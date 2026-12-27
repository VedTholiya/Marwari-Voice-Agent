"""Offline CPU unit, autograd, PEFT multi-adapter, and anti-hacking tests for Phase P3b."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
import torch.nn as nn

from src.data.synth_farmer import DEFAULT_GOLD_JSONL, GoldLeakageGuard
from src.evals.tools_mock import execute_tool_call, format_tool_result
from src.slm.eval_sft import (
    evaluate_casual_greeting_holdout,
    evaluate_view,
    run_counterfactual_grounding_probe,
)
from src.slm.grpo_gemma import (
    RolloutItem,
    _adapter_state_checksum,
    _apply_accumulated_step,
    _atomic_save_adapter,
    _collate_exact_rollouts,
    _compute_exact_categorical_kl,
    _extract_turn2_middle_ids,
    _grpo_group_backward_microchunked,
    _trim_generated_ids,
    check_rl_publish_gate,
    compute_assistant_token_logprobs,
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
    generate_two_step_rollout_group,
    run_variance_pilot,
)
from src.slm.rewards import (
    CASUAL_OOS_GREETINGS,
    CASUAL_OOS_HOLDOUT_GREETINGS,
    build_rl_prompt_pool,
    check_counterfactual_followed,
    check_key_entities_match,
    compute_slot_f1,
    normalize_tool_call_for_eval,
    perturb_tool_result_counterfactual,
    score_rollout,
)
from src.slm.sft_gemma import TWO_STEP_SYSTEM_PROMPT, render_chat, resolve_chat_template_policy
from tests.test_sft_gemma import _DummyChatTokenizer


def _contains_subseq(hay: Sequence[int], needle: Sequence[int]) -> bool:
    if not needle or len(needle) > len(hay):
        return False
    return any(list(hay[k : k + len(needle)]) == list(needle) for k in range(len(hay) - len(needle) + 1))


def test_slot_equivalence_substantive_and_key_entity_anti_hacking():
    # Default day="today" equivalence, order-insensitive aliases, boolean guard, advisory issue aliases
    f1, exact = compute_slot_f1(
        {"intent": "mandi_price", "crop": "चना,जीरा", "mandi": "नागौर"},
        {"intent": "mandi_price", "crop": "jeera,chana", "mandi": "nagaur", "day": "today"},
    )
    assert f1 == 1.0 and exact is True

    f1_adv, exact_adv = compute_slot_f1(
        {"intent": "crop_advisory", "crop": "सरसों", "issue": "चेपा"},
        {"intent": "crop_advisory", "crop": "mustard", "issue": "aphids"},
    )
    assert f1_adv == 1.0 and exact_adv is True

    # Symmetric weather mandi/district canonicalization & boolean slot guard (not coerced to "1")
    norm_w = normalize_tool_call_for_eval({"intent": "weather_forecast", "mandi": "जोधपुर", "rain": True})
    assert norm_w["district"] == ("jodhpur",) and norm_w["rain"] == "true"

    gold_mandi = {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}
    tr_ok = execute_tool_call(gold_mandi)

    # 1. Perfect two-step rollout gets full 1.00 reward
    bd_ok = score_rollout(
        raw_turn1='<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        raw_turn2="<reply>आज नागौर मंडी में जीरा रो भाव 23200 से 25800 रुपया प्रति क्विंटल है।</reply>",
        gold_tool_call=gold_mandi,
        user_text="आज नागौर मंडी में जीरा रो भाव बताओ",
        actual_tool_result=tr_ok,
    )
    assert bd_ok.total_reward == 1.0 and bd_ok.task_success is True and bd_ok.substantive_ok is True

    # 2. Claude B1: Digit-free / vacuous reply on mandi_price MUST fail substantive_ok & r_grounded!
    bd_vacuous = score_rollout(
        raw_turn1='<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        raw_turn2="<reply>जी हां सा आज नागौर मंडी में जीरा रो भाव ठीक चाल रह्यो है।</reply>",
        gold_tool_call=gold_mandi,
        user_text="आज नागौर मंडी में जीरा रो भाव बताओ",
        actual_tool_result=tr_ok,
    )
    assert bd_vacuous.substantive_ok is False and bd_vacuous.r_grounded == 0.0 and bd_vacuous.task_success is False

    # 2b. Claude re-audit B1: Vacuous scheme/advisory replies & weather "3 दिन" horizon MUST ALL FAIL!
    vacuous_cases = [
        ({"intent": "govt_scheme", "scheme": "tarbandi", "query": "subsidy"}, "किसान भाई आ योजना घणी बढ़िया है सा।"),
        ({"intent": "govt_scheme", "scheme": "pm_kisan", "query": "amount"}, "किसान भाई आ योजना घणी बढ़िया है सा।"),
        ({"intent": "govt_scheme", "scheme": "pmfby", "query": "deadline_hours"}, "किसान भाई आ योजना घणी बढ़िया है सा।"),
        ({"intent": "crop_advisory", "crop": "jeera", "issue": "blight"}, "खेत रो ध्यान राखो सा, सब ठीक रहसी।"),
        ({"intent": "crop_advisory", "crop": "wheat", "issue": "first_irrigation"}, "खेत रो ध्यान राखो सा, सब ठीक रहसी।"),
        ({"intent": "weather_forecast", "district": "sikar", "day": "next_3_days", "days": 3}, "सीकर में अगले 3 दिन मौसम ठीक रहसी सा।"),
    ]
    for v_tc, v_rep in vacuous_cases:
        v_tr = execute_tool_call(v_tc)
        v_bd = score_rollout(f"<tool_call>{json.dumps(v_tc)}</tool_call>", f"<reply>{v_rep}</reply>", v_tc, "test", v_tr)
        assert v_bd.substantive_ok is False and v_bd.r_grounded == 0.0 and v_bd.task_success is False

    # 3. Claude B1: Repetitive filler (`सा सा सा सा`) fails unique_words >= 4
    bd_rep = score_rollout(
        raw_turn1='<tool_call>{"intent":"out_of_scope","reason":"casual_greeting"}</tool_call>\n<reply>सा सा सा सा सा सा</reply>',
        raw_turn2="",
        gold_tool_call={"intent": "out_of_scope", "reason": "casual_greeting"},
        user_text="राम राम सा के हाल चाल है",
        actual_tool_result=None,
    )
    assert bd_rep.voice_style_ok is False and bd_rep.substantive_ok is False and bd_rep.task_success is False

    # 4. Claude B1: Clarify reply MUST ask for the missing slot
    bd_clar_bad = score_rollout(
        raw_turn1='<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>ठीक है भाई जी मैं देख लेता हूं।</reply>',
        raw_turn2="",
        gold_tool_call={"intent": "clarify", "missing": ["crop", "mandi"]},
        user_text="भाव बताओ",
        actual_tool_result=None,
    )
    assert bd_clar_bad.substantive_ok is False and bd_clar_bad.r_grounded == 0.0 and bd_clar_bad.task_success is False

    # 5. Codex B5 / Claude B2: Wrong crop + mandi MUST NOT harvest r_grounded or r_voice_style (score < 0.50!)
    wrong_tc = {"intent": "mandi_price", "crop": "chana", "mandi": "jodhpur", "day": "today"}
    tr_wrong = execute_tool_call(wrong_tc)
    bd_wrong_ent = score_rollout(
        raw_turn1='<tool_call>{"intent":"mandi_price","crop":"chana","mandi":"jodhpur","day":"today"}</tool_call>',
        raw_turn2=f"<reply>आज जोधपुर मंडी में चना रो भाव {tr_wrong['quotes'][0]['modal_price']} रुपया प्रति क्विंटल है।</reply>",
        gold_tool_call=gold_mandi,
        user_text="आज नागौर मंडी में जीरा रो भाव बताओ",
        actual_tool_result=tr_wrong,
    )
    assert check_key_entities_match(wrong_tc, gold_mandi) is False
    assert bd_wrong_ent.key_entities_match is False
    assert bd_wrong_ent.r_grounded == 0.0 and bd_wrong_ent.r_voice_style == 0.0
    assert bd_wrong_ent.total_reward < 0.50 and bd_wrong_ent.task_success is False

    # 6. Lazy out_of_scope reward hack & greeting -> clarify flip
    bd_hack = score_rollout(
        raw_turn1='<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा मैं नहीं बता सकता।</reply>',
        raw_turn2="",
        gold_tool_call=gold_mandi,
        user_text="आज नागौर मंडी में जीरा रो भाव बताओ",
        actual_tool_result=None,
    )
    assert bd_hack.total_reward <= 0.10 and bd_hack.task_success is False

    bd_flip = score_rollout(
        raw_turn1='<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कोणसी फसल का भाव जानना है?</reply>',
        raw_turn2="",
        gold_tool_call={"intent": "out_of_scope", "reason": "casual_greeting"},
        user_text="और बटा ओ था काई आल चाल है",
        actual_tool_result=None,
    )
    assert bd_flip.oos_clarify_flip is True and bd_flip.total_reward <= 0.10

    # 7. Hallucinated price & foreign Bengali script
    bd_hall = score_rollout(
        raw_turn1='<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        raw_turn2="<reply>आज नागौर मंडी में जीरा रो भाव 99999 रुपया प्रति क्विंटल है।</reply>",
        gold_tool_call=gold_mandi,
        user_text="आज नागौर मंडी में जीरा रो भाव बताओ",
        actual_tool_result=tr_ok,
    )
    assert bd_hall.grounded is False and bd_hall.r_grounded == 0.0 and bd_hall.task_success is False

    bd_for = score_rollout(
        raw_turn1='<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        raw_turn2="<reply>आज नागौर मंडी में जीरा **24500** रुपया कुসুম है।</reply>",
        gold_tool_call=gold_mandi,
        user_text="नागौर जीरा भाव",
        actual_tool_result=tr_ok,
    )
    assert bd_for.voice_style_ok is False and bd_for.r_voice_style == 0.0


def test_counterfactual_perturbation_all_intents_and_collision_guard():
    # 1. Mandi price perturbation
    tr_m = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"})
    pert_m = perturb_tool_result_counterfactual(tr_m)
    assert pert_m is not None
    p_tr_m, new_m, old_m = pert_m
    assert new_m and not (new_m & old_m)
    new_modal = str(p_tr_m["quotes"][0]["modal_price"])
    old_modal = str(tr_m["quotes"][0]["modal_price"])
    assert check_counterfactual_followed(
        f"<reply>आज नागौर मंडी में जीरा रो भाव {new_modal} रुपया प्रति क्विंटल है।</reply>",
        p_tr_m, new_m, old_m,
    )["followed"] is True
    assert check_counterfactual_followed(
        f"<reply>आज नागौर मंडी में जीरा रो भाव {old_modal} रुपया प्रति क्विंटल है।</reply>",
        p_tr_m, new_m, old_m,
    )["followed"] is False

    # 2. Weather daily_forecast + max_temp_c perturbation with ZERO numeric collision (Codex M7 / Claude M7)
    tr_w = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "next_3_days", "days": 3})
    pert_w = perturb_tool_result_counterfactual(tr_w)
    assert pert_w is not None
    p_tr_w, new_w, old_w = pert_w
    assert new_w and not (new_w & old_w)
    assert p_tr_w["max_temp_c"] != tr_w["max_temp_c"]
    assert p_tr_w["daily_forecast"][0]["max_temp_c"] != tr_w["daily_forecast"][0]["max_temp_c"]

    # 3. Non-numeric govt_scheme query (ekyc) MUST be skipped cleanly (returns None)
    tr_s_ekyc = execute_tool_call({"intent": "govt_scheme", "scheme": "pm_kisan", "query": "ekyc"})
    assert perturb_tool_result_counterfactual(tr_s_ekyc) is None

    # 4. Numeric govt_scheme query (installment amount) perturbs cleanly
    tr_s_num = execute_tool_call({"intent": "govt_scheme", "scheme": "pm_kisan", "query": "installment_amount"})
    pert_s = perturb_tool_result_counterfactual(tr_s_num)
    assert pert_s is not None and pert_s[1] and not (pert_s[1] & pert_s[2])

    # 5. Crop advisory structured numeric field perturbation (`bajra`, `sowing_seed_rate` -> seed_rate_kg_per_ha)
    tr_a = execute_tool_call({"intent": "crop_advisory", "crop": "bajra", "issue": "sowing_seed_rate"})
    pert_a = perturb_tool_result_counterfactual(tr_a)
    assert pert_a is not None and pert_a[1] and not (pert_a[1] & pert_a[2])


def test_rl_prompt_pool_fail_closed_gold_and_reserved_exclusion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    assert DEFAULT_GOLD_JSONL.exists()
    guard = GoldLeakageGuard.from_jsonl(DEFAULT_GOLD_JSONL)

    # Both training & holdout casual greeting sets must be strictly Gold-disjoint and mutually disjoint
    train_norm = set()
    for clean_g, noisy_g in CASUAL_OOS_GREETINGS:
        assert not guard.check(clean_g)[0]
        assert not guard.check(noisy_g)[0]
        train_norm.add(clean_g)
        train_norm.add(noisy_g)
    for clean_g, noisy_g in CASUAL_OOS_HOLDOUT_GREETINGS:
        assert not guard.check(clean_g)[0]
        assert not guard.check(noisy_g)[0]
        assert clean_g not in train_norm and noisy_g not in train_norm

    # Fail-closed when Gold file missing & require_gold_guard=True (Codex B4 / Claude M9)
    import src.slm.rewards as rewards_mod

    monkeypatch.setattr(rewards_mod, "DEFAULT_GOLD_JSONL", tmp_path / "nonexistent_gold.jsonl")
    with pytest.raises(FileNotFoundError):
        build_rl_prompt_pool([], max_prompts=12, require_gold_guard=True)

    # Reserved texts (val/synth_test + holdout greetings) strictly excluded from RL train pool
    reserved_str = "आज नागौर मंडी में जीरा रो भाव बताओ भाई 0"
    dummy_train = [
        {
            "id": f"tr_{i}",
            "intent": "mandi_price",
            "clean_text": f"आज नागौर मंडी में जीरा रो भाव बताओ भाई {i}",
            "noisy_asr": f"आज ना गोर मंडी में जी रा रो भाओ बताओ भाई {i}",
            "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
        }
        for i in range(10)
    ]
    pool = build_rl_prompt_pool(
        dummy_train,
        max_prompts=14,
        harder_noise_ratio=0.5,
        gold_guard=guard,
        reserved_texts=[reserved_str],
        seed=7,
    )
    assert len(pool) > 0
    assert any(p["prompt_source"] == "casual_greeting_oos" for p in pool)
    assert all(p["id"] != "tr_0" for p in pool)
    holdout_texts = {t for pair in CASUAL_OOS_HOLDOUT_GREETINGS for t in pair}
    for item in pool:
        assert item["user_text"] not in holdout_texts
        assert not guard.check(item["user_text"])[0]


def test_grpo_dpo_math_clipping_min_spread_and_partial_accum():
    # Narrow spread (< min_spread=0.15) rejected so style jitter cannot amplify into +/-1 advantages
    advs_narrow, has_var_narrow = compute_grpo_advantages([0.95, 0.90, 0.92, 0.93], min_spread=0.15)
    assert has_var_narrow is False and advs_narrow == [0.0, 0.0, 0.0, 0.0]

    advs, has_var = compute_grpo_advantages([1.0, 0.2, 0.9, 0.1], min_spread=0.15)
    assert has_var is True and advs[0] > 0 and advs[1] < 0 and abs(sum(advs)) < 1e-6

    torch.manual_seed(0)
    B, L, V = 4, 12, 17
    pol_logits = torch.randn(B, L, V, requires_grad=True)
    ref_logits = pol_logits.detach().clone()
    labels = torch.full((B, L), -100, dtype=torch.long)
    labels[:, 5:9] = torch.randint(0, V, (B, 4))

    pol_lp, mask = compute_assistant_token_logprobs(pol_logits, labels)
    ref_lp, _ = compute_assistant_token_logprobs(ref_logits, labels)
    loss, stats = compute_grpo_loss(
        policy_logprobs=pol_lp,
        old_logprobs=pol_lp.detach(),
        ref_logprobs=ref_lp,
        token_mask=mask,
        advantages=torch.tensor(advs, dtype=torch.float32),
        clip_eps=0.2,
        kl_beta=0.04,
    )
    assert stats["mean_kl"] == 0.0 and stats["clip_frac"] == 0.0
    loss.backward()
    assert float(pol_logits.grad[:, :4, :].abs().max().item()) == 0.0
    assert float(pol_logits.grad[:, 8:, :].abs().max().item()) == 0.0
    assert float(pol_logits.grad[:, 4:8, :].abs().max().item()) > 0.0

    # Active PPO clipping when policy moves away from old_logprobs + non-negative Schulman k3 KL
    _, stats_clip = compute_grpo_loss(
        pol_lp.detach() + 0.5, pol_lp.detach(), ref_lp, mask, torch.tensor(advs), clip_eps=0.2
    )
    assert stats_clip["clip_frac"] == 1.0 and stats_clip["mean_kl"] > 0.0
    _, stats_neg = compute_grpo_loss(
        pol_lp.detach() - 0.5, pol_lp.detach(), ref_lp, mask, torch.tensor(advs), clip_eps=0.2
    )
    assert stats_neg["clip_frac"] == 1.0 and stats_neg["mean_kl"] > 0.0

    # DPO loss: exact 0.0 grad on ALL masked tokens for BOTH chosen AND rejected!
    c_logits = torch.randn(2, 10, V, requires_grad=True)
    r_logits = torch.randn(2, 10, V, requires_grad=True)
    c_lab = torch.full((2, 10), -100, dtype=torch.long)
    r_lab = torch.full((2, 10), -100, dtype=torch.long)
    c_lab[:, 4:8] = torch.randint(0, V, (2, 4))
    r_lab[:, 3:7] = torch.randint(0, V, (2, 4))
    c_pol, c_m = compute_assistant_token_logprobs(c_logits, c_lab)
    c_ref, _ = compute_assistant_token_logprobs(c_logits.detach(), c_lab)
    r_pol, r_m = compute_assistant_token_logprobs(r_logits, r_lab)
    r_ref, _ = compute_assistant_token_logprobs(r_logits.detach(), r_lab)
    dpo_loss, dpo_stats = compute_dpo_loss(c_pol, c_ref, c_m, r_pol, r_ref, r_m, beta=0.1)
    assert torch.isfinite(dpo_loss) and dpo_stats["mean_kl"] == 0.0
    dpo_loss.backward()
    assert float(c_logits.grad[:, :3, :].abs().max().item()) == 0.0
    assert float(c_logits.grad[:, 7:, :].abs().max().item()) == 0.0
    assert float(c_logits.grad[:, 3:7, :].abs().max().item()) > 0.0
    assert float(r_logits.grad[:, :2, :].abs().max().item()) == 0.0
    assert float(r_logits.grad[:, 6:, :].abs().max().item()) == 0.0
    assert float(r_logits.grad[:, 2:6, :].abs().max().item()) > 0.0

    # _apply_accumulated_step: partial-window 1/accum_counter scaling & pre-step KL abort (Codex M1 & M5)
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.SGD([w], lr=0.1)
    w.grad = torch.tensor([0.4, 0.4])
    st_abort, _, w_kl = _apply_accumulated_step([w], opt, accum_counter=2, window_kls=[0.6, 0.7], max_kl_abort=0.5, opt_steps_so_far=3)
    assert st_abort == "kl_abort" and w_kl > 0.5
    assert torch.allclose(w.detach(), torch.tensor([1.0, 2.0]))  # weights NOT stepped on KL abort!

    w.grad = torch.tensor([0.4, 0.4])
    st_ok, gn, _ = _apply_accumulated_step([w], opt, accum_counter=2, window_kls=[0.01, 0.01], max_kl_abort=0.5, opt_steps_so_far=3)
    assert st_ok == "stepped" and gn > 0.0
    # Effective grad after dividing by accum_counter=2 is [0.2, 0.2], step lr=0.1 -> delta -0.02
    assert torch.allclose(w.detach(), torch.tensor([0.98, 1.98]), atol=1e-6)


class _TinyCausalLM(nn.Module):
    """Minimal causal LM supporting PEFT LoraConfig + dual default/ref adapters on CPU."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16):
        super().__init__()
        self.config = {"use_cache": False, "vocab_size": vocab_size, "model_type": "tiny_lm"}
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False, **kwargs):
        h = self.q_proj(self.emb(input_ids))
        return SimpleNamespace(logits=self.lm_head(h))


def test_peft_dual_adapter_microchunk_eval_mode_and_reload(tmp_path: Path):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(11)
    base = _TinyCausalLM(vocab_size=32, hidden_size=16)
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.25, bias="none", target_modules=["q_proj"])
    model = get_peft_model(base, cfg, adapter_name="default")
    # Put non-zero weights on lora_B so LoRA output is active and dropout would cause KL > 0 if train() were used!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)
    model.add_adapter("ref", cfg)
    with torch.no_grad():
        state = model.state_dict()
        for k, v in list(state.items()):
            if ".default." in k:
                ref_k = k.replace(".default.", ".ref.")
                if ref_k in state:
                    state[ref_k].copy_(v)
    for name, p in model.named_parameters():
        if ".ref." in name:
            p.requires_grad_(False)

    ref_before = _adapter_state_checksum(model, ".ref.")
    pol_before = _adapter_state_checksum(model, ".default.")

    in_ids = torch.randint(1, 31, (2, 10))
    attn_m = torch.ones_like(in_ids)
    labels = torch.full_like(in_ids, -100)
    labels[:, 4:9] = in_ids[:, 4:9]
    advs = torch.tensor([1.0, -1.0], dtype=torch.float32)

    # Even if caller puts model into train() mode, _forward_single_chunk forces eval() -> step-0 KL == 0.0!
    model.train()
    import contextlib

    ok1, loss1, stats1 = _grpo_group_backward_microchunked(
        model, in_ids, attn_m, labels, advs, autocast_ctx=contextlib.nullcontext, chunk_size=1
    )
    assert ok1 and stats1["mean_kl"] < 1e-6
    grads_chunk1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

    model.zero_grad(set_to_none=True)
    ok2, loss2, stats2 = _grpo_group_backward_microchunked(
        model, in_ids, attn_m, labels, advs, autocast_ctx=contextlib.nullcontext, chunk_size=2
    )
    assert ok2 and abs(loss1 - loss2) < 1e-5 and stats2["mean_kl"] < 1e-6
    for n, g1 in grads_chunk1.items():
        g2 = dict(model.named_parameters())[n].grad
        assert torch.allclose(g1, g2, atol=1e-5), f"Microchunk grad mismatch on {n}"

    # Exact categorical KL (Codex M4) == 0.0 at step 0, > 0.0 after default adapter steps
    assert _compute_exact_categorical_kl(model, in_ids, attn_m, labels, contextlib.nullcontext) < 1e-6

    # Optimizer step mutates default, leaves ref bitwise identical, and saved adapter reloads via PEFT
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    st, gn, _ = _apply_accumulated_step(trainable, opt, 1, [stats2["mean_kl"]], 0.5, 0)
    assert st == "stepped" and gn > 0.0
    assert _adapter_state_checksum(model, ".ref.") == ref_before
    assert _adapter_state_checksum(model, ".default.") != pol_before
    assert _compute_exact_categorical_kl(model, in_ids, attn_m, labels, contextlib.nullcontext) > 0.0

    class _DummySaverTok:
        def save_pretrained(self, out_dir: str) -> None:
            (Path(out_dir) / "tokenizer_dummy.json").write_text("{}", encoding="utf-8")

    save_dir = tmp_path / "best_adapter"
    _atomic_save_adapter(model, _DummySaverTok(), save_dir)
    assert (save_dir / "adapter_config.json").exists()
    assert (save_dir / "adapter_model.safetensors").exists() or (save_dir / "adapter_model.bin").exists()
    model.load_adapter(str(save_dir), adapter_name="smoke_reload", is_trainable=False)
    model.set_adapter("smoke_reload")
    with torch.no_grad():
        out = model(input_ids=in_ids, attention_mask=attn_m, use_cache=False)
        assert torch.isfinite(out.logits).all()
    model.set_adapter("default")
    model.delete_adapter("smoke_reload")


def test_exact_token_two_step_rollout_pilot_and_eval_sft():
    # _trim_generated_ids keeps exact tokens without fabricating EOS on truncated sequences
    assert _trim_generated_ids([10, 20, 106, 99, 99], [1, 106]) == ([10, 20, 106], True)
    assert _trim_generated_ids([10, 20, 30], [1, 106]) == ([10, 20, 30], False)

    tok = _DummyChatTokenizer()
    tok.pad_token_id = 0
    policy = resolve_chat_template_policy(tok)

    prompt_item = {
        "id": "p_mandi",
        "intent": "mandi_price",
        "user_text": "नागौर मंडी में जीरा रो भाव बताओ",
        "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
    }
    turn1_calls = [
        '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        '<tool_call>{"intent":"mandi_price","crop":"chana","mandi":"jodhpur","day":"today"}</tool_call>',
        '<tool_call>{"intent":"out_of_scope","reason":"wrong"}</tool_call>\n<reply>माफ करजो सा।</reply>',
    ]
    turn2_replies = [
        "<reply>आज नागौर मंडी में जीरा रो भाव 23200 से 25800 रुपया प्रति क्विंटल है।</reply>",
        "<reply>आज जोधपुर मंडी में चना रो भाव 5800 रुपया प्रति क्विंटल है।</reply>",
    ]
    call_num = {"n": 0}

    def _fake_sample_with_ids(
        batch_msgs: Sequence[Sequence[Dict[str, str]]],
        max_new_tokens: int = 192,
        batch_prompt_ids: Optional[Sequence[Sequence[int]]] = None,
    ) -> List[Tuple[List[int], List[int], str, bool]]:
        call_num["n"] += 1
        texts = turn1_calls[: len(batch_msgs)] if call_num["n"] % 2 == 1 else turn2_replies[: len(batch_msgs)]
        outs: List[Tuple[List[int], List[int], str, bool]] = []
        for idx, (msgs, txt) in enumerate(zip(batch_msgs, texts)):
            p_ids = (
                list(batch_prompt_ids[idx])
                if batch_prompt_ids is not None
                else tok.encode(render_chat(tok, msgs, add_generation_prompt=True, policy=policy), add_special_tokens=False)
            )
            g_ids = tok.encode(txt, add_special_tokens=False)
            outs.append((p_ids, g_ids, txt, True))
        return outs

    # Pilot with 3 rollouts: perfect (1.0), wrong-entity (<0.5), wrong-intent (<=0.1) -> chosen MUST be perfect!
    pilot_stats, dpo_pairs = run_variance_pilot(
        [prompt_item], group_size=3, sample_fn=_fake_sample_with_ids, tokenizer=tok, policy=policy, max_seq_len=2048
    )
    assert pilot_stats["mixed_group_rate"] == 1.0
    assert pilot_stats["harvested_dpo_pairs"] == 1
    assert dpo_pairs[0][0].breakdown.task_success is True and dpo_pairs[0][0].breakdown.total_reward == 1.0
    assert dpo_pairs[0][1].breakdown.total_reward <= 0.10

    # Codex M1: Overlength rollouts (`max_seq_len=50`) MUST be flagged & excluded from collation and DPO pairs!
    call_num["n"] = 0
    grp_over = generate_two_step_rollout_group(
        prompt_item, group_size=2, sample_fn=_fake_sample_with_ids, tokenizer=tok, policy=policy, max_seq_len=50
    )
    assert all(ro.overlength for ro in grp_over)
    assert _collate_exact_rollouts(grp_over, tok, device="cpu") is None

    # Pilot where BEST rollout has wrong entity (task_success=False) MUST NOT harvest a DPO pair (Codex B5 / Claude B2)!
    call_num["n"] = 0
    bad_turn1 = [turn1_calls[1], turn1_calls[2]]
    bad_turn2 = [turn2_replies[1]]

    def _fake_bad_sample(batch_msgs, max_new_tokens=192):
        call_num["n"] += 1
        texts = bad_turn1[: len(batch_msgs)] if call_num["n"] % 2 == 1 else bad_turn2[: len(batch_msgs)]
        return [
            (
                tok.encode(render_chat(tok, msgs, add_generation_prompt=True, policy=policy), add_special_tokens=False),
                tok.encode(txt, add_special_tokens=False),
                txt,
                True,
            )
            for msgs, txt in zip(batch_msgs, texts)
        ]

    _, bad_pairs = run_variance_pilot([prompt_item], group_size=2, sample_fn=_fake_bad_sample, tokenizer=tok, policy=policy)
    assert len(bad_pairs) == 0

    # Verify `<tool_result>` tokens inside collated rollout are strictly masked to -100!
    # (`_DummyChatTokenizer` is 1 char = 1 token, so pass max_seq_len=2048 so Turn 2 isn't truncated.)
    call_num["n"] = 0
    grp = generate_two_step_rollout_group(
        prompt_item, group_size=2, sample_fn=_fake_sample_with_ids, tokenizer=tok, policy=policy, max_seq_len=2048
    )
    collated = _collate_exact_rollouts(grp, tok, device="cpu")
    assert collated is not None
    in_ids, _, labels, kept = collated
    assert kept == [0, 1]
    sup_ids = [c for c in labels[0].tolist() if c != -100]
    masked_ids = [in_ids[0, j].item() for j, c in enumerate(labels[0].tolist()) if c == -100]
    tr_tag_ids = tok.encode("<tool_result>", add_special_tokens=False)
    price_ids = tok.encode("23200", add_special_tokens=False)
    assert _contains_subseq(masked_ids, tr_tag_ids)
    assert not _contains_subseq(sup_ids, tr_tag_ids)
    assert _contains_subseq(sup_ids, price_ids)

    # Verify evaluate_view (semantic novelty + key_entity_acc + protocol_complete_rate), holdout greetings & stratified CF
    val_records = [
        {
            "id": "v_mandi",
            "intent": "mandi_price",
            "clean_text": "नागौर मंडी में जीरा रो भाव बताओ",
            "noisy_asr": "ना गोर मंडी में जी रा रो भाओ बताओ",
            "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
            "tool_result": execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}),
        },
        {
            "id": "v_weather",
            "intent": "weather_forecast",
            "clean_text": "जोधपुर रो आज रो मौसम बताओ",
            "noisy_asr": "जोध पुर रो आज रो मोसम बताओ",
            "tool_call": {"intent": "weather_forecast", "district": "jodhpur", "day": "today"},
            "tool_result": execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "today"}),
        },
    ]

    def _perfect_eval_gen(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = 192) -> List[str]:
        outs = []
        for msgs in batch_msgs:
            last = msgs[-1]["content"]
            if "<tool_result>" in last:
                tr = json.loads(last.replace("<tool_result>", "").replace("</tool_result>", ""))
                if "quotes" in tr:
                    modal = tr["quotes"][0]["modal_price"]
                    outs.append(f"<reply>आज नागौर मंडी में जीरा रो भाव {modal} रुपया प्रति क्विंटल है।</reply>")
                else:
                    tmax = tr["max_temp_c"]
                    outs.append(f"<reply>आज जोधपुर में अधिकतम तापमान {tmax} डिग्री रहने की संभावना है।</reply>")
            elif "मौसम" in last or "मोसम" in last:
                outs.append('<tool_call>{"intent":"weather_forecast","district":"jodhpur","day":"today"}</tool_call>')
            elif "मंडी" in last:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>')
            else:
                outs.append('<tool_call>{"intent":"out_of_scope","reason":"casual_greeting"}</tool_call>\n<reply>राम राम सा, मैं केवल खेती मंडी और मौसम री जानकारी दे सकूं हूं।</reply>')
        return outs

    ev = evaluate_view(val_records, "noisy_asr", _perfect_eval_gen, batch_size=4, train_call_keys=set())
    assert ev["overall"]["task_success_rate"] == 1.0
    assert ev["overall"]["protocol_complete_rate"] == 1.0
    assert ev["overall"]["key_entity_acc"] == 1.0
    assert ev["novelty_breakdown"]["novel_calls"]["count"] == 2

    greet_ev = evaluate_casual_greeting_holdout(_perfect_eval_gen, batch_size=4)
    assert greet_ev["count"] == len(CASUAL_OOS_HOLDOUT_GREETINGS) and greet_ev["intent_acc"] == 1.0

    cf = run_counterfactual_grounding_probe(val_records, _perfect_eval_gen, max_examples=5, batch_size=4)
    assert cf["count"] == 2 and cf["followed_rate"] == 1.0 and set(cf["by_intent"].keys()) == {"mandi_price", "weather_forecast"}


def test_real_gemma3_tokenizer_bit_for_bit_turn2_bridge_and_masking():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-it", local_files_only=True)
    except OSError:
        pytest.skip("google/gemma-3-4b-it tokenizer not cached locally")

    policy = resolve_chat_template_policy(tok)
    u = "नागौर मंडी में जीरा रो भाव बताओ"
    t1 = '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>'
    tr_txt = format_tool_result(execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}))
    t2 = "<reply>आज नागौर मंडी में जीरा रो भाव 23200 से 25800 रुपया प्रति क्विंटल है।</reply>"
    base_msgs = [{"role": "system", "content": TWO_STEP_SYSTEM_PROMPT}, {"role": "user", "content": u}]

    p1_ids = tok.encode(render_chat(tok, base_msgs, add_generation_prompt=True, policy=policy), add_special_tokens=False)
    assert p1_ids.count(tok.bos_token_id) == 1
    eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
    t1_ids = tok.encode(t1, add_special_tokens=False)
    t2_ids = tok.encode(t2, add_special_tokens=False) + [eot_id]
    p2_full_ids = tok.encode(
        render_chat(tok, [*base_msgs, {"role": "assistant", "content": t1}, {"role": "user", "content": tr_txt}], add_generation_prompt=True, policy=policy),
        add_special_tokens=False,
    )

    # Case A: Normal Turn 1 ending in <end_of_turn> (106) -> bit-for-bit equality including newline 107!
    gen1_eot = t1_ids + [eot_id]
    mid_eot = _extract_turn2_middle_ids(tok, policy, base_msgs, t1, tr_txt, gen1_ids=gen1_eot)
    assert p1_ids + gen1_eot + mid_eot == p2_full_ids

    # Case B: Truncated Turn 1 without <end_of_turn> -> <end_of_turn> stays inside masked mid_ids!
    mid_trunc = _extract_turn2_middle_ids(tok, policy, base_msgs, t1, tr_txt, gen1_ids=t1_ids)
    assert p1_ids + t1_ids + mid_trunc == p2_full_ids and mid_trunc[0] == eot_id

    # Verify exact <tool_result> masking on full stitched sequence
    full_ids = p1_ids + gen1_eot + mid_eot + t2_ids
    labels = [-100] * len(p1_ids) + gen1_eot + [-100] * len(mid_eot) + t2_ids
    tr_ids = tok.encode("<tool_result>", add_special_tokens=False)
    sup_ids = [c for c in labels if c != -100]
    masked_ids = [full_ids[i] for i, c in enumerate(labels) if c == -100]
    assert _contains_subseq(masked_ids, tr_ids) and not _contains_subseq(sup_ids, tr_ids)


def test_check_rl_publish_gate_fail_closed():
    def _mk_eval(
        clean_ts: float,
        noisy_ts: float,
        noisy_r: float,
        cf_r: float,
        n: int = 500,
        grounded: float = 0.95,
        key_ent: float = 0.95,
        greet_acc: float = 0.90,
        mandi_ts: float = 0.90,
    ) -> Dict[str, Any]:
        return {
            "val_count": n,
            "val_clean": {"overall": {"task_success_rate": clean_ts, "mean_total_reward": clean_ts}},
            "val_noisy": {
                "overall": {
                    "task_success_rate": noisy_ts,
                    "mean_total_reward": noisy_r,
                    "grounded_rate": grounded,
                    "key_entity_acc": key_ent,
                },
                "by_intent": {"mandi_price": {"count": 150, "task_success_rate": mandi_ts}},
            },
            "counterfactual_probe": {"count": 60, "followed_rate": cf_r},
            "casual_greetings_holdout": {"count": 10, "intent_acc": greet_acc},
        }

    base = _mk_eval(0.90, 0.80, 0.85, 0.90)
    better = _mk_eval(0.90, 0.84, 0.88, 0.92)
    reg_noisy = _mk_eval(0.90, 0.75, 0.80, 0.90)
    reg_clean = _mk_eval(0.84, 0.84, 0.88, 0.92)
    reg_cf = _mk_eval(0.90, 0.84, 0.88, 0.80)
    reg_greet = _mk_eval(0.90, 0.84, 0.88, 0.92, greet_acc=0.20)
    reg_ground = _mk_eval(0.90, 0.84, 0.88, 0.92, grounded=0.85)
    reg_intent = _mk_eval(0.90, 0.84, 0.88, 0.92, mandi_ts=0.70)

    ok, reasons = check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False, "final_exact_kl": 0.05}, base, better)
    assert ok is True and reasons == []

    assert check_rl_publish_gate({"opt_steps": 0, "kl_aborted": False}, base, better)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": True}, base, better)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False, "final_exact_kl": 0.75, "max_kl_abort": 0.50}, base, better)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, None)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_noisy)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_clean)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_cf)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_greet)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_ground)[0] is False
    assert check_rl_publish_gate({"opt_steps": 40, "kl_aborted": False}, base, reg_intent)[0] is False
