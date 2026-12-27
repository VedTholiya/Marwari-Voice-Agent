"""
Phase P3b: Two-Step Verifiable-Reward Post-Training (GRPO + Verifier-Scored DPO Fallback)
for Gemma-3-4B-IT on AMD MI300X (Zero Black Boxes).

Hardened mathematical & operational invariants (post dual Codex + Claude audits):
  1. Exact on-policy distribution match: rollouts sample at `temperature=1.0, top_p=1.0, top_k=0`
     with `use_cache=True`, preserving exact sampled token IDs (NO decode->re-encode round-trip and
     NO fabricated `<end_of_turn>` on truncated rollouts!).
  2. Zero stale pilot reuse in GRPO: pilot rollouts measure `mixed_group_rate` & harvest off-policy
     DPO pairs (`chosen.task_success == True` required); online GRPO generates fresh on-policy
     rollouts at current policy weights for every prompt.
  3. Deterministic `model.eval()` during BOTH `"default"` and `"ref"` log-prob forwards so
     `lora_dropout=0.05` is disabled and step-0 KL is mathematically `0.000000`.
  4. True per-microchunk `.backward()` (bounds peak FP32 logit VRAM), exact gradient division by
     actual contributing `accum_counter` (handles partial trailing windows cleanly), full counter
     reset on non-finite loss, and pre-step window-averaged KL guard with `last_good_adapter` rollback.
  5. Fail-closed Gold-100 & split separation (`resolve_sft_records` + reserved `val`/`synth_test`
     collision check), fail-closed `check_rl_publish_gate()` (never ships regressed/zero-step/KL-aborted
     adapters), and real dual-algorithm (`GRPO` + `DPO`) smoke gate verifying changed policy weights
     and bitwise-unchanged reference weights.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.asr.train_whisper import push_artifacts_to_hub
from src.data.synth_farmer import (
    DEFAULT_GOLD_JSONL,
    GoldLeakageGuard,
    RealASRErrorModel,
)
from src.demo.agent_pipeline import (
    format_tool_call_tag,
    parse_tool_call_tag,
)
from src.evals.tools_mock import (
    ACTION_INTENTS,
    execute_tool_call,
    format_tool_result,
)
from src.slm.eval_sft import (
    TURN1_MAX_NEW_TOKENS,
    TURN2_MAX_NEW_TOKENS,
    evaluate_view,
    generate_batch_greedy,
    load_jsonl,
)
from src.slm.rewards import (
    RewardBreakdown,
    build_rl_prompt_pool,
    score_rollout,
)
from src.slm.sft_gemma import (
    DEFAULT_MODEL_ID,
    DUMMY_FARMER_EXAMPLES,
    TWO_STEP_SYSTEM_PROMPT,
    ChatTemplatePolicy,
    native_bf16_supported,
    render_chat,
    resolve_chat_template_policy,
    resolve_sft_records,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save_adapter(model: Any, tokenizer: Any, dest_dir: Path) -> None:
    """Atomically save ONLY the trainable `'default'` PEFT adapter + tokenizer at root of `dest_dir`."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest_dir.parent / f".{dest_dir.name}.tmp_{os.getpid()}_{int(time.time() * 1000)}"
    backup_dir = dest_dir.parent / f".{dest_dir.name}.bak_{os.getpid()}_{int(time.time() * 1000)}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")
        if hasattr(model, "save_pretrained"):
            try:
                model.save_pretrained(tmp_dir, selected_adapters=["default"])
            except TypeError:
                model.save_pretrained(tmp_dir)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(tmp_dir)

        moved_old = False
        if dest_dir.exists():
            dest_dir.rename(backup_dir)
            moved_old = True
        try:
            tmp_dir.rename(dest_dir)
        except Exception:
            if moved_old and backup_dir.exists() and not dest_dir.exists():
                backup_dir.rename(dest_dir)
            raise
        if moved_old and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _resolve_stop_ids(tokenizer: Any) -> Optional[List[int]]:
    stop_ids: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        stop_ids.append(eos_id)
    elif isinstance(eos_id, (list, tuple)):
        stop_ids.extend(int(x) for x in eos_id if isinstance(x, int))
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(conv):
        eot_id = conv("<end_of_turn>")
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id and eot_id not in stop_ids:
            stop_ids.append(eot_id)
    return stop_ids or None


def _adapter_state_checksum(model: Any, adapter_substr: str) -> str:
    """Compute deterministic SHA-256 over all tensors matching `adapter_substr` (e.g., '.ref.')."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if adapter_substr in name:
            h.update(name.encode("utf-8"))
            h.update(param.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def _snapshot_default_weights(model: Any) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().clone().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _restore_default_weights(model: Any, snapshot: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snapshot:
                param.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))


# ---- Exact Token-Level Sequence Construction (Zero Decode->Re-Encode Drift!) ----


def _trim_generated_ids(gen_ids: Sequence[int], stop_ids: Optional[Sequence[int]]) -> Tuple[List[int], bool]:
    """Slice generated token IDs up to and including the first emitted stop ID. Returns `(ids, hit_eos)`."""
    stops = set(stop_ids or ())
    out: List[int] = []
    for tok_id in gen_ids:
        out.append(int(tok_id))
        if int(tok_id) in stops:
            return out, True
    return out, False


def _extract_turn2_middle_ids(
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    base_msgs: Sequence[Dict[str, str]],
    turn1_text: str,
    tool_result_text: str,
    gen1_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Extract the exact masked template token span connecting `p1_ids + gen1_ids` to Turn 2 generation
    prompt (containing any un-emitted Turn 1 close tokens plus `<tool_result>` as a masked user turn).

    Handles Gemma-3's `<end_of_turn>\\n` boundary cleanly: `model.generate` stops at `<end_of_turn>`
    (token 106) without emitting `\\n` (token 107), so `mid_ids` keeps `[107, 105, ...]` while
    avoiding duplicate `106`, yielding bit-for-bit equality with `render_chat(..., add_generation_prompt=True)`.
    """
    clean_t1 = turn1_text.strip()
    s0 = render_chat(tokenizer, base_msgs, add_generation_prompt=True, policy=policy)
    msgs_after_t1 = [*base_msgs, {"role": "assistant", "content": clean_t1}]
    msgs_before_t2 = [*msgs_after_t1, {"role": "user", "content": tool_result_text}]
    s1 = render_chat(tokenizer, msgs_after_t1, add_generation_prompt=False, policy=policy)
    s2 = render_chat(tokenizer, msgs_before_t2, add_generation_prompt=True, policy=policy)
    if not s2.startswith(s1):
        raise ValueError("Chat template Turn 2 prefix does not cleanly extend Turn 1 output.")

    # Prefer slicing right after `s0 + clean_t1`; fall back to a clean sentinel if `clean_t1` is empty or merged.
    ids_before_close = tokenizer.encode(s0 + clean_t1, add_special_tokens=False)
    ids1 = tokenizer.encode(s1, add_special_tokens=False)
    ids2 = tokenizer.encode(s2, add_special_tokens=False)
    if (
        clean_t1
        and s1.startswith(s0 + clean_t1)
        and ids1[: len(ids_before_close)] == ids_before_close
        and ids2[: len(ids_before_close)] == ids_before_close
    ):
        close_len = len(ids1) - len(ids_before_close)
        full_mid = ids2[len(ids_before_close) :]
    else:
        sentinel = "TURN1_BOUNDARY_SENTINEL_9917"
        s1_sent = render_chat(
            tokenizer, [*base_msgs, {"role": "assistant", "content": sentinel}], add_generation_prompt=False, policy=policy
        )
        s2_sent = render_chat(
            tokenizer,
            [*base_msgs, {"role": "assistant", "content": sentinel}, {"role": "user", "content": tool_result_text}],
            add_generation_prompt=True,
            policy=policy,
        )
        ids_pre = tokenizer.encode(s0 + sentinel, add_special_tokens=False)
        ids1_sent = tokenizer.encode(s1_sent, add_special_tokens=False)
        ids2_sent = tokenizer.encode(s2_sent, add_special_tokens=False)
        if ids1_sent[: len(ids_pre)] != ids_pre or ids2_sent[: len(ids_pre)] != ids_pre:
            raise ValueError("Token boundary merge detected between Turn 1 and Turn 2 tool_result wrapper.")
        close_len = len(ids1_sent) - len(ids_pre)
        full_mid = ids2_sent[len(ids_pre) :]

    # Strip only the exact prefix of Turn 1 close tokens that `gen1_ids` ALREADY emitted (e.g. `<end_of_turn>`).
    overlap = 0
    if gen1_ids and close_len > 0:
        max_k = min(close_len, len(gen1_ids), len(full_mid))
        gen1_list = [int(x) for x in gen1_ids]
        for k in range(max_k, 0, -1):
            if gen1_list[-k:] == full_mid[:k]:
                overlap = k
                break
    return full_mid[overlap:]


# ---- Core Mathematical Building Blocks (100% Auditable & Unit-Testable on CPU) ----


def compute_assistant_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-token log-probabilities strictly on supervised assistant tokens (`labels != -100`).
    Casts logits to FP32 before `log_softmax` for numerical stability under BF16.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return gathered * mask.to(gathered.dtype), mask


def compute_grpo_advantages(
    rewards: Sequence[float],
    clip_value: float = 5.0,
    min_spread: float = 0.15,
    min_std: float = 1e-6,
) -> Tuple[List[float], bool]:
    """
    Group-normalized GRPO advantage: `A_i = (r_i - mean(r)) / (std(r) + 1e-8)`.
    Rejects groups with spread `< min_spread` so tiny style noise cannot get full-size advantages (Claude M5).
    """
    if not rewards:
        return [], False
    arr = np.asarray(rewards, dtype=np.float64)
    spread = float(np.max(arr) - np.min(arr))
    std = float(np.std(arr))
    if spread < min_spread or std < min_std:
        return [0.0] * len(rewards), False
    mean = float(np.mean(arr))
    advs = [float(np.clip((r - mean) / (std + 1e-8), -clip_value, clip_value)) for r in rewards]
    return advs, True


def compute_grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Pure PyTorch clipped GRPO objective with non-negative Schulman k3 KL penalty:
      `kl_t = exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1 >= 0`
      (clamped at delta <= 10.0 for float32 overflow protection; sampled k3 diagnostic reported separately).
    """
    mask_f = token_mask.to(policy_logprobs.dtype)
    tok_counts = mask_f.sum(dim=-1).clamp_min(1.0)

    log_ratio = torch.clamp(policy_logprobs - old_logprobs.detach(), -10.0, 10.0)
    ratio = torch.exp(log_ratio)

    adv = advantages.to(policy_logprobs.dtype).unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_term = torch.minimum(surr1, surr2)

    kl_delta = torch.clamp(ref_logprobs.detach() - policy_logprobs, -10.0, 10.0)
    kl_per_tok = torch.exp(kl_delta) - kl_delta - 1.0

    per_seq_obj = ((pg_term - kl_beta * kl_per_tok) * mask_f).sum(dim=-1) / tok_counts
    valid_seq = (mask_f.sum(dim=-1) > 0).to(policy_logprobs.dtype)
    denom = valid_seq.sum().clamp_min(1.0)
    loss = -(per_seq_obj * valid_seq).sum() / denom

    with torch.no_grad():
        total_toks = mask_f.sum().clamp_min(1.0)
        mean_kl = float((kl_per_tok * mask_f).sum().item() / total_toks.item())
        clip_frac = float((((ratio - 1.0).abs() > clip_eps).to(mask_f.dtype) * mask_f).sum().item() / total_toks.item())
        mean_pg = float((pg_term * mask_f).sum().item() / total_toks.item())

    return loss, {"mean_kl": round(mean_kl, 6), "clip_frac": round(clip_frac, 4), "mean_pg": round(mean_pg, 6)}


def compute_dpo_loss(
    chosen_pol_lp: torch.Tensor,
    chosen_ref_lp: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_pol_lp: torch.Tensor,
    rejected_ref_lp: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float = 0.1,
    sft_anchor_weight: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Verifier-Scored DPO loss strictly over assistant-only tokens (with small NLL anchor on chosen).
    """
    c_mask_f = chosen_mask.to(chosen_pol_lp.dtype)
    r_mask_f = rejected_mask.to(rejected_pol_lp.dtype)

    c_pol_sum = (chosen_pol_lp * c_mask_f).sum(dim=-1)
    c_ref_sum = (chosen_ref_lp.detach() * c_mask_f).sum(dim=-1)
    r_pol_sum = (rejected_pol_lp * r_mask_f).sum(dim=-1)
    r_ref_sum = (rejected_ref_lp.detach() * r_mask_f).sum(dim=-1)

    logits = beta * ((c_pol_sum - c_ref_sum) - (r_pol_sum - r_ref_sum))
    dpo_term = -F.logsigmoid(logits).mean()

    c_toks = c_mask_f.sum(dim=-1).clamp_min(1.0)
    nll_anchor = -(c_pol_sum / c_toks).mean()
    loss = dpo_term + sft_anchor_weight * nll_anchor

    with torch.no_grad():
        c_kl_delta = torch.clamp(chosen_ref_lp.detach() - chosen_pol_lp, -10.0, 10.0)
        c_kl_tok = torch.exp(c_kl_delta) - c_kl_delta - 1.0
        r_kl_delta = torch.clamp(rejected_ref_lp.detach() - rejected_pol_lp, -10.0, 10.0)
        r_kl_tok = torch.exp(r_kl_delta) - r_kl_delta - 1.0
        tot_mask = (c_mask_f.sum() + r_mask_f.sum()).clamp_min(1.0)
        mean_kl = float(((c_kl_tok * c_mask_f).sum() + (r_kl_tok * r_mask_f).sum()).item() / tot_mask.item())
        acc = float((logits > 0).float().mean().item())
        margin = float(logits.mean().item())

    return loss, {
        "dpo_acc": round(acc, 4),
        "dpo_margin": round(margin, 4),
        "mean_kl": round(mean_kl, 6),
        "nll_anchor": round(float(nll_anchor.item()), 4),
    }


# ---- Exact-Token Two-Step Rollout Generator ----


@dataclass
class RolloutItem:
    prompt_id: str
    user_text: str
    input_ids: List[int]
    labels: List[int]
    raw_turn1: str
    raw_turn2: str
    hit_eos_t1: bool
    hit_eos_t2: bool
    breakdown: RewardBreakdown
    overlength: bool = False


def _sample_batch_turns_with_ids(
    model: Any,
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    batch_messages: Sequence[Sequence[Dict[str, str]]],
    device: str,
    max_new_tokens: int = TURN1_MAX_NEW_TOKENS,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    stop_token_ids: Optional[List[int]] = None,
    batch_prompt_ids: Optional[Sequence[Sequence[int]]] = None,
    autocast_ctx: Any = contextlib.nullcontext,
) -> List[Tuple[List[int], List[int], str, bool]]:
    """
    Sample a batch of turns directly from the exact policy distribution (`T=1.0, top_p=1.0, top_k=0`),
    returning `(prompt_ids, trimmed_gen_ids, decoded_text, hit_eos)` per rollout so likelihood scoring
    uses the EXACT sampled token IDs (Codex B2 / Claude M3 & M4).
    When `batch_prompt_ids` is provided (Turn 2), generation conditions on those exact token IDs so
    Turn 2 sampling and GRPO/DPO forward passes share bit-for-bit identical prefixes.
    """
    if batch_prompt_ids is not None:
        encoded = [[int(x) for x in ids] for ids in batch_prompt_ids]
    else:
        if not batch_messages:
            return []
        encoded = []
        for msgs in batch_messages:
            prompt_str = render_chat(tokenizer, msgs, add_generation_prompt=True, policy=policy)
            encoded.append(tokenizer.encode(prompt_str, add_special_tokens=False))
    if not encoded:
        return []

    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", 0)
    )
    max_len = max(len(ids) for ids in encoded)
    padded_ids = [[pad_id] * (max_len - len(ids)) + ids for ids in encoded]
    attn_masks = [[0] * (max_len - len(ids)) + [1] * len(ids) for ids in encoded]

    input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=device)

    gen_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": True,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "num_beams": 1,
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    if stop_token_ids:
        gen_kwargs["eos_token_id"] = stop_token_ids if len(stop_token_ids) > 1 else stop_token_ids[0]

    model.eval()
    with torch.no_grad():
        with autocast_ctx():
            out_ids = model.generate(**gen_kwargs)

    outs: List[Tuple[List[int], List[int], str, bool]] = []
    for i, p_ids in enumerate(encoded):
        raw_gen = out_ids[i, max_len:].tolist()
        gen_ids, hit_eos = _trim_generated_ids(raw_gen, stop_token_ids)
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        outs.append((p_ids, gen_ids, text, hit_eos))
    return outs


def generate_two_step_rollout_group(
    prompt_item: Dict[str, Any],
    group_size: int,
    sample_fn: Any,
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    max_seq_len: int = 1024,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> List[RolloutItem]:
    """
    Generate `group_size` two-step rollouts preserving exact sampled token IDs and strictly masking
    system, user query, and `<tool_result>` tokens to `-100`.
    """
    user_text = str(prompt_item["user_text"])
    gold_tc = prompt_item["tool_call"]
    base_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]

    t1_batch = [base_msgs for _ in range(group_size)]
    t1_outs = sample_fn(t1_batch, max_new_tokens=TURN1_MAX_NEW_TOKENS)

    t2_indices: List[int] = []
    t2_msgs_batch: List[List[Dict[str, str]]] = []
    t2_prompt_ids_batch: List[List[int]] = []
    actual_results: List[Optional[Dict[str, Any]]] = [None] * group_size
    mid_ids_map: Dict[int, List[int]] = {}

    for i, (p1_ids, gen1_ids, raw_t1, hit_eos1) in enumerate(t1_outs):
        tc, err = parse_tool_call_tag(raw_t1)
        if tc is not None and err is None and str(tc["intent"]).strip() in ACTION_INTENTS:
            tr = execute_tool_call(tc)
            actual_results[i] = tr
            if tr.get("status") not in ("missing_slot", "invalid"):
                tr_text = format_tool_result(tr)
                mid_ids = _extract_turn2_middle_ids(
                    tokenizer, policy, base_msgs, raw_t1, tr_text, gen1_ids=gen1_ids
                )
                mid_ids_map[i] = mid_ids
                t2_indices.append(i)
                t2_prompt_ids_batch.append(list(p1_ids) + list(gen1_ids) + list(mid_ids))
                t2_msgs_batch.append(
                    [
                        *base_msgs,
                        {"role": "assistant", "content": raw_t1},
                        {"role": "user", "content": tr_text},
                    ]
                )

    t2_outs_map: Dict[int, Tuple[List[int], List[int], str, bool]] = {}
    if t2_msgs_batch:
        sig = inspect.signature(sample_fn)
        if "batch_prompt_ids" in sig.parameters:
            t2_outs = sample_fn(
                t2_msgs_batch,
                max_new_tokens=TURN2_MAX_NEW_TOKENS,
                batch_prompt_ids=t2_prompt_ids_batch,
            )
        else:
            t2_outs = sample_fn(t2_msgs_batch, max_new_tokens=TURN2_MAX_NEW_TOKENS)
        for idx_pos, tup in zip(t2_indices, t2_outs):
            t2_outs_map[idx_pos] = tup

    rollouts: List[RolloutItem] = []
    for i, (p1_ids, gen1_ids, raw_t1, hit_eos1) in enumerate(t1_outs):
        if i in t2_outs_map:
            _, gen2_ids, raw_t2, hit_eos2 = t2_outs_map[i]
            mid_ids = mid_ids_map[i]
            full_ids = list(p1_ids) + list(gen1_ids) + list(mid_ids) + list(gen2_ids)
            labels = (
                [-100] * len(p1_ids)
                + list(gen1_ids)
                + [-100] * len(mid_ids)
                + list(gen2_ids)
            )
        else:
            raw_t2 = ""
            hit_eos2 = True
            full_ids = list(p1_ids) + list(gen1_ids)
            labels = [-100] * len(p1_ids) + list(gen1_ids)

        overlength = len(full_ids) > max_seq_len
        if overlength:
            # Reject overlength trajectories cleanly instead of silently truncating trained tokens (Codex M1)
            full_ids = []
            labels = []

        bd = score_rollout(
            raw_turn1=raw_t1,
            raw_turn2=raw_t2,
            gold_tool_call=gold_tc,
            user_text=user_text,
            actual_tool_result=actual_results[i],
        )
        rollouts.append(
            RolloutItem(
                prompt_id=str(prompt_item["id"]),
                user_text=user_text,
                input_ids=full_ids,
                labels=labels,
                raw_turn1=raw_t1,
                raw_turn2=raw_t2,
                hit_eos_t1=hit_eos1,
                hit_eos_t2=hit_eos2,
                breakdown=bd,
                overlength=overlength,
            )
        )
    return rollouts


def _collate_exact_rollouts(
    rollouts: Sequence[RolloutItem],
    tokenizer: Any,
    device: str,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]]:
    """Pad exact rollout token/label sequences cleanly without re-tokenization."""
    kept_indices: List[int] = []
    kept_items: List[RolloutItem] = []
    for idx, ro in enumerate(rollouts):
        if ro.overlength or sum(1 for lab in ro.labels if lab != -100) <= 0:
            continue
        kept_indices.append(idx)
        kept_items.append(ro)
    if not kept_items:
        return None

    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", 0)
    )
    max_len = max(len(ro.input_ids) for ro in kept_items)
    ids_list, mask_list, lab_list = [], [], []
    for ro in kept_items:
        pad_n = max_len - len(ro.input_ids)
        ids_list.append(ro.input_ids + [pad_id] * pad_n)
        mask_list.append([1] * len(ro.input_ids) + [0] * pad_n)
        lab_list.append(ro.labels + [-100] * pad_n)

    return (
        torch.tensor(ids_list, dtype=torch.long, device=device),
        torch.tensor(mask_list, dtype=torch.long, device=device),
        torch.tensor(lab_list, dtype=torch.long, device=device),
        kept_indices,
    )


def _forward_single_chunk(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    adapter_name: str,
    use_grad: bool,
    autocast_ctx: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run forward pass on named PEFT adapter (`default` or `ref`) STRICTLY in `model.eval()` mode
    so `lora_dropout=0.05` is disabled and step-0 KL == 0.000000 (Codex M2 / Claude M1).
    """
    if hasattr(model, "set_adapter"):
        model.set_adapter(adapter_name)
    if hasattr(model, "eval"):
        model.eval()
    grad_ctx = contextlib.nullcontext() if use_grad else torch.no_grad()
    with grad_ctx:
        with autocast_ctx():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        return compute_assistant_token_logprobs(out.logits, labels)


def _grpo_group_backward_microchunked(
    model: Any,
    in_ids: torch.Tensor,
    attn_m: torch.Tensor,
    labels: torch.Tensor,
    advantages: torch.Tensor,
    autocast_ctx: Any,
    clip_eps: float = 0.20,
    kl_beta: float = 0.04,
    chunk_size: int = 2,
    old_lp_override: Optional[torch.Tensor] = None,
) -> Tuple[bool, float, Dict[str, float]]:
    """
    Compute GRPO loss and `.backward()` PER MICROCHUNK so only `chunk_size` FP32 logit tensors
    exist in VRAM at once (Codex M6), weighting each chunk cleanly by `chunk_n / total_n`.
    Returns `(is_finite, total_loss_val, agg_stats)`.
    """
    total_n = in_ids.size(0)
    total_loss_val = 0.0
    total_kl_weighted = 0.0
    total_clip_weighted = 0.0
    total_pg_weighted = 0.0
    total_sup_toks = 0.0

    for start in range(0, total_n, chunk_size):
        end = min(total_n, start + chunk_size)
        c_ids = in_ids[start:end]
        c_am = attn_m[start:end]
        c_lab = labels[start:end]
        c_adv = advantages[start:end]
        weight = (end - start) / float(total_n)

        ref_lp, _ = _forward_single_chunk(model, c_ids, c_am, c_lab, "ref", use_grad=False, autocast_ctx=autocast_ctx)
        pol_lp, tok_mask = _forward_single_chunk(model, c_ids, c_am, c_lab, "default", use_grad=True, autocast_ctx=autocast_ctx)
        old_lp = old_lp_override[start:end].detach() if old_lp_override is not None else pol_lp.detach()

        c_loss, c_stats = compute_grpo_loss(
            policy_logprobs=pol_lp,
            old_logprobs=old_lp,
            ref_logprobs=ref_lp,
            token_mask=tok_mask,
            advantages=c_adv,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
        )
        if not torch.isfinite(c_loss):
            return False, float("nan"), c_stats

        (c_loss * weight).backward()
        total_loss_val += float(c_loss.item()) * weight
        c_toks = float(tok_mask.sum().item())
        total_kl_weighted += c_stats["mean_kl"] * c_toks
        total_clip_weighted += c_stats["clip_frac"] * c_toks
        total_pg_weighted += c_stats["mean_pg"] * c_toks
        total_sup_toks += c_toks

    denom = max(1.0, total_sup_toks)
    return True, round(total_loss_val, 6), {
        "mean_kl": round(total_kl_weighted / denom, 6),
        "clip_frac": round(total_clip_weighted / denom, 4),
        "mean_pg": round(total_pg_weighted / denom, 6),
    }


def _compute_exact_categorical_kl(
    model: Any,
    in_ids: torch.Tensor,
    attn_m: torch.Tensor,
    labels: torch.Tensor,
    autocast_ctx: Any,
) -> float:
    """
    Exact per-token forward categorical KL `sum_v p_pol(v) * (log p_pol(v) - log p_ref(v))`
    strictly over supervised assistant tokens (`labels != -100`), in `model.eval()` with no grad.
    Used for statistically valid DPO and final-checkpoint KL verification (Codex M3 / M4).
    """
    with torch.no_grad():
        if hasattr(model, "eval"):
            model.eval()
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")
        with autocast_ctx():
            pol_logits = model(input_ids=in_ids, attention_mask=attn_m, use_cache=False).logits[:, :-1, :].float()
        if hasattr(model, "set_adapter"):
            model.set_adapter("ref")
        with autocast_ctx():
            ref_logits = model(input_ids=in_ids, attention_mask=attn_m, use_cache=False).logits[:, :-1, :].float()
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")

        mask = (labels[:, 1:] != -100).float()
        toks = mask.sum().clamp_min(1.0)
        pol_logp = F.log_softmax(pol_logits, dim=-1)
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        pol_p = pol_logp.exp()
        kl_per_tok = (pol_p * (pol_logp - ref_logp)).sum(dim=-1).clamp_min(0.0)
        return round(float((kl_per_tok * mask).sum().item() / toks.item()), 6)


def _apply_accumulated_step(
    trainable_params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    accum_counter: int,
    window_kls: Sequence[float],
    max_kl_abort: float,
    opt_steps_so_far: int,
) -> Tuple[str, float, float]:
    """
    Divide accumulated gradients by exact `accum_counter` (handles partial trailing windows cleanly,
    Codex M1!), check window-averaged KL BEFORE stepping (Codex M5 / Claude M6!), and step optimizer.
    Returns `(status: 'stepped'|'kl_abort'|'nonfinite', grad_norm, window_mean_kl)`.
    """
    window_kl = float(np.mean(window_kls)) if window_kls else 0.0
    if opt_steps_so_far >= 3 and window_kl > max_kl_abort:
        optimizer.zero_grad(set_to_none=True)
        return "kl_abort", 0.0, window_kl

    if accum_counter > 1:
        scale = 1.0 / float(accum_counter)
        with torch.no_grad():
            for p in trainable_params:
                if p.grad is not None:
                    p.grad.mul_(scale)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return "nonfinite", grad_norm, window_kl

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return "stepped", grad_norm, window_kl


# ---- Variance Pilot & Fail-Closed Publish Gate ----


def run_variance_pilot(
    prompts: Sequence[Dict[str, Any]],
    group_size: int,
    sample_fn: Any,
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    max_seq_len: int = 1024,
    min_reward_spread: float = 0.15,
) -> Tuple[Dict[str, Any], List[Tuple[RolloutItem, RolloutItem]]]:
    """
    Measure `mixed_group_rate` AND harvest strictly task-successful `(chosen, rejected)` DPO pairs
    (Codex B5 / Claude B2: `chosen.breakdown.task_success` MUST be True!).
    """
    dpo_pairs: List[Tuple[RolloutItem, RolloutItem]] = []
    mixed_groups = 0
    all_rewards: List[float] = []
    all_task_ok = 0
    all_rollouts = 0

    for item in prompts:
        grp = generate_two_step_rollout_group(
            item, group_size=group_size, sample_fn=sample_fn,
            tokenizer=tokenizer, policy=policy, max_seq_len=max_seq_len,
        )
        valid_grp = [ro for ro in grp if not ro.overlength and sum(1 for lab in ro.labels if lab != -100) > 0]
        if len(valid_grp) < 2:
            continue
        rs = [ro.breakdown.total_reward for ro in valid_grp]
        all_rewards.extend(rs)
        all_rollouts += len(valid_grp)
        all_task_ok += sum(1 for ro in valid_grp if ro.breakdown.task_success)

        best_i = int(np.argmax(rs))
        worst_i = int(np.argmin(rs))
        spread = rs[best_i] - rs[worst_i]
        if spread >= min_reward_spread:
            mixed_groups += 1
            if valid_grp[best_i].breakdown.task_success:
                dpo_pairs.append((valid_grp[best_i], valid_grp[worst_i]))

    n_p = max(1, len(prompts))
    stats = {
        "pilot_prompts": len(prompts),
        "group_size": group_size,
        "mixed_groups": mixed_groups,
        "mixed_group_rate": round(mixed_groups / float(n_p), 4),
        "harvested_dpo_pairs": len(dpo_pairs),
        "mean_rollout_reward": round(float(np.mean(all_rewards)) if all_rewards else 0.0, 4),
        "rollout_task_success_rate": round(all_task_ok / float(max(1, all_rollouts)), 4),
    }
    return stats, dpo_pairs


def check_rl_publish_gate(
    rl_metrics: Dict[str, Any],
    baseline_eval: Optional[Dict[str, Any]],
    rl_eval: Optional[Dict[str, Any]],
    max_noisy_task_drop: float = 0.01,
    max_clean_task_drop: float = 0.02,
    max_cf_drop: float = 0.02,
    max_noisy_grounding_drop: float = 0.015,
    max_noisy_entity_drop: float = 0.015,
    max_greeting_drop: float = 0.05,
    max_intent_collapse: float = 0.08,
) -> Tuple[bool, List[str]]:
    """
    Shared fail-closed publication gate (Codex B3 / M5, Claude B3): refuses to publish zero-step,
    KL-aborted, uncompared, non-finite, or regressed RL adapters to the production HF repo.
    """
    reasons: List[str] = []
    opt_steps = int(rl_metrics.get("opt_steps") or 0)
    if opt_steps <= 0:
        reasons.append("opt_steps == 0")
    if rl_metrics.get("kl_aborted"):
        reasons.append("kl_aborted == True")
    final_kl = rl_metrics.get("final_exact_kl")
    max_kl_lim = float(rl_metrics.get("max_kl_abort") or 0.50)
    if final_kl is not None and (not math.isfinite(float(final_kl)) or float(final_kl) > max_kl_lim):
        reasons.append(f"final_exact_kl_exceeded:{final_kl}>{max_kl_lim}")
    if baseline_eval is None or rl_eval is None:
        reasons.append("missing_baseline_or_rl_eval")
        return False, reasons

    b_n = int(baseline_eval.get("val_count") or 0)
    r_n = int(rl_eval.get("val_count") or 0)
    if b_n <= 0 or r_n <= 0 or b_n != r_n:
        reasons.append(f"val_count_invalid_or_mismatch:{b_n}!={r_n}")

    b_noisy = baseline_eval["val_noisy"]["overall"]
    r_noisy = rl_eval["val_noisy"]["overall"]
    b_clean = baseline_eval["val_clean"]["overall"]
    r_clean = rl_eval["val_clean"]["overall"]
    b_cf = baseline_eval["counterfactual_probe"]
    r_cf = rl_eval["counterfactual_probe"]

    for name, val in (
        ("b_noisy_ts", b_noisy.get("task_success_rate")),
        ("r_noisy_ts", r_noisy.get("task_success_rate")),
        ("b_clean_ts", b_clean.get("task_success_rate")),
        ("r_clean_ts", r_clean.get("task_success_rate")),
    ):
        if val is None or not math.isfinite(float(val)):
            reasons.append(f"nonfinite_metric:{name}")
    if reasons:
        return False, reasons

    if r_noisy["task_success_rate"] < b_noisy["task_success_rate"] - max_noisy_task_drop:
        reasons.append(
            f"noisy_task_regressed:{r_noisy['task_success_rate']:.4f}<{b_noisy['task_success_rate']:.4f}"
        )
    if (
        r_noisy["mean_total_reward"] < b_noisy["mean_total_reward"] - 0.005
        and r_noisy["task_success_rate"] <= b_noisy["task_success_rate"]
    ):
        reasons.append(
            f"noisy_reward_did_not_improve:{r_noisy['mean_total_reward']:.4f}<{b_noisy['mean_total_reward']:.4f}"
        )
    if (
        "grounded_rate" in b_noisy
        and "grounded_rate" in r_noisy
        and r_noisy["grounded_rate"] < b_noisy["grounded_rate"] - max_noisy_grounding_drop
    ):
        reasons.append(
            f"noisy_grounding_regressed:{r_noisy['grounded_rate']:.4f}<{b_noisy['grounded_rate']:.4f}"
        )
    if (
        "key_entity_acc" in b_noisy
        and "key_entity_acc" in r_noisy
        and r_noisy["key_entity_acc"] < b_noisy["key_entity_acc"] - max_noisy_entity_drop
    ):
        reasons.append(
            f"noisy_key_entity_regressed:{r_noisy['key_entity_acc']:.4f}<{b_noisy['key_entity_acc']:.4f}"
        )
    if r_clean["task_success_rate"] < b_clean["task_success_rate"] - max_clean_task_drop:
        reasons.append(
            f"clean_task_regressed:{r_clean['task_success_rate']:.4f}<{b_clean['task_success_rate']:.4f}"
        )
    if b_cf.get("count", 0) > 0 and r_cf["followed_rate"] < b_cf["followed_rate"] - max_cf_drop:
        reasons.append(
            f"counterfactual_regressed:{r_cf['followed_rate']:.4f}<{b_cf['followed_rate']:.4f}"
        )
    # Held-out casual greeting regression guard (Codex M5)
    b_gr = baseline_eval.get("casual_greetings_holdout") or {}
    r_gr = rl_eval.get("casual_greetings_holdout") or {}
    if b_gr.get("count", 0) > 0 and r_gr.get("count", 0) > 0:
        if r_gr["intent_acc"] < b_gr["intent_acc"] - max_greeting_drop:
            reasons.append(
                f"greeting_holdout_regressed:{r_gr['intent_acc']:.4f}<{b_gr['intent_acc']:.4f}"
            )
    # Per-intent collapse guard on val_noisy (Codex M5)
    b_by = baseline_eval["val_noisy"].get("by_intent") or {}
    r_by = rl_eval["val_noisy"].get("by_intent") or {}
    for intent_k, b_st in b_by.items():
        r_st = r_by.get(intent_k)
        if b_st and r_st and int(b_st.get("count", 0)) >= 20:
            if r_st["task_success_rate"] < b_st["task_success_rate"] - max_intent_collapse:
                reasons.append(
                    f"intent_collapse:{intent_k}:{r_st['task_success_rate']:.4f}<{b_st['task_success_rate']:.4f}"
                )

    return len(reasons) == 0, reasons


# ---- Model Loader & Controlled Dual-Algo Smoke Gate ----


def load_policy_and_ref_model(
    base_model_id: str,
    sft_adapter_path: Optional[str],
    device: str,
    dtype_torch: torch.dtype,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> Tuple[Any, Any, ChatTemplatePolicy]:
    """
    Load Gemma-3-4B base ONCE + attach trainable `'default'` LoRA and frozen `'ref'` LoRA
    from the immutable local snapshot `sft_adapter_path`.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = sft_adapter_path or base_model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
    except (OSError, FileNotFoundError):
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy = resolve_chat_template_policy(tokenizer)

    try:
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype_torch)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype_torch)
    base_model.to(device)
    base_model.config.use_cache = False

    if sft_adapter_path:
        model = PeftModel.from_pretrained(base_model, sft_adapter_path, adapter_name="default", is_trainable=True)
        model.load_adapter(sft_adapter_path, adapter_name="ref", is_trainable=False)
    else:
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            exclude_modules=".*vision_tower.*",
        )
        model = get_peft_model(base_model, cfg, adapter_name="default")
        model.add_adapter("ref", cfg)
        with torch.no_grad():
            state = model.state_dict()
            for k, v in list(state.items()):
                if ".default." in k:
                    ref_k = k.replace(".default.", ".ref.")
                    if ref_k in state:
                        state[ref_k].copy_(v)

    model.set_adapter("default")
    for name, param in model.named_parameters():
        if ".ref." in name or "vision_tower" in name:
            param.requires_grad_(False)
    ref_tr = sum(p.numel() for n, p in model.named_parameters() if ".ref." in n and p.requires_grad)
    vis_tr = sum(p.numel() for n, p in model.named_parameters() if "vision_tower" in n and p.requires_grad)
    pol_tr = sum(p.numel() for n, p in model.named_parameters() if ".default." in n and p.requires_grad)
    all_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if ref_tr != 0 or vis_tr != 0 or pol_tr == 0 or pol_tr != all_tr:
        raise RuntimeError(
            f"FATAL: Invalid RL trainable parameter split: default={pol_tr}, all={all_tr}, ref={ref_tr}, vision={vis_tr}"
        )
    print(f"[rl] Loaded policy+ref adapters: trainable={pol_tr:,} (default only), ref_frozen=True, vision=0")
    return model, tokenizer, policy


def run_controlled_dual_smoke(
    model: Any,
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    device: str,
    autocast_ctx: Any,
    out_dir: Path,
) -> Dict[str, Any]:
    """
    Bulletproof pre-RL smoke gate (Codex M4 / Claude B5):
      - Forces a controlled mixed-reward 2-rollout fixture (`good` r=1.0 vs `bad` r=0.1).
      - Exercises BOTH 1 GRPO backward/step AND 1 DPO backward/step on real Gemma-3-4B multi-adapter.
      - Asserts: step-0 KL == 0.0 (proves eval() disabled dropout!), default weights CHANGED,
        ref weights BITWISE UNCHANGED, and saved `best_adapter` reloads cleanly with PeftModel.
    """
    from peft import PeftModel

    user_q = "आज ना गोर मंडी में जी रा रो भाओ कतरो है सा"
    gold_tc = {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}
    tr_ok = execute_tool_call(gold_tc)
    tr_txt = format_tool_result(tr_ok)
    base_msgs = [{"role": "system", "content": TWO_STEP_SYSTEM_PROMPT}, {"role": "user", "content": user_q}]
    p1_ids = tokenizer.encode(render_chat(tokenizer, base_msgs, add_generation_prompt=True, policy=policy), add_special_tokens=False)

    good_t1 = '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>'
    good_t2 = "<reply>आज नागौर मंडी में जीरा रो भाव 23200 से 25800 रुपया प्रति क्विंटल है।</reply>"
    bad_t1 = '<tool_call>{"intent":"out_of_scope","reason":"none"}</tool_call>\n<reply>माफ करजो सा।</reply>'

    stop_ids = _resolve_stop_ids(tokenizer) or []
    eot_suffix = [stop_ids[-1]] if stop_ids else []
    g1_ids = tokenizer.encode(good_t1, add_special_tokens=False) + eot_suffix
    g2_ids = tokenizer.encode(good_t2, add_special_tokens=False) + eot_suffix
    mid_ids = _extract_turn2_middle_ids(tokenizer, policy, base_msgs, good_t1, tr_txt, gen1_ids=g1_ids)
    b1_ids = tokenizer.encode(bad_t1, add_special_tokens=False) + eot_suffix

    ro_good = RolloutItem(
        prompt_id="smoke_good",
        user_text=user_q,
        input_ids=p1_ids + g1_ids + mid_ids + g2_ids,
        labels=[-100] * len(p1_ids) + g1_ids + [-100] * len(mid_ids) + g2_ids,
        raw_turn1=good_t1,
        raw_turn2=good_t2,
        hit_eos_t1=True,
        hit_eos_t2=True,
        breakdown=score_rollout(good_t1, good_t2, gold_tc, user_q, tr_ok),
    )
    ro_bad = RolloutItem(
        prompt_id="smoke_bad",
        user_text=user_q,
        input_ids=p1_ids + b1_ids,
        labels=[-100] * len(p1_ids) + b1_ids,
        raw_turn1=bad_t1,
        raw_turn2="",
        hit_eos_t1=True,
        hit_eos_t2=True,
        breakdown=score_rollout(bad_t1, "", gold_tc, user_q, None),
    )
    assert ro_good.breakdown.task_success and ro_good.breakdown.total_reward == 1.0
    assert ro_bad.breakdown.total_reward <= 0.10

    ref_hash_before = _adapter_state_checksum(model, ".ref.")
    pol_hash_before = _adapter_state_checksum(model, ".default.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-5)
    opt.zero_grad(set_to_none=True)

    # 1. GRPO step
    col = _collate_exact_rollouts([ro_good, ro_bad], tokenizer, device)
    assert col is not None
    in_ids, am, labs, _ = col
    advs, has_var = compute_grpo_advantages([ro_good.breakdown.total_reward, ro_bad.breakdown.total_reward])
    assert has_var
    ok_g, grpo_loss, grpo_stats = _grpo_group_backward_microchunked(
        model, in_ids, am, labs, torch.tensor(advs, dtype=torch.float32, device=device),
        autocast_ctx=autocast_ctx, chunk_size=2,
    )
    assert ok_g and math.isfinite(grpo_loss)
    assert grpo_stats["mean_kl"] < 1e-5, f"Step-0 KL non-zero ({grpo_stats['mean_kl']}): dropout still active!"
    st_g, gn_g, _ = _apply_accumulated_step(trainable, opt, 1, [grpo_stats["mean_kl"]], 0.5, 0)
    assert st_g == "stepped" and gn_g > 0.0

    # 2. DPO step
    c_col = _collate_exact_rollouts([ro_good], tokenizer, device)
    r_col = _collate_exact_rollouts([ro_bad], tokenizer, device)
    assert c_col is not None and r_col is not None
    c_ref, _ = _forward_single_chunk(model, c_col[0], c_col[1], c_col[2], "ref", False, autocast_ctx)
    r_ref, _ = _forward_single_chunk(model, r_col[0], r_col[1], r_col[2], "ref", False, autocast_ctx)
    c_pol, c_m = _forward_single_chunk(model, c_col[0], c_col[1], c_col[2], "default", True, autocast_ctx)
    r_pol, r_m = _forward_single_chunk(model, r_col[0], r_col[1], r_col[2], "default", True, autocast_ctx)
    dpo_loss, dpo_stats = compute_dpo_loss(c_pol, c_ref, c_m, r_pol, r_ref, r_m, beta=0.1)
    assert torch.isfinite(dpo_loss)
    dpo_loss.backward()
    st_d, gn_d, _ = _apply_accumulated_step(trainable, opt, 1, [dpo_stats["mean_kl"]], 0.5, 1)
    assert st_d == "stepped" and gn_d > 0.0

    ref_hash_after = _adapter_state_checksum(model, ".ref.")
    pol_hash_after = _adapter_state_checksum(model, ".default.")
    assert ref_hash_after == ref_hash_before, "FATAL: Frozen ref adapter weights mutated during RL step!"
    assert pol_hash_after != pol_hash_before, "FATAL: Policy adapter weights did not change after 2 RL steps!"

    # Save & verify real PEFT reload into clean memory (no nested default/ folder!)
    best_dir = out_dir / "best_adapter"
    _atomic_save_adapter(model, tokenizer, best_dir)
    assert (best_dir / "adapter_config.json").exists()
    assert (best_dir / "adapter_model.safetensors").exists() or (best_dir / "adapter_model.bin").exists()
    # Verify PEFT can actually load the saved adapter weights back on the underlying base model
    model.load_adapter(str(best_dir), adapter_name="smoke_reload", is_trainable=False)
    model.set_adapter("smoke_reload")
    with torch.no_grad():
        with autocast_ctx():
            chk_out = model(input_ids=c_col[0][:, :16], attention_mask=c_col[1][:, :16], use_cache=False)
        assert torch.isfinite(chk_out.logits).all()
    model.set_adapter("default")
    model.delete_adapter("smoke_reload")

    return {
        "mode": "dryrun_dual_smoke",
        "opt_steps": 2,
        "step0_kl": grpo_stats["mean_kl"],
        "grpo_loss": grpo_loss,
        "grpo_grad_norm": round(gn_g, 4),
        "dpo_loss": round(float(dpo_loss.item()), 5),
        "dpo_grad_norm": round(gn_d, 4),
        "ref_bitwise_unchanged": True,
        "policy_weights_updated": True,
        "adapter_reload_forward_finite": True,
    }


# ---- CLI & Production Runner ----


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase P3b Verifiable-Reward GRPO / DPO for Gemma-3-4B-IT.")
    p.add_argument("--mode", type=str, default="dryrun", choices=["dryrun", "rl_bf16"])
    p.add_argument("--algo", type=str, default="auto", choices=["auto", "grpo", "dpo"])
    p.add_argument("--base-model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--sft-adapter", type=str, default="", help="Immutable local snapshot dir of Phase P3a Noisy-SFT.")
    p.add_argument("--train-jsonl", type=str, default=None)
    p.add_argument("--val-jsonl", type=str, default=None)
    p.add_argument("--synth-test-jsonl", type=str, default=None, help="Reserved synth_test.jsonl to hard-exclude from RL prompts.")
    p.add_argument("--p1-val-errors-jsonl", type=str, default=None)
    p.add_argument("--dataset-revision", type=str, default="")
    p.add_argument("--sft-adapter-revision", type=str, default="")
    p.add_argument("--max-prompts", type=int, default=240)
    p.add_argument("--pilot-prompts", type=int, default=64)
    p.add_argument("--pilot-min-mixed-rate", type=float, default=0.20)
    p.add_argument("--grpo-min-spread", type=float, default=0.15)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--dpo-beta", type=float, default=0.10)
    p.add_argument("--dpo-min-margin", type=float, default=0.15)
    p.add_argument("--dpo-epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--forward-chunk-size", type=int, default=2)
    p.add_argument("--max-kl-abort", type=float, default=0.50, help="Pre-step window-mean KL ceiling (nats/tok).")
    p.add_argument("--eval-val-n", type=int, default=100)
    p.add_argument("--harder-noise-ratio", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args(argv)


def run_rl_training(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.dtype == "bf16" and device.startswith("cuda") and native_bf16_supported():
        dtype_torch = torch.bfloat16
        autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        dtype_torch = torch.float32
        autocast_ctx = contextlib.nullcontext

    model, tokenizer, policy = load_policy_and_ref_model(
        base_model_id=args.base_model,
        sft_adapter_path=args.sft_adapter.strip() or None,
        device=device,
        dtype_torch=dtype_torch,
    )

    if args.mode == "dryrun":
        smoke_rep = run_controlled_dual_smoke(model, tokenizer, policy, device, autocast_ctx, out_dir)
        (out_dir / "rl_metrics.json").write_text(json.dumps(smoke_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[rl][smoke] PASSED: {json.dumps(smoke_rep)}")
        return smoke_rep

    # Production `rl_bf16`: fail-closed split & Gold validation via `resolve_sft_records` (Claude M9 / Codex B4)
    if not args.train_jsonl or not args.val_jsonl:
        raise ValueError("--train-jsonl and --val-jsonl are required in rl_bf16 mode.")
    train_rows, val_records = resolve_sft_records(
        mode="lora_bf16",
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
    )
    reserved_texts: List[str] = []
    for rec in val_records:
        reserved_texts.extend([str(rec.get("clean_text") or ""), str(rec.get("noisy_asr") or "")])
    if args.synth_test_jsonl and Path(args.synth_test_jsonl).exists():
        for rec in load_jsonl(args.synth_test_jsonl):
            reserved_texts.extend([str(rec.get("clean_text") or ""), str(rec.get("noisy_asr") or "")])

    asr_model: Optional[RealASRErrorModel] = None
    if args.p1_val_errors_jsonl and Path(args.p1_val_errors_jsonl).exists():
        asr_model = RealASRErrorModel.from_jsonl(args.p1_val_errors_jsonl)

    prompt_pool = build_rl_prompt_pool(
        train_records=train_rows,
        max_prompts=args.max_prompts,
        harder_noise_ratio=args.harder_noise_ratio,
        include_casual_greetings=True,
        asr_model=asr_model,
        require_gold_guard=True,
        reserved_texts=reserved_texts,
        seed=args.seed,
    )
    stop_ids = _resolve_stop_ids(tokenizer)
    ref_hash_start = _adapter_state_checksum(model, ".ref.")

    def _sample_fn(
        batch_msgs: Sequence[Sequence[Dict[str, str]]],
        max_new_tokens: int = TURN1_MAX_NEW_TOKENS,
        batch_prompt_ids: Optional[Sequence[Sequence[int]]] = None,
    ):
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")
        # Exact policy sampling distribution: T=1.0, top_p=1.0, top_k=0 (Codex B2 / Claude M3)
        return _sample_batch_turns_with_ids(
            model=model,
            tokenizer=tokenizer,
            policy=policy,
            batch_messages=batch_msgs,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            stop_token_ids=stop_ids,
            batch_prompt_ids=batch_prompt_ids,
            autocast_ctx=autocast_ctx,
        )

    def _greedy_fn(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = TURN1_MAX_NEW_TOKENS) -> List[str]:
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")
        return generate_batch_greedy(
            model=model,
            tokenizer=tokenizer,
            policy=policy,
            batch_messages=batch_msgs,
            device=device,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
        )

    val_slice = val_records[: args.eval_val_n] if args.eval_val_n > 0 else []
    pre_val_noisy = evaluate_view(val_slice, "noisy_asr", _greedy_fn, batch_size=16) if val_slice else None
    if pre_val_noisy is not None:
        print(
            f"[rl][pre] val_noisy({len(val_slice)}): task_success={pre_val_noisy['overall']['task_success_rate']:.4f} "
            f"| slot_f1={pre_val_noisy['overall']['slot_f1']:.4f} | reward={pre_val_noisy['overall']['mean_total_reward']:.4f}"
        )

    # 1. Variance Pilot (strictly diagnostic + off-policy DPO pair harvest; NEVER reused stale in GRPO!)
    pilot_n = min(len(prompt_pool), args.pilot_prompts)
    print(f"[rl] Running variance pilot on {pilot_n} prompts (G={args.group_size}, T=1.0, top_p=1.0, top_k=0)...")
    pilot_stats, pilot_dpo_pairs = run_variance_pilot(
        prompt_pool[:pilot_n],
        group_size=args.group_size,
        sample_fn=_sample_fn,
        tokenizer=tokenizer,
        policy=policy,
        max_seq_len=args.max_seq_len,
        min_reward_spread=args.dpo_min_margin,
    )
    print(f"[rl] Pilot stats: {json.dumps(pilot_stats)}")

    chosen_algo = args.algo
    if args.algo == "auto":
        chosen_algo = "grpo" if pilot_stats["mixed_group_rate"] >= args.pilot_min_mixed_rate else "dpo"
        if chosen_algo == "dpo":
            print(
                f"[rl] Mixed group rate {pilot_stats['mixed_group_rate']:.3f} < {args.pilot_min_mixed_rate:.2f}; "
                "selecting Verifier-Scored DPO."
            )
    elif args.algo == "grpo" and pilot_stats["mixed_group_rate"] < args.pilot_min_mixed_rate:
        raise RuntimeError(
            f"GRPO variance pilot failed ({pilot_stats['mixed_group_rate']:.3f} < {args.pilot_min_mixed_rate:.2f})."
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    init_weights_snap = _snapshot_default_weights(model)
    last_good_snap = _snapshot_default_weights(model)
    history: List[Dict[str, Any]] = []
    opt_steps = 0
    skipped_zero_var = 0
    skipped_nonfinite = 0
    kl_aborted = False
    last_eval_tensors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def _run_dpo_phase(seed_pairs: List[Tuple[RolloutItem, RolloutItem]]) -> None:
        nonlocal opt_steps, skipped_nonfinite, kl_aborted, last_good_snap, last_eval_tensors
        print(f"[rl][dpo] Harvesting task-successful Verifier-Scored DPO pairs across {len(prompt_pool)} prompts...")
        dpo_pairs = list(seed_pairs)
        for p_idx in range(pilot_n, len(prompt_pool)):
            grp = generate_two_step_rollout_group(
                prompt_pool[p_idx], group_size=args.group_size, sample_fn=_sample_fn,
                tokenizer=tokenizer, policy=policy, max_seq_len=args.max_seq_len,
            )
            valid_grp = [ro for ro in grp if not ro.overlength and sum(1 for lab in ro.labels if lab != -100) > 0]
            if len(valid_grp) < 2:
                continue
            rs = [ro.breakdown.total_reward for ro in valid_grp]
            best_i, worst_i = int(np.argmax(rs)), int(np.argmin(rs))
            if (rs[best_i] - rs[worst_i]) >= args.dpo_min_margin and valid_grp[best_i].breakdown.task_success:
                dpo_pairs.append((valid_grp[best_i], valid_grp[worst_i]))

        print(f"[rl][dpo] Harvested {len(dpo_pairs)} strict DPO pairs (chosen.task_success=True, non-overlength, margin>={args.dpo_min_margin}).")
        if len(dpo_pairs) < 4:
            raise RuntimeError(f"Insufficient valid DPO pairs ({len(dpo_pairs)} < 4); aborting safely.")

        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        for ep in range(1, args.dpo_epochs + 1):
            random.Random(args.seed + ep).shuffle(dpo_pairs)
            opt.zero_grad(set_to_none=True)
            accum_counter = 0
            window_kls: List[float] = []
            window_losses: List[float] = []
            window_accs: List[float] = []
            window_margins: List[float] = []

            for chosen_ro, rejected_ro in dpo_pairs:
                c_col = _collate_exact_rollouts([chosen_ro], tokenizer, device)
                r_col = _collate_exact_rollouts([rejected_ro], tokenizer, device)
                if c_col is None or r_col is None:
                    continue
                last_eval_tensors = (c_col[0].detach().cpu(), c_col[1].detach().cpu(), c_col[2].detach().cpu())
                c_ref, _ = _forward_single_chunk(model, c_col[0], c_col[1], c_col[2], "ref", False, autocast_ctx)
                r_ref, _ = _forward_single_chunk(model, r_col[0], r_col[1], r_col[2], "ref", False, autocast_ctx)
                c_pol, c_m = _forward_single_chunk(model, c_col[0], c_col[1], c_col[2], "default", True, autocast_ctx)
                r_pol, r_m = _forward_single_chunk(model, r_col[0], r_col[1], r_col[2], "default", True, autocast_ctx)

                loss, d_stats = compute_dpo_loss(c_pol, c_ref, c_m, r_pol, r_ref, r_m, beta=args.dpo_beta)
                if not torch.isfinite(loss):
                    skipped_nonfinite += 1
                    opt.zero_grad(set_to_none=True)
                    accum_counter = 0
                    window_kls.clear(); window_losses.clear(); window_accs.clear(); window_margins.clear()
                    continue

                loss.backward()
                accum_counter += 1
                # Use exact categorical forward KL on chosen+rejected instead of biased off-policy k3 (Codex M4!)
                exact_kl_c = _compute_exact_categorical_kl(model, c_col[0], c_col[1], c_col[2], autocast_ctx)
                exact_kl_r = _compute_exact_categorical_kl(model, r_col[0], r_col[1], r_col[2], autocast_ctx)
                window_kls.append(0.5 * (exact_kl_c + exact_kl_r))
                window_losses.append(float(loss.item()))
                window_accs.append(d_stats["dpo_acc"])
                window_margins.append(d_stats["dpo_margin"])

                if accum_counter >= args.grad_accum:
                    # Snapshot CURRENT KL-validated weights BEFORE stepping (Codex M3 / Claude M6!)
                    pre_step_snap = _snapshot_default_weights(model)
                    st, gn, w_kl = _apply_accumulated_step(
                        trainable_params, opt, accum_counter, window_kls, args.max_kl_abort, opt_steps
                    )
                    accum_counter = 0
                    if st == "stepped":
                        last_good_snap = pre_step_snap
                        opt_steps += 1
                        entry = {
                            "algo": "dpo", "epoch": ep, "opt_step": opt_steps,
                            "loss": round(float(np.mean(window_losses)), 5),
                            "dpo_acc": round(float(np.mean(window_accs)), 4),
                            "dpo_margin": round(float(np.mean(window_margins)), 4),
                            "mean_kl": round(w_kl, 6), "grad_norm": round(gn, 4),
                        }
                        history.append(entry)
                        if opt_steps % 5 == 0 or opt_steps == 1:
                            print(
                                f"  [dpo ep={ep}] step={opt_steps} | loss={entry['loss']:.4f} | "
                                f"acc={entry['dpo_acc']:.2f} | margin={entry['dpo_margin']:.3f} | exact_kl={entry['mean_kl']:.4f}"
                            )
                        if opt_steps % 15 == 0:
                            _atomic_save_adapter(model, tokenizer, out_dir / "last_good_adapter")
                    elif st == "kl_abort":
                        kl_aborted = True
                        _restore_default_weights(model, last_good_snap)
                        print(f"[rl][dpo][WARN] Pre-step exact KL {w_kl:.4f} > {args.max_kl_abort}; restored prior KL-validated weights.")
                        return
                    else:
                        skipped_nonfinite += 1
                    window_kls.clear(); window_losses.clear(); window_accs.clear(); window_margins.clear()

            # Flush trailing partial accumulation window cleanly (Codex M1!)
            if accum_counter > 0:
                pre_step_snap = _snapshot_default_weights(model)
                st, gn, w_kl = _apply_accumulated_step(
                    trainable_params, opt, accum_counter, window_kls, args.max_kl_abort, opt_steps
                )
                if st == "stepped":
                    last_good_snap = pre_step_snap
                    opt_steps += 1
                    history.append({
                        "algo": "dpo", "epoch": ep, "opt_step": opt_steps,
                        "loss": round(float(np.mean(window_losses)), 5),
                        "dpo_acc": round(float(np.mean(window_accs)), 4),
                        "dpo_margin": round(float(np.mean(window_margins)), 4),
                        "mean_kl": round(w_kl, 6), "grad_norm": round(gn, 4),
                    })
                elif st == "kl_abort":
                    kl_aborted = True
                    _restore_default_weights(model, last_good_snap)
                    return

    if chosen_algo == "grpo":
        print(f"[rl][grpo] Running strictly on-policy Two-Step GRPO over {len(prompt_pool)} fresh prompts...")
        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        opt.zero_grad(set_to_none=True)
        accum_counter = 0
        window_kls: List[float] = []
        window_losses: List[float] = []
        window_rewards: List[float] = []

        for p_idx, item in enumerate(prompt_pool):
            # ALWAYS generate fresh on-policy rollouts (NEVER reuse stale pilot rollouts, Codex B1!)
            grp = generate_two_step_rollout_group(
                item, group_size=args.group_size, sample_fn=_sample_fn,
                tokenizer=tokenizer, policy=policy, max_seq_len=args.max_seq_len,
            )
            col = _collate_exact_rollouts(grp, tokenizer, device)
            if col is None:
                skipped_zero_var += 1
                continue
            in_ids, attn_m, labels, kept_idx = col
            last_eval_tensors = (in_ids[:2].detach().cpu(), attn_m[:2].detach().cpu(), labels[:2].detach().cpu())
            # Compute advantages strictly AFTER filtering dropped/overlength rollouts!
            kept_rewards = [grp[k].breakdown.total_reward for k in kept_idx]
            advs, has_var = compute_grpo_advantages(kept_rewards, min_spread=args.grpo_min_spread)
            if not has_var:
                skipped_zero_var += 1
                continue

            ok_g, g_loss, g_stats = _grpo_group_backward_microchunked(
                model, in_ids, attn_m, labels,
                torch.tensor(advs, dtype=torch.float32, device=device),
                autocast_ctx=autocast_ctx,
                clip_eps=args.clip_eps,
                kl_beta=args.kl_beta,
                chunk_size=args.forward_chunk_size,
            )
            if not ok_g:
                skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
                accum_counter = 0
                window_kls.clear(); window_losses.clear(); window_rewards.clear()
                continue

            accum_counter += 1
            window_kls.append(g_stats["mean_kl"])
            window_losses.append(g_loss)
            window_rewards.append(float(np.mean(kept_rewards)))

            if accum_counter >= args.grad_accum:
                # Snapshot CURRENT KL-validated weights BEFORE stepping (Codex M3 / Claude M6!)
                pre_step_snap = _snapshot_default_weights(model)
                st, gn, w_kl = _apply_accumulated_step(
                    trainable_params, opt, accum_counter, window_kls, args.max_kl_abort, opt_steps
                )
                accum_counter = 0
                if st == "stepped":
                    last_good_snap = pre_step_snap
                    opt_steps += 1
                    entry = {
                        "algo": "grpo", "opt_step": opt_steps, "prompt_idx": p_idx + 1,
                        "loss": round(float(np.mean(window_losses)), 5),
                        "mean_reward": round(float(np.mean(window_rewards)), 4),
                        "mean_kl": round(w_kl, 6), "grad_norm": round(gn, 4),
                    }
                    history.append(entry)
                    if opt_steps % 5 == 0 or opt_steps == 1:
                        print(
                            f"  [grpo] step={opt_steps} (prompt {p_idx + 1}/{len(prompt_pool)}) | "
                            f"loss={entry['loss']:.4f} | R={entry['mean_reward']:.3f} | kl={entry['mean_kl']:.4f} | grad={gn:.2f}"
                        )
                    if opt_steps % 15 == 0:
                        _atomic_save_adapter(model, tokenizer, out_dir / "last_good_adapter")
                elif st == "kl_abort":
                    print(f"[rl][grpo][WARN] Pre-step window KL {w_kl:.4f} > {args.max_kl_abort}.")
                    if args.algo == "auto" and p_idx < max(20, len(prompt_pool) // 3):
                        print("[rl][auto] Early GRPO KL instability -> restoring SFT weights and falling back to Verifier-Scored DPO!")
                        _restore_default_weights(model, init_weights_snap)
                        last_good_snap = _snapshot_default_weights(model)
                        chosen_algo = "dpo"
                        opt_steps = 0
                        history.clear()
                        _run_dpo_phase(pilot_dpo_pairs)
                        break
                    else:
                        kl_aborted = True
                        _restore_default_weights(model, last_good_snap)
                        break
                else:
                    skipped_nonfinite += 1
                window_kls.clear(); window_losses.clear(); window_rewards.clear()

        # Flush trailing partial window if GRPO finished normally (Codex M1!)
        if chosen_algo == "grpo" and not kl_aborted and accum_counter > 0:
            pre_step_snap = _snapshot_default_weights(model)
            st, gn, w_kl = _apply_accumulated_step(
                trainable_params, opt, accum_counter, window_kls, args.max_kl_abort, opt_steps
            )
            if st == "stepped":
                last_good_snap = pre_step_snap
                opt_steps += 1
                history.append({
                    "algo": "grpo", "opt_step": opt_steps, "prompt_idx": len(prompt_pool),
                    "loss": round(float(np.mean(window_losses)), 5),
                    "mean_reward": round(float(np.mean(window_rewards)), 4),
                    "mean_kl": round(w_kl, 6), "grad_norm": round(gn, 4),
                })
            elif st == "kl_abort":
                kl_aborted = True
                _restore_default_weights(model, last_good_snap)
    else:
        _run_dpo_phase(pilot_dpo_pairs)

    # Validate final weights' exact categorical KL after the last update (Codex M3!)
    final_exact_kl: Optional[float] = None
    if last_eval_tensors is not None and not kl_aborted:
        f_ids, f_am, f_lab = (t.to(device) for t in last_eval_tensors)
        final_exact_kl = _compute_exact_categorical_kl(model, f_ids, f_am, f_lab, autocast_ctx)
        if opt_steps >= 3 and final_exact_kl > args.max_kl_abort:
            kl_aborted = True
            _restore_default_weights(model, last_good_snap)
            print(f"[rl][WARN] Final exact KL {final_exact_kl:.4f} > {args.max_kl_abort}; restored prior KL-validated weights.")

    # Assert frozen ref adapter remained bitwise identical throughout the entire run!
    ref_hash_end = _adapter_state_checksum(model, ".ref.")
    if ref_hash_end != ref_hash_start:
        raise RuntimeError("FATAL: Frozen reference adapter weights mutated during RL training!")

    # Save trained adapter & metrics BEFORE post-training eval so a late crash never loses weights (Claude M11!)
    best_dir = out_dir / "best_adapter"
    _atomic_save_adapter(model, tokenizer, best_dir)
    metrics = {
        "mode": args.mode,
        "requested_algo": args.algo,
        "executed_algo": chosen_algo,
        "base_model": args.base_model,
        "sft_adapter": args.sft_adapter.strip() or None,
        "sft_adapter_revision": args.sft_adapter_revision or None,
        "dataset_revision": args.dataset_revision or None,
        "prompts_total": len(prompt_pool),
        "group_size": args.group_size,
        "opt_steps": opt_steps,
        "skipped_zero_var": skipped_zero_var,
        "skipped_nonfinite": skipped_nonfinite,
        "kl_aborted": kl_aborted,
        "max_kl_abort": args.max_kl_abort,
        "final_exact_kl": final_exact_kl,
        "ref_bitwise_unchanged": True,
        "pilot_stats": pilot_stats,
        "pre_val_noisy": pre_val_noisy["overall"] if pre_val_noisy else None,
        "post_val_noisy": None,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "history": history,
    }
    (out_dir / "rl_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    post_val_noisy = evaluate_view(val_slice, "noisy_asr", _greedy_fn, batch_size=16) if val_slice else None
    if post_val_noisy is not None:
        print(
            f"[rl][post] val_noisy({len(val_slice)}): task_success={post_val_noisy['overall']['task_success_rate']:.4f} "
            f"| slot_f1={post_val_noisy['overall']['slot_f1']:.4f} | reward={post_val_noisy['overall']['mean_total_reward']:.4f}"
        )
        metrics["post_val_noisy"] = post_val_noisy["overall"]
        metrics["elapsed_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
        (out_dir / "rl_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_rl_training(args)


if __name__ == "__main__":
    main()
