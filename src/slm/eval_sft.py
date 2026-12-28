"""
Fast Batched Autoregressive Two-Step Evaluator & Counterfactual Grounding Probe (Zero Black Boxes).

Evaluates any Gemma-3-4B checkpoint (`zero-shot base`, `Clean-SFT`, `Noisy-ASR-SFT`, or `P3b RL`)
deterministically (`do_sample=False`, `num_beams=1`, `use_cache=True`, `model.eval()`) on:
  - `val_clean` & `val_noisy` views (256 max Turn-1 tokens, 256 max Turn-2 tokens, matching runtime across Gemma & Qwen!)
  - Per-intent breakdown + semantic novel-vs-repeated tool-call breakdown (via `normalize_tool_call_for_eval`)
  - Stratified Counterfactual Tool-Value Perturbation Probe across all 4 action intents
  - Held-out Casual Marwari Greeting OOS probe (`CASUAL_OOS_HOLDOUT_GREETINGS`, 10 unseen greetings)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from src.demo.agent_pipeline import (
    GemmaSLMBackend,
    format_tool_call_tag,
    parse_tool_call_tag,
)
from src.evals.tools_mock import (
    ACTION_INTENTS,
    execute_tool_call,
    format_tool_result,
)
from src.slm.rewards import (
    CASUAL_OOS_HOLDOUT_GREETINGS,
    check_counterfactual_followed,
    normalize_tool_call_for_eval,
    perturb_tool_result_counterfactual,
    score_rollout,
)
from src.slm.sft_gemma import (
    DEFAULT_MODEL_ID,
    TWO_STEP_SYSTEM_PROMPT,
    ChatTemplatePolicy,
    render_chat,
)

TURN1_MAX_NEW_TOKENS = 256
TURN2_MAX_NEW_TOKENS = 256


def _semantic_tool_call_key(tc: Dict[str, Any]) -> str:
    """Canonical semantic key using frozen slot-equivalence rules (Codex m1)."""
    norm = normalize_tool_call_for_eval(tc, fill_default_day=True, core_only=False)
    return json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def generate_batch_greedy(
    model: Any,
    tokenizer: Any,
    policy: ChatTemplatePolicy,
    batch_messages: Sequence[Sequence[Dict[str, str]]],
    device: str,
    max_new_tokens: int = TURN1_MAX_NEW_TOKENS,
    stop_token_ids: Optional[List[int]] = None,
) -> List[str]:
    """
    Deterministic left-padded batched greedy decoding (`model.eval()`, `use_cache=True`,
    `num_beams=1`, `add_special_tokens=False`, explicit `[eos, <end_of_turn>]` stop IDs).
    """
    if not batch_messages:
        return []

    encoded: List[List[int]] = []
    for msgs in batch_messages:
        prompt_str = render_chat(tokenizer, msgs, add_generation_prompt=True, policy=policy)
        encoded.append(tokenizer.encode(prompt_str, add_special_tokens=False))

    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", 0)
    )
    max_len = max(len(ids) for ids in encoded)
    padded_ids: List[List[int]] = []
    attn_masks: List[List[int]] = []
    for ids in encoded:
        pad_n = max_len - len(ids)
        padded_ids.append([pad_id] * pad_n + ids)
        attn_masks.append([0] * pad_n + [1] * len(ids))

    input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=device)

    gen_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    if stop_token_ids:
        gen_kwargs["eos_token_id"] = stop_token_ids if len(stop_token_ids) > 1 else stop_token_ids[0]

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.no_grad():
            out_ids = model.generate(**gen_kwargs)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    outputs: List[str] = []
    for i in range(len(encoded)):
        gen_slice = out_ids[i, max_len:].tolist()
        outputs.append(tokenizer.decode(gen_slice, skip_special_tokens=True).strip())
    return outputs


def _aggregate_records(scored_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(scored_rows)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "schema_valid_rate": round(sum(1 for r in scored_rows if r["schema_valid"]) / n, 4),
        "protocol_complete_rate": round(sum(1 for r in scored_rows if r["protocol_complete"]) / n, 4),
        "intent_acc": round(sum(1 for r in scored_rows if r["intent_match"]) / n, 4),
        "key_entity_acc": round(sum(1 for r in scored_rows if r["key_entities_match"]) / n, 4),
        "slot_f1": round(sum(r["slot_f1"] for r in scored_rows) / n, 4),
        "slot_exact_rate": round(sum(1 for r in scored_rows if r["slot_exact"]) / n, 4),
        "grounding_pass_rate": round(sum(1 for r in scored_rows if r["grounded"]) / n, 4),
        "voice_style_pass_rate": round(sum(1 for r in scored_rows if r["voice_style_ok"]) / n, 4),
        "task_success_rate": round(sum(1 for r in scored_rows if r["task_success"]) / n, 4),
        "mean_total_reward": round(sum(r["total_reward"] for r in scored_rows) / n, 4),
        "oos_clarify_flips": sum(1 for r in scored_rows if r["oos_clarify_flip"]),
    }


def evaluate_view(
    records: Sequence[Dict[str, Any]],
    input_field: str,
    generate_fn: Any,
    batch_size: int = 32,
    train_call_keys: Optional[Set[str]] = None,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> Dict[str, Any]:
    """Evaluate a split view (`clean_text` or `noisy_asr`) end-to-end with Turn 1 -> Tool -> Turn 2."""
    t0 = time.perf_counter()
    scored_rows: List[Dict[str, Any]] = []
    failure_samples: List[Dict[str, Any]] = []

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        t1_msgs = [
            [
                {"role": "system", "content": str(rec.get("system_prompt") or system_prompt)},
                {"role": "user", "content": str(rec[input_field])},
            ]
            for rec in chunk
        ]
        t1_outputs = generate_fn(t1_msgs, max_new_tokens=TURN1_MAX_NEW_TOKENS)

        t2_indices: List[int] = []
        t2_msgs: List[List[Dict[str, str]]] = []
        actual_tool_results: List[Optional[Dict[str, Any]]] = [None] * len(chunk)

        for i, (rec, raw_t1) in enumerate(zip(chunk, t1_outputs)):
            tc, err = parse_tool_call_tag(raw_t1)
            if tc is not None and err is None and str(tc["intent"]).strip() in ACTION_INTENTS:
                tr = execute_tool_call(tc)
                actual_tool_results[i] = tr
                if tr.get("status") not in ("missing_slot", "invalid"):
                    t2_indices.append(i)
                    # Canonical `<tool_call>{JSON}</tool_call>` matches runtime `MarwariVoiceAgent` & training
                    t2_msgs.append(
                        [
                            *t1_msgs[i],
                            {"role": "assistant", "content": format_tool_call_tag(tc)},
                            {"role": "user", "content": format_tool_result(tr)},
                        ]
                    )

        t2_raw_map: Dict[int, str] = {}
        if t2_msgs:
            t2_outs = generate_fn(t2_msgs, max_new_tokens=TURN2_MAX_NEW_TOKENS)
            for idx_pos, raw_t2 in zip(t2_indices, t2_outs):
                t2_raw_map[idx_pos] = raw_t2

        for i, (rec, raw_t1) in enumerate(zip(chunk, t1_outputs)):
            raw_t2 = t2_raw_map.get(i, "")
            bd = score_rollout(
                raw_turn1=raw_t1,
                raw_turn2=raw_t2,
                gold_tool_call=rec["tool_call"],
                user_text=str(rec[input_field]),
                actual_tool_result=actual_tool_results[i],
            )
            row_dict = bd.to_dict()
            row_dict["id"] = rec.get("id")
            row_dict["gold_intent"] = rec.get("intent") or rec["tool_call"].get("intent")
            if train_call_keys is not None:
                row_dict["call_novel"] = _semantic_tool_call_key(rec["tool_call"]) not in train_call_keys
            scored_rows.append(row_dict)
            if not bd.task_success and len(failure_samples) < 25:
                failure_samples.append(
                    {
                        "id": rec.get("id"),
                        "gold_intent": row_dict["gold_intent"],
                        "pred_intent": bd.pred_intent,
                        "input": str(rec[input_field]),
                        "gold_call": rec["tool_call"],
                        "raw_turn1": raw_t1,
                        "raw_turn2": raw_t2,
                        "reward": bd.total_reward,
                        "schema_error": bd.schema_error,
                        "reply_error": bd.reply_error,
                        "grounding_errors": bd.grounding_errors,
                    }
                )

    overall = _aggregate_records(scored_rows)
    by_intent: Dict[str, Any] = {}
    grouped_intent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        grouped_intent[str(r["gold_intent"])].append(r)
    for intent_k in sorted(grouped_intent.keys()):
        by_intent[intent_k] = _aggregate_records(grouped_intent[intent_k])

    novelty_split: Dict[str, Any] = {}
    if train_call_keys is not None:
        novel_rows = [r for r in scored_rows if r.get("call_novel")]
        rep_rows = [r for r in scored_rows if not r.get("call_novel")]
        novelty_split = {
            "novel_calls": _aggregate_records(novel_rows),
            "repeated_calls": _aggregate_records(rep_rows),
        }

    return {
        "input_field": input_field,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall": overall,
        "by_intent": by_intent,
        "novelty_breakdown": novelty_split,
        "failure_samples": failure_samples,
    }


def evaluate_casual_greeting_holdout(
    generate_fn: Any,
    batch_size: int = 16,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> Dict[str, Any]:
    """Measure whether the model routes unseen noisy casual Marwari greetings to `out_of_scope` vs `clarify`."""
    records = [
        {
            "id": f"holdout_greet_{i:02d}",
            "intent": "out_of_scope",
            "clean_text": clean_g,
            "noisy_asr": noisy_g,
            "tool_call": {"intent": "out_of_scope", "reason": "casual_greeting"},
        }
        for i, (clean_g, noisy_g) in enumerate(CASUAL_OOS_HOLDOUT_GREETINGS)
    ]
    res = evaluate_view(records, "noisy_asr", generate_fn, batch_size=batch_size, system_prompt=system_prompt)
    return res["overall"]


def run_counterfactual_grounding_probe(
    records: Sequence[Dict[str, Any]],
    generate_fn: Any,
    input_field: str = "noisy_asr",
    max_examples: int = 60,
    batch_size: int = 32,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> Dict[str, Any]:
    """
    Stratified counterfactual probe across all 4 action intents: holds prompt & `<tool_call>` fixed,
    mutates numeric values inside `<tool_result>`, and tests whether Turn 2 follows the new figures.
    """
    by_intent: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any], Set[str], Set[str]]]] = defaultdict(list)
    for rec in records:
        tc = rec.get("tool_call")
        if not isinstance(tc, dict) or tc.get("intent") not in ACTION_INTENTS:
            continue
        base_tr = rec.get("tool_result") or execute_tool_call(tc)
        pert = perturb_tool_result_counterfactual(base_tr)
        if pert is None:
            continue
        pert_tr, new_nums, old_only = pert
        by_intent[str(tc["intent"])].append((rec, pert_tr, new_nums, old_only))

    # Round-robin stratified pick across all eligible action intents (Codex M7: avoids single-intent bias!)
    probes: List[Tuple[Dict[str, Any], Dict[str, Any], Set[str], Set[str]]] = []
    intents_order = sorted(by_intent.keys())
    cursors = {k: 0 for k in intents_order}
    while len(probes) < max_examples:
        progressed = False
        for k in intents_order:
            if len(probes) >= max_examples:
                break
            c = cursors[k]
            if c < len(by_intent[k]):
                probes.append(by_intent[k][c])
                cursors[k] = c + 1
                progressed = True
        if not progressed:
            break

    if not probes:
        return {"count": 0, "followed_rate": 0.0, "grounded_rate": 0.0, "stale_leak_rate": 0.0, "by_intent": {}}

    results: List[Dict[str, Any]] = []
    for start in range(0, len(probes), batch_size):
        chunk = probes[start : start + batch_size]
        msgs_batch = [
            [
                {"role": "system", "content": str(rec.get("system_prompt") or system_prompt)},
                {"role": "user", "content": str(rec[input_field])},
                {"role": "assistant", "content": format_tool_call_tag(rec["tool_call"])},
                {"role": "user", "content": format_tool_result(pert_tr)},
            ]
            for rec, pert_tr, _, _ in chunk
        ]
        outs = generate_fn(msgs_batch, max_new_tokens=TURN2_MAX_NEW_TOKENS)
        for (rec, pert_tr, new_nums, old_only), raw_t2 in zip(chunk, outs):
            chk = check_counterfactual_followed(
                raw_t2,
                pert_tr,
                new_nums,
                old_only,
                user_text=str(rec[input_field]),
            )
            chk["id"] = rec.get("id")
            chk["intent"] = rec["tool_call"].get("intent")
            results.append(chk)

    n = len(results)
    per_intent: Dict[str, Any] = {}
    for k in intents_order:
        grp = [r for r in results if r["intent"] == k]
        if grp:
            per_intent[k] = {
                "count": len(grp),
                "followed_rate": round(sum(1 for r in grp if r["followed"]) / len(grp), 4),
                "stale_leak_rate": round(sum(1 for r in grp if r["leaked_old"]) / len(grp), 4),
            }
    return {
        "count": n,
        "followed_rate": round(sum(1 for r in results if r["followed"]) / n, 4),
        "grounded_rate": round(sum(1 for r in results if r["grounded"]) / n, 4),
        "stale_leak_rate": round(sum(1 for r in results if r["leaked_old"]) / n, 4),
        "by_intent": per_intent,
        "failed_examples": [r for r in results if not r["followed"]][:10],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batched autoregressive two-step evaluator for Gemma-3-4B SFT/RL arms.")
    p.add_argument("--val-jsonl", type=str, required=True, help="Validation or synth_test JSONL.")
    p.add_argument("--train-jsonl", type=str, default=None, help="Optional train JSONL for semantic novel-vs-repeated split.")
    p.add_argument("--base-model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--adapter", type=str, default="", help="Local snapshot dir or HF repo ('' for zero-shot base).")
    p.add_argument("--label", type=str, default="model", help="Human-readable arm label.")
    p.add_argument("--max-examples", type=int, default=0, help="0 = evaluate full split.")
    p.add_argument("--counterfactual-n", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--output-json", type=str, required=True)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    val_rows = load_jsonl(args.val_jsonl)
    if args.max_examples > 0:
        val_rows = val_rows[: args.max_examples]

    train_call_keys: Optional[Set[str]] = None
    if args.train_jsonl:
        train_rows = load_jsonl(args.train_jsonl)
        train_call_keys = {_semantic_tool_call_key(r["tool_call"]) for r in train_rows if "tool_call" in r}

    adapter_id = args.adapter.strip() or None
    backend = GemmaSLMBackend(
        base_model_id=args.base_model,
        adapter_id=adapter_id,
        device=args.device,
        dtype=args.dtype,
    )
    stop_ids = backend.resolve_stop_token_ids()

    def _gen(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = TURN1_MAX_NEW_TOKENS) -> List[str]:
        return generate_batch_greedy(
            model=backend.model,
            tokenizer=backend.tokenizer,
            policy=backend.policy,
            batch_messages=batch_msgs,
            device=backend.device,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
        )

    print(f"[eval] Evaluating {args.label} (adapter={adapter_id or 'ZERO_SHOT'}) on {len(val_rows)} rows...")
    clean_res = evaluate_view(val_rows, "clean_text", _gen, batch_size=args.batch_size, train_call_keys=train_call_keys)
    noisy_res = evaluate_view(val_rows, "noisy_asr", _gen, batch_size=args.batch_size, train_call_keys=train_call_keys)
    cf_res = run_counterfactual_grounding_probe(
        val_rows,
        _gen,
        input_field="noisy_asr",
        max_examples=args.counterfactual_n,
        batch_size=args.batch_size,
    )
    greet_res = evaluate_casual_greeting_holdout(_gen, batch_size=min(16, args.batch_size))

    report = {
        "label": args.label,
        "base_model": args.base_model,
        "adapter": adapter_id,
        "val_count": len(val_rows),
        "val_clean": clean_res,
        "val_noisy": noisy_res,
        "counterfactual_probe": cf_res,
        "casual_greetings_holdout": greet_res,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[eval] DONE {args.label} | "
        f"clean_task={clean_res['overall']['task_success_rate']:.3f} (slotF1={clean_res['overall']['slot_f1']:.3f}) | "
        f"noisy_task={noisy_res['overall']['task_success_rate']:.3f} (slotF1={noisy_res['overall']['slot_f1']:.3f}) | "
        f"cf_followed={cf_res['followed_rate']:.3f} | greet_oos={greet_res['intent_acc']:.3f}"
    )


if __name__ == "__main__":
    main()
