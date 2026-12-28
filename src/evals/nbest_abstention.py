"""
Round-2 Whisper 5-Best Beam Recovery & Hypothesis-Agreement Abstention (Zero Black Boxes).

Directly tests two falsifiable hypotheses (Codex & Claude post-P4 reviews):
  1. H5a (Oracle entity ceiling): Does Whisper `num_beams=5, num_return_sequences=5` raise
     oracle key-entity recall by >= +8.0 pp over 1-best on real Marwari farmer speech?
  2. H5b (Safety via selective abstention): Does running a frozen SLM across the 5 hypotheses
     and abstaining (`clarify`) when uniform hypothesis agreement falls below a Dev-selected
     threshold `theta*` cut wrong Turn-1 action execution by >= 30% relative vs 1-best at
     >= 80% valid response coverage?

Hardened invariants (post dual Codex + Claude pre-MI300X audits):
  - Exact K-best hypothesis cardinality check & finite-score validation (never fabricates
    synthetic rank scores when `sequences_scores` is unavailable; fails closed if
    `beam_softmax` is requested without real finite scores).
  - Keeps empty rank-0 transcripts intact when computing 1-best recall (never promotes rank-1).
  - Computes `entity_agreement` strictly for the winning consensus call's entity key.
  - Defines `wrong_action` strictly on Turn-1 intent/slot execution (independent of Turn-2
    wording/grounding) and constructs + scores actual abstention `clarify` outputs.
  - Reports separated `valid_response_coverage`, `action_coverage`, `actionable_correct_action_rate`,
    `actionable_false_clarify_rate`, and `non_action_false_action_rate`.
  - When `frozen_threshold` is supplied (Gold-100), computes ONLY the single registered
    operating point and suppresses the full risk-coverage curve (`risk_coverage_curve=None`).
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.demo.agent_pipeline import format_tool_call_tag, parse_tool_call_tag
from src.evals.fuzzy_gazetteer import FuzzyGazetteer, _gold_required_entities
from src.evals.run_eval_suite import exact_mcnemar_pvalue, paired_bootstrap_ci
from src.evals.tools_mock import ACTION_INTENTS, execute_tool_call, format_tool_result
from src.slm.eval_sft import TURN1_MAX_NEW_TOKENS, TURN2_MAX_NEW_TOKENS
from src.slm.rewards import (
    REQUIRED_KEY_ENTITIES_BY_INTENT,
    normalize_tool_call_for_eval,
    score_rollout,
)
from src.slm.sft_gemma import TWO_STEP_SYSTEM_PROMPT

ABSTAIN_CLARIFY_REPLY = (
    "<reply>आवाज साफ कोनी आई सा, कृपया फसल, मंडी या योजना रो नाम एक बार फिर सूं बताओ।</reply>"
)


def softmax_beam_weights(scores: Sequence[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax over finite Whisper beam `sequences_scores`."""
    if not scores:
        return []
    for s in scores:
        if s is None or not math.isfinite(float(s)):
            raise ValueError(f"beam_softmax requires finite numeric beam scores, got {s!r}")
    tau = max(1e-6, float(temperature))
    arr = np.asarray([float(s) for s in scores], dtype=np.float64) / tau
    arr = arr - float(np.max(arr))
    exps = np.exp(arr)
    denom = float(exps.sum())
    if denom <= 0.0 or not math.isfinite(denom):
        raise ValueError("Softmax normalization produced non-finite denominator.")
    return [float(x / denom) for x in exps]


def _validate_nbest_not_collapsed(
    all_nbest: Sequence[Sequence[Dict[str, Any]]],
    num_beams: int,
    min_clips: int = 10,
    min_diverse_fraction: float = 0.50,
) -> None:
    """
    Fail-closed guard against upstream WhisperGenerationMixin beam-duplication bugs
    (observed in transformers 5.27.1 where num_return_sequences=K returns K identical
    copies of beam 0). Checks distinct decoded text only (ignoring score jitter) and
    requires at least `min_diverse_fraction` of clips to exhibit >1 unique hypothesis.
    """
    if num_beams < 3 or len(all_nbest) < min_clips:
        return
    diverse_clips = sum(
        1 for hyps in all_nbest if len({str(h.get("text", "")) for h in hyps}) > 1
    )
    if diverse_clips / float(len(all_nbest)) < float(min_diverse_fraction):
        raise RuntimeError(
            f"Fail-closed: Whisper {num_beams}-best collapsed to duplicate beams "
            f"({diverse_clips}/{len(all_nbest)} clips have >1 distinct hypothesis, "
            f"below required {min_diverse_fraction:.0%})!"
        )


def _resolve_whisper_decoder_init_ids(processor: Any, model: Any) -> List[int]:
    """Build exact short-form Hindi transcribe decoder_input_ids without timestamps."""
    gen_cfg = getattr(model, "generation_config", None)
    cfg = getattr(model, "config", None)
    decoder_start_id = getattr(gen_cfg, "decoder_start_token_id", None)
    if decoder_start_id is None:
        decoder_start_id = getattr(cfg, "decoder_start_token_id", None)
    if decoder_start_id is None:
        raise RuntimeError("Whisper model is missing decoder_start_token_id.")
    prompt_pairs = processor.get_decoder_prompt_ids(language="hi", task="transcribe", no_timestamps=True)
    return [int(decoder_start_id)] + [int(tid) for _, tid in sorted(prompt_pairs)]


def transcribe_with_whisper_nbest(
    model_path_or_id: str,
    waveforms: Sequence[Tuple[np.ndarray, int]],
    device: str,
    dtype_torch: torch.dtype,
    num_beams: int = 5,
    max_new_tokens: int = 224,
    revision: Optional[str] = None,
) -> Tuple[List[List[Dict[str, Any]]], List[float], List[float]]:
    """
    Deterministic `batch_size=1` Whisper N-best beam transcription (`num_beams=num_return_sequences=K`).
    Uses `GenerationMixin.generate` with explicit Hindi `decoder_input_ids` when `num_beams > 1`
    to bypass a `transformers 5.27.1` `WhisperGenerationMixin.generate` bug that returned K
    identical copies of beam 0. Enforces <=30s short-form clips, exact K outputs per clip,
    explicit `score_source` (`sequences_scores` vs `missing`), and fails closed if beams collapse.
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, GenerationMixin

    if num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {num_beams}")

    if num_beams > 1:
        for idx, (wav, sr) in enumerate(waveforms):
            dur_s = len(wav) / float(sr)
            if dur_s > 30.0:
                raise ValueError(
                    f"Whisper short-form N-best requires clips <= 30.0s, got clip[{idx}]={dur_s:.2f}s."
                )

    rev_kw: Dict[str, Any] = {}
    if revision and not Path(model_path_or_id).exists():
        rev_kw["revision"] = str(revision)

    processor = AutoProcessor.from_pretrained(model_path_or_id, **rev_kw)
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path_or_id, dtype=dtype_torch, **rev_kw)
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path_or_id, torch_dtype=dtype_torch, **rev_kw)
    model.to(device)
    model.eval()
    if getattr(model.generation_config, "forced_decoder_ids", None) is not None:
        model.generation_config.forced_decoder_ids = None

    decoder_input_ids: Optional[torch.Tensor] = None
    if num_beams > 1:
        init_ids = _resolve_whisper_decoder_init_ids(processor, model)
        decoder_input_ids = torch.tensor([init_ids], dtype=torch.long, device=device)

    def _infer_one(wav: np.ndarray, sr: int) -> List[Dict[str, Any]]:
        feats = processor.feature_extractor(wav, sampling_rate=sr, return_tensors="pt").input_features.to(
            device=device, dtype=dtype_torch
        )
        with torch.no_grad():
            if num_beams > 1:
                gen_out = GenerationMixin.generate(
                    model,
                    inputs=feats,
                    decoder_input_ids=decoder_input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            else:
                gen_out = model.generate(
                    feats,
                    language="hi",
                    task="transcribe",
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
        seqs = gen_out.sequences
        texts = processor.tokenizer.batch_decode(
            seqs, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if len(texts) != num_beams:
            raise RuntimeError(f"Whisper N-best cardinality mismatch: expected {num_beams}, got {len(texts)}")

        raw_scores = getattr(gen_out, "sequences_scores", None)
        if raw_scores is not None:
            score_vals = [float(s) for s in raw_scores.detach().cpu().tolist()]
            if len(score_vals) != num_beams:
                raise RuntimeError(
                    f"Whisper sequences_scores length mismatch: expected {num_beams}, got {len(score_vals)}"
                )
            if not all(math.isfinite(s) for s in score_vals):
                raise RuntimeError(f"Whisper produced non-finite sequences_scores: {score_vals}")
            hyps = [
                {
                    "rank": i,
                    "text": t.strip(),
                    "score": round(s, 6),
                    "score_source": "sequences_scores",
                }
                for i, (t, s) in enumerate(zip(texts, score_vals))
            ]
        else:
            hyps = [
                {
                    "rank": i,
                    "text": t.strip(),
                    "score": None,
                    "score_source": "missing",
                }
                for i, t in enumerate(texts)
            ]
        return hyps

    if waveforms:
        for _ in range(2):
            _infer_one(waveforms[0][0], waveforms[0][1])
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    all_nbest: List[List[Dict[str, Any]]] = []
    latencies_ms: List[float] = []
    durations_sec: List[float] = []
    for wav, sr in waveforms:
        durations_sec.append(len(wav) / float(sr))
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        hyps = _infer_one(wav, sr)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        all_nbest.append(hyps)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _validate_nbest_not_collapsed(all_nbest, num_beams=num_beams)
    return all_nbest, latencies_ms, durations_sec


def evaluate_nbest_oracle_entity_recovery(
    records: Sequence[Dict[str, Any]],
    nbest_hyps: Sequence[Sequence[Dict[str, Any]]],
    gazetteer: Optional[FuzzyGazetteer] = None,
    expected_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Measure 1-best vs K-best oracle entity recall (both exact-surface and fuzzy-gazetteer)
    strictly on action-intent records. Never filters out empty rank-0 transcripts before 1-best!
    """
    if len(records) != len(nbest_hyps):
        raise ValueError(f"Length mismatch: {len(records)} records vs {len(nbest_hyps)} nbest lists.")

    exact_gz = FuzzyGazetteer(min_sim=1.0, min_margin=0.0, use_phonetic_fold=False)
    fuzzy_gz = gazetteer or FuzzyGazetteer(min_sim=0.78, min_margin=0.02, use_phonetic_fold=True)

    def _matches_all_required(text: str, req: Dict[str, Tuple[str, ...]], gz: FuzzyGazetteer) -> bool:
        if not text:
            return False
        for slot_type, gold_vals in req.items():
            gold_set = set(gold_vals)
            preds = {m.canonical for m in gz.extract_slot(text, slot_type, max_matches=max(2, len(gold_set)))}
            if preds != gold_set:
                return False
        return True

    action_n = 0
    exact_1best = exact_kbest = 0
    fuzzy_1best = fuzzy_kbest = 0
    empty_rank0_count = 0
    unique_hyp_counts: List[int] = []

    for idx, (rec, hyps) in enumerate(zip(records, nbest_hyps)):
        if not hyps:
            raise ValueError(f"Empty hypothesis list at record index {idx} (id={rec.get('id')!r}).")
        if expected_k is not None and len(hyps) != expected_k:
            raise ValueError(
                f"Expected exactly {expected_k} hypotheses at id={rec.get('id')!r}, got {len(hyps)}."
            )
        texts = [str(h.get("text", "")).strip() for h in hyps]
        rank0_text = texts[0]
        if not rank0_text:
            empty_rank0_count += 1
        unique_hyp_counts.append(len({t for t in texts if t}))
        req = _gold_required_entities(rec["tool_call"])
        if not req:
            continue
        action_n += 1
        if _matches_all_required(rank0_text, req, exact_gz):
            exact_1best += 1
        if any(_matches_all_required(t, req, exact_gz) for t in texts):
            exact_kbest += 1
        if _matches_all_required(rank0_text, req, fuzzy_gz):
            fuzzy_1best += 1
        if any(_matches_all_required(t, req, fuzzy_gz) for t in texts):
            fuzzy_kbest += 1

    denom = float(max(1, action_n))
    return {
        "action_total": action_n,
        "empty_rank0_count": empty_rank0_count,
        "mean_unique_hypotheses": round(float(np.mean(unique_hyp_counts)) if unique_hyp_counts else 0.0, 2),
        "exact_1best_entity_recall": round(exact_1best / denom, 4),
        "exact_kbest_oracle_entity_recall": round(exact_kbest / denom, 4),
        "exact_oracle_gain": round((exact_kbest - exact_1best) / denom, 4),
        "fuzzy_1best_entity_recall": round(fuzzy_1best / denom, 4),
        "fuzzy_kbest_oracle_entity_recall": round(fuzzy_kbest / denom, 4),
        "fuzzy_oracle_gain": round((fuzzy_kbest - fuzzy_1best) / denom, 4),
    }


def _canonical_call_key(tc: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(tc, dict):
        return None
    norm = normalize_tool_call_for_eval(tc, fill_default_day=True, core_only=True)
    if not norm or "intent" not in norm:
        return None
    return json.dumps(norm, sort_keys=True, ensure_ascii=False)


def _canonical_entity_key(tc: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(tc, dict):
        return None
    norm = normalize_tool_call_for_eval(tc, fill_default_day=True, core_only=True)
    intent = str(norm.get("intent", ""))
    if not intent:
        return None
    req_keys = REQUIRED_KEY_ENTITIES_BY_INTENT.get(intent, ())
    ent_payload = {"intent": intent, **{k: norm.get(k) for k in req_keys}}
    return json.dumps(ent_payload, sort_keys=True, ensure_ascii=False)


def _default_abstain_missing(consensus_tc: Optional[Dict[str, Any]]) -> List[str]:
    intent = str((consensus_tc or {}).get("intent", ""))
    if intent == "mandi_price":
        return ["crop", "mandi"]
    if intent == "weather_forecast":
        return ["district"]
    if intent == "govt_scheme":
        return ["scheme"]
    if intent == "crop_advisory":
        return ["crop", "issue"]
    return ["crop", "mandi"]


def aggregate_nbest_turn1_votes(
    raw_turn1_list: Sequence[str],
    beam_scores: Optional[Sequence[Optional[float]]] = None,
    weighting: str = "uniform",
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """
    Aggregate K Turn-1 predictions from a frozen SLM across Whisper K-best hypotheses.
    Returns consensus tool_call, call-agreement score, winning-call entity-agreement score, and vote stats.
    Fails closed if `weighting='beam_softmax'` is requested without real finite beam scores.
    """
    k = len(raw_turn1_list)
    if k == 0:
        raise ValueError("raw_turn1_list must be non-empty.")
    if weighting not in ("uniform", "beam_softmax"):
        raise ValueError(f"Unsupported weighting={weighting!r}; expected 'uniform' or 'beam_softmax'.")

    if weighting == "beam_softmax":
        if beam_scores is None or len(beam_scores) != k:
            raise ValueError(
                f"weighting='beam_softmax' requires {k} real finite beam scores, got {beam_scores!r}."
            )
        weights = softmax_beam_weights(beam_scores, temperature=temperature)
    else:
        weights = [1.0 / float(k)] * k

    call_weights: Dict[str, float] = defaultdict(float)
    call_first_rank: Dict[str, int] = {}
    call_rep_tc: Dict[str, Dict[str, Any]] = {}
    call_rep_raw: Dict[str, str] = {}
    ent_weights: Dict[str, float] = defaultdict(float)
    valid_weight = 0.0

    parsed_list: List[Optional[Dict[str, Any]]] = []
    for rank, (raw_t1, w) in enumerate(zip(raw_turn1_list, weights)):
        tc, err = parse_tool_call_tag(raw_t1)
        if tc is not None and err is None:
            parsed_list.append(tc)
            ck = _canonical_call_key(tc)
            ek = _canonical_entity_key(tc)
            if ck is not None:
                valid_weight += w
                call_weights[ck] += w
                if ck not in call_first_rank:
                    call_first_rank[ck] = rank
                    call_rep_tc[ck] = tc
                    call_rep_raw[ck] = raw_t1
            if ek is not None:
                ent_weights[ek] += w
        else:
            parsed_list.append(None)

    if not call_weights:
        return {
            "consensus_tc": None,
            "consensus_raw_turn1": raw_turn1_list[0],
            "consensus_rank": 0,
            "consensus_valid_call": False,
            "call_agreement": 0.0,
            "entity_agreement": 0.0,
            "valid_vote_weight": 0.0,
            "unique_valid_calls": 0,
            "parsed_list": parsed_list,
        }

    # Pick highest vote weight; tie-break by best (lowest) Whisper beam rank
    best_ck = min(call_weights.keys(), key=lambda ck: (-round(call_weights[ck], 8), call_first_rank[ck]))
    win_tc = call_rep_tc[best_ck]
    win_ek = _canonical_entity_key(win_tc)
    win_ent_agree = float(ent_weights.get(win_ek, 0.0)) if win_ek is not None else 0.0
    return {
        "consensus_tc": win_tc,
        "consensus_raw_turn1": call_rep_raw[best_ck],
        "consensus_rank": call_first_rank[best_ck],
        "consensus_valid_call": True,
        "call_agreement": round(float(call_weights[best_ck]), 4),
        "entity_agreement": round(win_ent_agree, 4),
        "valid_vote_weight": round(float(valid_weight), 4),
        "unique_valid_calls": len(call_weights),
        "parsed_list": parsed_list,
    }


def _turn1_action_flags(
    raw_turn1: str,
    bd_core: Dict[str, Any],
    tool_result: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, bool, bool, bool, str]:
    """
    Strictly Turn-1 action classification (Codex M6, M13 / Claude Major 16):
      Returns `(valid_call, executed_action, turn1_action_correct, turn1_wrong_action, pred_intent)`.
    A correct Turn-1 tool call whose Turn-2 reply later fails grounding/style is NOT a wrong action;
    an executed action on a `clarify`/`out_of_scope` clip IS a wrong action; a `missing_slot`/`invalid`
    tool call does NOT count as an executed action!
    """
    tc, err = parse_tool_call_tag(raw_turn1)
    valid_call = bool(tc is not None and err is None)
    pred_intent = str(tc.get("intent", "")).strip() if valid_call and isinstance(tc, dict) else ""
    tr_ok = tool_result is None or tool_result.get("status") not in ("missing_slot", "invalid")
    is_action = bool(valid_call and pred_intent in ACTION_INTENTS and tr_ok)
    turn1_action_correct = bool(
        is_action and bool(bd_core.get("intent_match")) and bool(bd_core.get("slot_exact"))
    )
    turn1_wrong_action = bool(is_action and not turn1_action_correct)
    return valid_call, is_action, turn1_action_correct, turn1_wrong_action, pred_intent


# Single source of truth for the registered Dev abstention threshold grid (imported by run_r2_eval.py; fixes Claude N10)
DEFAULT_ABSTENTION_THRESHOLDS: Tuple[float, ...] = (0.0, 0.25, 0.40, 0.55, 0.60, 0.75, 0.80, 0.99)


def evaluate_nbest_slm_and_abstention(
    records: Sequence[Dict[str, Any]],
    nbest_hyps: Sequence[Sequence[Dict[str, Any]]],
    generate_fn: Callable[..., List[str]],
    batch_size: int = 32,
    weighting: str = "uniform",
    thresholds: Sequence[float] = DEFAULT_ABSTENTION_THRESHOLDS,
    frozen_threshold: Optional[float] = None,
    expected_k: Optional[int] = None,
    greedy_1best_traces: Optional[Sequence[Dict[str, Any]]] = None,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run frozen SLM across all K Whisper hypotheses per clip and evaluate:
      - Beam-top-1 baseline (+ Greedy 1-best baseline when `greedy_1best_traces` provided),
      - K-best oracle task success & key-entity accuracy,
      - K-best consensus voting + Turn-1 wrong-action abstention gate with ACTUAL scored clarify outputs.

    Threshold hygiene (Codex B5):
      - When `frozen_threshold is None` (Dev selection): evaluates `thresholds` and returns both
        `selected_operating_point` and `risk_coverage_curve`.
      - When `frozen_threshold is not None` (Gold-100): evaluates ONLY `frozen_threshold` and sets
        `risk_coverage_curve = None`!
    """
    if len(records) != len(nbest_hyps):
        raise ValueError("records and nbest_hyps must have equal length.")
    if weighting not in ("uniform", "beam_softmax"):
        raise ValueError(f"Unsupported weighting={weighting!r}; expected 'uniform' or 'beam_softmax'.")

    greedy_by_id: Dict[str, Dict[str, Any]] = {}
    if greedy_1best_traces is not None:
        if len(greedy_1best_traces) != len(records):
            raise ValueError(
                f"greedy_1best_traces length ({len(greedy_1best_traces)}) != records ({len(records)})."
            )
        greedy_by_id = {str(r["id"]): r for r in greedy_1best_traces}
        rec_id_set = {str(r["id"]) for r in records}
        if set(greedy_by_id.keys()) != rec_id_set:
            raise ValueError("greedy_1best_traces IDs do not match evaluation records.")

    # Validate N-best cardinality & score availability upfront
    beam_scores_available = True
    for idx, (rec, hyps) in enumerate(zip(records, nbest_hyps)):
        if not hyps:
            raise ValueError(f"Empty nbest list at index {idx} (id={rec.get('id')!r}).")
        if expected_k is not None and len(hyps) != expected_k:
            raise ValueError(f"Expected {expected_k} hypotheses at id={rec.get('id')!r}, got {len(hyps)}.")
        for h in hyps:
            s = h.get("score")
            if s is None or not math.isfinite(float(s)) or h.get("score_source") == "missing":
                beam_scores_available = False

    if weighting == "beam_softmax" and not beam_scores_available:
        raise ValueError("Fail-closed: weighting='beam_softmax' requested, but finite beam scores are missing.")

    t_slm0 = time.perf_counter()

    # Flatten (clip_idx, rank) Turn-1 prompts for batched inference
    flat_meta: List[Tuple[int, int, str]] = []
    flat_t1_msgs: List[List[Dict[str, str]]] = []
    for clip_idx, (rec, hyps) in enumerate(zip(records, nbest_hyps)):
        sys_p = str(rec.get("system_prompt") or system_prompt)
        for rank, h in enumerate(hyps):
            h_text = str(h.get("text", "")).strip()
            flat_meta.append((clip_idx, rank, h_text))
            flat_t1_msgs.append(
                [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": h_text},
                ]
            )

    flat_t1_outs: List[str] = []
    for start in range(0, len(flat_t1_msgs), batch_size):
        chunk = flat_t1_msgs[start : start + batch_size]
        outs = generate_fn(chunk, max_new_tokens=TURN1_MAX_NEW_TOKENS)
        if len(outs) != len(chunk):
            raise RuntimeError(f"N-best Turn-1 length mismatch: {len(outs)} != {len(chunk)}")
        flat_t1_outs.extend(outs)

    per_clip_t1: List[List[str]] = [[] for _ in range(len(records))]
    for (clip_idx, _rank, _h_text), out in zip(flat_meta, flat_t1_outs):
        per_clip_t1[clip_idx].append(out)

    # Run Turn-2 for every valid action hypothesis so oracle and consensus scoring are exact
    t2_keys: List[Tuple[int, int]] = []
    t2_msgs: List[List[Dict[str, str]]] = []
    t2_tool_results: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}

    for clip_idx, (rec, hyps, t1_outs) in enumerate(zip(records, nbest_hyps, per_clip_t1)):
        sys_p = str(rec.get("system_prompt") or system_prompt)
        for rank, (h, raw_t1) in enumerate(zip(hyps, t1_outs)):
            tc, err = parse_tool_call_tag(raw_t1)
            if tc is not None and err is None and str(tc["intent"]).strip() in ACTION_INTENTS:
                tr = execute_tool_call(tc)
                t2_tool_results[(clip_idx, rank)] = tr
                if tr.get("status") not in ("missing_slot", "invalid"):
                    t2_keys.append((clip_idx, rank))
                    t2_msgs.append(
                        [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": str(h.get("text", "")).strip()},
                            {"role": "assistant", "content": format_tool_call_tag(tc)},
                            {"role": "user", "content": format_tool_result(tr)},
                        ]
                    )
            else:
                t2_tool_results[(clip_idx, rank)] = None

    t2_out_map: Dict[Tuple[int, int], str] = {}
    for start in range(0, len(t2_msgs), batch_size):
        chunk = t2_msgs[start : start + batch_size]
        outs = generate_fn(chunk, max_new_tokens=TURN2_MAX_NEW_TOKENS)
        if len(outs) != len(chunk):
            raise RuntimeError(f"N-best Turn-2 length mismatch: {len(outs)} != {len(chunk)}")
        for key, out in zip(t2_keys[start : start + batch_size], outs):
            t2_out_map[key] = out

    slm_elapsed_sec = time.perf_counter() - t_slm0

    # Score every hypothesis + actual constructed abstention output
    clip_traces: List[Dict[str, Any]] = []
    for clip_idx, (rec, hyps, t1_outs) in enumerate(zip(records, nbest_hyps, per_clip_t1)):
        beam_scores = [h.get("score") for h in hyps] if beam_scores_available else None
        vote = aggregate_nbest_turn1_votes(t1_outs, beam_scores=beam_scores, weighting=weighting)

        hyp_bds = []
        for rank, (h, raw_t1) in enumerate(zip(hyps, t1_outs)):
            raw_t2 = t2_out_map.get((clip_idx, rank), "")
            tr = t2_tool_results.get((clip_idx, rank))
            bd = score_rollout(
                raw_turn1=raw_t1,
                raw_turn2=raw_t2,
                gold_tool_call=rec["tool_call"],
                user_text=str(h.get("text", "")).strip(),
                actual_tool_result=tr,
                core_slots_only=True,
            )
            hyp_bds.append(bd.to_dict())

        cons_rank = int(vote["consensus_rank"])
        cons_bd = hyp_bds[cons_rank]
        one_bd = hyp_bds[0]
        oracle_task = any(b["task_success"] for b in hyp_bds)
        oracle_key_ent = any(b["key_entities_match"] for b in hyp_bds)

        cons_tr = t2_tool_results.get((clip_idx, cons_rank))
        one_tr = t2_tool_results.get((clip_idx, 0))
        cons_valid, cons_is_act, cons_t1_ok, cons_wrong_act, cons_pred_intent = _turn1_action_flags(
            vote["consensus_raw_turn1"] if vote["consensus_valid_call"] else "", cons_bd, tool_result=cons_tr
        )
        one_valid, one_is_act, one_t1_ok, one_wrong_act, _one_intent = _turn1_action_flags(
            t1_outs[0], one_bd, tool_result=one_tr
        )

        # Construct & score the ACTUAL abstention clarify output (Codex M6 / Claude Major 17)
        abstain_tc = {"intent": "clarify", "missing": _default_abstain_missing(vote["consensus_tc"])}
        abstain_raw_t1 = f"{format_tool_call_tag(abstain_tc)}\n{ABSTAIN_CLARIFY_REPLY}"
        abstain_bd = score_rollout(
            raw_turn1=abstain_raw_t1,
            raw_turn2="",
            gold_tool_call=rec["tool_call"],
            user_text=str(hyps[0].get("text", "")).strip(),
            actual_tool_result=None,
            core_slots_only=True,
        ).to_dict()

        gold_intent = str(rec["tool_call"]["intent"])
        gold_is_action = gold_intent in ACTION_INTENTS

        greedy_fields: Dict[str, Any] = {}
        if greedy_by_id:
            gr = greedy_by_id[str(rec["id"])]
            gr_bd = gr["breakdown_core"]
            _, gr_is_act, gr_t1_ok, gr_wrong_act, _ = _turn1_action_flags(
                str(gr.get("pred_turn1", "")), gr_bd, tool_result=gr.get("actual_tool_result")
            )
            greedy_fields = {
                "greedy_1best_task_success": bool(gr_bd["task_success"]),
                "greedy_1best_is_action": gr_is_act,
                "greedy_1best_turn1_action_correct": gr_t1_ok,
                "greedy_1best_wrong_action": gr_wrong_act,
            }

        clip_traces.append(
            {
                "id": rec["id"],
                "intent": gold_intent,
                "gold_is_action": gold_is_action,
                "beam_top1_valid_call": one_valid,
                "beam_top1_task_success": bool(one_bd["task_success"]),
                "beam_top1_key_entity": bool(one_bd["key_entities_match"]),
                "beam_top1_is_action": one_is_act,
                "beam_top1_turn1_action_correct": one_t1_ok,
                "beam_top1_wrong_action": one_wrong_act,
                "oracle_kbest_task_success": bool(oracle_task),
                "oracle_kbest_key_entity": bool(oracle_key_ent),
                "consensus_rank": cons_rank,
                "consensus_valid_call": cons_valid,
                "consensus_protocol_complete": bool(cons_bd.get("protocol_complete")),
                "consensus_pred_intent": cons_pred_intent,
                "consensus_task_success": bool(cons_bd["task_success"]),
                "consensus_key_entity": bool(cons_bd["key_entities_match"]),
                "consensus_is_action": cons_is_act,
                "consensus_turn1_action_correct": cons_t1_ok,
                "consensus_wrong_action": cons_wrong_act,
                "abstain_raw_turn1": abstain_raw_t1,
                "abstain_schema_valid": bool(abstain_bd["schema_valid"]),
                "abstain_style_ok": bool(abstain_bd["voice_style_ok"]),
                "abstain_task_success": bool(abstain_bd["task_success"]),
                "call_agreement": float(vote["call_agreement"]),
                "entity_agreement": float(vote["entity_agreement"]),
                "unique_valid_calls": int(vote["unique_valid_calls"]),
                **greedy_fields,
            }
        )

    n = max(1, len(clip_traces))
    actionable = [c for c in clip_traces if c["gold_is_action"]]
    non_action = [c for c in clip_traces if not c["gold_is_action"]]
    n_act = len(actionable)
    n_non_act = len(non_action)

    beam1_wrong_rate = sum(1 for c in clip_traces if c["beam_top1_wrong_action"]) / float(n)
    greedy1_wrong_rate: Optional[float] = (
        sum(1 for c in clip_traces if c["greedy_1best_wrong_action"]) / float(n)
        if greedy_by_id
        else None
    )

    def _eval_threshold(theta: float) -> Dict[str, Any]:
        # Gate-passed clips executed without abstaining; valid_response_coverage strictly requires protocol_complete (Codex M13)!
        gate_passed = [c for c in clip_traces if c["consensus_valid_call"] and c["call_agreement"] >= theta]
        abstained = [c for c in clip_traces if not (c["consensus_valid_call"] and c["call_agreement"] >= theta)]
        gp_ids = {c["id"] for c in gate_passed}
        answered_complete = [c for c in gate_passed if c["consensus_protocol_complete"]]
        comp_ids = {c["id"] for c in answered_complete}

        valid_cov = len(answered_complete) / float(n)
        act_executed_on_act = sum(1 for c in actionable if c["id"] in comp_ids and c["consensus_is_action"])
        act_cov = act_executed_on_act / float(n_act) if n_act else None
        act_correct_rate = (
            sum(1 for c in actionable if c["id"] in comp_ids and c["consensus_turn1_action_correct"]) / float(n_act)
            if n_act
            else None
        )
        act_false_clarify = (
            sum(
                1
                for c in actionable
                if (c["id"] not in gp_ids) or (c["consensus_pred_intent"] == "clarify")
            )
            / float(n_act)
            if n_act
            else None
        )
        non_act_false_action = (
            sum(1 for c in non_action if c["id"] in gp_ids and c["consensus_is_action"]) / float(n_non_act)
            if n_non_act
            else None
        )

        sel_acc = sum(1 for c in gate_passed if c["consensus_task_success"]) / float(max(1, len(gate_passed)))
        end_to_end_with_abstain = (
            sum(1 for c in gate_passed if c["consensus_task_success"])
            + sum(1 for c in abstained if c["abstain_task_success"])
        ) / float(n)

        # Every executed wrong Turn-1 action among gate_passed counts (empty Turn 2 never hides a wrong action!)
        wrong_act_vec = [bool(c["id"] in gp_ids and c["consensus_wrong_action"]) for c in clip_traces]
        wrong_act = sum(1 for x in wrong_act_vec if x) / float(n)
        rel_red_beam1 = (beam1_wrong_rate - wrong_act) / beam1_wrong_rate if beam1_wrong_rate > 1e-9 else 0.0
        rel_red_greedy1 = (
            (greedy1_wrong_rate - wrong_act) / greedy1_wrong_rate
            if (greedy1_wrong_rate is not None and greedy1_wrong_rate > 1e-9)
            else (0.0 if greedy1_wrong_rate is not None else None)
        )
        abstain_prec_wrong_act = (
            sum(1 for c in abstained if c["consensus_wrong_action"]) / float(len(abstained))
            if abstained
            else None
        )

        # Statistical comparison vs beam-top-1 and vs greedy-1best on wrong-action indicators
        beam1_vec = [bool(c["beam_top1_wrong_action"]) for c in clip_traces]
        stats_vs_beam1 = {
            "mcnemar": exact_mcnemar_pvalue(beam1_vec, wrong_act_vec),
            "paired_bootstrap_delta": paired_bootstrap_ci(
                [float(x) for x in beam1_vec], [float(x) for x in wrong_act_vec], seed=seed
            ),
        }
        stats_vs_greedy1 = None
        if greedy_by_id:
            gr_vec = [bool(c["greedy_1best_wrong_action"]) for c in clip_traces]
            stats_vs_greedy1 = {
                "mcnemar": exact_mcnemar_pvalue(gr_vec, wrong_act_vec),
                "paired_bootstrap_delta": paired_bootstrap_ci(
                    [float(x) for x in gr_vec], [float(x) for x in wrong_act_vec], seed=seed
                ),
            }

        return {
            "threshold": round(float(theta), 4),
            "valid_response_coverage": round(valid_cov, 4),
            "action_coverage": round(act_cov, 4) if act_cov is not None else None,
            "n_answered": len(answered_complete),
            "n_gate_passed": len(gate_passed),
            "n_abstained": len(abstained),
            "selective_task_success": round(sel_acc, 4) if gate_passed else None,
            "end_to_end_task_success_with_abstention": round(end_to_end_with_abstain, 4),
            "wrong_action_rate_all": round(wrong_act, 4),
            "wrong_action_rel_reduction_vs_beam_top1": round(rel_red_beam1, 4),
            "wrong_action_rel_reduction_vs_greedy_1best": round(rel_red_greedy1, 4)
            if rel_red_greedy1 is not None
            else None,
            "actionable_correct_action_rate": round(act_correct_rate, 4) if act_correct_rate is not None else None,
            "actionable_false_clarify_rate": round(act_false_clarify, 4) if act_false_clarify is not None else None,
            "non_action_false_action_rate": round(non_act_false_action, 4) if non_act_false_action is not None else None,
            "abstain_precision_on_wrong_actions": round(abstain_prec_wrong_act, 4)
            if abstain_prec_wrong_act is not None
            else None,
            "wrong_action_stats_vs_beam_top1": stats_vs_beam1,
            "wrong_action_stats_vs_greedy_1best": stats_vs_greedy1,
        }

    if frozen_threshold is not None:
        selected_point = _eval_threshold(float(frozen_threshold))
        curve: Optional[List[Dict[str, Any]]] = None
        threshold_mode = "frozen_single_point"
    else:
        curve = [_eval_threshold(th) for th in thresholds]
        eligible = [pt for pt in curve if pt["valid_response_coverage"] >= 0.80]
        if eligible:
            selected_point = min(
                eligible,
                key=lambda pt: (
                    pt["wrong_action_rate_all"],
                    -(pt["actionable_correct_action_rate"] or 0.0),
                    pt["threshold"],
                ),
            )
        else:
            selected_point = max(curve, key=lambda pt: pt["valid_response_coverage"])
        threshold_mode = "dev_selection"

    summary: Dict[str, Any] = {
        "n_clips": len(clip_traces),
        "n_actionable": n_act,
        "n_non_action": n_non_act,
        "weighting": weighting,
        "beam_scores_available": beam_scores_available,
        "threshold_mode": threshold_mode,
        "slm_nbest_total_sec": round(slm_elapsed_sec, 3),
        "slm_nbest_latency_ms_per_clip": round((slm_elapsed_sec * 1000.0) / float(n), 2),
        "beam_top1_task_success_core": round(sum(1 for c in clip_traces if c["beam_top1_task_success"]) / float(n), 4),
        "beam_top1_key_entity_acc": round(sum(1 for c in clip_traces if c["beam_top1_key_entity"]) / float(n), 4),
        "beam_top1_wrong_action_rate_all": round(beam1_wrong_rate, 4),
        "greedy_1best_task_success_core": round(
            sum(1 for c in clip_traces if c["greedy_1best_task_success"]) / float(n), 4
        )
        if greedy_by_id
        else None,
        "greedy_1best_wrong_action_rate_all": round(greedy1_wrong_rate, 4) if greedy1_wrong_rate is not None else None,
        "oracle_kbest_task_success_core": round(sum(1 for c in clip_traces if c["oracle_kbest_task_success"]) / float(n), 4),
        "oracle_kbest_key_entity_acc": round(sum(1 for c in clip_traces if c["oracle_kbest_key_entity"]) / float(n), 4),
        "consensus_full_cov_task_success_core": round(
            sum(1 for c in clip_traces if c["consensus_task_success"]) / float(n), 4
        ),
        "consensus_full_cov_wrong_action_rate_all": round(
            sum(1 for c in clip_traces if c["consensus_wrong_action"]) / float(n), 4
        ),
        "selected_operating_point": selected_point,
        "risk_coverage_curve": curve,
    }
    return summary, clip_traces
