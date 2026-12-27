"""
Phase P4b — Cross-Family `Qwen/Qwen2.5-72B-Instruct` Few-Shot Reference, Blinded LLM-as-Judge,
and Human Calibration via Pure-Python Cohen's Kappa (Hardened Post Dual Codex + Claude Audits).

Key audit fixes incorporated:
  - Explicit 4-arm Gemma allowlist (`GEMMA_ARMS`) so Qwen NEVER self-judges and missing arms fail closed.
  - Full 6-intent slot schema + 6 Gold-disjoint few-shot examples (1 per intent) for `qwen72b_fewshot_ref` (B3).
  - Degenerate Cohen's kappa returns `kappa: None` (`undefined_reason: "zero_expected_disagreement"`) — never `1.0`!
  - Reports kappa overall, per-arm, AND excluding `zero_shot_base`, with Gold-ID cluster bootstrap 95% CIs (M2).
  - Compares Judge `grounding_ok` against `det_raw_factual_grounded` (aligned construct — M1/M11).
  - Strict JSON parser rejecting duplicate keys, surrounding prose, and empty rationales; supports vLLM structured
    JSON output + 1 retry + fail-closed `parse_ok_rate >= 0.99` gate + worst-case `[lower, upper]` arm bounds (M3/M9).
  - Cryptographic random `eval_key`s (`secrets.token_hex(6)`) + 1 arm per distinct `gold_id` (100 distinct Gold IDs,
    25 per arm, stratified across intents) + independent per-axis validation & duplicate-key rejection in CSV calibration!
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import secrets
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.demo.agent_pipeline import extract_reply_tag, parse_tool_call_tag
from src.evals.run_eval_suite import (
    _assert_unique_and_aligned,
    evaluate_slm_arm_on_records,
    paired_bootstrap_ci,
)
from src.evals.tools_mock import ACTION_INTENTS, execute_tool_call
from src.slm.sft_gemma import TWO_STEP_SYSTEM_PROMPT, load_jsonl, render_chat, resolve_chat_template_policy

DEFAULT_JUDGE_MODEL = "Qwen/Qwen2.5-72B-Instruct"

GEMMA_ARMS: Tuple[str, ...] = (
    "zero_shot_base",
    "clean_sft",
    "noisy_sft",
    "noisy_sft_rl",
)

VALID_ERROR_CATEGORIES = frozenset(
    {
        "ok",
        "asr_unrecoverable",
        "wrong_intent",
        "wrong_slot",
        "hallucinated_fact",
        "missing_tool_info",
        "bad_style",
        "oos_clarify_flip",
    }
)

JUDGE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "task_correct",
        "grounding_ok",
        "marwari_naturalness",
        "concise_voice_ready",
        "error_category",
        "short_rationale",
    ],
    "properties": {
        "task_correct": {"type": "integer", "enum": [0, 1]},
        "grounding_ok": {"type": "integer", "enum": [0, 1]},
        "marwari_naturalness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "concise_voice_ready": {"type": "integer", "enum": [0, 1]},
        "error_category": {"type": "string", "enum": sorted(VALID_ERROR_CATEGORIES)},
        "short_rationale": {"type": "string", "minLength": 5, "maxLength": 240},
    },
}

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluator for a rural Rajasthan Marwari/Hindi farmer voice assistant. "
    "You receive: the farmer's true Marwari query (ref_text), the noisy ASR transcript the agent heard (asr_text), "
    "the gold expected tool_call, the agent's predicted Turn 1 output, the deterministic tool_result returned by the "
    "database (if an action tool ran), and the agent's final reply.\n"
    "Evaluate STRICTLY on 4 criteria and return ONLY a single valid JSON object (no markdown fences, no extra text):\n"
    "{\n"
    '  "task_correct": 0 or 1 (1 ONLY if intent AND core entities/slots match gold AND the final reply accurately answers the farmer using tool_result without hallucination and in concise spoken Devanagari; if gold is an action intent, asking clarify instead of calling the tool is 0),\n'
    '  "grounding_ok": 0 or 1 (1 ONLY if ZERO numbers, prices, temperatures, subsidies, or dosages in agent_final_reply are hallucinated outside actual_tool_result or user query thresholds; evaluate purely on factual grounding of the reply against actual_tool_result),\n'
    '  "marwari_naturalness": integer 1 to 5 (5 = natural polite rural Rajasthan Marwari/Hindi voice phrasing; 1 = broken/garbled/wrong script),\n'
    '  "concise_voice_ready": 0 or 1 (1 ONLY if spoken Devanagari under 40 words with no markdown/lists/JSON leakage),\n'
    '  "error_category": one of ["ok", "asr_unrecoverable", "wrong_intent", "wrong_slot", "hallucinated_fact", "missing_tool_info", "bad_style", "oos_clarify_flip"],\n'
    '  "short_rationale": "one concise factual English sentence (max 25 words)"\n'
    "}"
)

# Full P2 training slot schema + 6 Gold-disjoint few-shot examples (1 per locked intent) for `qwen72b_fewshot_ref` (Claude B3 / N2)
FEWSHOT_SCHEMA_ADDENDUM = (
    "\nExact flat JSON slot schema by intent (use ONLY applicable slots):\n"
    "- mandi_price: {\"intent\":\"mandi_price\",\"crop\":\"<canonical_crop_csv>\",\"mandi\":\"<canonical_mandi_csv>\",\"day\":\"today|yesterday\",\"period\":\"last_week\",\"price_type\":\"msp|modal|min|max\",\"quantity_qtl\":<num>}\n"
    "  (Omit day when period is used; omit optional price_type/quantity_qtl unless asked.)\n"
    "- weather_forecast: {\"intent\":\"weather_forecast\",\"district\":\"<canonical_district>\",\"day\":\"today|tomorrow|tonight\"} OR {\"intent\":\"weather_forecast\",\"district\":\"<canonical_district>\",\"days\":<int e.g. 3 or 5>}\n"
    "  (Use `days` integer for multi-day forecasts without `day`; do not use `next_3_days`.)\n"
    "- govt_scheme: {\"intent\":\"govt_scheme\",\"scheme\":\"pm_kisan|pmfby|pm_kusum|tarbandi|kcc|diggi_subsidy|farm_pond|cm_kisan_raj|gopal_credit_card|micro_irrigation|pashudhan_bima|pkvy|polyhouse_subsidy|raj_kisan_sathi|soil_health_card|kisan_kalyan_kosh\",\"query\":\"amount|installment_amount|ekyc|aadhaar_seeding|land_verification|status_check|subsidy|farmer_share|premium_rabi|premium_kharif|claim_process|deadline_hours|helpline|apply|eligibility|interest_rate|subvention|loan_limit|machinery_subsidy|documents|fee|where|assistance|support\"}\n"
    "- crop_advisory: {\"intent\":\"crop_advisory\",\"crop\":\"<canonical_crop>\",\"issue\":\"blight|aphids|sowing_seed_rate|wilt|first_irrigation|termites|frost_protection|fertilizer|harvest_timing|irrigation|pest_control|seed_treatment|weed_control|storage\"}\n"
    "- clarify (1 turn): {\"intent\":\"clarify\",\"missing\":[\"crop\"|\"mandi\"|\"district\"|\"scheme\"|\"issue\"] , optional known slots e.g. \"crop\"/\"mandi\"/\"district\"/\"scheme\"/\"issue\"}\n"
    "- out_of_scope (1 turn): {\"intent\":\"out_of_scope\",\"reason\":\"<short_reason>\"}\n"
    "Output ONLY <tool_call>{...}</tool_call> in Turn 1 for action intents, and ONLY <reply>...</reply> in Turn 2 (<40 words, Devanagari, standard digits, zero markdown)."
)

FEWSHOT_REF_MSGS: Tuple[Dict[str, str], ...] = (
    # 1. mandi_price
    {"role": "user", "content": "आज कोटा मंडी में सोयाबीन रो ताजा रेट कतरो है सा?"},
    {"role": "assistant", "content": '<tool_call>{"intent":"mandi_price","crop":"soybean","mandi":"kota","day":"today"}</tool_call>'},
    {"role": "user", "content": '<tool_result>{"status":"ok","intent":"mandi_price","quotes":[{"mandi":"kota","crop":"soybean","min_price":4420,"modal_price":4650,"max_price":4780,"unit":"INR/quintal"}]}</tool_result>'},
    {"role": "assistant", "content": "<reply>आज कोटा मंडी में सोयाबीन रो भाव 4420 से 4780 रुपया प्रति क्विंटल अर मॉडल भाव 4650 रुपया है सा।</reply>"},
    # 2. weather_forecast
    {"role": "user", "content": "काले सीकर जिला में मेह आवण रो अंदेशो है के?"},
    {"role": "assistant", "content": '<tool_call>{"intent":"weather_forecast","district":"sikar","day":"tomorrow"}</tool_call>'},
    {"role": "user", "content": '<tool_result>{"status":"ok","intent":"weather_forecast","district":"sikar","day":"tomorrow","min_temp_c":12,"max_temp_c":27,"rain_prob_pct":15}</tool_result>'},
    {"role": "assistant", "content": "<reply>काले सीकर में न्यूनतम तापमान 12 अर अधिकतम 27 डिग्री रहसी, बारिश री संभावना केवल 15 प्रतिशत है सा।</reply>"},
    # 3. govt_scheme
    {"role": "user", "content": "राजस्थान राज किसान साथी पोर्टल सूं कृषि यंत्र खरीदण पे कतरा प्रतिशत अनुदान मिलै है सा?"},
    {"role": "assistant", "content": '<tool_call>{"intent":"govt_scheme","scheme":"raj_kisan_sathi","query":"machinery_subsidy"}</tool_call>'},
    {"role": "user", "content": '<tool_result>{"status":"ok","intent":"govt_scheme","scheme":"raj_kisan_sathi","machinery_subsidy_pct":50}</tool_result>'},
    {"role": "assistant", "content": "<reply>राज किसान साथी पोर्टल पे कृषि यंत्र खरीदण खातिर 50 प्रतिशत तक अनुदान मिलै है, ई-मित्र सूं जन आधार के साथ आवेदन कर सको सा।</reply>"},
    # 4. crop_advisory
    {"role": "user", "content": "म्हारी सरसों में चेपा लाग ग्यो है, कांई छिड़काव करूं?"},
    {"role": "assistant", "content": '<tool_call>{"intent":"crop_advisory","crop":"sarson","issue":"aphids"}</tool_call>'},
    {"role": "user", "content": '<tool_result>{"status":"ok","intent":"crop_advisory","advisories":[{"crop":"sarson","issue":"aphids","remedy":"Imidacloprid 17.8% SL","dosage":"0.5 ml per liter water"}]}</tool_result>'},
    {"role": "assistant", "content": "<reply>सरसों में चेपा खातिर इमिडाक्लोप्रिड 17.8% एसएल री 0.5 मिली प्रति लीटर पानी में घोल बणा ने शाम ने छिड़काव करजो सा।</reply>"},
    # 5. clarify
    {"role": "user", "content": "भाई जी आज रो भाव बता दो।"},
    {"role": "assistant", "content": '<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया बताओ सा कि आपणे कुणसी फसल अर कुणसी मंडी रो भाव जाणणो है?</reply>'},
    # 6. out_of_scope
    {"role": "user", "content": "आज सिनेमाघर में कुणसी नई फिल्म लागी है भाई जी?"},
    {"role": "assistant", "content": '<tool_call>{"intent":"out_of_scope","reason":"entertainment"}</tool_call>\n<reply>माफ करजो सा, मैं केवल खेती, मंडी भाव, मौसम अर सरकारी योजनावां री जानकारी दे सकूं हूं।</reply>'},
)


# ---- Pure-Python Cohen's Kappa & Cluster-Aware Bootstrap CIs (Zero Black Boxes) ----


def cohens_kappa(
    y_a: Sequence[int],
    y_b: Sequence[int],
    labels: Optional[Sequence[int]] = None,
    weights: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Exact Cohen's kappa (unweighted, `linear`, or `quadratic` weighted).
    Returns `kappa: None` with `undefined_reason` when empty or when expected disagreement == 0
    (degenerate constant ratings — fixes Claude M4 / Codex M8!).
    """
    if len(y_a) != len(y_b):
        raise ValueError(f"Rater lengths differ: {len(y_a)} != {len(y_b)}")
    n = len(y_a)
    if n == 0:
        return {
            "n": 0,
            "weights": weights or "unweighted",
            "kappa": None,
            "undefined_reason": "empty_input",
            "observed_agreement": None,
            "expected_agreement": None,
            "labels": [],
            "confusion_matrix": [],
        }
    if weights not in (None, "linear", "quadratic"):
        raise ValueError(f"Unsupported kappa weights: {weights}")

    uniq = sorted(set(labels) if labels is not None else (set(y_a) | set(y_b)))
    k = len(uniq)
    idx_map = {lab: i for i, lab in enumerate(uniq)}
    mat = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y_a, y_b):
        if a not in idx_map or b not in idx_map:
            raise ValueError(f"Label out of allowed set {uniq}: ({a}, {b})")
        mat[idx_map[a], idx_map[b]] += 1.0

    obs_mat = mat / float(n)
    marg_a = obs_mat.sum(axis=1)
    marg_b = obs_mat.sum(axis=0)
    exp_mat = np.outer(marg_a, marg_b)

    w = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i == j:
                w[i, j] = 0.0
            elif weights is None:
                w[i, j] = 1.0
            elif weights == "linear":
                w[i, j] = abs(i - j) / float(max(1, k - 1))
            else:
                w[i, j] = ((i - j) / float(max(1, k - 1))) ** 2

    obs_disagree = float((w * obs_mat).sum())
    exp_disagree = float((w * exp_mat).sum())
    obs_agree = 1.0 - obs_disagree
    exp_agree = 1.0 - exp_disagree

    if exp_disagree <= 1e-12:
        return {
            "n": n,
            "weights": weights or "unweighted",
            "kappa": None,
            "undefined_reason": "zero_expected_disagreement",
            "observed_agreement": round(float(obs_agree), 4),
            "expected_agreement": round(float(exp_agree), 4),
            "labels": [int(x) for x in uniq],
            "confusion_matrix": [[int(c) for c in row] for row in mat.tolist()],
        }

    kappa = 1.0 - (obs_disagree / exp_disagree)
    return {
        "n": n,
        "weights": weights or "unweighted",
        "kappa": round(float(kappa), 4),
        "undefined_reason": None,
        "observed_agreement": round(float(obs_agree), 4),
        "expected_agreement": round(float(exp_agree), 4),
        "labels": [int(x) for x in uniq],
        "confusion_matrix": [[int(c) for c in row] for row in mat.tolist()],
    }


def bootstrap_kappa_ci(
    y_a: Sequence[int],
    y_b: Sequence[int],
    labels: Optional[Sequence[int]] = None,
    weights: Optional[str] = None,
    cluster_ids: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Point estimate + deterministic paired bootstrap 95% CI for Cohen's kappa.
    Supports Gold-ID cluster resampling (`cluster_ids`, Claude M2 / Codex M10) and filters
    undefined degenerate bootstrap draws cleanly, reporting `valid_bootstrap_replicates`.
    """
    point = cohens_kappa(y_a, y_b, labels=labels, weights=weights)
    n = len(y_a)
    if n < 2:
        point["ci_low"] = point["kappa"]
        point["ci_high"] = point["kappa"]
        point["valid_bootstrap_replicates"] = 0
        point["undefined_bootstrap_replicates"] = 0
        return point

    rng = np.random.default_rng(seed)
    valid_kappas: List[float] = []
    undef_count = 0

    if cluster_ids is not None:
        if len(cluster_ids) != n:
            raise ValueError(f"cluster_ids length {len(cluster_ids)} != {n}")
        clusters: Dict[str, List[int]] = defaultdict(list)
        for i, cid in enumerate(cluster_ids):
            clusters[str(cid)].append(i)
        cluster_list = [clusters[k] for k in sorted(clusters.keys())]
        n_c = len(cluster_list)
        for _ in range(n_boot):
            drawn = rng.integers(0, n_c, size=n_c)
            idxs = [i for c_i in drawn for i in cluster_list[c_i]]
            k_res = cohens_kappa([y_a[i] for i in idxs], [y_b[i] for i in idxs], labels=point["labels"], weights=weights)
            if k_res["kappa"] is None:
                undef_count += 1
            else:
                valid_kappas.append(float(k_res["kappa"]))
    else:
        arr_a = np.asarray(y_a, dtype=np.int64)
        arr_b = np.asarray(y_b, dtype=np.int64)
        for _ in range(n_boot):
            idxs = rng.integers(0, n, size=n)
            k_res = cohens_kappa(arr_a[idxs].tolist(), arr_b[idxs].tolist(), labels=point["labels"], weights=weights)
            if k_res["kappa"] is None:
                undef_count += 1
            else:
                valid_kappas.append(float(k_res["kappa"]))

    point["valid_bootstrap_replicates"] = len(valid_kappas)
    point["undefined_bootstrap_replicates"] = undef_count
    point["bootstrap_mode"] = "clustered_by_gold_id" if cluster_ids is not None else "item_level"
    if valid_kappas:
        point["ci_low"] = round(float(np.quantile(valid_kappas, alpha / 2.0)), 4)
        point["ci_high"] = round(float(np.quantile(valid_kappas, 1.0 - alpha / 2.0)), 4)
    else:
        point["ci_low"] = None
        point["ci_high"] = None
    return point


# ---- Blinded Case Packaging & Strict Judge JSON Parser ----


def build_blinded_judge_items(
    arm_predictions: Dict[str, Sequence[Dict[str, Any]]],
    seed: int = 42,
    use_random_keys: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Create anonymized, shuffled judge items with opaque random IDs (`secrets.token_hex(6)`) so neither
    the 72B Judge nor human raters can invert arm names from IDs (Claude m5 / Codex Minor).
    """
    raw_entries: List[Tuple[str, Dict[str, Any]]] = []
    for arm_name in sorted(arm_predictions.keys()):
        for row in arm_predictions[arm_name]:
            raw_entries.append((arm_name, row))

    rng = random.Random(seed)
    rng.shuffle(raw_entries)

    blinded: List[Dict[str, Any]] = []
    key_map: Dict[str, Dict[str, Any]] = {}
    used_keys: Set[str] = set()

    for idx, (arm_name, row) in enumerate(raw_entries, start=1):
        if use_random_keys:
            while True:
                eval_key = f"case_{secrets.token_hex(6)}"
                if eval_key not in used_keys:
                    break
        else:
            eval_key = f"case_{idx:04d}_{rng.randrange(100000, 999999)}"
        used_keys.add(eval_key)

        intent_pred_tc, _ = parse_tool_call_tag(row.get("pred_turn1", ""))
        pred_intent = (
            str(intent_pred_tc["intent"]).strip()
            if isinstance(intent_pred_tc, dict) and "intent" in intent_pred_tc
            else ""
        )
        if pred_intent in ACTION_INTENTS:
            final_reply, _ = extract_reply_tag(row.get("pred_turn2", ""), require_only_reply=False)
        else:
            final_reply, _ = extract_reply_tag(row.get("pred_turn1", ""), require_only_reply=False)
        final_reply_str = final_reply if final_reply is not None else (row.get("pred_turn2") or row.get("pred_turn1") or "")

        blinded.append(
            {
                "eval_key": eval_key,
                "gold_id": row["id"],
                "speaker_id": row.get("speaker_id", "unknown"),
                "intent": row["intent"],
                "difficulty": row.get("difficulty", "unknown"),
                "ref_text": row.get("ref_text", ""),
                "asr_text": row.get("input_text", ""),
                "gold_tool_call": row["gold_tool_call"],
                "pred_turn1": row.get("pred_turn1", ""),
                "actual_tool_result": row.get("actual_tool_result"),
                "pred_turn2": row.get("pred_turn2", ""),
                "final_reply": final_reply_str,
            }
        )
        bd_core = row.get("breakdown_core") or {}
        key_map[eval_key] = {
            "arm_name": arm_name,
            "gold_id": row["id"],
            "intent": row["intent"],
            "difficulty": row.get("difficulty", "unknown"),
            "det_task_core": int(bool(bd_core.get("task_success", False))),
            "det_raw_factual_grounded": int(bool(bd_core.get("raw_factual_grounded", bd_core.get("grounded", False)))),
            "det_grounded_task": int(bool(bd_core.get("grounded", False))),
            "det_style_ok": int(bool(bd_core.get("voice_style_ok", False))),
        }
    return blinded, key_map


def format_judge_user_prompt(item: Dict[str, Any]) -> str:
    tr_str = json.dumps(item["actual_tool_result"], ensure_ascii=False) if item.get("actual_tool_result") is not None else "NONE"
    return (
        f"ref_text (true farmer Marwari query): {item['ref_text']}\n"
        f"asr_text (noisy Whisper transcript): {item['asr_text']}\n"
        f"gold_tool_call: {json.dumps(item['gold_tool_call'], ensure_ascii=False)}\n"
        f"agent_turn1: {item['pred_turn1']}\n"
        f"actual_tool_result: {tr_str}\n"
        f"agent_turn2: {item['pred_turn2'] or 'NONE'}\n"
        f"agent_final_reply: {item['final_reply']}\n"
        "Return ONLY the strict JSON object with no surrounding prose."
    )


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate_json_key:{k}")
        obj[k] = v
    return obj


def parse_judge_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Strict 4-axis judge JSON parser:
      - Strips optional single markdown ```json ... ``` fence, then requires ENTIRE text to be one JSON object
        (rejects surrounding prose — Codex Minor).
      - Rejects duplicate JSON keys via `object_pairs_hook`.
      - Requires non-empty `short_rationale`.
    """
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        m_fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", txt, re.DOTALL)
        if not m_fence:
            return None, "malformed_markdown_fence"
        txt = m_fence.group(1).strip()
    if not (txt.startswith("{") and txt.endswith("}")):
        return None, "non_json_surrounding_text"
    try:
        obj = json.loads(txt, object_pairs_hook=_no_duplicate_keys_hook)
    except (json.JSONDecodeError, ValueError) as e:
        return None, f"json_error:{e}"
    if not isinstance(obj, dict):
        return None, "json_not_object"

    out: Dict[str, Any] = {}
    for k in ("task_correct", "grounding_ok", "concise_voice_ready"):
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            return None, f"invalid_binary:{k}={v!r}"
        out[k] = v

    nat = obj.get("marwari_naturalness")
    if isinstance(nat, bool) or not isinstance(nat, int) or not (1 <= nat <= 5):
        return None, f"invalid_naturalness:{nat!r}"
    out["marwari_naturalness"] = nat

    cat = str(obj.get("error_category") or "").strip().lower()
    if cat not in VALID_ERROR_CATEGORIES:
        return None, f"invalid_error_category:{cat!r}"
    out["error_category"] = cat

    rat = str(obj.get("short_rationale") or "").strip()
    if len(rat) < 3:
        return None, "missing_short_rationale"
    out["short_rationale"] = rat[:240]
    return out, None


def export_human_calibration_sheet(
    blinded_items: Sequence[Dict[str, Any]],
    key_map: Dict[str, Dict[str, Any]],
    out_csv: Path,
    n_samples: int = 100,
    seed: int = 42,
) -> List[str]:
    """
    Export a completely blinded, 1-arm-per-distinct-Gold-ID human grading CSV (`n_samples=100`
    covers ALL 100 distinct Gold IDs with 25 per arm, stratified across intents — fixes Codex M10 / Claude M2!).
    """
    by_gold: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for item in blinded_items:
        arm = key_map[item["eval_key"]]["arm_name"]
        by_gold[item["gold_id"]][arm] = item

    # Group distinct Gold IDs by intent and assign arms round-robin across each intent for exact balance!
    gold_by_intent: Dict[str, List[str]] = defaultdict(list)
    for gid in sorted(by_gold.keys()):
        first_item = next(iter(by_gold[gid].values()))
        gold_by_intent[first_item["intent"]].append(gid)

    rng = random.Random(seed)
    all_arms = sorted({key_map[it["eval_key"]]["arm_name"] for it in blinded_items})
    picked: List[Dict[str, Any]] = []
    arm_cursor = 0

    for intent in sorted(gold_by_intent.keys()):
        gids = list(gold_by_intent[intent])
        rng.shuffle(gids)
        for gid in gids:
            avail = by_gold[gid]
            chosen_arm = None
            for offset in range(len(all_arms)):
                cand = all_arms[(arm_cursor + offset) % len(all_arms)]
                if cand in avail:
                    chosen_arm = cand
                    arm_cursor = (arm_cursor + offset + 1) % len(all_arms)
                    break
            if chosen_arm is not None:
                picked.append(avail[chosen_arm])

    rng.shuffle(picked)
    picked = picked[: min(n_samples, len(picked))]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "eval_key",
        "gold_id",
        "intent",
        "difficulty",
        "ref_text",
        "asr_text",
        "gold_tool_call",
        "pred_turn1",
        "actual_tool_result",
        "final_reply",
        "human_task_correct",
        "human_grounding_ok",
        "human_naturalness_1_5",
        "human_notes",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for it in picked:
            writer.writerow(
                {
                    "eval_key": it["eval_key"],
                    "gold_id": it["gold_id"],
                    "intent": it["intent"],
                    "difficulty": it["difficulty"],
                    "ref_text": it["ref_text"],
                    "asr_text": it["asr_text"],
                    "gold_tool_call": json.dumps(it["gold_tool_call"], ensure_ascii=False),
                    "pred_turn1": it["pred_turn1"],
                    "actual_tool_result": json.dumps(it["actual_tool_result"], ensure_ascii=False)
                    if it.get("actual_tool_result") is not None
                    else "",
                    "final_reply": it["final_reply"],
                    "human_task_correct": "",
                    "human_grounding_ok": "",
                    "human_naturalness_1_5": "",
                    "human_notes": "",
                }
            )
    return [it["eval_key"] for it in picked]


def aggregate_judge_results(
    judge_rows: Sequence[Dict[str, Any]],
    key_map: Dict[str, Dict[str, Any]],
    min_parse_ok_rate: float = 0.99,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Unblind judge verdicts, track per-arm parse failures & conservative `[lower, upper]` bounds,
    and compute Judge-vs-Deterministic cross-verifier kappa:
      - overall (Gold-ID clustered bootstrap)
      - excluding `zero_shot_base` (non-trivial arms only — Claude M2!)
      - per arm
    Comparing Judge `grounding_ok` strictly against `det_raw_factual_grounded` (Claude M1 / Codex M11)!
    """
    by_arm_ok: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_arm_fail: Dict[str, int] = defaultdict(int)

    all_ok_rows: List[Dict[str, Any]] = []
    parse_ok_count = 0

    for jr in judge_rows:
        ek = jr["eval_key"]
        meta = key_map.get(ek)
        if not meta:
            continue
        arm = meta["arm_name"]
        if jr.get("parse_ok") and isinstance(jr.get("verdict"), dict):
            parse_ok_count += 1
            rec = {**meta, **jr["verdict"], "eval_key": ek}
            by_arm_ok[arm].append(rec)
            all_ok_rows.append(rec)
        else:
            by_arm_fail[arm] += 1

    all_arms = sorted(set(by_arm_ok.keys()) | set(by_arm_fail.keys()))
    arm_summary: Dict[str, Any] = {}
    for arm_name in all_arms:
        rows = by_arm_ok[arm_name]
        n_ok = len(rows)
        n_fail = by_arm_fail[arm_name]
        n_tot = max(1, n_ok + n_fail)
        err_dist: Dict[str, int] = defaultdict(int)
        for r in rows:
            err_dist[r["error_category"]] += 1
        sum_tc = sum(r["task_correct"] for r in rows)
        sum_gr = sum(r["grounding_ok"] for r in rows)
        arm_summary[arm_name] = {
            "total_submitted": n_ok + n_fail,
            "parsed_ok": n_ok,
            "parse_failed": n_fail,
            "judge_task_correct_rate": round(sum_tc / float(max(1, n_ok)), 4) if n_ok else None,
            "judge_task_correct_bounds": [round(sum_tc / float(n_tot), 4), round((sum_tc + n_fail) / float(n_tot), 4)],
            "judge_grounding_ok_rate": round(sum_gr / float(max(1, n_ok)), 4) if n_ok else None,
            "judge_grounding_ok_bounds": [round(sum_gr / float(n_tot), 4), round((sum_gr + n_fail) / float(n_tot), 4)],
            "judge_concise_voice_rate": round(sum(r["concise_voice_ready"] for r in rows) / float(max(1, n_ok)), 4) if n_ok else None,
            "judge_mean_naturalness": round(float(np.mean([r["marwari_naturalness"] for r in rows])), 3) if n_ok else None,
            "error_categories": dict(sorted(err_dist.items())),
        }

    def _kappa_block(rows: Sequence[Dict[str, Any]], cluster: bool) -> Dict[str, Any]:
        cids = [r["gold_id"] for r in rows] if cluster else None
        return {
            "n": len(rows),
            "task_correct_vs_det_core": bootstrap_kappa_ci(
                [int(r["det_task_core"]) for r in rows],
                [int(r["task_correct"]) for r in rows],
                labels=[0, 1],
                cluster_ids=cids,
                seed=seed,
            ),
            "grounding_ok_vs_det_raw_factual": bootstrap_kappa_ci(
                [int(r["det_raw_factual_grounded"]) for r in rows],
                [int(r["grounding_ok"]) for r in rows],
                labels=[0, 1],
                cluster_ids=cids,
                seed=seed,
            ),
        }

    non_zs_rows = [r for r in all_ok_rows if r["arm_name"] != "zero_shot_base"]
    per_arm_kappa = {a: _kappa_block(by_arm_ok[a], cluster=False) for a in all_arms}

    h2h: Dict[str, Any] = {}
    for arm_a, arm_b in (("clean_sft", "noisy_sft"), ("noisy_sft", "noisy_sft_rl"), ("clean_sft", "noisy_sft_rl")):
        if arm_a not in by_arm_ok or arm_b not in by_arm_ok:
            continue
        ma = {r["gold_id"]: r for r in by_arm_ok[arm_a]}
        mb = {r["gold_id"]: r for r in by_arm_ok[arm_b]}
        common = sorted(set(ma.keys()) & set(mb.keys()))
        if common:
            h2h[f"{arm_b}_vs_{arm_a}"] = {
                "n_paired": len(common),
                "judge_task_correct": paired_bootstrap_ci(
                    [float(ma[i]["task_correct"]) for i in common],
                    [float(mb[i]["task_correct"]) for i in common],
                    seed=seed,
                ),
                "judge_naturalness": paired_bootstrap_ci(
                    [float(ma[i]["marwari_naturalness"]) for i in common],
                    [float(mb[i]["marwari_naturalness"]) for i in common],
                    seed=seed,
                ),
            }

    parse_ok_rate = round(parse_ok_count / float(max(1, len(judge_rows))), 4)
    return {
        "total_graded": len(judge_rows),
        "parse_ok_count": parse_ok_count,
        "parse_ok_rate": parse_ok_rate,
        "parse_completeness_passed": parse_ok_rate >= min_parse_ok_rate and len(judge_rows) > 0,
        "by_arm": arm_summary,
        "head_to_head": h2h,
        "cross_verifier_agreement": {
            "all_arms_clustered": _kappa_block(all_ok_rows, cluster=True),
            "tuned_arms_excl_zeroshot_clustered": _kappa_block(non_zs_rows, cluster=True),
            "by_arm": per_arm_kappa,
        },
    }


def calibrate_human_vs_judge(
    human_csv_path: Path,
    judge_jsonl_path: Path,
    key_map_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute exact Human-vs-72B-Judge Cohen's kappa validating each axis independently,
    rejecting duplicate `eval_key`s in CSV, and reporting both overall and excluding `zero_shot_base` (Codex M10 / Claude M2).
    """
    judge_map: Dict[str, Dict[str, Any]] = {}
    for row in load_jsonl(judge_jsonl_path):
        if row.get("parse_ok") and isinstance(row.get("verdict"), dict):
            judge_map[row["eval_key"]] = row["verdict"]

    key_map: Dict[str, Dict[str, Any]] = {}
    if key_map_path and key_map_path.exists():
        key_map = json.loads(key_map_path.read_text(encoding="utf-8"))

    seen_keys: Set[str] = set()
    task_pairs: List[Tuple[int, int, str, str]] = []
    grd_pairs: List[Tuple[int, int, str, str]] = []
    nat_pairs: List[Tuple[int, int, str, str]] = []
    skipped_unmatched = 0

    with open(human_csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ek = (row.get("eval_key") or "").strip()
            if not ek:
                continue
            if ek in seen_keys:
                raise ValueError(f"Duplicate eval_key in human calibration CSV: {ek}")
            seen_keys.add(ek)
            if ek not in judge_map:
                skipped_unmatched += 1
                continue
            jv = judge_map[ek]
            gid = (row.get("gold_id") or "").strip() or ek
            arm = key_map.get(ek, {}).get("arm_name", "unknown")

            ht = (row.get("human_task_correct") or "").strip()
            if ht in ("0", "1"):
                task_pairs.append((int(ht), int(jv["task_correct"]), gid, arm))

            hg = (row.get("human_grounding_ok") or "").strip()
            if hg in ("0", "1"):
                grd_pairs.append((int(hg), int(jv["grounding_ok"]), gid, arm))

            hn = (row.get("human_naturalness_1_5") or "").strip()
            if hn in ("1", "2", "3", "4", "5"):
                nat_pairs.append((int(hn), int(jv["marwari_naturalness"]), gid, arm))

    def _axis_summary(pairs: Sequence[Tuple[int, int, str, str]], labels: Sequence[int], weights: Optional[str]) -> Optional[Dict[str, Any]]:
        if not pairs:
            return None
        gids = [p[2] for p in pairs]
        use_cluster = len(set(gids)) < len(gids)
        return bootstrap_kappa_ci(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            labels=labels,
            weights=weights,
            cluster_ids=gids if use_cluster else None,
            seed=seed,
        )

    tuned_task = [p for p in task_pairs if p[3] != "zero_shot_base"]
    tuned_grd = [p for p in grd_pairs if p[3] != "zero_shot_base"]
    tuned_nat = [p for p in nat_pairs if p[3] != "zero_shot_base"]

    return {
        "distinct_gold_ids_task": len({p[2] for p in task_pairs}),
        "paired_task_count": len(task_pairs),
        "paired_grounding_count": len(grd_pairs),
        "paired_naturalness_count": len(nat_pairs),
        "skipped_unmatched_keys": skipped_unmatched,
        "task_correct_kappa": _axis_summary(task_pairs, [0, 1], None),
        "task_correct_kappa_excl_zeroshot": _axis_summary(tuned_task, [0, 1], None) if key_map else None,
        "grounding_ok_kappa": _axis_summary(grd_pairs, [0, 1], None),
        "grounding_ok_kappa_excl_zeroshot": _axis_summary(tuned_grd, [0, 1], None) if key_map else None,
        "naturalness_linear_kappa": _axis_summary(nat_pairs, [1, 2, 3, 4, 5], "linear"),
        "naturalness_quadratic_kappa": _axis_summary(nat_pairs, [1, 2, 3, 4, 5], "quadratic"),
        "naturalness_quadratic_kappa_excl_zeroshot": _axis_summary(tuned_nat, [1, 2, 3, 4, 5], "quadratic") if key_map else None,
    }


# ---- Deterministic Offline `vLLM` 72B Runner (MI300X 192 GB BF16) ----


class VLLM72BBackend:
    """Offline batched BF16 `vLLM` wrapper for `Qwen/Qwen2.5-72B-Instruct` on 1x MI300X."""

    def __init__(
        self,
        model_id: str = DEFAULT_JUDGE_MODEL,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.92,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.model_id = model_id
        self.max_model_len = max_model_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.policy = resolve_chat_template_policy(self.tokenizer)
        self.llm = LLM(
            model=model_id,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=False,
        )

    def _build_structured_sampling_params(self, max_new_tokens: int, json_schema: Optional[Dict[str, Any]]) -> Any:
        kwargs: Dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "max_tokens": int(max_new_tokens)}
        if json_schema is not None:
            try:
                from vllm.sampling_params import StructuredOutputsParams

                kwargs["structured_outputs"] = StructuredOutputsParams(json=json_schema)
            except Exception:
                try:
                    from vllm.sampling_params import GuidedDecodingParams

                    kwargs["guided_decoding"] = GuidedDecodingParams(json=json_schema)
                except Exception:
                    pass
        return self._SamplingParams(**kwargs)

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Dict[str, str]]],
        max_new_tokens: int = 256,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        prompts_ids = []
        for msgs in batch_messages:
            rendered = render_chat(self.tokenizer, msgs, add_generation_prompt=True, policy=self.policy)
            toks = self.tokenizer.encode(rendered, add_special_tokens=False)
            bos = getattr(self.tokenizer, "bos_token_id", None)
            if bos is not None and toks.count(bos) > 1:
                raise RuntimeError("Duplicate BOS detected in vLLM prompt_token_ids.")
            if len(toks) + int(max_new_tokens) > self.max_model_len:
                raise RuntimeError(
                    f"Rendered prompt ({len(toks)} toks) + max_new_tokens ({max_new_tokens}) exceeds max_model_len={self.max_model_len}!"
                )
            prompts_ids.append({"prompt_token_ids": toks})
        sp = self._build_structured_sampling_params(max_new_tokens, json_schema)
        outputs = self.llm.generate(prompts_ids, sp, use_tqdm=False)
        if len(outputs) != len(batch_messages):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(batch_messages)} prompts!")
        return [o.outputs[0].text.strip() for o in outputs]


def _load_whitelisted_arm_predictions(
    eval_dir: Path,
    allowed_arms: Sequence[str] = GEMMA_ARMS,
    require_all_arms: bool = True,
    require_exact_count: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load ONLY explicitly whitelisted Gemma arms and verify identical Gold-ID populations,
    reference transcripts, ASR inputs, and gold tool_calls across all arms (Codex M2/M3).
    """
    arm_preds: Dict[str, List[Dict[str, Any]]] = {}
    for arm in allowed_arms:
        p = eval_dir / f"gold_p1_predictions_{arm}.jsonl"
        if p.exists():
            arm_preds[arm] = load_jsonl(p)
        elif require_all_arms:
            raise FileNotFoundError(f"FATAL: Missing required Gemma arm predictions file: {p}")
    if not arm_preds:
        raise FileNotFoundError(f"No whitelisted arm predictions found under {eval_dir}")
    ref_arm = next(iter(arm_preds.keys()))
    if require_exact_count is not None and len(arm_preds[ref_arm]) != require_exact_count:
        raise ValueError(
            f"FATAL: Expected exactly {require_exact_count} Gold rows per arm, found {len(arm_preds[ref_arm])} in '{ref_arm}'."
        )
    ref_map = {r["id"]: r for r in arm_preds[ref_arm]}
    for arm in list(arm_preds.keys())[1:]:
        _assert_unique_and_aligned(arm_preds[ref_arm], arm_preds[arm], ref_arm, arm)
        for r in arm_preds[arm]:
            base_r = ref_map[r["id"]]
            for fld in ("ref_text", "input_text", "gold_tool_call"):
                if r.get(fld) != base_r.get(fld):
                    raise ValueError(
                        f"FATAL: Paired input mismatch on {r['id']}.{fld} between '{ref_arm}' and '{arm}'!"
                    )
    return arm_preds


def run_72b_reference_and_judge(
    eval_dir: Path,
    out_dir: Path,
    generate_fn: Callable[..., List[str]],
    gold_items_with_asr: Optional[Sequence[Dict[str, Any]]] = None,
    judge_model_id: str = DEFAULT_JUDGE_MODEL,
    allowed_arms: Sequence[str] = GEMMA_ARMS,
    require_all_arms: bool = True,
    min_parse_ok_rate: float = 0.99,
    seed: int = 42,
    human_sheet_n: int = 100,
) -> Dict[str, Any]:
    """
    Run BOTH:
      1. Cross-family `qwen72b_fewshot_ref` (full 6-intent schema + 6 Gold-disjoint examples, 1 per intent).
      2. Blinded cross-family 72B Judge strictly over whitelisted Gemma arms (with 1 retry on parse failures
         and fail-closed `min_parse_ok_rate=0.99` check).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_preds = _load_whitelisted_arm_predictions(eval_dir, allowed_arms=allowed_arms, require_all_arms=require_all_arms)

    # 1. Optional 72B Cross-Family Few-Shot Reference (explicit schema + 1 example per intent — Claude B3!)
    ref_72b_summary: Optional[Dict[str, Any]] = None
    if gold_items_with_asr:
        def _fewshot_gen(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = 192) -> List[str]:
            aug = []
            for msgs in batch_msgs:
                sys_m = {"role": "system", "content": msgs[0]["content"] + FEWSHOT_SCHEMA_ADDENDUM}
                aug.append([sys_m, *FEWSHOT_REF_MSGS, *msgs[1:]])
            return generate_fn(aug, max_new_tokens=max_new_tokens)

        ub_clean, tr_ub_c = evaluate_slm_arm_on_records(gold_items_with_asr, "clean_text", _fewshot_gen, batch_size=32)
        ub_p1, tr_ub_p1 = evaluate_slm_arm_on_records(gold_items_with_asr, "p1_asr", _fewshot_gen, batch_size=32)
        (out_dir / "gold_p1_predictions_qwen72b_fewshot_ref.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_ub_p1) + "\n", encoding="utf-8"
        )
        (out_dir / "gold_clean_predictions_qwen72b_fewshot_ref.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_ub_c) + "\n", encoding="utf-8"
        )
        ref_72b_summary = {"gold_clean": ub_clean, "gold_p1_asr": ub_p1}

    # 2. Blinded Cross-Family 72B Judge strictly over whitelisted Gemma arms
    blinded_items, key_map = build_blinded_judge_items(arm_preds, seed=seed, use_random_keys=True)
    judge_msgs = [
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": format_judge_user_prompt(item)},
        ]
        for item in blinded_items
    ]
    try:
        raw_verdicts = generate_fn(judge_msgs, max_new_tokens=256, json_schema=JUDGE_JSON_SCHEMA)
    except TypeError:
        raw_verdicts = generate_fn(judge_msgs, max_new_tokens=256)
    if len(raw_verdicts) != len(blinded_items):
        raise RuntimeError(f"Judge returned {len(raw_verdicts)} outputs for {len(blinded_items)} blinded items!")

    judge_rows: List[Dict[str, Any]] = []
    retry_indices: List[int] = []
    for idx, (item, raw_v) in enumerate(zip(blinded_items, raw_verdicts)):
        parsed, err = parse_judge_json(raw_v)
        if parsed is None or err is not None:
            retry_indices.append(idx)
        judge_rows.append(
            {
                "eval_key": item["eval_key"],
                "gold_id": item["gold_id"],
                "parse_ok": parsed is not None and err is None,
                "parse_error": err,
                "retried": False,
                "verdict": parsed,
                "raw_output": raw_v,
            }
        )

    # Retry malformed judge outputs ONCE with a strict repair instruction (Claude M3 / Codex M9)
    if retry_indices:
        retry_msgs = [
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT + "\nCRITICAL: Output ONLY valid minified JSON with all 6 required keys and zero prose."},
                {"role": "user", "content": format_judge_user_prompt(blinded_items[i])},
            ]
            for i in retry_indices
        ]
        try:
            retry_raws = generate_fn(retry_msgs, max_new_tokens=256, json_schema=JUDGE_JSON_SCHEMA)
        except TypeError:
            retry_raws = generate_fn(retry_msgs, max_new_tokens=256)
        for i, rv in zip(retry_indices, retry_raws):
            parsed, err = parse_judge_json(rv)
            judge_rows[i]["retried"] = True
            judge_rows[i]["raw_output"] = rv
            judge_rows[i]["parse_ok"] = parsed is not None and err is None
            judge_rows[i]["parse_error"] = err
            judge_rows[i]["verdict"] = parsed

    # Store unblinding key map in a separate subdirectory away from the human rater CSV!
    key_map_dir = out_dir / "private_key_map"
    key_map_dir.mkdir(parents=True, exist_ok=True)
    (key_map_dir / "judge_blind_key_map.json").write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "judge_verdicts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in judge_rows) + "\n", encoding="utf-8"
    )
    export_human_calibration_sheet(blinded_items, key_map, out_dir / "human_calibration_100.csv", n_samples=human_sheet_n, seed=seed)

    agg = aggregate_judge_results(judge_rows, key_map, min_parse_ok_rate=min_parse_ok_rate, seed=seed)
    report = {
        "judge_model": judge_model_id,
        "arms_judged": sorted(arm_preds.keys()),
        "qwen72b_fewshot_ref": ref_72b_summary,
        "judge_summary": agg,
    }
    (out_dir / "p4b_judge_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not agg["parse_completeness_passed"]:
        raise RuntimeError(
            f"FATAL: Judge parse_ok_rate={agg['parse_ok_rate']:.4f} < required {min_parse_ok_rate:.2f} "
            f"(parse_ok={agg['parse_ok_count']}/{agg['total_graded']}). Verdicts preserved for inspection."
        )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase P4b — Qwen-72B Few-Shot Reference, Blinded Judge & Cohen's Kappa.")
    p.add_argument("--mode", type=str, required=True, choices=["judge_vllm", "export_human", "calibrate"])
    p.add_argument("--eval-dir", type=str, default="")
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--skip-fewshot-ref", action="store_true")
    p.add_argument("--min-parse-ok-rate", type=float, default=0.99)
    p.add_argument("--human-sheet-n", type=int, default=100)
    p.add_argument("--human-csv", type=str, default="")
    p.add_argument("--judge-jsonl", type=str, default="")
    p.add_argument("--key-map-json", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "calibrate":
        if not args.human_csv or not args.judge_jsonl:
            raise ValueError("--human-csv and --judge-jsonl are required in calibrate mode.")
        res = calibrate_human_vs_judge(
            Path(args.human_csv),
            Path(args.judge_jsonl),
            key_map_path=Path(args.key_map_json) if args.key_map_json else None,
            seed=args.seed,
        )
        if args.output_dir:
            out_p = Path(args.output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "human_judge_kappa.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.output_dir or args.eval_dir)
    if args.mode == "export_human":
        arm_preds = _load_whitelisted_arm_predictions(eval_dir, allowed_arms=GEMMA_ARMS, require_all_arms=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        km_path = out_dir / "private_key_map" / "judge_blind_key_map.json"
        if km_path.exists():
            # Reuse persisted blind keys so existing judge verdicts remain calibrated (Codex M3!)
            key_map = json.loads(km_path.read_text(encoding="utf-8"))
            rev_map = {(v["arm_name"], v["gold_id"]): ek for ek, v in key_map.items()}
            blinded, _ = build_blinded_judge_items(arm_preds, seed=args.seed, use_random_keys=False)
            for item in blinded:
                # Match via arm_preds lookup to restore exact original eval_key
                for arm_n, rows in arm_preds.items():
                    if any(
                        r["id"] == item["gold_id"]
                        and r.get("pred_turn1", "") == item["pred_turn1"]
                        and r.get("pred_turn2", "") == item["pred_turn2"]
                        for r in rows
                    ):
                        if (arm_n, item["gold_id"]) in rev_map:
                            item["eval_key"] = rev_map[(arm_n, item["gold_id"])]
                            break
        else:
            blinded, key_map = build_blinded_judge_items(arm_preds, seed=args.seed, use_random_keys=True)
            km_path.parent.mkdir(parents=True, exist_ok=True)
            km_path.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
        keys = export_human_calibration_sheet(blinded, key_map, out_dir / "human_calibration_100.csv", n_samples=args.human_sheet_n, seed=args.seed)
        print(f"Exported {len(keys)} blinded distinct-Gold-ID human rows -> {out_dir / 'human_calibration_100.csv'}")
        return

    # Production `judge_vllm` on MI300X 192 GB HBM3
    t0 = time.perf_counter()
    arm_preds = _load_whitelisted_arm_predictions(
        eval_dir, allowed_arms=GEMMA_ARMS, require_all_arms=True, require_exact_count=100
    )
    gold_items_with_asr: Optional[List[Dict[str, Any]]] = None
    if not args.skip_fewshot_ref:
        first_rows = arm_preds[GEMMA_ARMS[0]]
        gold_items_with_asr = [
            {
                "id": r["id"],
                "speaker_id": r.get("speaker_id", "unknown"),
                "intent": r["intent"],
                "difficulty": r.get("difficulty", "unknown"),
                "clean_text": r["ref_text"],
                "p1_asr": r["input_text"],
                "tool_call": r["gold_tool_call"],
                "tool_result": execute_tool_call(r["gold_tool_call"]) if r["intent"] in ACTION_INTENTS else None,
            }
            for r in first_rows
        ]

    backend = VLLM72BBackend(
        model_id=args.judge_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    # 1-prompt generation smoke check before submitting 400-row batch (Codex M15!)
    smoke_out = backend.generate_batch(
        [[{"role": "system", "content": "Reply with valid JSON."}, {"role": "user", "content": 'Return {"ok": 1}'}]],
        max_new_tokens=32,
    )
    if not smoke_out or not smoke_out[0]:
        raise RuntimeError("FATAL: 72B vLLM 1-prompt generation smoke returned empty text!")
    print(f"[P4b] 72B vLLM smoke generation OK: {smoke_out[0][:80]}")

    report = run_72b_reference_and_judge(
        eval_dir=eval_dir,
        out_dir=out_dir,
        generate_fn=backend.generate_batch,
        gold_items_with_asr=gold_items_with_asr,
        judge_model_id=args.judge_model,
        allowed_arms=GEMMA_ARMS,
        require_all_arms=True,
        min_parse_ok_rate=args.min_parse_ok_rate,
        seed=args.seed,
        human_sheet_n=args.human_sheet_n,
    )
    report["elapsed_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    (out_dir / "p4b_judge_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    cv = report["judge_summary"]["cross_verifier_agreement"]["tuned_arms_excl_zeroshot_clustered"]
    print(
        f"[P4b] Done in {report['elapsed_minutes']}m | parse_ok={report['judge_summary']['parse_ok_rate']:.4f} | "
        f"tuned_excl_zs_task_kappa={cv['task_correct_vs_det_core']['kappa']} | "
        f"raw_grounding_kappa={cv['grounding_ok_vs_det_raw_factual']['kappa']}"
    )


if __name__ == "__main__":
    main()
