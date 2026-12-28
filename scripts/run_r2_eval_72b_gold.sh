#!/usr/bin/env bash
# Round-2 Session 4b (MI300X vLLM 0.29.0): Pinned Repaired 6-Shot Qwen2.5-72B Gold-100 Evaluation (E4)
#
# Runs AFTER Session 4a (`scripts/run_r2_final_eval.sh EVAL_SPLIT=gold100`) publishes frozen
# `asr_transcripts_and_nbest.jsonl` and requires BOTH the passed Session-1 `qwen72b_synth_validation_receipt.json`
# AND the Dev `dev_selection_receipt.json` + Session-4a `R2_EVAL_DIR` to unconditionally merge E4 vs Dev-best 4B
# into `round2_final_combined_summary.json` with updated unified Holm-Bonferroni p-values!
#
# Usage inside tmux on MI300X vLLM droplet:
#   GOLD_ASR_JSONL=outputs/gold_asr.jsonl SYNTH_RECEIPT=outputs/qwen72b_synth_validation_receipt.json \
#   DEV_SELECTION_RECEIPT=outputs/dev_selection_receipt.json R2_EVAL_DIR=outputs/r2_gold100_eval \
#   bash scripts/run_r2_eval_72b_gold.sh

set -euo pipefail

[[ -d /opt/vllm-venv/bin ]] && export PATH="/opt/vllm-venv/bin:$PATH"
export GLOO_SOCKET_IFNAME="lo"
export NCCL_SOCKET_IFNAME="lo"
export VLLM_HOST_IP="127.0.0.1"
export MASTER_ADDR="127.0.0.1"
export HF_HUB_DISABLE_TELEMETRY=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
if [[ "$ALLOW_DIRTY" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
    echo "FATAL: Git working tree is dirty! Commit and push before launching MI300X (or set ALLOW_DIRTY=1 for local testing only)." >&2
    exit 1
fi
GIT_FULL_SHA="$(git rev-parse HEAD)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "/opt/vllm-venv/bin/python" ]]; then
        PYTHON_BIN="/opt/vllm-venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

GOLD_ASR_JSONL="${GOLD_ASR_JSONL:?Set GOLD_ASR_JSONL to frozen Gold-100 asr_transcripts_and_nbest.jsonl}"
SYNTH_RECEIPT="${SYNTH_RECEIPT:?Set SYNTH_RECEIPT to passed qwen72b_synth_validation_receipt.json}"
DEV_SELECTION_RECEIPT="${DEV_SELECTION_RECEIPT:?Set DEV_SELECTION_RECEIPT to Dev dev_selection_receipt.json}"
R2_EVAL_DIR="${R2_EVAL_DIR:?Set R2_EVAL_DIR to Session-4a Gold-100 eval directory containing round2_eval_summary.json}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct}"
JUDGE_REV="${JUDGE_REV:-495f39366efef23836d0cfae4fbe635880d2be31}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
RESULTS_REPO="${RESULTS_REPO:-Ved-iitm/marwari-voice-r2-results}"
RUN_ID="${RUN_ID:-r2_gold72b_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_FULL_SHA:0:7}}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"
SEED="${SEED:-42}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ ! -f "$GOLD_ASR_JSONL" ]]; then
    echo "FATAL: GOLD_ASR_JSONL not found: $GOLD_ASR_JSONL" >&2
    exit 1
fi
if [[ ! -f "$SYNTH_RECEIPT" ]]; then
    echo "FATAL: SYNTH_RECEIPT not found: $SYNTH_RECEIPT" >&2
    exit 1
fi
if [[ ! -f "$DEV_SELECTION_RECEIPT" ]]; then
    echo "FATAL: DEV_SELECTION_RECEIPT not found: $DEV_SELECTION_RECEIPT" >&2
    exit 1
fi
if [[ ! -f "$R2_EVAL_DIR/round2_eval_summary.json" ]]; then
    echo "FATAL: Missing Session-4a summary: $R2_EVAL_DIR/round2_eval_summary.json" >&2
    exit 1
fi
if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty." >&2
    exit 1
fi
mkdir -p "$OUT_ROOT/qwen72b_gold"

on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[R2-72B-GOLD][FAILURE] Exiting with code $rc. Logs preserved under $OUT_ROOT." >&2
        echo "  >>> DESTROY MI300X vLLM DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[R2-72B-GOLD] Stage 0/2: ROCm/vLLM/VRAM/disk/receipt/scorer-hash preflight (git=${GIT_FULL_SHA})..."
"$PYTHON_BIN" - "$RESULTS_REPO" "$JUDGE_MODEL" "$JUDGE_REV" "$SYNTH_RECEIPT" "$DEV_SELECTION_RECEIPT" "$R2_EVAL_DIR" "$OUT_ROOT" "$GIT_FULL_SHA" "$ALLOW_NON_ROCM" "$ALLOW_DIRTY" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import json, os, re, shutil, sys, torch, vllm
from pathlib import Path
from huggingface_hub import HfApi
from src.evals.run_r2_eval import validate_72b_synth_receipt, validate_dev_selection_receipt, verify_frozen_scorer_hashes

res_repo, j_model, j_rev, receipt_s, dev_sel_s, r2_dir_s, out_root_s, git_sha, allow_non_rocm_s, allow_dirty_s = sys.argv[1:11]
out_root = Path(out_root_s)
r2_dir = Path(r2_dir_s)
allow_non_rocm = allow_non_rocm_s == "1"
allow_dirty = allow_dirty_s == "1"

for lbl, sha in (("JUDGE_REV", j_rev), ("GIT_FULL_SHA", git_sha)):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"FATAL: {lbl} must be 40-char SHA, got {sha!r}")

scorer_hashes = verify_frozen_scorer_hashes()
receipt = validate_72b_synth_receipt(Path(receipt_s), min_records=500)
r2_summary = json.loads((r2_dir / "round2_eval_summary.json").read_text(encoding="utf-8"))
arm_specs_list = [
    {
        "name": k,
        "group": v["group"],
        "seed": v["seed"],
        "base_model": v["base_model"],
        "base_revision": v.get("base_revision"),
        "adapter": v.get("adapter"),
        "adapter_revision": v.get("adapter_revision"),
    }
    for k, v in (r2_summary.get("arms") or {}).items()
]
dev_sel = validate_dev_selection_receipt(Path(dev_sel_s), arm_specs_list, scorer_hashes)
comp_name = str(dev_sel["best_4b_arm_name"])
if not (r2_dir / f"p1_predictions_{comp_name}.jsonl").exists():
    raise SystemExit(f"FATAL: Missing Dev-selected 4B predictions in {r2_dir}: p1_predictions_{comp_name}.jsonl")

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected!")
if not getattr(torch.version, "hip", None) and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime.")
free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
hf_cache_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
hf_cache_root.mkdir(parents=True, exist_ok=True)
free_out_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
free_hf_gb = shutil.disk_usage(hf_cache_root).free / (1024 ** 3)
print(
    f"  Env: GPU={torch.cuda.get_device_name(0)} | vram={free_vram_gb:.1f} GiB | "
    f"disk(out)={free_out_gb:.1f} GiB | disk(hf)={free_hf_gb:.1f} GiB | vllm={vllm.__version__}"
)
if free_vram_gb < 170.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=170 GiB free VRAM for BF16 72B, got {free_vram_gb:.1f} GiB.")
if min(free_out_gb, free_hf_gb) < 180.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=180 GiB free disk on BOTH out_root and HF cache.")

api = HfApi()
api.create_repo(repo_id=res_repo, repo_type="dataset", private=True, exist_ok=True)
if not getattr(api.repo_info(repo_id=res_repo, repo_type="dataset"), "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{res_repo}' is PUBLIC!")

(out_root / "run_provenance.json").write_text(
    json.dumps(
        {
            "git_sha": git_sha,
            "allow_dirty": allow_dirty,
            "judge_model": j_model,
            "judge_rev": j_rev,
            "vllm_version": vllm.__version__,
            "scorer_hashes": scorer_hashes,
            "synth_receipt": receipt,
            "dev_selection_receipt": dev_sel,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
print(f"  ✓ Verified scorer hashes, 72B full-500 synth receipt, Dev comparator ({comp_name}), and private {res_repo}")
EOF

echo ""
echo "[R2-72B-GOLD] Stage 1/2: Evaluating pinned repaired 6-shot Qwen2.5-72B on frozen Gold-100 (max_model_len=${MAX_MODEL_LEN})..."
"$PYTHON_BIN" -u -m src.evals.judge_72b \
    --mode eval_72b_ref_only \
    --judge-model "$JUDGE_MODEL" \
    --model-revision "$JUDGE_REV" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gold-asr-jsonl "$GOLD_ASR_JSONL" \
    --synth-validation-receipt-json "$SYNTH_RECEIPT" \
    --output-dir "$OUT_ROOT/qwen72b_gold" \
    --seed "$SEED" \
    2>&1 | tee "$OUT_ROOT/qwen72b_gold.log"

echo "[R2-72B-GOLD] Merging E4 vs Dev-selected 4B into combined Round-2 summary + unified Holm-Bonferroni table..."
"$PYTHON_BIN" - "$R2_EVAL_DIR" "$OUT_ROOT/qwen72b_gold" "$SYNTH_RECEIPT" "$DEV_SELECTION_RECEIPT" "$OUT_ROOT/qwen72b_gold/round2_final_combined_summary.json" "$SEED" <<'EOF'
import sys
from pathlib import Path
from src.evals.run_r2_eval import merge_e4_72b_into_r2_summary

merge_e4_72b_into_r2_summary(
    r2_eval_dir=Path(sys.argv[1]),
    qwen72b_dir=Path(sys.argv[2]),
    qwen72b_synth_receipt_path=Path(sys.argv[3]),
    dev_selection_receipt_path=Path(sys.argv[4]),
    out_path=Path(sys.argv[5]),
    seed=int(sys.argv[6]),
)
print("  ✓ Merged E4 vs Dev-selected 4B into round2_final_combined_summary.json")
EOF

echo ""
echo "[R2-72B-GOLD] Stage 2/2: Atomic private HF upload & remote SHA-256 verification..."
"$PYTHON_BIN" - "$RESULTS_REPO" "$RUN_ID" "$OUT_ROOT/qwen72b_gold" "$OUT_ROOT/qwen72b_gold.log" "$OUT_ROOT/preflight.log" "$OUT_ROOT/run_provenance.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, run_id, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
extra_files = [Path(p) for p in sys.argv[4:7]]

api = HfApi()
if not getattr(api.repo_info(repo_id=repo_id, repo_type="dataset"), "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC!")

prefix = f"gold100_72b/{run_id}/"
ops, expected = [], {}
for fp in sorted(out_dir.rglob("*")):
    if fp.is_file():
        rp = f"{prefix}{fp.relative_to(out_dir).as_posix()}"
        ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(fp)))
        expected[rp] = hashlib.sha256(fp.read_bytes()).hexdigest()
for lp in extra_files:
    if lp.exists() and lp.stat().st_size > 0:
        rp = f"{prefix}logs/{lp.name}"
        ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp)))
        expected[rp] = hashlib.sha256(lp.read_bytes()).hexdigest()

ci = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"Publish verified Round-2 E4 repaired 72B Gold-100 eval ({run_id})")
oid = str(ci.oid)
for rp, exp in expected.items():
    dl = hf_hub_download(repo_id=repo_id, filename=rp, repo_type="dataset", revision=oid, force_download=True)
    if hashlib.sha256(Path(dl).read_bytes()).hexdigest() != exp:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {rp}@{oid}")
print(f"✓ Verified ALL {len(expected)} remote E4 72B Gold files@{oid} -> https://huggingface.co/datasets/{repo_id}:{prefix}")
print(f"R2_72B_GOLD_COMMIT_OID={oid}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ ROUND-2 E4 (REPAIRED 72B GOLD-100) COMPLETE & REMOTE SHA-256 VERIFIED ON HF!"
echo "  >>> VERIFY OFF-INSTANCE ON UBUNTU & DESTROY DROPLET TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
