#!/usr/bin/env bash
# Phase P1: Full BF16 Whisper-large-v3-turbo Training on Official VAANI Splits (MI300X)
#
# Uses official HF `train` / `validation` / `test` splits (`--split-policy official --eval-test`),
# selects checkpoints on Marwari validation WER while logging Marwari vs Rajasthani, district,
# and seen-vs-unseen referenceImage breakdowns, pushes improved checkpoints after EVERY epoch
# (`--push-every-epoch`), reloads the best checkpoint for one-shot official test evaluation,
# preserves/uploads `train.log` on both success and failure via EXIT trap, and verifies all
# remote Hugging Face files before declaring completion.
#
# Recommended usage (inside tmux so SSH disconnects cannot send SIGHUP):
#   tmux new -s p1
#   export HF_TOKEN="hf_..."
#   bash scripts/run_p1_whisper.sh
#
# Optional overrides:
#   HUB_REPO="Ved-iitm/whisper-v3-turbo-marwari-vaani" EPOCHS=3 BATCH_SIZE=16 GRAD_ACCUM=2 bash scripts/run_p1_whisper.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)}"
HUB_REPO="${HUB_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/p1_whisper_${RUN_ID}}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-1e-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P1][WARN] Not running inside tmux or screen. An SSH disconnect (SIGHUP) will kill this run."
fi

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/train.log"
FREEZE_FILE="$OUTPUT_DIR/pip_freeze.txt"

echo "[P1] Verifying ROCm HIP, native BF16, and private Hugging Face write access BEFORE training..."
python3 - "$HUB_REPO" <<'EOF'
import os, sys, torch
from huggingface_hub import whoami
from src.asr.train_whisper import verify_hub_write_access

hub_repo = sys.argv[1]
if not torch.cuda.is_available():
    raise SystemExit("FATAL: No ROCm/CUDA GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and os.environ.get("ALLOW_NON_ROCM", "0") != "1":
    raise SystemExit("FATAL: torch.version.hip is None (set ALLOW_NON_ROCM=1 only on NVIDIA).")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("FATAL: GPU does not support native BF16.")
info = whoami()
print(f"  GPU : {torch.cuda.get_device_name(0)} (hip={hip_ver})")
print(f"  User: {info['name']}")
verify_hub_write_access(hub_repo, private=True)
EOF

{
    echo "git_head=$(git rev-parse HEAD)"
    python3 - <<'EOF'
import torch
hip_ver = getattr(torch.version, "hip", None)
print(f"torch={torch.__version__} hip={hip_ver} gpu={torch.cuda.get_device_name(0)}")
EOF
    python3 -m pip freeze
} > "$FREEZE_FILE"

upload_diagnostics() {
    local exit_code="$1"
    local mode="${2:-best_effort}"
    local py_rc=0
    python3 - "$HUB_REPO" "$LOG_FILE" "$FREEZE_FILE" "$OUTPUT_DIR" "$exit_code" <<'EOF' || py_rc=$?
import sys
from pathlib import Path
from huggingface_hub import HfApi

repo_id, log_file, freeze_file, out_dir, exit_code = (
    sys.argv[1],
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    Path(sys.argv[4]),
    int(sys.argv[5]),
)
api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="model")
if getattr(info, "private", False) is not True:
    raise SystemExit(f"FATAL: Refusing diagnostic upload because {repo_id} is not private.")

candidates = [
    (log_file, "artifacts/train.log"),
    (freeze_file, "artifacts/pip_freeze.txt"),
]
if exit_code != 0:
    for fname in ("eval_metrics.json", "split_summary.json"):
        p = out_dir / fname
        if p.exists():
            candidates.append((p, f"artifacts/{fname}"))

for local_path, remote_path in candidates:
    if not local_path.exists():
        if exit_code == 0:
            raise SystemExit(f"FATAL: Missing diagnostic file on success path: {local_path}")
        continue
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {local_path.name} (exit_code={exit_code})",
    )
    print(f"✓ Uploaded {local_path} -> https://huggingface.co/{repo_id}/blob/main/{remote_path}")
EOF
    if [[ "$mode" == "strict" && "$py_rc" -ne 0 ]]; then
        return "$py_rc"
    fi
    return "$exit_code"
}

on_exit() {
    local rc=$?
    upload_diagnostics "$rc" best_effort
    exit "$rc"
}
trap on_exit EXIT

echo "[P1] Launching full BF16 Whisper training -> $OUTPUT_DIR (HF repo: $HUB_REPO)"
python3 -u -m src.asr.train_whisper \
    --mode full_bf16 \
    --source vaani \
    --split-policy official \
    --eval-test \
    --select-metric-language Marwari \
    --subsets Marwari Rajasthani \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --max-new-tokens 224 \
    --num-workers "$NUM_WORKERS" \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    --push-to-hub \
    --push-every-epoch \
    --hub-repo "$HUB_REPO" \
    2>&1 | tee "$LOG_FILE"

# Upload final log + freeze STRICTLY (fail loudly if upload fails), then clear exit trap
upload_diagnostics 0 strict
trap - EXIT

echo "[P1] Verifying complete remote artifact manifest on https://huggingface.co/$HUB_REPO ..."
python3 - "$HUB_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi

repo_id = sys.argv[1]
api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="model")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: {repo_id} is NOT private!")

remote = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
required = {
    "config.json",
    "artifacts/eval_metrics.json",
    "artifacts/split_summary.json",
    "artifacts/heldout_val_asr_errors.jsonl",
    "artifacts/official_test_asr_errors.jsonl",
    "artifacts/train.log",
    "artifacts/pip_freeze.txt",
}
missing = sorted(required - remote)
has_weights = any(f.endswith((".safetensors", ".bin")) for f in remote)
if missing or not has_weights:
    raise SystemExit(f"FATAL: Remote Hub verification failed! missing={missing}, has_weights={has_weights}")
print(f"✓ Remote Hub manifest verified ({len(remote)} files, private=True) at https://huggingface.co/{repo_id}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P1 COMPLETE & VERIFIED OFF-INSTANCE!"
echo "  Verify in browser: https://huggingface.co/$HUB_REPO"
echo "  Verified files: config/weights + artifacts/{eval_metrics.json, split_summary.json, heldout_val_asr_errors.jsonl, official_test_asr_errors.jsonl, train.log, pip_freeze.txt}"
echo ""
echo "  >>> DESTROY YOUR MI300X DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
