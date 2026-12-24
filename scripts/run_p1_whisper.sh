#!/usr/bin/env bash
# Phase P1: Full BF16 Whisper-large-v3-turbo Training on Official VAANI Splits (MI300X)
#
# Uses official HF `train` / `validation` / `test` splits (`--split-policy official --eval-test`),
# selects checkpoints on Marwari validation WER while logging Marwari vs Rajasthani, district,
# and seen-vs-unseen referenceImage breakdowns, exports validation real-ASR error pairs for P2,
# evaluates official test once on the best checkpoint, and pushes all artifacts to HF Hub.
#
# Usage:
#   export HF_TOKEN="hf_..."
#   bash scripts/run_p1_whisper.sh
#
# Optional overrides:
#   HUB_REPO="Ved-iitm/whisper-v3-turbo-marwari-vaani" EPOCHS=3 BATCH_SIZE=16 GRAD_ACCUM=2 bash scripts/run_p1_whisper.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HUB_REPO="${HUB_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/p1_whisper_full_bf16}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-1e-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/train.log"

echo "[P1] Verifying GPU + Hugging Face write auth before launching..."
python3 - <<'EOF'
import torch
from huggingface_hub import whoami
assert torch.cuda.is_available(), "FATAL: No ROCm/CUDA GPU detected!"
info = whoami()
print(f"  GPU : {torch.cuda.get_device_name(0)}")
print(f"  User: {info['name']}")
EOF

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
    --hub-repo "$HUB_REPO" \
    2>&1 | tee "$LOG_FILE"

echo "[P1] Uploading training log ($LOG_FILE) to HF Hub..."
python3 - "$HUB_REPO" "$LOG_FILE" <<'EOF'
import sys
from huggingface_hub import HfApi
repo_id, log_file = sys.argv[1], sys.argv[2]
HfApi().upload_file(
    path_or_fileobj=log_file,
    path_in_repo="artifacts/train.log",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Upload Phase P1 training log",
)
print(f"✓ Uploaded {log_file} -> https://huggingface.co/{repo_id}/blob/main/artifacts/train.log")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P1 COMPLETE & PUSHED OFF-INSTANCE!"
echo "  Verify in browser: https://huggingface.co/$HUB_REPO"
echo "  Check files: config/weights + artifacts/{eval_metrics.json, split_summary.json, heldout_val_asr_errors.jsonl, official_test_asr_errors.jsonl, train.log}"
echo ""
echo "  >>> DESTROY YOUR MI300X DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
