#!/usr/bin/env bash
# Phase P0 (Step 2) — Mandatory AMD MI300X Device Probe & HF Write Verification
#
# Actually EXECUTES (not just prints) the real P1/P3a code paths on ROCm:
#   1. Non-streaming full_bf16 Whisper-large-v3-turbo (5 steps, --eval-test, reloaded checkpoint,
#      and real private Hugging Face Hub upload + remote file verification -> warms VAANI Parquet cache).
#   2. BF16 Gemma-3-4B-IT LoRA SFT (5 real optimizer updates, language_model-only LoRA excluding vision_tower).
#
# Usage:
#   export HF_TOKEN="hf_..."
#   bash scripts/run_p0_smoke.sh
#
# Optional overrides:
#   P0_HUB_REPO="Ved-iitm/p0-smoke-whisper" P0_OUT_ROOT="/tmp/p0_smoke" bash scripts/run_p0_smoke.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

P0_HUB_REPO="${P0_HUB_REPO:-Ved-iitm/p0-smoke-whisper}"
P0_PARENT_DIR="${P0_PARENT_DIR:-/tmp}"
mkdir -p "$P0_PARENT_DIR"
P0_OUT_ROOT="$(mktemp -d "${P0_PARENT_DIR%/}/p0_smoke_XXXXXX")"
WHISPER_DIR="$P0_OUT_ROOT/whisper_full_bf16"
GEMMA_DIR="$P0_OUT_ROOT/gemma_sft"

echo "========================================================================"
echo "  Phase P0: Live MI300X ROCm + VAANI Parquet + HF Write Probe"
echo "  Scratch private Hub repo : $P0_HUB_REPO"
echo "  Output directory         : $P0_OUT_ROOT"
echo "========================================================================"

echo ""
echo "[1/4] Verifying ROCm HIP + native BF16 + HF write access to $P0_HUB_REPO..."
python3 - "$P0_HUB_REPO" <<'EOF'
import os, sys, torch
from src.asr.train_whisper import verify_hub_write_access

hub_repo = sys.argv[1]
if not torch.cuda.is_available():
    raise SystemExit("FATAL: torch.cuda.is_available() is False.")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and os.environ.get("ALLOW_NON_ROCM", "0") != "1":
    raise SystemExit("FATAL: torch.version.hip is None.")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("FATAL: Native BF16 not supported.")
verify_hub_write_access(hub_repo, private=True)
EOF

{
    echo "git_head=$(git rev-parse HEAD)"
    python3 - <<'EOF'
import torch, transformers, datasets, peft
hip_ver = getattr(torch.version, "hip", None)
print(
    f"torch={torch.__version__} hip={hip_ver} gpu={torch.cuda.get_device_name(0)} "
    f"transformers={transformers.__version__} datasets={datasets.__version__} peft={peft.__version__}"
)
EOF
    python3 -m pip freeze
} > "$P0_OUT_ROOT/p0_env_manifest.txt"

echo ""
echo "[2/4] Running P1-parity Whisper full_bf16 non-streaming smoke (5 steps + --eval-test + HF upload)..."
python3 -u -m src.asr.train_whisper \
    --mode full_bf16 \
    --source vaani \
    --split-policy official \
    --eval-test \
    --subsets Marwari Rajasthani \
    --max-clips-per-lang 40 \
    --max-steps 5 \
    --batch-size 16 \
    --eval-batch-size 8 \
    --max-eval-batches 2 \
    --grad-accum 1 \
    --num-workers 4 \
    --device cuda \
    --output-dir "$WHISPER_DIR" \
    --push-to-hub \
    --hub-repo "$P0_HUB_REPO" \
    2>&1 | tee "$P0_OUT_ROOT/whisper_p0.log"

echo ""
echo "[3/4] Running Gemma-3-4B-IT BF16 LoRA smoke (5 real optimizer updates, language_model-only LoRA)..."
python3 -u -m src.slm.sft_gemma \
    --mode dryrun \
    --dtype bf16 \
    --device cuda \
    --max-steps 5 \
    --output-dir "$GEMMA_DIR" \
    2>&1 | tee "$P0_OUT_ROOT/gemma_p0.log"

echo ""
echo "[4/4] Verifying P0 metrics, step counts, finite values, and remote HF artifacts..."
python3 - "$WHISPER_DIR/eval_metrics.json" "$GEMMA_DIR/sft_metrics.json" "$P0_HUB_REPO" <<'EOF'
import json, math, sys
from pathlib import Path
from huggingface_hub import HfApi

w_path, g_path, hub_repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
w = json.loads(w_path.read_text(encoding="utf-8"))
g = json.loads(g_path.read_text(encoding="utf-8"))

if w.get("global_opt_steps") != 5:
    raise SystemExit(f"FATAL: Whisper P0 ran {w.get('global_opt_steps')} steps (expected 5)")
if w.get("actual_autocast_dtype") != "torch.bfloat16":
    raise SystemExit(f"FATAL: Whisper P0 did not run BF16 autocast (got {w.get('actual_autocast_dtype')})")
if not math.isfinite(w.get("best_val_wer", float("nan"))):
    raise SystemExit("FATAL: Whisper P0 best_val_wer is not finite")
if w.get("official_test") is None:
    raise SystemExit("FATAL: Whisper P0 official_test was skipped")
if g.get("global_opt_steps") != 5:
    raise SystemExit(f"FATAL: Gemma P0 ran {g.get('global_opt_steps')} steps (expected 5)")
if g.get("actual_base_dtype") != "torch.bfloat16" or g.get("actual_autocast_dtype") != "torch.bfloat16":
    raise SystemExit(
        f"FATAL: Gemma P0 did not run native BF16 "
        f"(base={g.get('actual_base_dtype')}, autocast={g.get('actual_autocast_dtype')})"
    )
if not math.isfinite(g.get("best_val_ce", float("nan"))):
    raise SystemExit("FATAL: Gemma P0 best_val_ce is not finite")

remote = set(HfApi().list_repo_files(repo_id=hub_repo, repo_type="model"))
required = {
    "config.json",
    "artifacts/eval_metrics.json",
    "artifacts/split_summary.json",
    "artifacts/heldout_val_asr_errors.jsonl",
    "artifacts/official_test_asr_errors.jsonl",
}
missing = sorted(required - remote)
has_weights = any(f.endswith((".safetensors", ".bin")) for f in remote)
if missing or not has_weights:
    raise SystemExit(f"FATAL: Missing expected remote files in {hub_repo}: missing={missing}, has_weights={has_weights}")

print(f"  ✓ Whisper P0: steps={w['global_opt_steps']}, best_val_wer={w['best_val_wer']}, test_wer={w['official_test']['wer']}")
print(f"  ✓ Gemma P0  : steps={g['global_opt_steps']}, baseline_ce={g['baseline_val_ce']}, best_val_ce={g['best_val_ce']}")
print(f"  ✓ Remote HF : all required artifacts verified in https://huggingface.co/{hub_repo}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P0 DEVICE PROBE VERIFIED — READY FOR PHASE P1!"
echo "  Run Phase P1 inside tmux: tmux new -s p1 'bash scripts/run_p1_whisper.sh'"
echo "  Or destroy your MI300X droplet now if stopping after Phase P0."
echo "========================================================================"
