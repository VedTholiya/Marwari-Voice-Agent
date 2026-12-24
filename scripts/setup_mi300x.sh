#!/usr/bin/env bash
# Phase P0 — AMD MI300X (192 GB HBM3, Ubuntu + ROCm) Environment Setup & Pre-Flight Guard
#
# Usage (after `git clone https://github.com/VedTholiya/Marwari-Voice-Agent.git`):
#   cd Marwari-Voice-Agent
#   export HF_TOKEN="hf_..."        # Write token for Ved-iitm
#   bash scripts/setup_mi300x.sh
#
# CRITICAL RULES:
#   1. Boot AMD's pre-built ROCm PyTorch / vLLM image. NEVER overwrite ROCm PyTorch with CUDA wheels!
#   2. MI300X bills at $1.99/hr. Destroy the droplet immediately after artifacts land on HF Hub.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "========================================================================"
echo "  Marwari Voice Agent — AMD MI300X ROCm Pre-Flight Check (Phase P0)"
echo "========================================================================"

echo ""
echo "[1/5] Checking ROCm GPU & preinstalled PyTorch (MUST be HIP/ROCm)..."
python3 - <<'EOF'
import torch
print("PyTorch version :", torch.__version__)
print("ROCm HIP version:", getattr(torch.version, "hip", None))
print("CUDA/HIP avail  :", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("FATAL: torch.cuda.is_available() is False. Wrong droplet image or ROCm driver issue!")
name = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info(0)
print(f"GPU Device      : {name}")
print(f"VRAM            : {free_b / 1e9:.1f} GB free / {total_b / 1e9:.1f} GB total")
print(f"BF16 supported  : {torch.cuda.is_bf16_supported()}")
EOF

echo ""
echo "[2/5] Checking system audio libs (libsndfile / ffmpeg)..."
if ldconfig -p | grep -qi libsndfile; then
    echo "  ✓ libsndfile present"
else
    echo "  Installing libsndfile1 + ffmpeg..."
    sudo apt-get update -qq && sudo apt-get install -y -qq libsndfile1 ffmpeg
fi

echo ""
echo "[3/5] Installing lightweight project dependencies WITHOUT touching ROCm torch..."
# Pin currently installed torch version in a temp constraints file so pip cannot replace ROCm torch.
CONSTRAINT_FILE="$(mktemp)"
python3 -c "import torch; print(f'torch=={torch.__version__}')" > "$CONSTRAINT_FILE"
pip install -q --no-build-isolation -c "$CONSTRAINT_FILE" -r requirements.txt || \
    pip install -q -c "$CONSTRAINT_FILE" -r requirements.txt
rm -f "$CONSTRAINT_FILE"

# Re-verify ROCm PyTorch survived untouched and check vLLM availability
python3 - <<'EOF'
import torch, transformers, datasets, peft, trl, accelerate, soundfile, librosa
assert torch.cuda.is_available(), "FATAL: GPU disappeared after pip install!"
print(f"  ✓ torch={torch.__version__} | transformers={transformers.__version__} | datasets={datasets.__version__}")
print(f"  ✓ peft={peft.__version__} | trl={trl.__version__} | accelerate={accelerate.__version__}")
try:
    import vllm
    print(f"  ✓ vLLM={vllm.__version__} (ready for Phase P2 27B/72B teacher!)")
except ImportError:
    print("  [!] vLLM not preinstalled in this Python env (not needed for P1 Whisper; install/use vLLM image for P2).")
EOF

echo ""
echo "[4/5] Verifying Hugging Face authentication..."
if [[ -n "${HF_TOKEN:-}" ]]; then
    python3 -c "import os; from huggingface_hub import login, whoami; login(token=os.environ['HF_TOKEN'], add_to_git_credential=False); print('  ✓ Logged in as:', whoami()['name'])"
else
    python3 -c "from huggingface_hub import whoami; print('  ✓ Logged in as:', whoami()['name'])" || {
        echo "  [!] Not logged into Hugging Face. Run: export HF_TOKEN='hf_...' or 'hf auth login'"
        exit 1
    }
fi

echo ""
echo "[5/5] Running offline unit test suite (pytest)..."
pytest

echo ""
echo "========================================================================"
echo "  ✓ MI300X Pre-Flight PASSED! Next commands:"
echo ""
echo "  Phase P0 ROCm smoke tests (run BOTH before Phase P1):"
echo "    python3 -m src.asr.train_whisper --mode dryrun --split-policy official --max-clips-per-lang 40 --max-steps 5 --eval-batch-size 8 --output-dir /tmp/p0_whisper_smoke"
echo "    python3 -m src.slm.sft_gemma --mode dryrun --max-steps 5 --output-dir /tmp/p0_gemma_smoke"
echo ""
echo "  Phase P1 Full BF16 Whisper training (official VAANI splits -> HF Hub):"
echo "    bash scripts/run_p1_whisper.sh"
echo ""
echo "  REMINDER: MI300X costs \$1.99/hr. Destroy the droplet IMMEDIATELY after"
echo "  confirming artifacts are uploaded to https://huggingface.co/Ved-iitm"
echo "========================================================================"
