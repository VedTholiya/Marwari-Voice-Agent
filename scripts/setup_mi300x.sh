#!/usr/bin/env bash
# Phase P0 (Step 1) — AMD MI300X (192 GB HBM3, Ubuntu + ROCm) Environment Setup Guard
#
# Usage (after `git clone https://github.com/VedTholiya/Marwari-Voice-Agent.git`):
#   cd Marwari-Voice-Agent
#   export HF_TOKEN="hf_..."        # Write token for Ved-iitm
#   bash scripts/setup_mi300x.sh
#   bash scripts/run_p0_smoke.sh    # Mandatory GPU + HF write probe before Phase P1
#
# CRITICAL RULES:
#   1. Boot AMD's pre-built ROCm PyTorch / vLLM image. NEVER overwrite ROCm PyTorch with CUDA wheels!
#   2. MI300X bills at $1.99/hr. Destroy the droplet immediately after artifacts land on HF Hub.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SUDO=""
if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
fi

echo "========================================================================"
echo "  Marwari Voice Agent — AMD MI300X ROCm Environment Setup (Phase P0)"
echo "========================================================================"

echo ""
echo "[1/5] Checking ROCm HIP GPU, native BF16, and host RAM/disk..."
PRE_TORCH_META="$(python3 - <<'EOF'
import os, shutil, torch
hip_ver = getattr(torch.version, "hip", None)
print("PyTorch version :", torch.__version__, flush=True)
print("ROCm HIP version:", hip_ver, flush=True)
print("CUDA/HIP avail  :", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("FATAL: torch.cuda.is_available() is False. Wrong droplet image or ROCm driver issue!")
if not hip_ver and os.environ.get("ALLOW_NON_ROCM", "0") != "1":
    raise SystemExit("FATAL: torch.version.hip is None (not a ROCm build). Set ALLOW_NON_ROCM=1 only on NVIDIA.")
try:
    bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16_ok = bool(hip_ver) or torch.cuda.get_device_properties(0).major >= 8
if not bf16_ok:
    raise SystemExit("FATAL: GPU does not support native BF16.")
name = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info(0)
disk_free_gb = shutil.disk_usage(".").free / 1e9
print(f"GPU Device      : {name}")
print(f"VRAM            : {free_b / 1e9:.1f} GB free / {total_b / 1e9:.1f} GB total")
print(f"Native BF16     : {bf16_ok}")
print(f"Disk Free       : {disk_free_gb:.1f} GB")
EOF
)"
echo "$PRE_TORCH_META"
PRE_TORCH_VER="$(python3 -c 'import torch; print(torch.__version__)')"
PRE_HIP_VER="$(python3 -c 'import torch; print(getattr(torch.version, "hip", None))')"

echo ""
echo "[2/5] Checking system audio libs (libsndfile + ffmpeg)..."
NEED_SNDFILE=0
NEED_FFMPEG=0
python3 -c "import ctypes.util, sys; sys.exit(0 if ctypes.util.find_library('sndfile') else 1)" || NEED_SNDFILE=1
command -v ffmpeg >/dev/null 2>&1 || NEED_FFMPEG=1
if [[ "$NEED_SNDFILE" -eq 0 && "$NEED_FFMPEG" -eq 0 ]]; then
    echo "  ✓ libsndfile and ffmpeg present"
else
    echo "  Installing missing audio packages (libsndfile1, ffmpeg)..."
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq libsndfile1 ffmpeg
fi

echo ""
echo "[3/5] Installing project dependencies via python3 -m pip WITHOUT touching ROCm torch..."
CONSTRAINT_FILE="$(mktemp)"
trap 'rm -f "$CONSTRAINT_FILE"' EXIT
python3 -c "import torch; print(f'torch=={torch.__version__}')" > "$CONSTRAINT_FILE"
python3 -m pip install -q --no-build-isolation -c "$CONSTRAINT_FILE" -r requirements.txt || \
    python3 -m pip install -q -c "$CONSTRAINT_FILE" -r requirements.txt
rm -f "$CONSTRAINT_FILE"
trap - EXIT

python3 - "$PRE_TORCH_VER" "$PRE_HIP_VER" <<'EOF'
import sys, torch, transformers, datasets, peft, trl, accelerate, soundfile, librosa
from transformers import AutoModelForCausalLM, Gemma3Config

pre_torch, pre_hip = sys.argv[1], sys.argv[2]
if torch.__version__ != pre_torch or str(getattr(torch.version, "hip", None)) != pre_hip:
    raise SystemExit(
        f"FATAL: ROCm torch changed during pip install! "
        f"before=({pre_torch}, hip={pre_hip}) after=({torch.__version__}, hip={getattr(torch.version, 'hip', None)})"
    )
if not torch.cuda.is_available():
    raise SystemExit("FATAL: GPU disappeared after pip install!")
parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
if parts < (4, 56):
    raise SystemExit(f"FATAL: transformers=={transformers.__version__} < 4.56.0 (incompatible with Gemma-3 / dtype=)")
if Gemma3Config not in AutoModelForCausalLM._model_mapping:
    raise SystemExit("FATAL: Gemma3Config is not mapped in AutoModelForCausalLM.")

print(f"  ✓ torch={torch.__version__} (hip={getattr(torch.version, 'hip', None)}) unchanged")
print(f"  ✓ transformers={transformers.__version__} | datasets={datasets.__version__}")
print(f"  ✓ peft={peft.__version__} | trl={trl.__version__} | accelerate={accelerate.__version__}")
try:
    import vllm
    print(f"  ✓ vLLM={vllm.__version__} (ready for Phase P2 27B/72B teacher)")
except ImportError:
    print("  [!] vLLM not preinstalled in this Python env (not needed for P1 Whisper; use vLLM image for P2).")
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
echo "[5/5] Running isolated offline CPU unit test suite (pytest)..."
env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
    python3 -m pytest -q -p no:cacheprovider

echo ""
echo "========================================================================"
echo "  ✓ MI300X Environment Setup Complete (GPU smoke tests NOT run yet!)"
echo ""
echo "  REQUIRED NEXT STEP — Run the actual Phase P0 ROCm + HF write probe:"
echo "    bash scripts/run_p0_smoke.sh"
echo ""
echo "  Do NOT launch scripts/run_p1_whisper.sh until scripts/run_p0_smoke.sh"
echo "  verifies full_bf16 Whisper, Gemma-3-4B LoRA, and private HF Hub upload."
echo "========================================================================"
