#!/usr/bin/env bash
# Phase P2: Synthetic Paired Clean + Noisy-ASR Farmer Dataset via vLLM on MI300X
#
# Boot AMD's pre-built ROCm vLLM image (1x MI300X, 192 GB HBM3), clone main, transfer HF token,
# then run this script inside tmux:
#   tmux new -s p2 'bash scripts/run_p2_synth.sh'
#
# Optional overrides:
#   TEACHER_MODEL="Qwen/Qwen2.5-72B-Instruct" MAX_TOKENS=640 bash scripts/run_p2_synth.sh
#   RESUME=1 OUTPUT_DIR="outputs/p2_synth_..." bash scripts/run_p2_synth.sh

set -euo pipefail

# AMD vLLM native droplets expose /opt/vllm-venv/bin and may have hostname "0" (from 0.29.0-...),
# which resolves to 0.0.0.0 and breaks PyTorch Gloo unless loopback interface/IP are pinned.
[[ -d /opt/vllm-venv/bin ]] && export PATH="/opt/vllm-venv/bin:$PATH"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export HF_HUB_DISABLE_TELEMETRY=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)}"
TEACHER_MODEL="${TEACHER_MODEL:-google/gemma-3-27b-it}"
HUB_REPO="${HUB_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/p2_synth_${RUN_ID}}"
N_TRAIN="${N_TRAIN:-4500}"
N_VAL="${N_VAL:-500}"
N_SYNTH_TEST="${N_SYNTH_TEST:-500}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MAX_ROUNDS="${MAX_ROUNDS:-6}"
SEED="${SEED:-42}"
RESUME="${RESUME:-0}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P2][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi

# Reject reusing a non-empty output directory unless RESUME=1 is explicitly requested
if [[ -d "$OUTPUT_DIR" && -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" && "$RESUME" != "1" ]]; then
    echo "FATAL: OUTPUT_DIR '$OUTPUT_DIR' already exists and is non-empty. Pass RESUME=1 or a fresh OUTPUT_DIR." >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR"
PREFLIGHT_LOG="$OUTPUT_DIR/preflight.log"
SMOKE_LOG="$OUTPUT_DIR/p2_smoke.log"
LOG_FILE="$OUTPUT_DIR/synth.log"
SMOKE_DIR=""
HF_VERIFIED=0

on_exit() {
    local rc=$?
    if [[ -n "$SMOKE_DIR" && -d "$SMOKE_DIR" ]]; then
        if [[ "$rc" -ne 0 && -f "$SMOKE_DIR/incomplete_report.json" ]]; then
            cp -f "$SMOKE_DIR/incomplete_report.json" "$OUTPUT_DIR/smoke_incomplete_report.json" || true
        fi
        rm -rf "$SMOKE_DIR" || true
    fi
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[P2][FAILURE] Exiting with code $rc. Attempting best-effort failure log recovery..." >&2
        if [[ "$HF_VERIFIED" -eq 1 ]]; then
            python3 - "$HUB_REPO" "$RUN_ID" "$PREFLIGHT_LOG" "$SMOKE_LOG" "$LOG_FILE" "$OUTPUT_DIR/incomplete_report.json" "$OUTPUT_DIR/smoke_incomplete_report.json" <<'PYEOF' || true
import sys
from pathlib import Path
from huggingface_hub import HfApi

repo_id, run_id = sys.argv[1], sys.argv[2]
api = HfApi()
for raw in sys.argv[3:]:
    p = Path(raw)
    if p.exists() and p.stat().st_size > 0:
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"failed_runs/{run_id}/{p.name}",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload Phase P2 failure diagnostic {p.name} ({run_id})",
        )
        print(f"  ✓ Uploaded failure diagnostic -> {repo_id}:failed_runs/{run_id}/{p.name}", file=sys.stderr)
PYEOF
        fi
        echo "  >>> CHECK LOGS & DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[P2] Verifying ROCm HIP GPU, BF16 kernel, vLLM, and private HF write access ($HUB_REPO)..."
python3 - "$HUB_REPO" "$ALLOW_NON_ROCM" <<'EOF' 2>&1 | tee "$PREFLIGHT_LOG"
import sys, torch, vllm
from huggingface_hub import whoami
from src.data.synth_farmer import verify_dataset_hub_write_access
from src.slm.sft_gemma import native_bf16_supported

hub_repo = sys.argv[1]
allow_non_rocm = sys.argv[2] == "1"
if not torch.cuda.is_available():
    raise SystemExit("FATAL: No ROCm/CUDA GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime (`torch.version.hip` is None). Set ALLOW_NON_ROCM=1 to override.")
if not native_bf16_supported():
    raise SystemExit("FATAL: Hardware-native BF16 not supported on this GPU.")
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
if vram_gb < 80.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Expected MI300X-class GPU (>=80 GB VRAM), found {vram_gb:.1f} GB.")
# Small native BF16 matmul sanity check
a = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
b = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
c = a @ b
if not torch.isfinite(c).all():
    raise SystemExit("FATAL: Native BF16 matmul produced non-finite values.")
print(f"  GPU  : {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM, hip={hip_ver})")
print(f"  vLLM : {vllm.__version__}")
print(f"  User : {whoami()['name']}")
verify_dataset_hub_write_access(hub_repo, private=True)
print(f"  ✓ Verified private HF dataset write access -> https://huggingface.co/datasets/{hub_repo}")
EOF
HF_VERIFIED=1

if [[ "$SKIP_SMOKE" != "1" ]]; then
echo ""
echo "[P2] Step 1/2: Running exact 24-example vLLM smoke check ($TEACHER_MODEL)..."
SMOKE_DIR="$(mktemp -d /tmp/p2_smoke_XXXXXX)"
python3 -u -m src.data.synth_farmer \
    --backend vllm \
    --model-id "$TEACHER_MODEL" \
    --n-train 12 \
    --n-val 6 \
    --n-synth-test 6 \
    --batch-size 24 \
    --max-tokens "$MAX_TOKENS" \
    --max-rounds 3 \
    --seed "$SEED" \
    --output-dir "$SMOKE_DIR" \
    2>&1 | tee "$SMOKE_LOG"

python3 - "$SMOKE_DIR" <<'EOF' | tee -a "$SMOKE_LOG"
import json, sys
from pathlib import Path

smoke_dir = Path(sys.argv[1])
rep = json.loads((smoke_dir / "generation_report.json").read_text(encoding="utf-8"))
expected = {"train": 12, "val": 6, "synth_test": 6}
if not rep.get("complete") or rep.get("counts") != expected or rep["acceptance_rate"] < 0.35:
    raise SystemExit(f"FATAL: P2 smoke check failed strict gate: {rep}")
print(
    f"  ✓ P2 smoke passed: counts={rep['counts']}, rate={rep['acceptance_rate']}, "
    f"mean_cer={rep['mean_noisy_vs_clean_cer']}, noise_sources={rep['noise_source_counts']}"
)
print("  --- Sample smoke outputs (manual inspection) ---")
train_rows = [json.loads(l) for l in (smoke_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
for r in train_rows[:3]:
    print(f"    [{r['intent']}] clean={r['clean_text']}")
    print(f"             noisy={r['noisy_asr']} (cer={r['noisy_vs_clean_cer']})")
    print(f"             call ={r['tool_call_text']}")
    print(f"             reply={r['reply_text']}")
EOF
rm -rf "$SMOKE_DIR"
SMOKE_DIR=""
else
echo ""
echo "[P2] Step 1/2: SKIP_SMOKE=1 set (live 24-row smoke already verified); proceeding directly to full generation."
fi

echo ""
echo "[P2] Step 2/2: Generating full Phase P2 dataset (train=$N_TRAIN, val=$N_VAL, synth_test=$N_SYNTH_TEST)..."
RESUME_FLAG=()
if [[ "$RESUME" == "1" ]]; then
    RESUME_FLAG+=(--resume)
fi
python3 -u -m src.data.synth_farmer \
    --backend vllm \
    --model-id "$TEACHER_MODEL" \
    --n-train "$N_TRAIN" \
    --n-val "$N_VAL" \
    --n-synth-test "$N_SYNTH_TEST" \
    --batch-size "$BATCH_SIZE" \
    --max-tokens "$MAX_TOKENS" \
    --max-rounds "$MAX_ROUNDS" \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    --push-to-hub \
    --hub-repo "$HUB_REPO" \
    "${RESUME_FLAG[@]}" \
    2>&1 | tee "$LOG_FILE"

echo "[P2] Uploading logs and verifying ALL remote split SHA-256 hashes on HF Hub..."
python3 - "$HUB_REPO" "$OUTPUT_DIR" "$N_TRAIN" "$N_VAL" "$N_SYNTH_TEST" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, out_dir = sys.argv[1], Path(sys.argv[2])
exp_counts = {"train": int(sys.argv[3]), "val": int(sys.argv[4]), "synth_test": int(sys.argv[5])}
api = HfApi()

receipt = json.loads((out_dir / "hub_publish_receipt.json").read_text(encoding="utf-8"))
data_commit = str(receipt.get("hub_commit_oid") or "") or None

ops = []
for log_name in ("synth.log", "p2_smoke.log", "preflight.log"):
    lp = out_dir / log_name
    if lp.exists():
        ops.append(CommitOperationAdd(path_in_repo=log_name, path_or_fileobj=str(lp)))
if ops:
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message="Upload Phase P2 logs",
    )

head_rev = api.repo_info(repo_id=repo_id, repo_type="dataset").sha
remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=head_rev))
required = {"train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json", "artifact_manifest.json", "synth.log"}
missing = sorted(required - remote_files)
if missing:
    raise SystemExit(f"FATAL: Missing remote dataset files in {repo_id}@{head_rev}: {missing}")

verify_rev = data_commit or head_rev
local_manifest = json.loads((out_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
remote_manifest_path = hf_hub_download(repo_id=repo_id, filename="artifact_manifest.json", repo_type="dataset", revision=verify_rev)
remote_manifest = json.loads(Path(remote_manifest_path).read_text(encoding="utf-8"))
if remote_manifest != local_manifest:
    raise SystemExit("FATAL: Remote artifact_manifest.json does not match current run's local manifest!")

# Independently verify remote SHA-256 of ALL 4 dataset artifacts (including synth_test.jsonl!)
for fname in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json"):
    dl = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", revision=verify_rev)
    got_sha = hashlib.sha256(Path(dl).read_bytes()).hexdigest()
    exp_sha = local_manifest["files"][fname]["sha256"]
    if got_sha != exp_sha:
        raise SystemExit(f"FATAL: Remote {fname}@{verify_rev} SHA-256 mismatch ({got_sha} != {exp_sha})!")
    if fname == "generation_report.json":
        rep = json.loads(Path(dl).read_text(encoding="utf-8"))
        if not rep.get("complete") or rep.get("counts") != exp_counts:
            raise SystemExit(f"FATAL: Remote report counts mismatch: got {rep.get('counts')}, expected {exp_counts}")

print(f"✓ Verified ALL 4 remote split/report SHA-256 hashes at commit {verify_rev[:12]} -> https://huggingface.co/datasets/{repo_id}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P2 COMPLETE & VERIFIED OFF-INSTANCE!"
echo "  Dataset: https://huggingface.co/datasets/$HUB_REPO"
echo "  >>> DESTROY YOUR MI300X DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
