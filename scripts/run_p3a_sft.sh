#!/usr/bin/env bash
# Phase P3a: Controlled Clean-SFT vs Noisy-ASR-SFT Ablations on Gemma-3-4B-IT (MI300X BF16 LoRA)
#
# 1. Downloads an immutable pinned revision of the Phase P2 dataset & validates its SHA-256 manifest.
# 2. Runs a 1-step real Gemma-3-4B-IT BF16 LoRA forward/backward/reload smoke gate on the droplet.
# 3. Trains Ablation #1 (`clean_text`) and Ablation #2 (`noisy_asr`) locally with identical
#    hyperparameters, paired eligibility filtering, matched checkpoint selection (`final` by default),
#    and dual-view (`clean_text` + `noisy_asr`) validation evaluation.
# 4. Asserts strict paired parity across BOTH arms BEFORE pushing either adapter to HF Hub, then
#    pushes both private adapters + metrics + logs and verifies remote adapter & metrics SHA-256.
#
# Usage (inside tmux on MI300X PyTorch droplet):
#   tmux new -s p3a 'bash scripts/run_p3a_sft.sh'

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)}"
DATA_REPO="${DATA_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
DATA_REVISION="${DATA_REVISION:-}"
CLEAN_HUB_REPO="${CLEAN_HUB_REPO:-Ved-iitm/gemma-3-4b-marwari-clean-sft}"
NOISY_HUB_REPO="${NOISY_HUB_REPO:-Ved-iitm/gemma-3-4b-marwari-noisy-sft}"
DATA_DIR="${DATA_DIR:-outputs/p2_data_${RUN_ID}}"
CLEAN_OUT="${CLEAN_OUT:-outputs/p3a_clean_sft_${RUN_ID}}"
NOISY_OUT="${NOISY_OUT:-outputs/p3a_noisy_sft_${RUN_ID}}"
CHECKPOINT_SELECT="${CHECKPOINT_SELECT:-final}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-2e-4}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
SEED="${SEED:-42}"
ALLOW_REUSE="${ALLOW_REUSE:-0}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P3a][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi

# Reject colliding output paths, colliding HF repos, or dirty pre-existing output directories
python3 - "$DATA_DIR" "$CLEAN_OUT" "$NOISY_OUT" "$CLEAN_HUB_REPO" "$NOISY_HUB_REPO" "$ALLOW_REUSE" <<'EOF'
import sys
from pathlib import Path

data_d, clean_d, noisy_d = (Path(p).resolve() for p in sys.argv[1:4])
clean_repo, noisy_repo = sys.argv[4].strip(), sys.argv[5].strip()
allow_reuse = sys.argv[6] == "1"

if len({data_d, clean_d, noisy_d}) != 3:
    raise SystemExit(f"FATAL: DATA_DIR, CLEAN_OUT, and NOISY_OUT must resolve to distinct paths: {data_d}, {clean_d}, {noisy_d}")
if clean_repo == noisy_repo:
    raise SystemExit(f"FATAL: CLEAN_HUB_REPO and NOISY_HUB_REPO cannot be identical ({clean_repo!r}).")
if not allow_reuse:
    for label, d in (("DATA_DIR", data_d), ("CLEAN_OUT", clean_d), ("NOISY_OUT", noisy_d)):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"FATAL: {label} ({d}) already exists and is non-empty. Use a fresh RUN_ID or set ALLOW_REUSE=1.")
EOF

mkdir -p "$DATA_DIR" "$CLEAN_OUT" "$NOISY_OUT"
PREFLIGHT_LOG="$DATA_DIR/preflight.log"
REV_FILE="$DATA_DIR/pinned_revision.txt"
SMOKE_OUT=""
HF_VERIFIED=0

on_exit() {
    local rc=$?
    if [[ -n "$SMOKE_OUT" && -d "$SMOKE_OUT" ]]; then
        rm -rf "$SMOKE_OUT" || true
    fi
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[P3a][FAILURE] Exiting with code $rc. Attempting best-effort failure log recovery..." >&2
        if [[ "$HF_VERIFIED" -eq 1 ]]; then
            python3 - "$RUN_ID" "$CLEAN_HUB_REPO" "$CLEAN_OUT" "$NOISY_HUB_REPO" "$NOISY_OUT" "$PREFLIGHT_LOG" <<'PYEOF' || true
import sys
from pathlib import Path
from huggingface_hub import HfApi

run_id = sys.argv[1]
pairs = ((sys.argv[2], Path(sys.argv[3])), (sys.argv[4], Path(sys.argv[5])))
preflight = Path(sys.argv[6])
api = HfApi()

for repo_id, out_d in pairs:
    candidates = [preflight, out_d / "train.log", out_d / "sft_metrics.json"]
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"artifacts/failed_{run_id}/{p.name}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload Phase P3a failure diagnostic {p.name} ({run_id})",
            )
            print(f"  ✓ Uploaded failure diagnostic -> {repo_id}:artifacts/failed_{run_id}/{p.name}", file=sys.stderr)
PYEOF
        fi
        echo "  >>> CHECK LOGS & DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[P3a] Verifying ROCm HIP BF16, private HF access, and downloading pinned Phase P2 dataset ($DATA_REPO)..."
python3 - "$DATA_REPO" "$DATA_REVISION" "$DATA_DIR" "$REV_FILE" "$CLEAN_HUB_REPO" "$NOISY_HUB_REPO" "$ALLOW_NON_ROCM" <<'EOF' 2>&1 | tee "$PREFLIGHT_LOG"
import hashlib, json, re, shutil, sys, torch, transformers, peft
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from src.asr.train_whisper import verify_hub_write_access
from src.slm.sft_gemma import native_bf16_supported

data_repo, requested_rev = sys.argv[1], sys.argv[2].strip() or None
data_dir, rev_file = Path(sys.argv[3]), Path(sys.argv[4])
clean_repo, noisy_repo = sys.argv[5], sys.argv[6]
allow_non_rocm = sys.argv[7] == "1"

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No ROCm/CUDA GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime (`torch.version.hip` is None). Set ALLOW_NON_ROCM=1 to override.")
if not native_bf16_supported():
    raise SystemExit("FATAL: Hardware-native BF16 not supported.")
a = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
b = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
if not torch.isfinite(a @ b).all():
    raise SystemExit("FATAL: Native BF16 matmul check failed.")
print(
    f"  Env : GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | "
    f"torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}"
)

verify_hub_write_access(clean_repo, private=True)
verify_hub_write_access(noisy_repo, private=True)

api = HfApi()
info = api.repo_info(repo_id=data_repo, repo_type="dataset", revision=requested_rev)
pinned_sha = str(info.sha or "").strip()
if not re.fullmatch(r"[0-9a-f]{40}", pinned_sha):
    raise SystemExit(f"FATAL: Invalid dataset commit SHA from HF Hub: {pinned_sha!r}")
rev_file.write_text(pinned_sha + "\n", encoding="utf-8")
print(f"  Pinned P2 dataset revision: {data_repo}@{pinned_sha}")

for fname in ("train.jsonl", "val.jsonl", "generation_report.json", "artifact_manifest.json"):
    src = hf_hub_download(repo_id=data_repo, filename=fname, repo_type="dataset", revision=pinned_sha)
    shutil.copy2(src, data_dir / fname)
    print(f"  ✓ Downloaded {fname}@{pinned_sha[:12]} -> {data_dir / fname}")

report = json.loads((data_dir / "generation_report.json").read_text(encoding="utf-8"))
if not report.get("complete") or report.get("backend") == "mock":
    raise SystemExit(f"FATAL: Refusing to train on incomplete or mock P2 dataset: {report}")
if report.get("counts") != report.get("targets"):
    raise SystemExit(f"FATAL: P2 dataset counts != targets: {report.get('counts')} vs {report.get('targets')}")
expected_intents = {"mandi_price", "weather_forecast", "govt_scheme", "crop_advisory", "clarify", "out_of_scope"}
if set(report.get("by_intent", {}).get("train", {}).keys()) != expected_intents:
    raise SystemExit(f"FATAL: P2 train split missing locked intents: {report.get('by_intent', {}).get('train')}")

manifest = json.loads((data_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
for fname in ("train.jsonl", "val.jsonl", "generation_report.json"):
    actual_sha = hashlib.sha256((data_dir / fname).read_bytes()).hexdigest()
    expected_sha = manifest["files"][fname]["sha256"]
    if actual_sha != expected_sha:
        raise SystemExit(f"FATAL: SHA-256 mismatch on downloaded {fname}: {actual_sha} != {expected_sha}")
print("  ✓ Validated P2 generation_report.json & SHA-256 manifest.")
EOF
HF_VERIFIED=1

PINNED_REV="$(tr -d '[:space:]' < "$REV_FILE")"
if [[ ! "$PINNED_REV" =~ ^[0-9a-f]{40}$ ]]; then
    echo "FATAL: Invalid pinned dataset revision SHA in $REV_FILE: '$PINNED_REV'" >&2
    exit 1
fi
echo "[P3a] Using immutable P2 dataset revision: $PINNED_REV"

echo ""
echo "[P3a] Pre-flight Step 0/2: 1-step real Gemma-3-4B-IT BF16 forward/backward/reload smoke check..."
SMOKE_OUT="$(mktemp -d /tmp/p3a_smoke_XXXXXX)"
python3 -u -m src.slm.sft_gemma \
    --mode dryrun \
    --dtype bf16 \
    --device cuda \
    --max-steps 1 \
    --batch-size 2 \
    --grad-accum 1 \
    --lora-r 8 \
    --seed "$SEED" \
    --output-dir "$SMOKE_OUT" \
    2>&1 | tee "$DATA_DIR/p3a_smoke.log"

python3 - "$SMOKE_OUT/best_adapter" <<'EOF'
import sys
from pathlib import Path
from peft import PeftConfig
cfg = PeftConfig.from_pretrained(sys.argv[1])
assert (Path(sys.argv[1]) / "adapter_model.safetensors").exists() or (Path(sys.argv[1]) / "adapter_model.bin").exists()
print(f"  ✓ 1-step Gemma-3 BF16 smoke + adapter config reload passed (r={cfg.r}, base={cfg.base_model_name_or_path})")
EOF
rm -rf "$SMOKE_OUT"
SMOKE_OUT=""

echo ""
echo "[P3a] Ablation #1/2 (local stage): Clean-Text SFT (--input-field clean_text, select=$CHECKPOINT_SELECT)..."
python3 -u -m src.slm.sft_gemma \
    --mode lora_bf16 \
    --dtype bf16 \
    --device cuda \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --dataset-revision "$PINNED_REV" \
    --input-field clean_text \
    --checkpoint-select "$CHECKPOINT_SELECT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --fail-on-drop \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --seed "$SEED" \
    --output-dir "$CLEAN_OUT" \
    2>&1 | tee "$CLEAN_OUT/train.log"

echo ""
echo "[P3a] Ablation #2/2 (local stage): Noisy-ASR SFT (--input-field noisy_asr, select=$CHECKPOINT_SELECT)..."
python3 -u -m src.slm.sft_gemma \
    --mode lora_bf16 \
    --dtype bf16 \
    --device cuda \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --dataset-revision "$PINNED_REV" \
    --input-field noisy_asr \
    --checkpoint-select "$CHECKPOINT_SELECT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --fail-on-drop \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --seed "$SEED" \
    --output-dir "$NOISY_OUT" \
    2>&1 | tee "$NOISY_OUT/train.log"

echo ""
echo "[P3a] Asserting Clean-vs-Noisy paired parity BEFORE publishing, then uploading & SHA-verifying both adapters..."
python3 - "$CLEAN_HUB_REPO" "$CLEAN_OUT" "$NOISY_HUB_REPO" "$NOISY_OUT" "$PINNED_REV" "$CHECKPOINT_SELECT" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from src.asr.train_whisper import push_artifacts_to_hub

clean_repo, clean_out = sys.argv[1], Path(sys.argv[2])
noisy_repo, noisy_out = sys.argv[3], Path(sys.argv[4])
pinned_rev, ckpt_select = sys.argv[5], sys.argv[6]

c_met = json.loads((clean_out / "sft_metrics.json").read_text(encoding="utf-8"))
n_met = json.loads((noisy_out / "sft_metrics.json").read_text(encoding="utf-8"))

# Strict paired ablation parity assertions BEFORE publishing either adapter (Codex M14)
if c_met["retained_train_ids"] != n_met["retained_train_ids"]:
    raise SystemExit("FATAL: Clean-SFT and Noisy-SFT trained on DIFFERENT ordered train IDs!")
if c_met["retained_val_ids"] != n_met["retained_val_ids"]:
    raise SystemExit("FATAL: Clean-SFT and Noisy-SFT evaluated on DIFFERENT ordered val IDs!")
if c_met["train_targets_sha256"] != n_met["train_targets_sha256"]:
    raise SystemExit("FATAL: Clean-SFT and Noisy-SFT train target supervision SHA-256 mismatch!")
if c_met["val_targets_sha256"] != n_met["val_targets_sha256"]:
    raise SystemExit("FATAL: Clean-SFT and Noisy-SFT val target supervision SHA-256 mismatch!")
if c_met["global_opt_steps"] != n_met["global_opt_steps"]:
    raise SystemExit(
        f"FATAL: Optimizer step mismatch: Clean={c_met['global_opt_steps']} vs Noisy={n_met['global_opt_steps']}"
    )
if ckpt_select == "final" and c_met["selected_checkpoint_opt_step"] != n_met["selected_checkpoint_opt_step"]:
    raise SystemExit(
        f"FATAL: Selected checkpoint opt_step mismatch under 'final': "
        f"Clean={c_met['selected_checkpoint_opt_step']} vs Noisy={n_met['selected_checkpoint_opt_step']}"
    )
if c_met.get("dataset_revision") != pinned_rev or n_met.get("dataset_revision") != pinned_rev:
    raise SystemExit("FATAL: Dataset revision provenance mismatch in sft_metrics.json!")

print("✓ Paired ablation parity verified BEFORE publishing:")
print(
    f"  train={c_met['retained_train_count']}, val={c_met['retained_val_count']}, "
    f"opt_steps={c_met['global_opt_steps']}, selected_step={c_met['selected_checkpoint_opt_step']}"
)
print(f"  Clean-SFT -> val_clean={c_met['best_val_clean']} | val_noisy={c_met['best_val_noisy']}")
print(f"  Noisy-SFT -> val_clean={n_met['best_val_clean']} | val_noisy={n_met['best_val_noisy']}")

api = HfApi()
for repo_id, out_dir in ((clean_repo, clean_out), (noisy_repo, noisy_out)):
    best_dir = out_dir / "best_adapter"
    metrics_file = out_dir / "sft_metrics.json"
    log_file = out_dir / "train.log"
    push_artifacts_to_hub(
        best_checkpoint_dir=best_dir,
        artifact_files=[metrics_file, log_file],
        hub_repo=repo_id,
        private=True,
    )
    rev = api.repo_info(repo_id=repo_id, repo_type="model").sha
    remote = set(api.list_repo_files(repo_id=repo_id, repo_type="model", revision=rev))
    weight_name = "adapter_model.safetensors" if (best_dir / "adapter_model.safetensors").exists() else "adapter_model.bin"
    required = {"adapter_config.json", weight_name, "artifacts/sft_metrics.json", "artifacts/train.log"}
    missing = sorted(required - remote)
    if missing:
        raise SystemExit(f"FATAL: Missing remote adapter files in {repo_id}@{rev}: {missing}")

    # Verify exact SHA-256 of BOTH adapter weights AND sft_metrics.json at immutable commit revision!
    for local_p, remote_name in ((best_dir / weight_name, weight_name), (metrics_file, "artifacts/sft_metrics.json")):
        local_sha = hashlib.sha256(local_p.read_bytes()).hexdigest()
        remote_p = hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="model", revision=rev)
        remote_sha = hashlib.sha256(Path(remote_p).read_bytes()).hexdigest()
        if remote_sha != local_sha:
            raise SystemExit(f"FATAL: Remote {remote_name} in {repo_id}@{rev} SHA-256 mismatch!")
    print(f"✓ Verified private adapter + weights/metrics SHA-256@{rev[:12]} -> https://huggingface.co/{repo_id}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P3a COMPLETE (Clean-SFT + Noisy-ASR-SFT VERIFIED ON HF HUB!)"
echo "  >>> DESTROY YOUR MI300X DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
