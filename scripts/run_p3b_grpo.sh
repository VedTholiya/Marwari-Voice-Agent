#!/usr/bin/env bash
# Phase P3b: Pre-RL Autoregressive Eval + Counterfactual Probe + Verifiable-Reward GRPO/DPO
#
# Hardened MI300X orchestrator (post dual Codex + Claude reviews):
#   Stage 0: ROCm HIP BF16 preflight, immutable snapshot downloads of P2 dataset + P1 val errors
#            (SHA-256 verified) + Clean-SFT & Noisy-SFT adapters at exact pinned 40-char SHAs.
#   Stage 1: Pre-RL deterministic autoregressive eval + stratified counterfactual probe +
#            held-out casual Marwari greetings probe on Zero-shot, Clean-SFT, and Noisy-SFT.
#   Stage 2: Controlled dual-algo (GRPO + DPO) real Gemma-3-4B BF16 multi-adapter smoke gate
#            (asserts step-0 KL == 0, default weights changed, ref weights bitwise unchanged, reload OK).
#   Stage 3: Phase P3b RL (`--algo auto`: variance pilot -> strictly on-policy GRPO or Verifier DPO).
#   Stage 4: Post-RL identical eval + fail-closed `check_rl_publish_gate()` -> pushes production
#            adapter ONLY if gate passes (else archives candidate safely under `artifacts/candidate_*`),
#            and SHA-256 verifies ALL uploaded files at the exact returned commit SHA.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-p3b_$(date -u +%Y%m%dT%H%M%SZ)}"
DATA_REPO="${DATA_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
DATA_REVISION="${DATA_REVISION:-e01db5acc66405b684309ec7bbd44c844d580943}"
P1_REPO="${P1_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
P1_REVISION="${P1_REVISION:-7ce3f5dfa47295de1229d1fceef397a63d374a82}"
P1_VAL_ERRORS_SHA256_PREFIX="${P1_VAL_ERRORS_SHA256_PREFIX:-8650ad739e299461}"

CLEAN_ADAPTER="${CLEAN_ADAPTER:-Ved-iitm/gemma-3-4b-marwari-clean-sft}"
CLEAN_ADAPTER_REV="${CLEAN_ADAPTER_REV:-b56d673925b9a40eb949ba2271caf2be5a9c7fd9}"
NOISY_ADAPTER="${NOISY_ADAPTER:-Ved-iitm/gemma-3-4b-marwari-noisy-sft}"
NOISY_ADAPTER_REV="${NOISY_ADAPTER_REV:-f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8}"
RL_HUB_REPO="${RL_HUB_REPO:-Ved-iitm/gemma-3-4b-marwari-noisy-grpo}"

OUT_ROOT="${OUT_ROOT:-outputs/p3b_${RUN_ID}}"
DATA_DIR="$OUT_ROOT/data"
CLEAN_SNAP="$DATA_DIR/clean_sft_snapshot"
NOISY_SNAP="$DATA_DIR/noisy_sft_snapshot"
EVAL_DIR="$OUT_ROOT/evals"
RL_DIR="$OUT_ROOT/rl_run"

ALGO="${ALGO:-auto}"
MAX_PROMPTS="${MAX_PROMPTS:-240}"
PILOT_PROMPTS="${PILOT_PROMPTS:-64}"
GROUP_SIZE="${GROUP_SIZE:-8}"
LR="${LR:-1e-5}"
KL_BETA="${KL_BETA:-0.04}"
MAX_KL_ABORT="${MAX_KL_ABORT:-0.50}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
SEED="${SEED:-42}"
STAGE_TIMEOUT_SEC="${STAGE_TIMEOUT_SEC:-5400}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P3b][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi

if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty. Pass a fresh RUN_ID." >&2
    exit 1
fi
mkdir -p "$DATA_DIR" "$EVAL_DIR" "$RL_DIR"

PREFLIGHT_LOG="$OUT_ROOT/preflight.log"
SMOKE_OUT=""

on_exit() {
    local rc=$?
    if [[ -n "$SMOKE_OUT" && -d "$SMOKE_OUT" ]]; then
        rm -rf "$SMOKE_OUT" || true
    fi
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[P3b][FAILURE] Exiting with code $rc. Local logs & checkpoints preserved under $OUT_ROOT." >&2
        echo "  >>> INSPECT LOGS & DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[P3b] Stage 0/4: Verifying ROCm HIP BF16, Gold-100 file, private HF access, and pinning immutable snapshots..."
python3 - "$DATA_REPO" "$DATA_REVISION" "$P1_REPO" "$P1_REVISION" "$P1_VAL_ERRORS_SHA256_PREFIX" \
          "$CLEAN_ADAPTER" "$CLEAN_ADAPTER_REV" "$NOISY_ADAPTER" "$NOISY_ADAPTER_REV" \
          "$RL_HUB_REPO" "$DATA_DIR" "$CLEAN_SNAP" "$NOISY_SNAP" "$ALLOW_NON_ROCM" <<'EOF' 2>&1 | tee "$PREFLIGHT_LOG"
import hashlib, json, shutil, sys, torch, transformers, peft
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from src.asr.train_whisper import verify_hub_write_access
from src.data.synth_farmer import DEFAULT_GOLD_JSONL, GoldLeakageGuard
from src.slm.sft_gemma import native_bf16_supported

(
    data_repo, data_rev, p1_repo, p1_rev, p1_sha_prefix,
    clean_repo, clean_rev, noisy_repo, noisy_rev,
    rl_repo, data_dir_s, clean_snap_s, noisy_snap_s, allow_non_rocm_s
) = sys.argv[1:15]
data_dir = Path(data_dir_s)
allow_non_rocm = allow_non_rocm_s == "1"

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No ROCm/CUDA GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime (`torch.version.hip` is None).")
if not native_bf16_supported():
    raise SystemExit("FATAL: Hardware-native BF16 not supported.")
a = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
b = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
if not torch.isfinite(a @ b).all():
    raise SystemExit("FATAL: Native BF16 matmul check failed.")
print(f"  Env: GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}")

# Fail-closed Gold-100 availability check BEFORE spending any GPU time (Codex B4 / Claude M9)
if not DEFAULT_GOLD_JSONL.exists():
    raise SystemExit(f"FATAL: Missing Gold-100 guard file: {DEFAULT_GOLD_JSONL}")
GoldLeakageGuard.from_jsonl(DEFAULT_GOLD_JSONL)
print(f"  ✓ Verified fail-closed Gold-100 leakage guard ({DEFAULT_GOLD_JSONL.name})")

verify_hub_write_access(rl_repo, private=True)

# Download immutable pinned snapshots of BOTH P3a adapters once (Codex M3 / Claude B4)
snapshot_download(repo_id=clean_repo, revision=clean_rev, local_dir=clean_snap_s)
snapshot_download(repo_id=noisy_repo, revision=noisy_rev, local_dir=noisy_snap_s)
for label, snap_p, rev in (("clean_sft", Path(clean_snap_s), clean_rev), ("noisy_sft", Path(noisy_snap_s), noisy_rev)):
    assert (snap_p / "adapter_config.json").exists(), f"Missing adapter_config.json in {snap_p}"
    assert (snap_p / "adapter_model.safetensors").exists() or (snap_p / "adapter_model.bin").exists()
    print(f"  ✓ Pinned immutable snapshot {label}@{rev[:12]} -> {snap_p}")

for fname in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json", "artifact_manifest.json"):
    src = hf_hub_download(repo_id=data_repo, filename=fname, repo_type="dataset", revision=data_rev)
    shutil.copy2(src, data_dir / fname)
manifest = json.loads((data_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
for fname in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json"):
    got = hashlib.sha256((data_dir / fname).read_bytes()).hexdigest()
    exp = manifest["files"][fname]["sha256"]
    if got != exp:
        raise SystemExit(f"FATAL: SHA-256 mismatch on {fname}@{data_rev}")
print(f"  ✓ Verified P2 dataset SHA-256@{data_rev[:12]}")

p1_val = hf_hub_download(
    repo_id=p1_repo,
    filename="artifacts/heldout_val_asr_errors.jsonl",
    repo_type="model",
    revision=p1_rev,
)
p1_dst = data_dir / "heldout_val_asr_errors.jsonl"
shutil.copy2(p1_val, p1_dst)
p1_sha = hashlib.sha256(p1_dst.read_bytes()).hexdigest()
if p1_sha_prefix and not p1_sha.startswith(p1_sha_prefix):
    raise SystemExit(f"FATAL: P1 heldout_val_asr_errors.jsonl SHA mismatch ({p1_sha[:16]} != {p1_sha_prefix})")
print(f"  ✓ Verified P1 heldout_val_asr_errors.jsonl SHA-256={p1_sha[:16]}@{p1_rev[:12]}")
EOF

echo ""
echo "[P3b] Stage 1/4: Pre-RL deterministic autoregressive eval + counterfactual + greeting probe..."
timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.slm.eval_sft \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --adapter "" \
    --label "zero_shot_base" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --counterfactual-n 60 \
    --device cuda \
    --dtype bfloat16 \
    --output-json "$EVAL_DIR/eval_zeroshot_val.json" \
    2>&1 | tee "$EVAL_DIR/eval_zeroshot.log"

timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.slm.eval_sft \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --adapter "$CLEAN_SNAP" \
    --label "clean_sft" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --counterfactual-n 60 \
    --device cuda \
    --dtype bfloat16 \
    --output-json "$EVAL_DIR/eval_clean_sft_val.json" \
    2>&1 | tee "$EVAL_DIR/eval_clean_sft.log"

timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.slm.eval_sft \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --adapter "$NOISY_SNAP" \
    --label "noisy_sft" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --counterfactual-n 60 \
    --device cuda \
    --dtype bfloat16 \
    --output-json "$EVAL_DIR/eval_noisy_sft_val.json" \
    2>&1 | tee "$EVAL_DIR/eval_noisy_sft.log"

echo ""
echo "[P3b] Stage 2/4: Controlled dual-algo (GRPO + DPO) real Gemma-3-4B multi-adapter BF16 smoke gate..."
SMOKE_OUT="$(mktemp -d /tmp/p3b_smoke_XXXXXX)"
timeout 900 python3 -u -m src.slm.grpo_gemma \
    --mode dryrun \
    --sft-adapter "$NOISY_SNAP" \
    --device cuda \
    --dtype bf16 \
    --output-dir "$SMOKE_OUT" \
    2>&1 | tee "$OUT_ROOT/p3b_smoke.log"
rm -rf "$SMOKE_OUT"
SMOKE_OUT=""

echo ""
echo "[P3b] Stage 3/4: Launching Phase P3b Verifiable-Reward RL (algo=$ALGO, prompts=$MAX_PROMPTS, G=$GROUP_SIZE)..."
timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.slm.grpo_gemma \
    --mode rl_bf16 \
    --algo "$ALGO" \
    --sft-adapter "$NOISY_SNAP" \
    --sft-adapter-revision "$NOISY_ADAPTER_REV" \
    --dataset-revision "$DATA_REVISION" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --synth-test-jsonl "$DATA_DIR/synth_test.jsonl" \
    --p1-val-errors-jsonl "$DATA_DIR/heldout_val_asr_errors.jsonl" \
    --max-prompts "$MAX_PROMPTS" \
    --pilot-prompts "$PILOT_PROMPTS" \
    --group-size "$GROUP_SIZE" \
    --lr "$LR" \
    --kl-beta "$KL_BETA" \
    --max-kl-abort "$MAX_KL_ABORT" \
    --seed "$SEED" \
    --device cuda \
    --dtype bf16 \
    --output-dir "$RL_DIR" \
    2>&1 | tee "$RL_DIR/rl.log"

echo ""
echo "[P3b] Stage 3b/4: Archiving Stage 3 checkpoint + Stage 1 pre-RL evals to HF candidates/${RUN_ID}/ (crash safety)..."
python3 - "$RL_HUB_REPO" "$RUN_ID" "$RL_DIR" "$EVAL_DIR" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

repo_id, run_id, rl_dir, eval_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
prefix = f"candidates/{run_id}/"
ops = []
best_dir = rl_dir / "best_adapter"
for fp in sorted(best_dir.rglob("*")):
    if fp.is_file():
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{fp.relative_to(best_dir).as_posix()}", path_or_fileobj=str(fp)))
for art_p in [rl_dir / "rl_metrics.json", rl_dir / "rl.log", *sorted(eval_dir.glob("eval_*.json"))]:
    if art_p.exists() and art_p.stat().st_size > 0:
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}artifacts/{art_p.name}", path_or_fileobj=str(art_p)))
if ops:
    ci = api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message=f"Checkpoint Phase P3b candidate ({run_id}) before Stage 4 eval")
    print(f"  ✓ Safely backed up {len(ops)} Stage 3 candidate/eval files to {repo_id}:{prefix}@{getattr(ci, 'oid', '')[:12]}")
EOF

echo ""
echo "[P3b] Stage 4/4: Post-RL identical eval, fail-closed regression gate, HF push & full SHA-256 verification..."
timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.slm.eval_sft \
    --val-jsonl "$DATA_DIR/val.jsonl" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --adapter "$RL_DIR/best_adapter" \
    --label "noisy_sft_rl" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --counterfactual-n 60 \
    --device cuda \
    --dtype bfloat16 \
    --output-json "$EVAL_DIR/eval_noisy_rl_val.json" \
    2>&1 | tee "$EVAL_DIR/eval_noisy_rl.log"

python3 - "$RL_HUB_REPO" "$RUN_ID" "$RL_DIR" "$EVAL_DIR" "$PREFLIGHT_LOG" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from src.slm.grpo_gemma import check_rl_publish_gate

repo_id, run_id = sys.argv[1], sys.argv[2]
rl_dir, eval_dir, preflight_log = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
best_dir = rl_dir / "best_adapter"
metrics_p = rl_dir / "rl_metrics.json"
rl_log = rl_dir / "rl.log"
base_eval_p = eval_dir / "eval_noisy_sft_val.json"
rl_eval_p = eval_dir / "eval_noisy_rl_val.json"

rl_metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
base_eval = json.loads(base_eval_p.read_text(encoding="utf-8"))
rl_eval = json.loads(rl_eval_p.read_text(encoding="utf-8"))

gate_ok, gate_reasons = check_rl_publish_gate(rl_metrics, base_eval, rl_eval)
print(f"[P3b] Fail-closed publish gate: passed={gate_ok} | reasons={gate_reasons}")
print(
    f"  Baseline Noisy-SFT: clean_task={base_eval['val_clean']['overall']['task_success_rate']:.4f} | "
    f"noisy_task={base_eval['val_noisy']['overall']['task_success_rate']:.4f} | "
    f"cf={base_eval['counterfactual_probe']['followed_rate']:.4f} | "
    f"greet_oos={base_eval['casual_greetings_holdout']['intent_acc']:.4f}"
)
print(
    f"  Phase P3b RL      : clean_task={rl_eval['val_clean']['overall']['task_success_rate']:.4f} | "
    f"noisy_task={rl_eval['val_noisy']['overall']['task_success_rate']:.4f} | "
    f"cf={rl_eval['counterfactual_probe']['followed_rate']:.4f} | "
    f"greet_oos={rl_eval['casual_greetings_holdout']['intent_acc']:.4f}"
)

api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

# Always archive eval reports + metrics; ONLY publish adapter to production root if gate PASSED (Codex B3 / Claude B3)!
ops = []
expected_hashes = {}
prefix = "" if gate_ok else f"candidates/{run_id}/"
for fp in sorted(best_dir.rglob("*")):
    if fp.is_file():
        rel = fp.relative_to(best_dir).as_posix()
        remote_p = f"{prefix}{rel}"
        ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(fp)))
        expected_hashes[remote_p] = hashlib.sha256(fp.read_bytes()).hexdigest()

for art_p in [metrics_p, rl_log, preflight_log, *sorted(eval_dir.glob("eval_*.json"))]:
    if art_p.exists() and art_p.stat().st_size > 0:
        remote_p = f"{prefix}artifacts/{art_p.name}"
        ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(art_p)))
        expected_hashes[remote_p] = hashlib.sha256(art_p.read_bytes()).hexdigest()

manifest_obj = {
    "run_id": run_id,
    "publish_gate_passed": gate_ok,
    "publish_gate_reasons": gate_reasons,
    "files": expected_hashes,
}
manifest_path = rl_dir / "p3b_artifact_manifest.json"
manifest_path.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")
m_remote = f"{prefix}artifacts/p3b_artifact_manifest.json"
ops.append(CommitOperationAdd(path_in_repo=m_remote, path_or_fileobj=str(manifest_path)))
expected_hashes[m_remote] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

commit_msg = (
    f"Publish verified Phase P3b RL adapter ({rl_metrics.get('executed_algo')}, {run_id})"
    if gate_ok
    else f"Archive gated-out Phase P3b candidate ({run_id}): {'; '.join(gate_reasons)}"
)
commit_info = api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message=commit_msg)
commit_oid = getattr(commit_info, "oid", None) or api.repo_info(repo_id=repo_id, repo_type="model").sha

# Independently SHA-256 verify EVERY uploaded file at the exact commit OID (Codex M9 / Claude Minor)!
for remote_p, exp_sha in expected_hashes.items():
    dl = hf_hub_download(repo_id=repo_id, filename=remote_p, repo_type="model", revision=commit_oid)
    got_sha = hashlib.sha256(Path(dl).read_bytes()).hexdigest()
    if got_sha != exp_sha:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {remote_p}@{commit_oid}: {got_sha} != {exp_sha}")

if not gate_ok:
    raise SystemExit(
        f"PUBLISH GATE FAILED ({gate_reasons}); candidate & evals safely archived at "
        f"{repo_id}@{commit_oid[:12]}:{prefix} (production root untouched)."
    )
print(f"✓ Verified ALL {len(expected_hashes)} remote files SHA-256@{commit_oid[:12]} -> https://huggingface.co/{repo_id}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P3b COMPLETE, GATE-PASSED & VERIFIED OFF-INSTANCE!"
echo "  >>> DESTROY YOUR MI300X DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
