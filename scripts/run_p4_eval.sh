#!/usr/bin/env bash
# Phase P4a (PyTorch MI300X): Hardened 3-Layer Evaluation Suite on Untouched Human Gold-100 & Synth Test.
#
# Hardened after dual Codex + Claude pre-MI300X audits:
#   - Enforces `repo_info(RESULTS_REPO).private is True` fail-closed before upload (Codex B4 / Claude m8).
#   - Uses `Audio(decode=False)` + SoundFile bytes decoding and validates ALL 100 canonical Gold clips
#     in Stage 0 BEFORE loading Whisper or Gemma (Codex B2 / Claude B1).
#   - Isolates `ALLOW_PARTIAL_GOLD=1` strictly into `previews/<RUN_ID>/` (never `runs/<RUN_ID>/`, B3).
#   - Resolves & pins full 40-char SHAs for ALL models/datasets (including base Whisper & base Gemma) in `provenance.json`.
#   - Requires non-empty returned `commit_oid` and verifies EVERY remote file with `force_download=True` (Codex M14).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-p4a_$(date -u +%Y%m%dT%H%M%SZ)}"
GOLD_REPO="${GOLD_REPO:-Ved-iitm/marwari-farmer-voice-eval-100}"
GOLD_REVISION="${GOLD_REVISION:-7759616a2a868d34e2c24e53e8cd262555dadc4b}"
ALLOW_PARTIAL_GOLD="${ALLOW_PARTIAL_GOLD:-0}"

DATA_REPO="${DATA_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
DATA_REVISION="${DATA_REVISION:-e01db5acc66405b684309ec7bbd44c844d580943}"
WHISPER_BASE_REPO="${WHISPER_BASE_REPO:-openai/whisper-large-v3-turbo}"
BASE_MODEL_REPO="${BASE_MODEL_REPO:-google/gemma-3-4b-it}"
P1_WHISPER_REPO="${P1_WHISPER_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
P1_WHISPER_REV="${P1_WHISPER_REV:-7ce3f5dfa47295de1229d1fceef397a63d374a82}"
CLEAN_ADAPTER="${CLEAN_ADAPTER:-Ved-iitm/gemma-3-4b-marwari-clean-sft}"
CLEAN_ADAPTER_REV="${CLEAN_ADAPTER_REV:-b56d673925b9a40eb949ba2271caf2be5a9c7fd9}"
NOISY_ADAPTER="${NOISY_ADAPTER:-Ved-iitm/gemma-3-4b-marwari-noisy-sft}"
NOISY_ADAPTER_REV="${NOISY_ADAPTER_REV:-f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8}"
RL_ADAPTER="${RL_ADAPTER:-Ved-iitm/gemma-3-4b-marwari-noisy-grpo}"
RL_ADAPTER_REV="${RL_ADAPTER_REV:-be5fdd7b987770b6215d181e2d5435cbae4bd2d7}"

RESULTS_REPO="${RESULTS_REPO:-Ved-iitm/marwari-voice-p4-eval-results}"
OUT_ROOT="${OUT_ROOT:-outputs/p4a_${RUN_ID}}"
SNAP_DIR="$OUT_ROOT/snapshots"
EVAL_DIR="$OUT_ROOT/eval_results"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-42}"
STAGE_TIMEOUT_SEC="${STAGE_TIMEOUT_SEC:-5400}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P4a][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi
if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty. Pass a fresh RUN_ID." >&2
    exit 1
fi
mkdir -p "$SNAP_DIR" "$EVAL_DIR"

on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[P4a][FAILURE] Exiting with code $rc. Partial checkpoints preserved under $OUT_ROOT." >&2
        echo "  >>> INSPECT LOGS & DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[P4a] Stage 0/2: ROCm BF16 preflight, HF privacy check, full Gold-100 SoundFile decode check, and pinned snapshots..."
python3 - "$GOLD_REPO" "$GOLD_REVISION" "$ALLOW_PARTIAL_GOLD" \
          "$DATA_REPO" "$DATA_REVISION" \
          "$WHISPER_BASE_REPO" "$BASE_MODEL_REPO" \
          "$P1_WHISPER_REPO" "$P1_WHISPER_REV" \
          "$CLEAN_ADAPTER" "$CLEAN_ADAPTER_REV" \
          "$NOISY_ADAPTER" "$NOISY_ADAPTER_REV" \
          "$RL_ADAPTER" "$RL_ADAPTER_REV" \
          "$RESULTS_REPO" "$SNAP_DIR" "$ALLOW_NON_ROCM" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import hashlib, json, re, shutil, sys, torch, transformers, peft
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from src.evals.run_eval_suite import load_gold_dataset_with_audio
from src.slm.sft_gemma import native_bf16_supported

(
    gold_repo, gold_rev, allow_partial_s,
    data_repo, data_rev,
    whisper_base, base_model,
    p1_repo, p1_rev,
    clean_repo, clean_rev,
    noisy_repo, noisy_rev,
    rl_repo, rl_rev,
    results_repo, snap_dir_s, allow_non_rocm_s,
) = sys.argv[1:19]
snap_dir = Path(snap_dir_s)
allow_partial = allow_partial_s == "1"
allow_non_rocm = allow_non_rocm_s == "1"

HEX40 = re.compile(r"^[0-9a-f]{40}$")
for lbl, r in (
    ("DATA_REVISION", data_rev), ("P1_WHISPER_REV", p1_rev),
    ("CLEAN_ADAPTER_REV", clean_rev), ("NOISY_ADAPTER_REV", noisy_rev), ("RL_ADAPTER_REV", rl_rev),
):
    if not HEX40.match(r):
        raise SystemExit(f"FATAL: {lbl} must be a 40-char commit SHA, got '{r}'.")

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No ROCm/CUDA GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime (`torch.version.hip` is None).")
if not native_bf16_supported():
    raise SystemExit("FATAL: Native BF16 not supported.")
a = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
b = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
if not torch.isfinite(a @ b).all():
    raise SystemExit("FATAL: Native BF16 matmul check failed.")
free_gb = shutil.disk_usage(snap_dir).free / (1024 ** 3)
print(f"  Env: GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | free_disk={free_gb:.1f} GB | torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}")
if free_gb < 40.0:
    raise SystemExit(f"FATAL: Insufficient free disk ({free_gb:.1f} GB < 40 GB).")

# Fail-closed HF privacy verification BEFORE uploading any evaluation data (Codex B4 / Claude m8)
api = HfApi()
api.create_repo(repo_id=results_repo, repo_type="dataset", private=True, exist_ok=True)
info = api.repo_info(repo_id=results_repo, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{results_repo}' is PUBLIC! Refusing to upload private Gold eval artifacts.")
print(f"  ✓ Verified private=True HF dataset -> https://huggingface.co/datasets/{results_repo}")

# Resolve immutable 40-char SHAs for ALL upstream repos (incl. base Whisper & base Gemma — Codex M13)
resolved_gold_rev = gold_rev or api.repo_info(repo_id=gold_repo, repo_type="dataset").sha
if not HEX40.match(resolved_gold_rev):
    raise SystemExit(f"FATAL: GOLD_REVISION must resolve to 40-char SHA, got '{resolved_gold_rev}'.")
whisper_base_rev = api.repo_info(repo_id=whisper_base, repo_type="model").sha
base_model_rev = api.repo_info(repo_id=base_model, repo_type="model").sha

# ACTUALLY decode & validate ALL 100 canonical Gold clips via SoundFile (`Audio(decode=False)`) right here (B1/B2!)
gold_items, waveforms, gold_meta = load_gold_dataset_with_audio(
    gold_repo=gold_repo,
    gold_revision=resolved_gold_rev,
    require_full_gold=(not allow_partial),
)
print(f"  ✓ Decoded & verified Gold dataset {gold_repo}@{resolved_gold_rev[:12]} ({gold_meta['clip_count']} clips, complete={gold_meta['is_complete_gold_100']}, {gold_meta['total_audio_sec']}s)")
(snap_dir / "gold_revision.txt").write_text(resolved_gold_rev, encoding="utf-8")

# Download & SHA-256 verify P2 train + synth_test
data_dir = snap_dir / "p2_data"
data_dir.mkdir(parents=True, exist_ok=True)
for fname in ("train.jsonl", "synth_test.jsonl", "artifact_manifest.json"):
    shutil.copy2(hf_hub_download(repo_id=data_repo, filename=fname, repo_type="dataset", revision=data_rev), data_dir / fname)
manifest = json.loads((data_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
for fname in ("train.jsonl", "synth_test.jsonl"):
    got = hashlib.sha256((data_dir / fname).read_bytes()).hexdigest()
    exp = manifest["files"][fname]["sha256"]
    if got != exp:
        raise SystemExit(f"FATAL: SHA-256 mismatch on {fname}@{data_rev}")
print(f"  ✓ Verified P2 dataset SHA-256@{data_rev[:12]}")

# Download immutable pinned snapshots of base models + trained checkpoints OUTSIDE Stage 1 timeout (Claude M8!)
for name, repo_id, rev in (
    ("whisper_base", whisper_base, whisper_base_rev),
    ("whisper_p1", p1_repo, p1_rev),
    ("gemma_base", base_model, base_model_rev),
    ("clean_sft", clean_repo, clean_rev),
    ("noisy_sft", noisy_repo, noisy_rev),
    ("noisy_rl", rl_repo, rl_rev),
):
    dst = snap_dir / name
    snapshot_download(repo_id=repo_id, revision=rev, local_dir=str(dst))
    print(f"  ✓ Pinned snapshot {name}@{rev[:12]} -> {dst}")

prov = {
    "gold_repo": gold_repo, "gold_revision": resolved_gold_rev,
    "data_repo": data_repo, "data_revision": data_rev,
    "whisper_base": whisper_base, "whisper_base_revision": whisper_base_rev,
    "whisper_p1": p1_repo, "whisper_p1_revision": p1_rev,
    "gemma_base": base_model, "gemma_base_revision": base_model_rev,
    "clean_sft": clean_repo, "clean_sft_revision": clean_rev,
    "noisy_sft": noisy_repo, "noisy_sft_revision": noisy_rev,
    "noisy_rl": rl_repo, "noisy_rl_revision": rl_rev,
}
(snap_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
EOF

RESOLVED_GOLD_REV="$(cat "$SNAP_DIR/gold_revision.txt")"
PARTIAL_FLAG=()
if [[ "$ALLOW_PARTIAL_GOLD" == "1" ]]; then
    PARTIAL_FLAG=(--allow-partial-gold)
fi

echo ""
echo "[P4a] Stage 1/2: Running 3-Layer Evaluation Suite on Gold (@${RESOLVED_GOLD_REV:0:12}) + synth_test..."
timeout "$STAGE_TIMEOUT_SEC" python3 -u -m src.evals.run_eval_suite \
    --mode full_bf16 \
    --gold-repo "$GOLD_REPO" \
    --gold-revision "$RESOLVED_GOLD_REV" \
    "${PARTIAL_FLAG[@]}" \
    --train-jsonl "$SNAP_DIR/p2_data/train.jsonl" \
    --synth-test-jsonl "$SNAP_DIR/p2_data/synth_test.jsonl" \
    --whisper-base "$SNAP_DIR/whisper_base" \
    --whisper-p1 "$SNAP_DIR/whisper_p1" \
    --base-model "$SNAP_DIR/gemma_base" \
    --clean-sft "$SNAP_DIR/clean_sft" \
    --noisy-sft "$SNAP_DIR/noisy_sft" \
    --noisy-rl "$SNAP_DIR/noisy_rl" \
    --provenance-json "$SNAP_DIR/provenance.json" \
    --batch-size "$BATCH_SIZE" \
    --counterfactual-n 60 \
    --latency-n 24 \
    --seed "$SEED" \
    --device cuda \
    --dtype bfloat16 \
    --output-dir "$EVAL_DIR" \
    2>&1 | tee "$OUT_ROOT/p4a_eval.log"

echo ""
echo "[P4a] Stage 2/2: Atomic HF Hub upload & forced-fresh remote SHA-256 verification..."
python3 - "$RESULTS_REPO" "$RUN_ID" "$EVAL_DIR" "$OUT_ROOT/preflight.log" "$OUT_ROOT/p4a_eval.log" "$RESOLVED_GOLD_REV" "$ALLOW_PARTIAL_GOLD" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, run_id = sys.argv[1], sys.argv[2]
eval_dir, preflight_log, eval_log = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
gold_rev, allow_partial_s = sys.argv[6], sys.argv[7]
is_preview = allow_partial_s == "1"

summary = json.loads((eval_dir / "p4_eval_summary.json").read_text(encoding="utf-8"))
is_complete_100 = bool(summary["gold_meta"].get("is_complete_gold_100", False))

api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC! Aborting upload.")

# Preview/partial runs NEVER enter `runs/` production namespace (Codex B3!)
prefix = f"runs/{run_id}/" if (is_complete_100 and not is_preview) else f"previews/{run_id}/"
ops = []
expected_hashes = {}

for fp in sorted(eval_dir.rglob("*")):
    if fp.is_file() and fp.name != "p4_partial_checkpoint.json":
        rel = fp.relative_to(eval_dir).as_posix()
        remote_p = f"{prefix}{rel}"
        ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(fp)))
        expected_hashes[remote_p] = hashlib.sha256(fp.read_bytes()).hexdigest()

for log_p in (preflight_log, eval_log):
    if log_p.exists() and log_p.stat().st_size > 0:
        remote_p = f"{prefix}logs/{log_p.name}"
        ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(log_p)))
        expected_hashes[remote_p] = hashlib.sha256(log_p.read_bytes()).hexdigest()

manifest_obj = {
    "run_id": run_id,
    "is_complete_gold_100": is_complete_100,
    "prefix": prefix,
    "gold_revision": gold_rev,
    "files": expected_hashes,
}
manifest_p = eval_dir / "p4a_artifact_manifest.json"
manifest_p.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")
m_remote = f"{prefix}p4a_artifact_manifest.json"
ops.append(CommitOperationAdd(path_in_repo=m_remote, path_or_fileobj=str(manifest_p)))
expected_hashes[m_remote] = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

ci = api.create_commit(
    repo_id=repo_id, repo_type="dataset", operations=ops,
    commit_message=f"Publish {'verified Phase P4a Gold-100' if is_complete_100 else 'PREVIEW partial Gold'} eval ({run_id}, gold@{gold_rev[:12]})",
)
commit_oid = getattr(ci, "oid", None)
if not commit_oid or len(str(commit_oid)) != 40:
    raise SystemExit(f"FATAL: HF create_commit did not return a valid 40-char commit OID: {commit_oid!r}")

# Force fresh remote read-back downloads (never rely on local cache — Codex M14!)
for remote_p, exp_sha in expected_hashes.items():
    dl = hf_hub_download(
        repo_id=repo_id, filename=remote_p, repo_type="dataset", revision=commit_oid, force_download=True
    )
    got_sha = hashlib.sha256(Path(dl).read_bytes()).hexdigest()
    if got_sha != exp_sha:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {remote_p}@{commit_oid}: {got_sha} != {exp_sha}")

print(f"✓ Verified ALL {len(expected_hashes)} remote P4a files SHA-256@{commit_oid} -> https://huggingface.co/datasets/{repo_id}:{prefix}")
print(f"P4A_COMMIT_OID={commit_oid}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P4a COMPLETE & VERIFIED OFF-INSTANCE!"
echo "  >>> DESTROY YOUR MI300X PYTORCH DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
