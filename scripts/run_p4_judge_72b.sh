#!/usr/bin/env bash
# Phase P4b (vLLM MI300X 192 GB HBM3): Cross-Family `Qwen/Qwen2.5-72B-Instruct` Few-Shot Reference +
# Blinded 400-Row LLM-as-Judge + Blinded 100-Distinct-Gold-ID Human Calibration CSV & SHA-256 Verification.
#
# Hardened after dual Codex + Claude pre-MI300X audits:
#   - Force-sets GLOO loopback vars unconditionally (not overridable by broken host env).
#   - Enforces ROCm HIP + BF16 + >=180 GB free disk + private=True HF dataset check before download.
#   - Pre-downloads Qwen2.5-72B weights OUTSIDE Stage 1 timeout and pins exact 40-char model SHA.
#   - Binds strictly to pinned `RESULTS_REV` (40-char P4a commit OID) and requires ALL 4 exact Gemma arm files.
#   - Uploads `private_key_map/judge_blind_key_map.json` cleanly separated from `human_calibration_100.csv`,
#     requires valid returned 40-char `commit_oid`, and verifies every file with `force_download=True`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# AMD MI300X vLLM 0.29.0 hostname fix (force loopback unconditionally)
export GLOO_SOCKET_IFNAME="lo"
export VLLM_HOST_IP="127.0.0.1"
export MASTER_ADDR="127.0.0.1"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "/opt/vllm-venv/bin/python" ]]; then
        PYTHON_BIN="/opt/vllm-venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

P4A_RUN_ID="${P4A_RUN_ID:?Pass P4A_RUN_ID matching runs/<P4A_RUN_ID>/ in RESULTS_REPO}"
RESULTS_REV="${RESULTS_REV:?Pass exact 40-char P4A_COMMIT_OID in RESULTS_REV to bind P4b to verified P4a commit}"
RESULTS_REPO="${RESULTS_REPO:-Ved-iitm/marwari-voice-p4-eval-results}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct}"
SEED="${SEED:-42}"
STAGE_TIMEOUT_SEC="${STAGE_TIMEOUT_SEC:-3600}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

OUT_ROOT="${OUT_ROOT:-outputs/p4b_${P4A_RUN_ID}}"
IN_DIR="$OUT_ROOT/p4a_inputs"
MODEL_DIR="$OUT_ROOT/judge_model_snapshot"
OUT_DIR="$OUT_ROOT/judge_outputs"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[P4b][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi
if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty." >&2
    exit 1
fi
mkdir -p "$IN_DIR" "$MODEL_DIR" "$OUT_DIR"

on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[P4b][FAILURE] Exiting with code $rc. Logs preserved under $OUT_ROOT." >&2
        echo "  >>> DESTROY MI300X vLLM DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[P4b] Stage 0/2: ROCm/vLLM/disk/privacy preflight, pulling verified 4-arm P4a inputs, and pre-downloading 72B weights..."
"$PYTHON_BIN" - "$RESULTS_REPO" "$RESULTS_REV" "$P4A_RUN_ID" "$IN_DIR" "$JUDGE_MODEL" "$MODEL_DIR" "$ALLOW_NON_ROCM" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import hashlib, json, re, shutil, sys, torch, vllm
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from src.evals.judge_72b import GEMMA_ARMS

repo_id, rev, p4a_run_id, in_dir_s, judge_model, model_dir_s, allow_non_rocm_s = sys.argv[1:8]
in_dir, model_dir = Path(in_dir_s), Path(model_dir_s)
allow_non_rocm = allow_non_rocm_s == "1"

if not re.match(r"^[0-9a-f]{40}$", rev):
    raise SystemExit(f"FATAL: RESULTS_REV must be an immutable 40-char commit SHA, got '{rev}'.")
if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected for vLLM 72B!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime (`torch.version.hip` is None).")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("FATAL: Native BF16 not supported.")
free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
free_disk_gb = shutil.disk_usage(model_dir).free / (1024 ** 3)
print(
    f"  Env: GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | free_vram={free_vram_gb:.1f} GiB | "
    f"free_disk={free_disk_gb:.1f} GiB | torch={torch.__version__} | vllm={vllm.__version__}"
)
if free_vram_gb < 170.0:
    raise SystemExit(f"FATAL: Need >=170 GiB free VRAM for BF16 72B, found {free_vram_gb:.1f} GiB.")
if free_disk_gb < 180.0:
    raise SystemExit(f"FATAL: Need >=180 GiB free disk for Qwen2.5-72B weights, found {free_disk_gb:.1f} GiB.")

api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC! Aborting.")

prefix = f"runs/{p4a_run_id}/"
manifest_src = hf_hub_download(
    repo_id=repo_id, filename=f"{prefix}p4a_artifact_manifest.json", repo_type="dataset", revision=rev, force_download=True
)
manifest = json.loads(Path(manifest_src).read_text(encoding="utf-8"))
if not manifest.get("is_complete_gold_100"):
    raise SystemExit("FATAL: Refusing to run production P4b judge on incomplete/preview P4a run!")

# Require ALL 4 exact whitelisted Gemma arm files (never count transcripts toward arm minimum — Codex M2!)
required_files = {f"gold_p1_predictions_{a}.jsonl" for a in GEMMA_ARMS}
pulled_arms = set()
for remote_p, exp_sha in manifest["files"].items():
    fname = Path(remote_p).name
    if fname in required_files or fname == "gold_asr_transcripts.jsonl":
        dl = hf_hub_download(repo_id=repo_id, filename=remote_p, repo_type="dataset", revision=rev, force_download=True)
        dst = in_dir / fname
        shutil.copy2(dl, dst)
        got_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if got_sha != exp_sha:
            raise SystemExit(f"FATAL: SHA-256 mismatch on {remote_p}@{rev}")
        if fname in required_files:
            pulled_arms.add(fname)
        print(f"  ✓ Verified input {fname} (SHA-256={got_sha[:16]})")

missing = sorted(required_files - pulled_arms)
if missing:
    raise SystemExit(f"FATAL: Missing required P4a Gemma arm prediction files: {missing}")

# Pre-download pinned 72B weights OUTSIDE the Stage 1 timeout (Claude M8 / Codex M13!)
judge_rev = api.repo_info(repo_id=judge_model, repo_type="model").sha
print(f"  Downloading {judge_model}@{judge_rev[:12]} (~145 GB) outside Stage 1 timeout...")
snapshot_download(repo_id=judge_model, revision=judge_rev, local_dir=str(model_dir))
(model_dir / "resolved_revision.txt").write_text(judge_rev, encoding="utf-8")
print(f"  ✓ Downloaded pinned 72B snapshot {judge_model}@{judge_rev[:12]}")
EOF

echo ""
echo "[P4b] Stage 1/2: Running Qwen/Qwen2.5-72B-Instruct BF16 few-shot ref + blinded cross-family judge..."
timeout "$STAGE_TIMEOUT_SEC" "$PYTHON_BIN" -u -m src.evals.judge_72b \
    --mode judge_vllm \
    --eval-dir "$IN_DIR" \
    --output-dir "$OUT_DIR" \
    --judge-model "$MODEL_DIR" \
    --seed "$SEED" \
    2>&1 | tee "$OUT_ROOT/p4b_judge.log"

echo ""
echo "[P4b] Stage 2/2: Uploading Phase P4b judge verdicts, 72B ref & human CSV + forced-fresh SHA-256 verification..."
"$PYTHON_BIN" - "$RESULTS_REPO" "$P4A_RUN_ID" "$RESULTS_REV" "$OUT_DIR" "$OUT_ROOT/p4b_judge.log" "$MODEL_DIR/resolved_revision.txt" "$JUDGE_MODEL" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, p4a_run_id, p4a_rev = sys.argv[1], sys.argv[2], sys.argv[3]
out_dir, judge_log = Path(sys.argv[4]), Path(sys.argv[5])
judge_rev = Path(sys.argv[6]).read_text(encoding="utf-8").strip()
judge_model = sys.argv[7]

api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC! Aborting upload.")

# Record human-readable judge model ID + exact 40-char SHA in summary before upload
sum_p = out_dir / "p4b_judge_summary.json"
sum_obj = json.loads(sum_p.read_text(encoding="utf-8"))
sum_obj["judge_model"] = judge_model
sum_obj["judge_model_revision"] = judge_rev
sum_obj["p4a_commit_oid"] = p4a_rev
sum_p.write_text(json.dumps(sum_obj, ensure_ascii=False, indent=2), encoding="utf-8")

prefix = f"runs/{p4a_run_id}/judge_72b/"
ops = []
expected_hashes = {}

for fp in sorted(out_dir.rglob("*")):
    if fp.is_file():
        rel = fp.relative_to(out_dir).as_posix()
        remote_p = f"{prefix}{rel}"
        ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(fp)))
        expected_hashes[remote_p] = hashlib.sha256(fp.read_bytes()).hexdigest()

if judge_log.exists() and judge_log.stat().st_size > 0:
    remote_p = f"{prefix}p4b_judge.log"
    ops.append(CommitOperationAdd(path_in_repo=remote_p, path_or_fileobj=str(judge_log)))
    expected_hashes[remote_p] = hashlib.sha256(judge_log.read_bytes()).hexdigest()

manifest_p = out_dir / "p4b_artifact_manifest.json"
manifest_p.write_text(
    json.dumps(
        {"p4a_run_id": p4a_run_id, "p4a_commit_oid": p4a_rev, "judge_model": judge_model, "judge_model_revision": judge_rev, "files": expected_hashes},
        ensure_ascii=False, indent=2,
    ),
    encoding="utf-8",
)
m_remote = f"{prefix}p4b_artifact_manifest.json"
ops.append(CommitOperationAdd(path_in_repo=m_remote, path_or_fileobj=str(manifest_p)))
expected_hashes[m_remote] = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

ci = api.create_commit(
    repo_id=repo_id, repo_type="dataset", operations=ops,
    commit_message=f"Publish verified Phase P4b Qwen2.5-72B judge & few-shot ref ({p4a_run_id})",
)
commit_oid = getattr(ci, "oid", None)
if not commit_oid or len(str(commit_oid)) != 40:
    raise SystemExit(f"FATAL: HF create_commit did not return a valid 40-char commit OID: {commit_oid!r}")

for remote_p, exp_sha in expected_hashes.items():
    dl = hf_hub_download(
        repo_id=repo_id, filename=remote_p, repo_type="dataset", revision=commit_oid, force_download=True
    )
    got_sha = hashlib.sha256(Path(dl).read_bytes()).hexdigest()
    if got_sha != exp_sha:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {remote_p}@{commit_oid}: {got_sha} != {exp_sha}")

print(f"✓ Verified ALL {len(expected_hashes)} remote P4b files SHA-256@{commit_oid} -> https://huggingface.co/datasets/{repo_id}:{prefix}")
print(f"P4B_COMMIT_OID={commit_oid}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ PHASE P4b COMPLETE & VERIFIED OFF-INSTANCE!"
echo "  >>> DESTROY YOUR MI300X vLLM DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
