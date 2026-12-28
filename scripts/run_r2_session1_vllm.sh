#!/usr/bin/env bash
# Round-2 Session 1 (MI300X vLLM 0.29.0):
#   1. Generate P2-v2 broader-phrasing paired dataset (`--phrasing-profile v2`, pinned Gemma-3-27B,
#      4500/500/500, excluding BOTH Gold-100 and frozen Dev-60 prompts) -> atomic push + remote SHA-256
#      verification to private `Ved-iitm/marwari-farmer-sft-5k-v2`.
#   2. Validate repaired 6-shot `Qwen/Qwen2.5-72B-Instruct` (constrained JSON schema + pinned revision)
#      strictly on ALL 500 synthetic P2 v1 `synth_test.jsonl` rows (ZERO Gold-100 access; fail-closed
#      unless clean & noisy overall `protocol_complete_rate >= 0.98` and every locked intent >= 0.90)
#      -> emit & verify `qwen72b_synth_validation_receipt.json` required by Gold-100!
#
# Usage inside tmux on MI300X vLLM droplet:
#   tmux new -s r2_s1 'bash scripts/run_r2_session1_vllm.sh'

set -euo pipefail

[[ -d /opt/vllm-venv/bin ]] && export PATH="/opt/vllm-venv/bin:$PATH"
export GLOO_SOCKET_IFNAME="lo"
export NCCL_SOCKET_IFNAME="lo"
export VLLM_HOST_IP="127.0.0.1"
export MASTER_ADDR="127.0.0.1"
export HF_HUB_DISABLE_TELEMETRY=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
if [[ "$ALLOW_DIRTY" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
    echo "FATAL: Git working tree is dirty! Commit and push before launching MI300X (or set ALLOW_DIRTY=1 for local testing only)." >&2
    exit 1
fi
GIT_FULL_SHA="$(git rev-parse HEAD)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "/opt/vllm-venv/bin/python" ]]; then
        PYTHON_BIN="/opt/vllm-venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

RUN_ID="${RUN_ID:-r2_s1_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_FULL_SHA:0:7}}"
TEACHER_MODEL="${TEACHER_MODEL:-google/gemma-3-27b-it}"
TEACHER_REV="${TEACHER_REV:-005ad3404e59d6023443cb575daa05336842228a}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct}"
JUDGE_REV="${JUDGE_REV:-495f39366efef23836d0cfae4fbe635880d2be31}"
P2_V1_REPO="${P2_V1_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
P2_V1_REV="${P2_V1_REV:-e01db5acc66405b684309ec7bbd44c844d580943}"
P2_V2_REPO="${P2_V2_REPO:-Ved-iitm/marwari-farmer-sft-5k-v2}"
RESULTS_REPO="${RESULTS_REPO:-Ved-iitm/marwari-voice-r2-results}"
P1_ASR_REPO="${P1_ASR_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
P1_ASR_REV="${P1_ASR_REV:-7ce3f5dfa47295de1229d1fceef397a63d374a82}"
GOLD_PROMPTS="${GOLD_PROMPTS:-marwari_gold_eval_kit/marwari_gold_100_prompts.jsonl}"
DEV60_PROMPTS="${DEV60_PROMPTS:-dev60_eval_kit/marwari_dev_60_prompts.jsonl}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"
N_TRAIN="${N_TRAIN:-4500}"
N_VAL="${N_VAL:-500}"
N_SYNTH_TEST="${N_SYNTH_TEST:-500}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SEED="${SEED:-42}"
SKIP_P2_V2="${SKIP_P2_V2:-0}"
SKIP_72B_SYNTH="${SKIP_72B_SYNTH:-0}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ "$SKIP_P2_V2" == "1" && "$SKIP_72B_SYNTH" == "1" ]]; then
    echo "FATAL: Both SKIP_P2_V2=1 and SKIP_72B_SYNTH=1 were set (no-op Session 1 run forbidden)." >&2
    exit 1
fi

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[R2-S1][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi
if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty." >&2
    exit 1
fi
if [[ ! -f "$GOLD_PROMPTS" ]]; then
    echo "FATAL: Gold leakage exclusion file missing on droplet: $GOLD_PROMPTS" >&2
    exit 1
fi
if [[ ! -f "$DEV60_PROMPTS" ]]; then
    echo "FATAL: Frozen Dev-60 exclusion file missing on droplet: $DEV60_PROMPTS" >&2
    exit 1
fi
mkdir -p "$OUT_ROOT/p2_v2" "$OUT_ROOT/p2_v1_synth" "$OUT_ROOT/qwen72b_synth_val"

TMP_DIRS=()
on_exit() {
    local rc=$?
    for td in "${TMP_DIRS[@]:-}"; do
        [[ -n "$td" && -d "$td" ]] && rm -rf "$td"
    done
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[R2-S1][FAILURE] Exiting with code $rc. Logs preserved under $OUT_ROOT." >&2
        echo "  >>> DESTROY MI300X vLLM DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[R2-S1] Stage 0/2: ROCm/vLLM/disk/VRAM/HF preflight (git=${GIT_FULL_SHA})..."
"$PYTHON_BIN" - "$P2_V2_REPO" "$RESULTS_REPO" "$P2_V1_REPO" "$P2_V1_REV" "$P1_ASR_REPO" "$P1_ASR_REV" \
              "$TEACHER_MODEL" "$TEACHER_REV" "$JUDGE_MODEL" "$JUDGE_REV" "$OUT_ROOT" "$GIT_FULL_SHA" "$ALLOW_NON_ROCM" "$ALLOW_DIRTY" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import hashlib, json, os, re, shutil, sys, torch, vllm
from pathlib import Path
from huggingface_hub import hf_hub_download
from src.data.synth_farmer import verify_dataset_hub_write_access
from src.evals.run_r2_eval import verify_frozen_scorer_hashes

(
    p2_v2_repo, res_repo, p2_v1_repo, p2_v1_rev, p1_repo, p1_rev,
    teacher_model, teacher_rev, judge_model, judge_rev, out_root_s, git_sha, allow_non_rocm_s, allow_dirty_s,
) = sys.argv[1:15]
out_root = Path(out_root_s)
allow_non_rocm = allow_non_rocm_s == "1"
allow_dirty = allow_dirty_s == "1"

for lbl, sha in (
    ("P2_V1_REV", p2_v1_rev),
    ("P1_ASR_REV", p1_rev),
    ("TEACHER_REV", teacher_rev),
    ("JUDGE_REV", judge_rev),
    ("GIT_FULL_SHA", git_sha),
):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"FATAL: {lbl} must be 40-char SHA, got {sha!r}")

scorer_hashes = verify_frozen_scorer_hashes()

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime.")
free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)

hf_cache_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
hf_cache_root.mkdir(parents=True, exist_ok=True)
free_out_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
free_hf_gb = shutil.disk_usage(hf_cache_root).free / (1024 ** 3)
print(
    f"  Env: GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | vram={free_vram_gb:.1f} GiB | "
    f"disk(out)={free_out_gb:.1f} GiB | disk(hf_cache={hf_cache_root})={free_hf_gb:.1f} GiB | vllm={vllm.__version__}"
)
if free_vram_gb < 170.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=170 GiB free VRAM for BF16 72B, got {free_vram_gb:.1f} GiB.")
if min(free_out_gb, free_hf_gb) < 220.0 and not allow_non_rocm:
    raise SystemExit(
        f"FATAL: Need >=220 GiB free disk on BOTH out_root ({free_out_gb:.1f}) and HF cache ({free_hf_gb:.1f})."
    )

verify_dataset_hub_write_access(p2_v2_repo, private=True)
verify_dataset_hub_write_access(res_repo, private=True)

p1_err = hf_hub_download(repo_id=p1_repo, filename="artifacts/heldout_val_asr_errors.jsonl", repo_type="model", revision=p1_rev, force_download=True)
shutil.copy2(p1_err, out_root / "heldout_val_asr_errors.jsonl")
got_p1_sha = hashlib.sha256((out_root / "heldout_val_asr_errors.jsonl").read_bytes()).hexdigest()
if not got_p1_sha.startswith("8650ad739e299461"):
    raise SystemExit(f"FATAL: P1 heldout_val_asr_errors.jsonl SHA mismatch: {got_p1_sha}")

st = hf_hub_download(repo_id=p2_v1_repo, filename="synth_test.jsonl", repo_type="dataset", revision=p2_v1_rev, force_download=True)
shutil.copy2(st, out_root / "p2_v1_synth" / "synth_test.jsonl")

prov = {
    "git_sha": git_sha,
    "allow_dirty": allow_dirty,
    "teacher_model": teacher_model,
    "teacher_rev": teacher_rev,
    "judge_model": judge_model,
    "judge_rev": judge_rev,
    "p2_v1_repo": p2_v1_repo,
    "p2_v1_rev": p2_v1_rev,
    "p1_asr_repo": p1_repo,
    "p1_asr_rev": p1_rev,
    "vllm_version": vllm.__version__,
    "torch_version": torch.__version__,
    "scorer_hashes": scorer_hashes,
}
(out_root / "run_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
print(f"  ✓ Verified scorer hashes, P1 val errors ({got_p1_sha[:16]}), and P2 v1 synth_test@{p2_v1_rev[:12]}")
EOF

if [[ "$SKIP_P2_V2" != "1" ]]; then
    echo ""
    echo "[R2-S1] Stage 1/2: 24-row P2-v2 smoke gate + full P2-v2 generation (4500/500/500, phrasing=v2)..."
    SMOKE_DIR="$(mktemp -d /tmp/r2_p2v2_smoke_XXXXXX)"
    TMP_DIRS+=("$SMOKE_DIR")
    "$PYTHON_BIN" -u -m src.data.synth_farmer \
        --backend vllm \
        --phrasing-profile v2 \
        --model-id "$TEACHER_MODEL" \
        --model-revision "$TEACHER_REV" \
        --gold-jsonl "$GOLD_PROMPTS" \
        --extra-exclude-jsonl "$DEV60_PROMPTS" \
        --asr-errors-jsonl "$OUT_ROOT/heldout_val_asr_errors.jsonl" \
        --n-train 12 --n-val 6 --n-synth-test 6 \
        --batch-size 24 --max-tokens "$MAX_TOKENS" --max-rounds 3 --seed "$SEED" \
        --output-dir "$SMOKE_DIR" 2>&1 | tee "$OUT_ROOT/p2_v2_smoke.log"
    rm -rf "$SMOKE_DIR"

    "$PYTHON_BIN" -u -m src.data.synth_farmer \
        --backend vllm \
        --phrasing-profile v2 \
        --model-id "$TEACHER_MODEL" \
        --model-revision "$TEACHER_REV" \
        --gold-jsonl "$GOLD_PROMPTS" \
        --extra-exclude-jsonl "$DEV60_PROMPTS" \
        --asr-errors-jsonl "$OUT_ROOT/heldout_val_asr_errors.jsonl" \
        --n-train "$N_TRAIN" --n-val "$N_VAL" --n-synth-test "$N_SYNTH_TEST" \
        --batch-size "$BATCH_SIZE" --max-tokens "$MAX_TOKENS" --max-rounds 7 --seed "$SEED" \
        --output-dir "$OUT_ROOT/p2_v2" \
        --push-to-hub --hub-repo "$P2_V2_REPO" \
        2>&1 | tee "$OUT_ROOT/p2_v2_synth.log"

    "$PYTHON_BIN" - "$P2_V2_REPO" "$OUT_ROOT/p2_v2" "$TEACHER_REV" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, out_dir, exp_teacher_rev = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
report = json.loads((out_dir / "generation_report.json").read_text(encoding="utf-8"))
if report.get("complete") is not True:
    raise SystemExit("FATAL: P2-v2 generation_report.json complete != True")
if report.get("teacher_model_revision") != exp_teacher_rev:
    raise SystemExit(f"FATAL: P2-v2 teacher_model_revision mismatch: {report.get('teacher_model_revision')}")
receipt = json.loads((out_dir / "hub_publish_receipt.json").read_text(encoding="utf-8"))
commit_oid = str(receipt["hub_commit_oid"])
manifest = json.loads((out_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
for fname in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json"):
    dl = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", revision=commit_oid, force_download=True)
    got = hashlib.sha256(Path(dl).read_bytes()).hexdigest()
    exp = manifest["files"][fname]["sha256"]
    if got != exp:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on P2-v2 {fname}@{commit_oid}")
print(f"✓ Verified ALL 4 remote P2-v2 files@{commit_oid} -> https://huggingface.co/datasets/{repo_id}")
print(f"P2_V2_COMMIT_OID={commit_oid}")
EOF
fi

if [[ "$SKIP_72B_SYNTH" != "1" ]]; then
    echo ""
    echo "[R2-S1] Stage 2/2: Validating repaired 6-shot Qwen2.5-72B on ALL 500 synthetic synth_test.jsonl rows (gate>=0.98, max_model_len=${MAX_MODEL_LEN})..."
    set +e
    "$PYTHON_BIN" -u -m src.evals.judge_72b \
        --mode validate_72b_ref_synth \
        --judge-model "$JUDGE_MODEL" \
        --model-revision "$JUDGE_REV" \
        --max-model-len "$MAX_MODEL_LEN" \
        --synth-jsonl "$OUT_ROOT/p2_v1_synth/synth_test.jsonl" \
        --max-synth-rows 0 \
        --min-protocol-complete-rate 0.98 \
        --min-per-intent-protocol-rate 0.90 \
        --output-dir "$OUT_ROOT/qwen72b_synth_val" \
        --seed "$SEED" \
        2>&1 | tee "$OUT_ROOT/qwen72b_synth_val.log"
    V72_RC=${PIPESTATUS[0]}
    set -e

    if [[ "$V72_RC" -ne 0 ]]; then
        echo "[R2-S1][WARN] 72B synthetic validation failed (rc=${V72_RC}); uploading diagnostic artifacts before exiting..." >&2
        "$PYTHON_BIN" - "$RESULTS_REPO" "$RUN_ID" "$OUT_ROOT/qwen72b_synth_val" "$OUT_ROOT/qwen72b_synth_val.log" "$OUT_ROOT/run_provenance.json" <<'FAILEOF' || true
import sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

repo_id, run_id, out_dir, log_p, prov_p = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
api = HfApi()
if getattr(api.repo_info(repo_id=repo_id, repo_type="dataset"), "private", False):
    prefix = f"synth_validation_failed/{run_id}/"
    ops = []
    for fp in list(sorted(out_dir.glob("*"))) + [p for p in (log_p, prov_p) if p.exists()]:
        if fp.is_file():
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{fp.name}", path_or_fileobj=str(fp)))
    if ops:
        ci = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"Upload diagnostic failed 72B synth validation ({run_id})")
        print(f"Uploaded failed 72B synth diagnostics@{ci.oid} -> {repo_id}:{prefix}")
FAILEOF
        exit "$V72_RC"
    fi

    "$PYTHON_BIN" - "$RESULTS_REPO" "$RUN_ID" "$OUT_ROOT/qwen72b_synth_val" "$OUT_ROOT/qwen72b_synth_val.log" "$OUT_ROOT/run_provenance.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from src.evals.run_r2_eval import validate_72b_synth_receipt

repo_id, run_id, out_dir, log_p, prov_p = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
receipt_p = out_dir / "qwen72b_synth_validation_receipt.json"
validate_72b_synth_receipt(receipt_p, min_records=500)

api = HfApi()
info = api.repo_info(repo_id=repo_id, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: {repo_id} is PUBLIC!")
prefix = f"synth_validation/{run_id}/"
ops, expected = [], {}
for fp in list(sorted(out_dir.glob("*"))) + [p for p in (log_p, prov_p) if p.exists()]:
    if fp.is_file():
        rp = f"{prefix}{fp.name}"
        ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(fp)))
        expected[rp] = hashlib.sha256(fp.read_bytes()).hexdigest()
ci = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"Upload verified R2 72B full-500 synthetic validation ({run_id})")
oid = str(ci.oid)
for rp, exp in expected.items():
    dl = hf_hub_download(repo_id=repo_id, filename=rp, repo_type="dataset", revision=oid, force_download=True)
    if hashlib.sha256(Path(dl).read_bytes()).hexdigest() != exp:
        raise SystemExit(f"FATAL: Remote SHA mismatch on {rp}@{oid}")
print(f"✓ Verified ALL {len(expected)} 72B synth validation files@{oid}")
print(f"SYNTH_72B_COMMIT_OID={oid}")
EOF
fi

echo ""
echo "========================================================================"
echo "  ✓ ROUND-2 SESSION 1 (P2-v2 + Repaired 72B Full-500 Synth Gate) COMPLETE!"
echo "  >>> DESTROY YOUR MI300X vLLM DROPLET NOW TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
