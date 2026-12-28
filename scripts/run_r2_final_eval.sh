#!/usr/bin/env bash
# Round-2 Frozen Evaluation & Atomic Private HF Publication (Dev-60, Synth-Val, OR Single Gold-100 Release)
#
# Usage inside tmux on MI300X PyTorch droplet:
#   EVAL_SPLIT=dev60 ARM_MANIFEST=outputs/arm_manifest.json DEV_REPO=Ved-iitm/marwari-farmer-voice-dev-60 DEV_REVISION=<40-char-sha> NBEST_ARM=gemma_v2_realistic_s42 bash scripts/run_r2_final_eval.sh
#   EVAL_SPLIT=synth_val ARM_MANIFEST=outputs/arm_manifest.json SYNTH_VAL_JSONL=outputs/arm_d/val.jsonl bash scripts/run_r2_final_eval.sh
#   EVAL_SPLIT=gold100 ARM_MANIFEST=outputs/arm_manifest.json DEV_ABSTENTION_RECEIPT=outputs/dev60/dev_abstention_receipt.json bash scripts/run_r2_final_eval.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
if [[ "$ALLOW_DIRTY" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
    echo "FATAL: Git working tree is dirty! Commit and push before launching MI300X (or set ALLOW_DIRTY=1 for local testing only)." >&2
    exit 1
fi
GIT_FULL_SHA="$(git rev-parse HEAD)"

EVAL_SPLIT="${EVAL_SPLIT:?Set EVAL_SPLIT to dev60, synth_val, or gold100}"
ARM_MANIFEST="${ARM_MANIFEST:?Set ARM_MANIFEST to JSON list of pinned arm specs}"
RUN_ID="${RUN_ID:-r2_${EVAL_SPLIT}_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_FULL_SHA:0:7}}"
RESULTS_REPO="${RESULTS_REPO:-Ved-iitm/marwari-voice-r2-results}"
GOLD_REPO="${GOLD_REPO:-Ved-iitm/marwari-farmer-voice-eval-100}"
GOLD_REVISION="${GOLD_REVISION:-7759616a2a868d34e2c24e53e8cd262555dadc4b}"
DEV_REPO="${DEV_REPO:-Ved-iitm/marwari-farmer-voice-dev-60}"
DEV_REVISION="${DEV_REVISION:-}"
DEV_LOCAL_JSONL="${DEV_LOCAL_JSONL:-}"
EXPECTED_DEV_CANONICAL_SHA256="${EXPECTED_DEV_CANONICAL_SHA256:-29b3a70b028cb18a4c8559b820a45e3477570d4290cbacfd7725b59410f0821b}"
SYNTH_VAL_JSONL="${SYNTH_VAL_JSONL:-}"
P1_WHISPER_REPO="${P1_WHISPER_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
P1_WHISPER_REV="${P1_WHISPER_REV:-7ce3f5dfa47295de1229d1fceef397a63d374a82}"
NBEST_ARM="${NBEST_ARM:-}"
DEV_ABSTENTION_RECEIPT="${DEV_ABSTENTION_RECEIPT:-}"
DEV_SELECTION_RECEIPT="${DEV_SELECTION_RECEIPT:-}"
QWEN72B_SYNTH_RECEIPT="${QWEN72B_SYNTH_RECEIPT:-}"
REPAIRED_72B_P1_JSONL="${REPAIRED_72B_P1_JSONL:-}"
REPAIRED_72B_CLEAN_JSONL="${REPAIRED_72B_CLEAN_JSONL:-}"
EXTRA_WINNER_GROUP="${EXTRA_WINNER_GROUP:-}"
SKIP_NBEST="${SKIP_NBEST:-0}"
RESUME="${RESUME:-0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

case "$EVAL_SPLIT" in
    dev60|synth_val|gold100) ;;
    *)
        echo "FATAL: EVAL_SPLIT must be dev60, synth_val, or gold100, got '$EVAL_SPLIT'." >&2
        exit 1
        ;;
esac
if [[ "$EVAL_SPLIT" == "gold100" && "$SKIP_NBEST" != "1" && -z "$DEV_ABSTENTION_RECEIPT" ]]; then
    echo "FATAL: Gold-100 evaluation with N-best enabled requires DEV_ABSTENTION_RECEIPT from Dev-60!" >&2
    exit 1
fi
if [[ "$EVAL_SPLIT" == "dev60" && -z "$DEV_LOCAL_JSONL" && -z "$DEV_REVISION" ]]; then
    echo "FATAL: EVAL_SPLIT=dev60 requires pinned 40-char DEV_REVISION (or DEV_LOCAL_JSONL)." >&2
    exit 1
fi
if [[ "$EVAL_SPLIT" == "dev60" && "$SKIP_NBEST" != "1" && -z "$NBEST_ARM" ]]; then
    NBEST_ARM="auto_dev_best"
fi
if [[ "$EVAL_SPLIT" == "synth_val" && -z "$SYNTH_VAL_JSONL" ]]; then
    echo "FATAL: EVAL_SPLIT=synth_val requires SYNTH_VAL_JSONL." >&2
    exit 1
fi
if [[ "$RESUME" != "1" && -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty (set RESUME=1 to resume)." >&2
    exit 1
fi
mkdir -p "$OUT_ROOT/eval" "$OUT_ROOT/snapshots"

on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[R2-EVAL][FAILURE] Exiting with code $rc. Logs preserved under $OUT_ROOT." >&2
        echo "  >>> DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[R2-EVAL] Stage 0/2: ROCm/disk/VRAM/scorer-hash preflight & pinned Whisper P1 snapshot (git=${GIT_FULL_SHA})..."
python3 - "$RESULTS_REPO" "$P1_WHISPER_REPO" "$P1_WHISPER_REV" "$OUT_ROOT" "$EVAL_SPLIT" "$GIT_FULL_SHA" "$ALLOW_NON_ROCM" "$ALLOW_DIRTY" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import json, os, re, shutil, sys, torch
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from src.evals.run_r2_eval import verify_frozen_scorer_hashes
from src.slm.sft_gemma import native_bf16_supported

res_repo, p1_repo, p1_rev, out_root_s, eval_split, git_sha, allow_non_rocm_s, allow_dirty_s = sys.argv[1:9]
out_root = Path(out_root_s)
allow_non_rocm = allow_non_rocm_s == "1"
allow_dirty = allow_dirty_s == "1"

for lbl, sha in (("P1_WHISPER_REV", p1_rev), ("GIT_FULL_SHA", git_sha)):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"FATAL: {lbl} must be 40-char SHA, got {sha!r}")

scorer_hashes = verify_frozen_scorer_hashes()

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected!")
if not getattr(torch.version, "hip", None) and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime.")
if not native_bf16_supported():
    raise SystemExit("FATAL: Native BF16 not supported.")
free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
hf_cache_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
hf_cache_root.mkdir(parents=True, exist_ok=True)
free_out_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
free_hf_gb = shutil.disk_usage(hf_cache_root).free / (1024 ** 3)
print(
    f"  Env: GPU={torch.cuda.get_device_name(0)} | vram={free_vram_gb:.1f} GiB | "
    f"disk(out)={free_out_gb:.1f} GiB | disk(hf)={free_hf_gb:.1f} GiB"
)
if free_vram_gb < 40.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=40 GiB free VRAM, got {free_vram_gb:.1f} GiB.")
if min(free_out_gb, free_hf_gb) < 60.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=60 GiB free disk on BOTH out_root and HF cache.")

api = HfApi()
api.create_repo(repo_id=res_repo, repo_type="dataset", private=True, exist_ok=True)
info = api.repo_info(repo_id=res_repo, repo_type="dataset")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{res_repo}' is PUBLIC! Aborting.")
if eval_split != "synth_val":
    snapshot_download(repo_id=p1_repo, revision=p1_rev, local_dir=str(out_root / "snapshots" / "whisper_p1"))
(out_root / "run_provenance.json").write_text(
    json.dumps(
        {
            "git_sha": git_sha,
            "allow_dirty": allow_dirty,
            "eval_split": eval_split,
            "p1_whisper_rev": p1_rev,
            "scorer_hashes": scorer_hashes,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
print(f"  ✓ Verified frozen scorer hashes, private={info.private} {res_repo}, and pinned Whisper P1@{p1_rev[:12]}")
EOF

EXTRA_ARGS=()
if [[ "$EVAL_SPLIT" == "gold100" ]]; then
    EXTRA_ARGS+=(--gold-repo "$GOLD_REPO" --gold-revision "$GOLD_REVISION" --whisper-p1 "$OUT_ROOT/snapshots/whisper_p1")
elif [[ "$EVAL_SPLIT" == "dev60" ]]; then
    EXTRA_ARGS+=(--whisper-p1 "$OUT_ROOT/snapshots/whisper_p1" --expected-dev-canonical-sha256 "$EXPECTED_DEV_CANONICAL_SHA256")
    if [[ -n "$DEV_LOCAL_JSONL" ]]; then
        EXTRA_ARGS+=(--dev-local-jsonl "$DEV_LOCAL_JSONL")
    else
        EXTRA_ARGS+=(--dev-repo "$DEV_REPO" --dev-revision "$DEV_REVISION")
    fi
else
    EXTRA_ARGS+=(--synth-val-jsonl "$SYNTH_VAL_JSONL" --skip-nbest)
fi

[[ -n "$NBEST_ARM" ]] && EXTRA_ARGS+=(--nbest-arm-name "$NBEST_ARM")
[[ -n "$DEV_ABSTENTION_RECEIPT" ]] && EXTRA_ARGS+=(--dev-abstention-receipt-json "$DEV_ABSTENTION_RECEIPT")
[[ -n "$DEV_SELECTION_RECEIPT" ]] && EXTRA_ARGS+=(--dev-selection-receipt-json "$DEV_SELECTION_RECEIPT")
[[ -n "$QWEN72B_SYNTH_RECEIPT" ]] && EXTRA_ARGS+=(--qwen72b-synth-receipt-json "$QWEN72B_SYNTH_RECEIPT")
[[ -n "$REPAIRED_72B_P1_JSONL" ]] && EXTRA_ARGS+=(--repaired-72b-p1-jsonl "$REPAIRED_72B_P1_JSONL")
[[ -n "$REPAIRED_72B_CLEAN_JSONL" ]] && EXTRA_ARGS+=(--repaired-72b-clean-jsonl "$REPAIRED_72B_CLEAN_JSONL")
[[ -n "$EXTRA_WINNER_GROUP" ]] && EXTRA_ARGS+=(--extra-winner-group "$EXTRA_WINNER_GROUP")
[[ "$SKIP_NBEST" == "1" ]] && EXTRA_ARGS+=(--skip-nbest)
[[ "$RESUME" == "1" ]] && EXTRA_ARGS+=(--resume)

echo ""
echo "[R2-EVAL] Stage 1/2: Running Round-2 Evaluation Suite (${EVAL_SPLIT})..."
python3 -u -m src.evals.run_r2_eval \
    --eval-split "$EVAL_SPLIT" \
    --arm-manifest-json "$ARM_MANIFEST" \
    --batch-size "$BATCH_SIZE" \
    --device cuda \
    --dtype bfloat16 \
    --seed "$SEED" \
    --output-dir "$OUT_ROOT/eval" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT_ROOT/r2_eval.log"

echo ""
echo "[R2-EVAL] Stage 2/2: Atomic HF Hub upload & forced-fresh SHA-256 verification..."
python3 - "$RESULTS_REPO" "$EVAL_SPLIT" "$RUN_ID" "$OUT_ROOT/eval" "$OUT_ROOT/r2_eval.log" "$OUT_ROOT/preflight.log" "$OUT_ROOT/run_provenance.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, split_name, run_id = sys.argv[1], sys.argv[2], sys.argv[3]
eval_dir, eval_log, pre_log, prov_p = Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), Path(sys.argv[7])

api = HfApi()
if not getattr(api.repo_info(repo_id=repo_id, repo_type="dataset"), "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC!")

prefix = f"{split_name}/{run_id}/"
ops, expected = [], {}
for fp in sorted(eval_dir.rglob("*")):
    if fp.is_file():
        rp = f"{prefix}{fp.relative_to(eval_dir).as_posix()}"
        ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(fp)))
        expected[rp] = hashlib.sha256(fp.read_bytes()).hexdigest()
for lp in (eval_log, pre_log, prov_p):
    if lp.exists() and lp.stat().st_size > 0:
        rp = f"{prefix}logs/{lp.name}"
        ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp)))
        expected[rp] = hashlib.sha256(lp.read_bytes()).hexdigest()

man_p = eval_dir / "r2_artifact_manifest.json"
man_p.write_text(json.dumps({"run_id": run_id, "eval_split": split_name, "files": expected}, indent=2), encoding="utf-8")
m_rp = f"{prefix}r2_artifact_manifest.json"
ops.append(CommitOperationAdd(path_in_repo=m_rp, path_or_fileobj=str(man_p)))
expected[m_rp] = hashlib.sha256(man_p.read_bytes()).hexdigest()

ci = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"Publish verified Round-2 {split_name} eval ({run_id})")
oid = str(ci.oid)
for rp, exp in expected.items():
    dl = hf_hub_download(repo_id=repo_id, filename=rp, repo_type="dataset", revision=oid, force_download=True)
    if hashlib.sha256(Path(dl).read_bytes()).hexdigest() != exp:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {rp}@{oid}")
print(f"✓ Verified ALL {len(expected)} remote files@{oid} -> https://huggingface.co/datasets/{repo_id}:{prefix}")
print(f"R2_EVAL_COMMIT_OID={oid}")
EOF

echo ""
echo "========================================================================"
echo "  ✓ ROUND-2 ${EVAL_SPLIT} EVALUATION COMPLETE & REMOTE SHA-256 VERIFIED ON HF!"
echo "  >>> VERIFY OFF-INSTANCE ON UBUNTU & DESTROY DROPLET TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
