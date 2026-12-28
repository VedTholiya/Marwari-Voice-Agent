#!/usr/bin/env bash
# Round-2b Post-Hoc Exploratory Replication (MI300X ROCm PyTorch)
# Strictly separated from the frozen preregistered Round-2 release (@9e1511c85a39).
#
# Trains & remotely SHA-verifies 7 new Gemma-3-4B adapters (exact 846 steps):
#   - Arm D (`gemma_v1_realistic`) s43, s44 -> completes 3-seed Arm D
#   - Arm F (`gemma_v2_realistic`) s43, s44 -> completes 3-seed Arm F
#   - Arm D-random (`gemma_v1_realistic_random`) s42, s43, s44 -> 3-seed matched ~17.9% CER
#     uniform random Devanagari edits with IDENTICAL 316 clarify relabels & train_targets_sha256
# Runs a Dev-60 environment parity probe on frozen `gemma_v1_realistic_s42` BEFORE training,
# evaluates all 7 new adapters on frozen Dev-60 (@925ce07ba4c9) & frozen Gold-100 (@407a4045c7cb),
# and atomically publishes an explicit artifact inventory under `posthoc_r2b/<RUN_ID>/`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
if [[ "$ALLOW_DIRTY" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
    echo "FATAL: Git working tree is dirty! Commit and push before launching MI300X." >&2
    exit 1
fi
GIT_FULL_SHA="$(git rev-parse HEAD)"

RESUME="${RESUME:-0}"
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

# Fail-closed RESUME contract (Codex B2, m1; Claude M3): RESUME=1 MUST target an existing RUN_ID/OUT_ROOT!
if [[ "$RESUME" == "1" ]]; then
    if [[ -z "${RUN_ID:-}" && -z "${OUT_ROOT:-}" ]]; then
        echo "FATAL: RESUME=1 requires explicit RUN_ID or OUT_ROOT pointing to an existing run directory!" >&2
        exit 1
    fi
    RUN_ID="${RUN_ID:-$(basename "$OUT_ROOT")}"
    OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"
    if [[ ! -d "$OUT_ROOT" || ! -f "$OUT_ROOT/run_provenance.json" ]]; then
        echo "FATAL: RESUME=1 target '$OUT_ROOT' does not exist or is missing run_provenance.json!" >&2
        exit 1
    fi
else
    RUN_ID="${RUN_ID:-r2b_posthoc_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_FULL_SHA:0:7}}"
    OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"
    if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
        echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty (set RESUME=1 with explicit RUN_ID to resume)." >&2
        exit 1
    fi
fi

# Immutable pinned revisions & hyperparameters (non-overridable to prevent drift; Claude M5, Minor OID)
HF_USER="Ved-iitm"
RESULTS_REPO="Ved-iitm/marwari-voice-r2-results"
P2_V1_REPO="Ved-iitm/marwari-farmer-sft-5k"
P2_V1_REV="e01db5acc66405b684309ec7bbd44c844d580943"
P2_V2_REPO="Ved-iitm/marwari-farmer-sft-5k-v2"
P2_V2_REV="6e2257e1436bf20646cc557703d31617f07c1f7b"
P1_ASR_REPO="Ved-iitm/whisper-v3-turbo-marwari-vaani"
P1_ASR_REV="7ce3f5dfa47295de1229d1fceef397a63d374a82"
GEMMA_BASE="google/gemma-3-4b-it"
GEMMA_REV="093f9f388b31de276ce2de164bdc2081324b9767"
GOLD_R2_REV="407a4045c7cb4f09cf086016e1041ba038b9a9c7"
GOLD_R2_PREFIX="gold100/r2_gold100_20261228_e70e7be/"
DEV_R2_REV="925ce07ba4c9433cd921e22b842344663d7bb968"
DEV_R2_PREFIX="dev60/r2_dev60_nbest_20261228_e70e7be/"
GOLD_PROMPTS="marwari_gold_eval_kit/marwari_gold_100_prompts.jsonl"

BATCH_SIZE=8
GRAD_ACCUM=2
EPOCHS=3
LR="2e-4"
LORA_R=32
LORA_ALPHA=64
EVAL_BATCH_SIZE=32

mkdir -p "$OUT_ROOT/data" "$OUT_ROOT/runs" "$OUT_ROOT/baseline_dev60" "$OUT_ROOT/baseline_gold100" "$OUT_ROOT/eval_dev60" "$OUT_ROOT/eval_gold100"
LEDGER_JSONL="$OUT_ROOT/published_adapters_r2b_ledger.jsonl"

on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[R2b-POSTHOC][FAILURE] Exiting with code $rc. Logs preserved under $OUT_ROOT." >&2
        echo "  >>> DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[R2b-POSTHOC] Stage 0/3: Preflight (MI300X/VRAM/disk/HF-write/Gemma-access/scorer-hashes + baselines)..."
python3 - "$OUT_ROOT" "$RESULTS_REPO" "$P2_V1_REPO" "$P2_V1_REV" "$P2_V2_REPO" "$P2_V2_REV" \
          "$P1_ASR_REPO" "$P1_ASR_REV" "$GEMMA_BASE" "$GEMMA_REV" "$GOLD_R2_REV" "$GOLD_R2_PREFIX" \
          "$DEV_R2_REV" "$DEV_R2_PREFIX" "$GOLD_PROMPTS" "$GIT_FULL_SHA" "$RESUME" "$ALLOW_NON_ROCM" "$ALLOW_DIRTY" <<'PYEOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import hashlib, json, os, platform, re, shutil, sys, torch
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from src.evals.run_r2_eval import verify_frozen_scorer_hashes
from src.evals.run_r2b_posthoc import (
    PINNED_BASELINE_SUMMARY_SHA256,
    REQUIRED_BASELINE_ARMS,
    _runtime_versions,
    verify_baseline_trace_blob_sha1,
)
from src.slm.sft_gemma import native_bf16_supported

(
    out_root_s, res_repo, p2_v1_repo, p2_v1_rev, p2_v2_repo, p2_v2_rev,
    p1_repo, p1_rev, gemma_base, gemma_rev, gold_rev, gold_pref,
    dev_rev, dev_pref, gold_prompts_s, git_sha, resume_s, allow_non_rocm_s, allow_dirty_s,
) = sys.argv[1:20]
out_root = Path(out_root_s)
is_resume = resume_s == "1"
allow_non_rocm = allow_non_rocm_s == "1"

for lbl, sha in (
    ("P2_V1_REV", p2_v1_rev), ("P2_V2_REV", p2_v2_rev), ("P1_ASR_REV", p1_rev),
    ("GEMMA_REV", gemma_rev), ("GOLD_R2_REV", gold_rev), ("DEV_R2_REV", dev_rev), ("GIT_FULL_SHA", git_sha),
):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"FATAL: {lbl} must be 40-char SHA, got {sha!r}")

gold_p = Path(gold_prompts_s)
if not gold_p.exists():
    raise SystemExit(f"FATAL: Missing GOLD_PROMPTS file: {gold_p}")
gold_lines = [l for l in gold_p.read_text(encoding="utf-8").splitlines() if l.strip()]
if len(gold_lines) != 100:
    raise SystemExit(f"FATAL: Expected 100 rows in {gold_p}, got {len(gold_lines)}")

scorer_hashes = verify_frozen_scorer_hashes()
if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected!")
if not getattr(torch.version, "hip", None) and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime.")
gpu_name = torch.cuda.get_device_name(0)
if "MI300X" not in gpu_name.upper() and not allow_non_rocm:
    raise SystemExit(f"FATAL: Expected AMD MI300X GPU, got {gpu_name!r}.")
if not native_bf16_supported():
    raise SystemExit("FATAL: Native BF16 not supported.")

free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
hf_cache_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
hf_cache_root.mkdir(parents=True, exist_ok=True)
free_out_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
free_hf_gb = shutil.disk_usage(hf_cache_root).free / (1024 ** 3)
min_disk_gb = 30.0 if is_resume else 80.0
print(
    f"  Env: GPU={gpu_name} | vram={free_vram_gb:.1f} GiB | "
    f"disk(out)={free_out_gb:.1f} GiB | disk(hf)={free_hf_gb:.1f} GiB | versions={_runtime_versions()}"
)
if free_vram_gb < 40.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=40 GiB free VRAM, got {free_vram_gb:.1f} GiB.")
if min(free_out_gb, free_hf_gb) < min_disk_gb and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >={min_disk_gb:.0f} GiB free disk on BOTH out_root and HF cache.")

# Verify HF gated Gemma actual file download access + results dataset privacy + ALL 7 private adapter repo pre-checks
api = HfApi()
gemma_info = api.repo_info(repo_id=gemma_base, repo_type="model", revision=gemma_rev)
if str(gemma_info.sha) != gemma_rev:
    raise SystemExit(f"FATAL: Gated Gemma revision mismatch: {gemma_info.sha} != {gemma_rev}")
gemma_cfg = Path(hf_hub_download(repo_id=gemma_base, filename="config.json", repo_type="model", revision=gemma_rev))
if not gemma_cfg.exists() or gemma_cfg.stat().st_size == 0:
    raise SystemExit(f"FATAL: Failed gated file download check for {gemma_base}@{gemma_rev}")
if not getattr(api.repo_info(repo_id=res_repo, repo_type="dataset"), "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{res_repo}' is PUBLIC!")

target_adapter_repos = [
    "Ved-iitm/r2-gemma3-4b-v1-realistic-s43",
    "Ved-iitm/r2-gemma3-4b-v1-realistic-s44",
    "Ved-iitm/r2-gemma3-4b-v2-realistic-s43",
    "Ved-iitm/r2-gemma3-4b-v2-realistic-s44",
    "Ved-iitm/r2-gemma3-4b-v1-realistic-random-s42",
    "Ved-iitm/r2-gemma3-4b-v1-realistic-random-s43",
    "Ved-iitm/r2-gemma3-4b-v1-realistic-random-s44",
]
for repo in target_adapter_repos:
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
    rinfo = api.repo_info(repo_id=repo, repo_type="model")
    if not getattr(rinfo, "private", False):
        raise SystemExit(f"FATAL: Target adapter repo '{repo}' already exists as PUBLIC! Aborting BEFORE training.")
print(f"  ✓ Verified gated {gemma_base}@{gemma_rev[:12]} read access & private=True write access on all 7 adapter repos")

# Download pinned P2 v1, P2 v2, and P1 VAANI val errors
for repo, rev, dst in (
    (p2_v1_repo, p2_v1_rev, out_root / "data" / "p2_v1"),
    (p2_v2_repo, p2_v2_rev, out_root / "data" / "p2_v2"),
):
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("train.jsonl", "val.jsonl", "synth_test.jsonl"):
        if not (dst / fn).exists():
            p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", revision=rev)
            shutil.copyfile(p, dst / fn)

p1_dst = out_root / "data" / "heldout_val_asr_errors.jsonl"
if not p1_dst.exists():
    p1_err = hf_hub_download(repo_id=p1_repo, filename="artifacts/heldout_val_asr_errors.jsonl", repo_type="model", revision=p1_rev)
    shutil.copyfile(p1_err, p1_dst)
p1_sha = hashlib.sha256(p1_dst.read_bytes()).hexdigest()
if not p1_sha.startswith("8650ad739e299461"):
    raise SystemExit(f"FATAL: P1 heldout_val_asr_errors.jsonl SHA mismatch: {p1_sha}")

# Download & SHA-verify frozen Dev-60 & Gold-100 baselines
for split_lbl, rev, pref, dst in (
    ("dev60", dev_rev, dev_pref, out_root / "baseline_dev60"),
    ("gold100", gold_rev, gold_pref, out_root / "baseline_gold100"),
):
    req_files = ["round2_eval_summary.json", "asr_transcripts_and_nbest.jsonl"]
    for arm_name, _grp, _sd in REQUIRED_BASELINE_ARMS:
        req_files.append(f"p1_predictions_{arm_name}.jsonl")
        req_files.append(f"clean_predictions_{arm_name}.jsonl")
    for fn in req_files:
        if not (dst / fn).exists():
            dl = hf_hub_download(repo_id=res_repo, filename=pref + fn, repo_type="dataset", revision=rev, force_download=True)
            shutil.copyfile(dl, dst / fn)
    got_sum_sha = hashlib.sha256((dst / "round2_eval_summary.json").read_bytes()).hexdigest()
    if got_sum_sha != PINNED_BASELINE_SUMMARY_SHA256[split_lbl]:
        raise SystemExit(f"FATAL: Frozen {split_lbl} summary SHA mismatch: {got_sum_sha} != {PINNED_BASELINE_SUMMARY_SHA256[split_lbl]}")
    for arm_name, _grp, _sd in REQUIRED_BASELINE_ARMS:
        for fn in (f"p1_predictions_{arm_name}.jsonl", f"clean_predictions_{arm_name}.jsonl"):
            verify_baseline_trace_blob_sha1(dst / fn, split_lbl, fn)
    print(f"  ✓ Verified {len(req_files)} frozen {split_lbl} baseline files@{rev[:12]} (summary sha={got_sum_sha[:12]} + 22 pinned trace blob SHA-1s)")

prov_p = out_root / "run_provenance.json"
new_prov = {
    "study_phase": "round2b_posthoc_exploratory_replication",
    "git_sha": git_sha,
    "allow_dirty": allow_dirty_s == "1",
    "p2_v1_rev": p2_v1_rev,
    "p2_v2_rev": p2_v2_rev,
    "p1_asr_rev": p1_rev,
    "gold_r2_rev": gold_rev,
    "dev_r2_rev": dev_rev,
    "eval_batch_size": 32,
    "scorer_hashes": scorer_hashes,
    "runtime_versions": _runtime_versions(),
}
if is_resume:
    old_prov = json.loads(prov_p.read_text(encoding="utf-8"))
    for k in ("git_sha", "p2_v1_rev", "p2_v2_rev", "p1_asr_rev", "gold_r2_rev", "dev_r2_rev", "scorer_hashes"):
        if old_prov.get(k) != new_prov[k]:
            raise SystemExit(f"FATAL: RESUME=1 provenance mismatch on {k}: old={old_prov.get(k)!r} != current={new_prov[k]!r}")
    print("  ✓ RESUME=1 run_provenance.json verified unchanged")
else:
    prov_p.write_text(json.dumps(new_prov, indent=2) + "\n", encoding="utf-8")
print("  ✓ Stage 0 preflight passed!")
PYEOF

echo ""
echo "[R2b-POSTHOC] Stage 0b/3: Dev-60 environment parity probe on frozen gemma_v1_realistic_s42 (Claude M5)..."
if python3 - "$OUT_ROOT/dev60_parity_probe.json" <<'PYPROBE'
import json, sys
from pathlib import Path
from src.evals.run_r2b_posthoc import _runtime_versions
p = Path(sys.argv[1])
if not p.exists() or p.stat().st_size == 0:
    raise SystemExit(1)
try:
    d = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
if d.get("parity_passed") is not True:
    raise SystemExit(1)
if d.get("runtime_versions") != _runtime_versions():
    raise SystemExit(1)
if float(d.get("p1_item_match_rate", 0.0)) < 0.95 or float(d.get("clean_item_match_rate", 0.0)) < 0.95:
    raise SystemExit(1)
PYPROBE
then
    echo "  ✓ Reusing verified Dev-60 parity probe ($OUT_ROOT/dev60_parity_probe.json; parity_passed=true + matching runtime_versions)"
else
    rm -f "$OUT_ROOT/dev60_parity_probe.json" "$OUT_ROOT/dev60_parity_probe.json.tmp"
    python3 -u -m src.evals.run_r2b_posthoc \
        --dev60-parity-probe-only \
        --eval-split dev60 \
        --asr-jsonl "$OUT_ROOT/baseline_dev60/asr_transcripts_and_nbest.jsonl" \
        --baseline-eval-dir "$OUT_ROOT/baseline_dev60" \
        --dev60-parity-probe-out "$OUT_ROOT/dev60_parity_probe.json" \
        --batch-size "$EVAL_BATCH_SIZE" \
        --device cuda \
        --dtype bfloat16 \
        --seed 42 \
        2>&1 | tee "$OUT_ROOT/dev60_parity_probe.log"
    python3 - "$OUT_ROOT/dev60_parity_probe.json" <<'PYPROBE_POST'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists() or json.loads(p.read_text(encoding="utf-8")).get("parity_passed") is not True:
    raise SystemExit("FATAL: Dev-60 parity probe did not atomically write parity_passed=true!")
PYPROBE_POST
fi

echo ""
echo "[R2b-POSTHOC] Stage 1/3: Building & SHA-verifying deterministic Arm D, Arm F, and Arm D-random datasets..."
build_dataset_atomic_verified() {
    local name="$1"
    local mode="$2"
    local src_dir="$3"
    local dst_dir="$4"
    local report_name="$5"
    local group_key="$6"
    local extra_vaani="${7:-}"

    if python3 - "$dst_dir" "$report_name" "$group_key" <<'PYCHK'
import hashlib, json, os, sys
from pathlib import Path
from src.evals.run_r2b_posthoc import PINNED_R2B_DATASET_FILE_SHA256
d, rep_n, grp = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
exp_tr, exp_val = PINNED_R2B_DATASET_FILE_SHA256[grp]
if not (d / rep_n).exists() or not (d / "train.jsonl").exists() or not (d / "val.jsonl").exists():
    raise SystemExit(1)
try:
    rep = json.loads((d / rep_n).read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
if int(rep.get("gold_leakage_hits", -1)) != 0:
    raise SystemExit(1)
splits_rep = rep.get("splits") or {}
if (splits_rep.get("train") or {}).get("sha256") != exp_tr or (splits_rep.get("val") or {}).get("sha256") != exp_val:
    raise SystemExit(1)
got_tr = hashlib.sha256((d / "train.jsonl").read_bytes()).hexdigest()
got_val = hashlib.sha256((d / "val.jsonl").read_bytes()).hexdigest()
if got_tr != exp_tr or got_val != exp_val:
    raise SystemExit(1)
PYCHK
    then
        echo "  ✓ Verified existing ${name} dataset & JSON report match pinned train/val SHA-256"
        return 0
    fi

    local tmp_dir="${dst_dir}.tmp"
    rm -rf "$tmp_dir" "$dst_dir"
    if [[ -n "$extra_vaani" ]]; then
        python3 -m src.data.round2_noise \
            --mode "$mode" \
            --source-dir "$src_dir" \
            --vaani-val-errors-jsonl "$extra_vaani" \
            --output-dir "$tmp_dir" \
            --gold-jsonl "$GOLD_PROMPTS" \
            --seed 42
    else
        python3 -m src.data.round2_noise \
            --mode "$mode" \
            --source-dir "$src_dir" \
            --output-dir "$tmp_dir" \
            --gold-jsonl "$GOLD_PROMPTS" \
            --seed 42
    fi

    python3 - "$tmp_dir" "$report_name" "$group_key" <<'PYVER'
import hashlib, sys
from pathlib import Path
from src.evals.run_r2b_posthoc import PINNED_R2B_DATASET_FILE_SHA256
d, rep_n, grp = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
exp_tr, exp_val = PINNED_R2B_DATASET_FILE_SHA256[grp]
if not (d / rep_n).exists():
    raise SystemExit(f"FATAL: Missing {rep_n} in {d}")
got_tr = hashlib.sha256((d / "train.jsonl").read_bytes()).hexdigest()
got_val = hashlib.sha256((d / "val.jsonl").read_bytes()).hexdigest()
if got_tr != exp_tr or got_val != exp_val:
    raise SystemExit(f"FATAL: Built {grp} SHA mismatch! train={got_tr} (exp {exp_tr}), val={got_val} (exp {exp_val})")
print(f"  ✓ Pinned byte SHA-256 verified for {grp} (train={got_tr[:12]}, val={got_val[:12]})")
PYVER
    mv "$tmp_dir" "$dst_dir"
}

build_dataset_atomic_verified "Arm D" "vaani_realistic" "$OUT_ROOT/data/p2_v1" "$OUT_ROOT/data/arm_d" "realistic_noise_report.json" "gemma_v1_realistic" "$OUT_ROOT/data/heldout_val_asr_errors.jsonl"
build_dataset_atomic_verified "Arm F" "vaani_realistic" "$OUT_ROOT/data/p2_v2" "$OUT_ROOT/data/arm_f" "realistic_noise_report.json" "gemma_v2_realistic" "$OUT_ROOT/data/heldout_val_asr_errors.jsonl"
build_dataset_atomic_verified "Arm D-random" "arm_d_random" "$OUT_ROOT/data/arm_d" "$OUT_ROOT/data/arm_d_random" "arm_d_random_report.json" "gemma_v1_realistic_random"

train_and_push_r2b_arm() {
    local arm_label="$1"
    local arm_group="$2"
    local data_dir="$3"
    local data_rev="$4"
    local seed="$5"
    local hub_repo="$6"
    local exp_tr_sha="$7"
    local exp_val_sha="$8"
    local run_dir="$OUT_ROOT/runs/${arm_label}"

    # Strict JSON-parsed + FULL remote provenance-verified RESUME skip (Codex B2 + M2).
    # Exit code contract: 0=verified skip, 10=arm absent from ledger (proceed), any other code=FATAL abort!
    if [[ "$RESUME" == "1" && -f "$LEDGER_JSONL" ]]; then
        local skip_rc=0
        python3 - "$LEDGER_JSONL" "$arm_label" "$arm_group" "$seed" "$hub_repo" <<'PYSKIP' || skip_rc=$?
import json, sys
from pathlib import Path
from huggingface_hub import HfApi
from src.evals.run_r2b_posthoc import verify_single_r2b_adapter_provenance
ledger_p, want_name, want_grp, want_seed_s, want_repo = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
rows = []
for ln_no, raw_l in enumerate(ledger_p.read_text(encoding="utf-8").splitlines(), 1):
    if not raw_l.strip():
        continue
    try:
        rows.append(json.loads(raw_l))
    except Exception as exc:
        raise SystemExit(f"FATAL: Corrupted/truncated ledger JSON at {ledger_p}:{ln_no}: {exc}")
matches = [r for r in rows if r.get("name") == want_name]
if not matches:
    raise SystemExit(10)
rec = matches[-1]
if rec.get("adapter") != want_repo or not rec.get("adapter_revision"):
    raise SystemExit(f"FATAL: Ledger entry for {want_name} has mismatched adapter/revision: {rec!r}")
info = HfApi().repo_info(repo_id=want_repo, repo_type="model", revision=rec["adapter_revision"])
if not getattr(info, "private", False) or str(info.sha) != str(rec["adapter_revision"]):
    raise SystemExit(f"FATAL: Remote repo privacy/revision check failed for {want_name}@{rec['adapter_revision']}")
verify_single_r2b_adapter_provenance(
    {
        "name": want_name,
        "group": want_grp,
        "seed": int(want_seed_s),
        "adapter": want_repo,
        "adapter_revision": str(rec["adapter_revision"]),
    }
)
PYSKIP
        if [[ "$skip_rc" -eq 0 ]]; then
            echo "[R2b-SFT] Verified already-published remote adapter + full training provenance for ${arm_label} (RESUME=1 skip)"
            return 0
        elif [[ "$skip_rc" -ne 10 ]]; then
            echo "FATAL: RESUME=1 ledger/provenance verification failed for ${arm_label} (exit=${skip_rc}); refusing to silently retrain!" >&2
            return "$skip_rc"
        fi
    fi

    # Retry-push-only if local training already completed and passes full parity (Claude M4)
    local need_train=1
    if [[ -d "$run_dir/best_adapter" && -f "$run_dir/sft_metrics.json" ]]; then
        if python3 - "$arm_label" "$GEMMA_BASE" "$GEMMA_REV" "$data_rev" "$seed" "$exp_tr_sha" "$exp_val_sha" "$run_dir/sft_metrics.json" <<'PYLOC'
import json, sys
from pathlib import Path
arm_label, exp_m, exp_r, exp_ds, exp_sd, exp_tr, exp_vl, mp = sys.argv[1:9]
met = json.loads(Path(mp).read_text(encoding="utf-8"))
checks = [
    (met.get("model_id"), exp_m), (met.get("model_revision"), exp_r), (met.get("dataset_revision"), exp_ds),
    (met.get("input_field"), "noisy_asr"), (int(met.get("seed", -1)), int(exp_sd)),
    (int(met.get("global_opt_steps", -1)), 846), (int(met.get("selected_checkpoint_opt_step", -1)), 846),
    (met.get("checkpoint_select"), "final"), (met.get("train_targets_sha256"), exp_tr), (met.get("val_targets_sha256"), exp_vl),
]
if any(a != b for a, b in checks):
    raise SystemExit(1)
PYLOC
        then
            echo "[R2b-SFT] Local completed adapter for ${arm_label} passed parity -> skipping retrain, retrying HF push only!"
            need_train=0
        fi
    fi

    if [[ "$need_train" == "1" ]]; then
        echo ""
        echo "[R2b-SFT] Training ${arm_label} (group=${arm_group}, seed=${seed}, data_rev=${data_rev})..."
        python3 -u -m src.slm.sft_gemma \
            --mode lora_bf16 \
            --model-id "$GEMMA_BASE" \
            --model-revision "$GEMMA_REV" \
            --dtype bf16 \
            --device cuda \
            --train-jsonl "$data_dir/train.jsonl" \
            --val-jsonl "$data_dir/val.jsonl" \
            --gold-jsonl "$GOLD_PROMPTS" \
            --dataset-revision "$data_rev" \
            --input-field noisy_asr \
            --checkpoint-select final \
            --max-seq-len 1024 \
            --fail-on-drop \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --grad-accum "$GRAD_ACCUM" \
            --lr "$LR" \
            --lora-r "$LORA_R" \
            --lora-alpha "$LORA_ALPHA" \
            --seed "$seed" \
            --output-dir "$run_dir" \
            2>&1 | tee "$run_dir.train.log"
    fi

    python3 - "$arm_label" "$arm_group" "$GEMMA_BASE" "$GEMMA_REV" "$data_dir" "$data_rev" "$seed" \
              "$exp_tr_sha" "$exp_val_sha" "$run_dir" "$hub_repo" "$run_dir.train.log" "$LEDGER_JSONL" "$GIT_FULL_SHA" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from src.asr.train_whisper import push_artifacts_to_hub
from src.evals.run_r2b_posthoc import PINNED_R2B_DATASET_FILE_SHA256

(
    arm_label, arm_group, exp_model, exp_rev, data_dir_s, exp_ds_rev, exp_seed_s,
    exp_tr_sha, exp_val_sha, run_dir_s, repo_id, log_p_s, ledger_p_s, git_sha,
) = sys.argv[1:15]
data_dir = Path(data_dir_s)
run_dir = Path(run_dir_s)
best_dir = run_dir / "best_adapter"
metrics_p = run_dir / "sft_metrics.json"
met = json.loads(metrics_p.read_text(encoding="utf-8"))

exp_tr_file_sha, exp_val_file_sha = PINNED_R2B_DATASET_FILE_SHA256[arm_group]
got_tr_file_sha = hashlib.sha256((data_dir / "train.jsonl").read_bytes()).hexdigest()
got_val_file_sha = hashlib.sha256((data_dir / "val.jsonl").read_bytes()).hexdigest()

checks = [
    ("model_id", met.get("model_id"), exp_model),
    ("model_revision", met.get("model_revision"), exp_rev),
    ("dataset_revision", met.get("dataset_revision"), exp_ds_rev),
    ("input_field", met.get("input_field"), "noisy_asr"),
    ("max_seq_len", int(met.get("max_seq_len", -1)), 1024),
    ("seed", int(met.get("seed", -1)), int(exp_seed_s)),
    ("global_opt_steps", int(met.get("global_opt_steps", -1)), 846),
    ("selected_checkpoint_opt_step", int(met.get("selected_checkpoint_opt_step", -1)), 846),
    ("checkpoint_select", met.get("checkpoint_select"), "final"),
    ("batch_size", int(met.get("batch_size", -1)), 8),
    ("grad_accum", int(met.get("grad_accum", -1)), 2),
    ("epochs", int(met.get("epochs", -1)), 3),
    ("lora_r", int(met.get("lora_r", -1)), 32),
    ("lora_alpha", int(met.get("lora_alpha", -1)), 64),
    ("dropped_train_count", int(met.get("dropped_train_count", -1)), 0),
    ("dropped_val_count", int(met.get("dropped_val_count", -1)), 0),
    ("retained_train_dialogues", int(met.get("retained_train_dialogues", -1)), 4500),
    ("retained_val_dialogues", int(met.get("retained_val_dialogues", -1)), 500),
    ("train_targets_sha256", met.get("train_targets_sha256"), exp_tr_sha),
    ("val_targets_sha256", met.get("val_targets_sha256"), exp_val_sha),
    ("train_jsonl_sha256", got_tr_file_sha, exp_tr_file_sha),
    ("val_jsonl_sha256", got_val_file_sha, exp_val_file_sha),
]
for k, got, exp in checks:
    if got != exp:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): {k}={got!r} != {exp!r}")
if abs(float(met.get("lr", -1.0)) - 2e-4) > 1e-12:
    raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): lr={met.get('lr')}")

ds_prov_p = run_dir / "dataset_provenance.json"
ds_prov_p.write_text(
    json.dumps(
        {
            "arm_label": arm_label,
            "arm_group": arm_group,
            "git_sha": git_sha,
            "dataset_revision": exp_ds_rev,
            "train_jsonl_sha256": got_tr_file_sha,
            "val_jsonl_sha256": got_val_file_sha,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

api = HfApi()
pre_info = api.repo_info(repo_id=repo_id, repo_type="model")
if not getattr(pre_info, "private", False):
    raise SystemExit(f"FATAL: Target adapter repo {repo_id} is PUBLIC before push!")

print(f"  ✓ Pre-publish parity verified for {arm_label} (steps=846, exact target & input byte SHA-256)")
push_artifacts_to_hub(
    best_checkpoint_dir=best_dir,
    artifact_files=[metrics_p, ds_prov_p, Path(log_p_s)],
    hub_repo=repo_id,
    private=True,
)

info = api.repo_info(repo_id=repo_id, repo_type="model")
if not getattr(info, "private", False):
    raise SystemExit(f"FATAL: Uploaded adapter repo {repo_id} is PUBLIC!")
rev = str(info.sha)
w_name = "adapter_model.safetensors" if (best_dir / "adapter_model.safetensors").exists() else "adapter_model.bin"
for local_p, remote_name in (
    (best_dir / w_name, w_name),
    (metrics_p, "artifacts/sft_metrics.json"),
    (ds_prov_p, "artifacts/dataset_provenance.json"),
):
    local_sha = hashlib.sha256(local_p.read_bytes()).hexdigest()
    remote_p = hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="model", revision=rev, force_download=True)
    if hashlib.sha256(Path(remote_p).read_bytes()).hexdigest() != local_sha:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {repo_id}:{remote_name}@{rev}")

entry = {
    "name": arm_label,
    "group": arm_group,
    "seed": met["seed"],
    "git_sha": git_sha,
    "base_model": met["model_id"],
    "base_revision": met["model_revision"],
    "adapter": repo_id,
    "adapter_revision": rev,
    "dataset_revision": met["dataset_revision"],
    "train_jsonl_sha256": got_tr_file_sha,
    "val_jsonl_sha256": got_val_file_sha,
    "input_field": met["input_field"],
    "global_opt_steps": met["global_opt_steps"],
    "train_targets_sha256": met["train_targets_sha256"],
    "val_targets_sha256": met["val_targets_sha256"],
    "val_clean": met.get("best_val_clean"),
    "val_noisy": met.get("best_val_noisy"),
}
ledger_path = Path(ledger_p_s)
existing_lines = []
if ledger_path.exists():
    for ln_no, raw_l in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        if raw_l.strip():
            try:
                json.loads(raw_l)
            except Exception as exc:
                raise SystemExit(f"FATAL: Corrupted ledger JSON before atomic append at {ledger_path}:{ln_no}: {exc}")
            existing_lines.append(raw_l)
existing_lines.append(json.dumps(entry, ensure_ascii=False))
tmp_ledger = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
with open(tmp_ledger, "w", encoding="utf-8") as f:
    f.write("\n".join(existing_lines) + "\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp_ledger, ledger_path)
print(f"✓ Verified private adapter {arm_label}@{rev[:12]} -> https://huggingface.co/{repo_id}")
PYEOF
}

ARM_D_TR_SHA="46f5b57a63353c4a1a60ef9946a59061d059c300826416bf8eab0d9617f61091"
ARM_D_VAL_SHA="a839aef55aea2cf591a7da83163112139c7dcaf181e0d9f9816975654baa399c"
ARM_F_TR_SHA="eff45c2d89a5b74235f76e8501c426dbac73c323525b38e8239514feefd23d34"
ARM_F_VAL_SHA="9d72632421c700702d088f366a327b0ff8c293f5c1af922c30f6b48f5537aa92"

# Fail-closed pre-loop ledger validation on RESUME=1 BEFORE processing any arm
if [[ "$RESUME" == "1" && -f "$LEDGER_JSONL" ]]; then
    python3 - "$LEDGER_JSONL" <<'PYLEDGER_PRE'
import json, re, sys
from pathlib import Path
from src.evals.run_r2b_posthoc import EXPECTED_R2B_ARMS, PINNED_GEMMA_BASE, PINNED_GEMMA_REV
p = Path(sys.argv[1])
req_keys = ("name", "group", "seed", "base_model", "base_revision", "adapter", "adapter_revision")
valid_count = 0
for ln_no, raw_l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
    if not raw_l.strip():
        continue
    try:
        r = json.loads(raw_l)
    except Exception as exc:
        raise SystemExit(f"FATAL: RESUME=1 corrupted/truncated ledger at {p}:{ln_no}: {exc}")
    if not isinstance(r, dict) or any(k not in r for k in req_keys):
        raise SystemExit(f"FATAL: RESUME=1 incomplete ledger record at {p}:{ln_no}: {r!r}")
    if (str(r["group"]), int(r["seed"])) not in EXPECTED_R2B_ARMS or r["name"] != f"{r['group']}_s{int(r['seed'])}":
        raise SystemExit(f"FATAL: RESUME=1 invalid arm identity in ledger at {p}:{ln_no}: {r!r}")
    if r["base_model"] != PINNED_GEMMA_BASE or r["base_revision"] != PINNED_GEMMA_REV:
        raise SystemExit(f"FATAL: RESUME=1 base model mismatch in ledger at {p}:{ln_no}: {r!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(r["adapter_revision"])):
        raise SystemExit(f"FATAL: RESUME=1 unpinned adapter_revision in ledger at {p}:{ln_no}: {r!r}")
    valid_count += 1
print(f"  ✓ RESUME=1 pre-loop ledger integrity verified ({valid_count} valid record(s) in {p})")
PYLEDGER_PRE
fi

echo ""
echo "[R2b-POSTHOC] Stage 2/3: Training & verifying all 7 Round-2b Gemma-3-4B adapters..."
train_and_push_r2b_arm "gemma_v1_realistic_s43" "gemma_v1_realistic" "$OUT_ROOT/data/arm_d" "${P2_V1_REV}_arm_d" 43 "${HF_USER}/r2-gemma3-4b-v1-realistic-s43" "$ARM_D_TR_SHA" "$ARM_D_VAL_SHA"
train_and_push_r2b_arm "gemma_v1_realistic_s44" "gemma_v1_realistic" "$OUT_ROOT/data/arm_d" "${P2_V1_REV}_arm_d" 44 "${HF_USER}/r2-gemma3-4b-v1-realistic-s44" "$ARM_D_TR_SHA" "$ARM_D_VAL_SHA"
train_and_push_r2b_arm "gemma_v2_realistic_s43" "gemma_v2_realistic" "$OUT_ROOT/data/arm_f" "${P2_V2_REV}_arm_f" 43 "${HF_USER}/r2-gemma3-4b-v2-realistic-s43" "$ARM_F_TR_SHA" "$ARM_F_VAL_SHA"
train_and_push_r2b_arm "gemma_v2_realistic_s44" "gemma_v2_realistic" "$OUT_ROOT/data/arm_f" "${P2_V2_REV}_arm_f" 44 "${HF_USER}/r2-gemma3-4b-v2-realistic-s44" "$ARM_F_TR_SHA" "$ARM_F_VAL_SHA"
train_and_push_r2b_arm "gemma_v1_realistic_random_s42" "gemma_v1_realistic_random" "$OUT_ROOT/data/arm_d_random" "${P2_V1_REV}_arm_d_random" 42 "${HF_USER}/r2-gemma3-4b-v1-realistic-random-s42" "$ARM_D_TR_SHA" "$ARM_D_VAL_SHA"
train_and_push_r2b_arm "gemma_v1_realistic_random_s43" "gemma_v1_realistic_random" "$OUT_ROOT/data/arm_d_random" "${P2_V1_REV}_arm_d_random" 43 "${HF_USER}/r2-gemma3-4b-v1-realistic-random-s43" "$ARM_D_TR_SHA" "$ARM_D_VAL_SHA"
train_and_push_r2b_arm "gemma_v1_realistic_random_s44" "gemma_v1_realistic_random" "$OUT_ROOT/data/arm_d_random" "${P2_V1_REV}_arm_d_random" 44 "${HF_USER}/r2-gemma3-4b-v1-realistic-random-s44" "$ARM_D_TR_SHA" "$ARM_D_VAL_SHA"

echo ""
echo "[R2b-POSTHOC] Stage 3/3: Evaluating all 7 new adapters on frozen Dev-60 & Gold-100 ASR + Atomic HF upload..."
python3 - "$LEDGER_JSONL" "$OUT_ROOT/r2b_arm_manifest_7.json" <<'PYEOF'
import json, sys
from pathlib import Path
from src.evals.run_r2b_posthoc import validate_r2b_manifest

# Deduplicate by name keeping latest verified entry if RESUME=1 appended
by_name = {}
for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l)
        by_name[r["name"]] = {
            k: r[k] for k in ("name", "group", "seed", "base_model", "base_revision", "adapter", "adapter_revision")
        }
validated = validate_r2b_manifest(list(by_name.values()), require_pinned_revisions=True)
Path(sys.argv[2]).write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
print(f"  ✓ Validated 7-arm Round-2b manifest -> {sys.argv[2]}")
PYEOF

RESUME_FLAG=()
[[ "$RESUME" == "1" ]] && RESUME_FLAG=(--resume)

python3 -u -m src.evals.run_r2b_posthoc \
    --eval-split dev60 \
    --arm-manifest-json "$OUT_ROOT/r2b_arm_manifest_7.json" \
    --asr-jsonl "$OUT_ROOT/baseline_dev60/asr_transcripts_and_nbest.jsonl" \
    --baseline-eval-dir "$OUT_ROOT/baseline_dev60" \
    --output-dir "$OUT_ROOT/eval_dev60" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --device cuda \
    --dtype bfloat16 \
    --seed 42 \
    "${RESUME_FLAG[@]}" \
    2>&1 | tee "$OUT_ROOT/r2b_eval_dev60.log"

python3 -u -m src.evals.run_r2b_posthoc \
    --eval-split gold100 \
    --arm-manifest-json "$OUT_ROOT/r2b_arm_manifest_7.json" \
    --asr-jsonl "$OUT_ROOT/baseline_gold100/asr_transcripts_and_nbest.jsonl" \
    --baseline-eval-dir "$OUT_ROOT/baseline_gold100" \
    --output-dir "$OUT_ROOT/eval_gold100" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --device cuda \
    --dtype bfloat16 \
    --seed 42 \
    "${RESUME_FLAG[@]}" \
    2>&1 | tee "$OUT_ROOT/r2b_eval_gold100.log"

# Explicit fail-closed artifact inventory upload (Codex M4, Claude Minor)
python3 - "$RESULTS_REPO" "$RUN_ID" "$OUT_ROOT" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo_id, run_id, out_root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
api = HfApi()
if not getattr(api.repo_info(repo_id=repo_id, repo_type="dataset"), "private", False):
    raise SystemExit(f"FATAL: Target HF dataset '{repo_id}' is PUBLIC!")

manifest = json.loads((out_root / "r2b_arm_manifest_7.json").read_text(encoding="utf-8"))
arm_names = [m["name"] for m in manifest]

required_pairs = [
    (out_root / "published_adapters_r2b_ledger.jsonl", "published_adapters_r2b_ledger.jsonl"),
    (out_root / "r2b_arm_manifest_7.json", "r2b_arm_manifest_7.json"),
    (out_root / "run_provenance.json", "run_provenance.json"),
    (out_root / "dev60_parity_probe.json", "dev60_parity_probe.json"),
    (out_root / "preflight.log", "logs/preflight.log"),
    (out_root / "r2b_eval_dev60.log", "logs/r2b_eval_dev60.log"),
    (out_root / "r2b_eval_gold100.log", "logs/r2b_eval_gold100.log"),
    (out_root / "data/arm_d_random/arm_d_random_report.json", "reports/arm_d_random_report.json"),
    (out_root / "data/arm_d/realistic_noise_report.json", "reports/arm_d_report.json"),
    (out_root / "data/arm_f/realistic_noise_report.json", "reports/arm_f_report.json"),
    (out_root / "eval_dev60/round2b_posthoc_dev60_summary.json", "eval_dev60/round2b_posthoc_dev60_summary.json"),
    (out_root / "eval_gold100/round2b_posthoc_gold100_summary.json", "eval_gold100/round2b_posthoc_gold100_summary.json"),
]
for split_dir in ("eval_dev60", "eval_gold100"):
    for an in arm_names:
        for fn in (f"p1_predictions_{an}.jsonl", f"clean_predictions_{an}.jsonl", f"arm_meta_{an}.json"):
            required_pairs.append((out_root / split_dir / fn, f"{split_dir}/{fn}"))

prefix = f"posthoc_r2b/{run_id}/"
ops, expected = [], {}
for local_p, rel_name in required_pairs:
    if not local_p.exists() or local_p.stat().st_size == 0:
        raise SystemExit(f"FATAL: Missing or empty required Round-2b artifact: {local_p}")
    rp = f"{prefix}{rel_name}"
    ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(local_p)))
    expected[rp] = hashlib.sha256(local_p.read_bytes()).hexdigest()

ci = api.create_commit(
    repo_id=repo_id,
    repo_type="dataset",
    operations=ops,
    commit_message=f"Publish verified Round-2b post-hoc exploratory replication ({run_id})",
)
oid = str(ci.oid)
for rp, exp in expected.items():
    dl = hf_hub_download(repo_id=repo_id, filename=rp, repo_type="dataset", revision=oid, force_download=True)
    if hashlib.sha256(Path(dl).read_bytes()).hexdigest() != exp:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {rp}@{oid}")
print(f"✓ Verified ALL {len(expected)} required remote Round-2b files@{oid} -> https://huggingface.co/datasets/{repo_id}:{prefix}")
print(f"R2B_POSTHOC_COMMIT_OID={oid}")
PYEOF

echo ""
echo "========================================================================"
echo "  ✓ ROUND-2b POST-HOC EXPLORATORY REPLICATION COMPLETE & SHA-VERIFIED ON HF!"
echo "  >>> VERIFY OFF-INSTANCE ON UBUNTU & DESTROY DROPLET TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
