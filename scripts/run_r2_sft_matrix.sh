#!/usr/bin/env bash
# Round-2 Sessions 2 & 3 (MI300X ROCm PyTorch): Controlled SFT Matrix Runner (Hardened)
#
# Runs modular stages with FAIL-CLOSED pre-publication parity verification & remote SHA-256 checks:
#   STAGE=e1_causal    : 7 Gemma-3-4B runs (Clean s43/44, Learned s43/44, Matched Random s42/43/44;
#                        verifies exact Round-1 s42 Clean@b56d673925b9 & Learned@f7b1db7a4db3 parity).
#   STAGE=e2_factorial : 4 Gemma-3-4B runs (Arm D v1+realistic, E-clean v2+clean, E-mild v2+mild,
#                        Arm F v2+realistic; all s42, matched 846 steps).
#   STAGE=e2_winner    : 2 extra Gemma-3-4B seeds (s43, s44) on Dev-selected E2 WINNER_GROUP.
#   STAGE=e3_qwen3     : 6 Qwen/Qwen3-4B runs (Clean & Learned v1 x seeds 42/43/44; matched 1,587 steps).
#   STAGE=all          : Runs e1_causal -> e2_factorial -> e3_qwen3 sequentially.
#
# Usage inside tmux on MI300X PyTorch droplet:
#   STAGE=e1_causal bash scripts/run_r2_sft_matrix.sh
#   STAGE=e2_factorial P2_V2_REV=<40-char-sha> bash scripts/run_r2_sft_matrix.sh
#   STAGE=e2_winner WINNER_GROUP=gemma_v2_realistic P2_V2_REV=<40-char-sha> bash scripts/run_r2_sft_matrix.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
if [[ "$ALLOW_DIRTY" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
    echo "FATAL: Git working tree is dirty! Commit and push before launching MI300X (or set ALLOW_DIRTY=1 for local testing only)." >&2
    exit 1
fi
GIT_FULL_SHA="$(git rev-parse HEAD)"

STAGE="${STAGE:-e1_causal}"
WINNER_GROUP="${WINNER_GROUP:-}"
DEV_SELECTION_RECEIPT="${DEV_SELECTION_RECEIPT:-}"
case "$STAGE" in
    e1_causal|e2_factorial|e2_winner|e3_qwen3|all) ;;
    *)
        echo "FATAL: Invalid STAGE='$STAGE'. Must be one of: e1_causal, e2_factorial, e2_winner, e3_qwen3, all." >&2
        exit 1
        ;;
esac
if [[ "$STAGE" == "e2_winner" ]]; then
    case "$WINNER_GROUP" in
        gemma_v1_realistic|gemma_v2_clean|gemma_v2_mild|gemma_v2_realistic) ;;
        *)
            echo "FATAL: STAGE=e2_winner requires WINNER_GROUP in {gemma_v1_realistic, gemma_v2_clean, gemma_v2_mild, gemma_v2_realistic}, got '$WINNER_GROUP'." >&2
            exit 1
            ;;
    esac
    if [[ -z "$DEV_SELECTION_RECEIPT" || ! -f "$DEV_SELECTION_RECEIPT" ]]; then
        echo "FATAL: STAGE=e2_winner requires DEV_SELECTION_RECEIPT verifying the +3 pp Dev rule!" >&2
        exit 1
    fi
fi

RUN_ID="${RUN_ID:-r2_sft_${STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_FULL_SHA:0:7}}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_ID}}"

P2_V1_REPO="${P2_V1_REPO:-Ved-iitm/marwari-farmer-sft-5k}"
P2_V1_REV="${P2_V1_REV:-e01db5acc66405b684309ec7bbd44c844d580943}"
P2_V2_REPO="${P2_V2_REPO:-Ved-iitm/marwari-farmer-sft-5k-v2}"
P2_V2_REV="${P2_V2_REV:-}"
P1_ASR_REPO="${P1_ASR_REPO:-Ved-iitm/whisper-v3-turbo-marwari-vaani}"
P1_ASR_REV="${P1_ASR_REV:-7ce3f5dfa47295de1229d1fceef397a63d374a82}"

GEMMA_BASE="${GEMMA_BASE:-google/gemma-3-4b-it}"
GEMMA_REV="${GEMMA_REV:-093f9f388b31de276ce2de164bdc2081324b9767}"
QWEN3_BASE="${QWEN3_BASE:-Qwen/Qwen3-4B}"
QWEN3_REV="${QWEN3_REV:-1cfa9a7208912126459214e8b04321603b3df60c}"
R1_CLEAN_REPO="${R1_CLEAN_REPO:-Ved-iitm/gemma-3-4b-marwari-clean-sft}"
R1_CLEAN_REV="${R1_CLEAN_REV:-b56d673925b9a40eb949ba2271caf2be5a9c7fd9}"
R1_NOISY_REPO="${R1_NOISY_REPO:-Ved-iitm/gemma-3-4b-marwari-noisy-sft}"
R1_NOISY_REV="${R1_NOISY_REV:-f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8}"
GOLD_PROMPTS="${GOLD_PROMPTS:-marwari_gold_eval_kit/marwari_gold_100_prompts.jsonl}"

# Preregistered immutable Round-2 SFT constants (enforced fail-closed in pre-publish verifier; Codex M12)
HF_USER="${HF_USER:-Ved-iitm}"
BATCH_SIZE=8
GRAD_ACCUM=2
EPOCHS=3
LR="2e-4"
LORA_R=32
LORA_ALPHA=64
ALLOW_NON_ROCM="${ALLOW_NON_ROCM:-0}"

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "[R2-SFT][WARN] Not running inside tmux or screen. An SSH disconnect will kill this run."
fi
if [[ -d "$OUT_ROOT" && -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]]; then
    echo "FATAL: OUT_ROOT '$OUT_ROOT' already exists and is non-empty." >&2
    exit 1
fi
if [[ ! -f "$GOLD_PROMPTS" ]]; then
    echo "FATAL: Gold leakage exclusion file missing on droplet: $GOLD_PROMPTS" >&2
    exit 1
fi
mkdir -p "$OUT_ROOT/data" "$OUT_ROOT/runs"
LEDGER_JSONL="$OUT_ROOT/published_adapters_ledger.jsonl"

TMP_DIRS=()
on_exit() {
    local rc=$?
    for td in "${TMP_DIRS[@]:-}"; do
        [[ -n "$td" && -d "$td" ]] && rm -rf "$td"
    done
    if [[ "$rc" -ne 0 ]]; then
        echo "" >&2
        echo "[R2-SFT][FAILURE] Exiting with code $rc. Completed verified adapters recorded in $LEDGER_JSONL." >&2
        echo "  >>> CHECK LOGS & DESTROY MI300X DROPLET IF IDLE TO STOP \$1.99/HR BILLING! <<<" >&2
    fi
    exit "$rc"
}
trap on_exit EXIT

echo "[R2-SFT] Stage 0: ROCm BF16/disk/VRAM preflight, Round-1 s42 cryptographic parity check, & dataset staging (git=${GIT_FULL_SHA})..."
python3 - "$STAGE" "$WINNER_GROUP" "$DEV_SELECTION_RECEIPT" "$P2_V1_REPO" "$P2_V1_REV" "$P2_V2_REPO" "$P2_V2_REV" "$P1_ASR_REPO" "$P1_ASR_REV" \
          "$R1_CLEAN_REPO" "$R1_CLEAN_REV" "$R1_NOISY_REPO" "$R1_NOISY_REV" \
          "$GEMMA_BASE" "$GEMMA_REV" "$QWEN3_BASE" "$QWEN3_REV" \
          "$OUT_ROOT" "$GIT_FULL_SHA" "$ALLOW_NON_ROCM" "$ALLOW_DIRTY" <<'EOF' 2>&1 | tee "$OUT_ROOT/preflight.log"
import hashlib, json, os, re, shutil, sys, torch, transformers, peft
from pathlib import Path
from huggingface_hub import hf_hub_download
from src.data.round2_noise import (
    RealisticVAANINoiseModel,
    build_matched_random_noise_dataset,
    build_realistic_vaani_noise_dataset,
)
from src.slm.sft_gemma import build_two_step_messages, load_jsonl, native_bf16_supported

(
    stage, winner_group, dev_sel_s, p2_v1_repo, p2_v1_rev, p2_v2_repo, p2_v2_rev, p1_repo, p1_rev,
    r1_clean_repo, r1_clean_rev, r1_noisy_repo, r1_noisy_rev,
    gemma_base, gemma_rev, qwen3_base, qwen3_rev,
    out_root_s, git_sha, allow_non_rocm_s, allow_dirty_s,
) = sys.argv[1:22]
out_root = Path(out_root_s)
data_root = out_root / "data"
allow_non_rocm = allow_non_rocm_s == "1"
allow_dirty = allow_dirty_s == "1"

if stage == "e2_winner":
    dsel = json.loads(Path(dev_sel_s).read_text(encoding="utf-8"))
    if dsel.get("schema_version") != "r2_dev_selection_receipt_v1":
        raise SystemExit(f"FATAL: Invalid dev_selection_receipt schema_version: {dsel.get('schema_version')!r}")
    if dsel.get("best_e2_group") != winner_group:
        raise SystemExit(f"FATAL: WINNER_GROUP={winner_group!r} != dev_selection_receipt best_e2_group={dsel.get('best_e2_group')!r}!")
    if dsel.get("best_e2_beats_arm_b_by_3pp") is not True:
        raise SystemExit("FATAL: Preregistered +3 pp Dev gate not met (best_e2_beats_arm_b_by_3pp != True)!")
    print(f"  ✓ Verified Dev +3 pp gate for E2 winner group={winner_group}")

# Exact historical Round-1 sft_metrics.json cryptographic SHA-256 fingerprints (commit b30dae6 omitted "seed")
PINNED_R1_METRICS_SHA256 = {
    ("clean_s42", "b56d673925b9a40eb949ba2271caf2be5a9c7fd9"): "27d4186b1c49f4fa451e2eaae950a1ed9aa20cd8feea9a36f8f67f66a9d16cc5",
    ("noisy_s42", "f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8"): "82d7653146434bcb370995d62e3f5406520155fe261888b9f4a56d936b494fcb",
}
PINNED_R1_TRAIN_TARGETS_SHA256 = "53d3900a926fcb06ee4ca91c5abe0203f2bcedd19264b0b0c8d67bd637c775ee"
PINNED_R1_VAL_TARGETS_SHA256 = "a839aef55aea2cf591a7da83163112139c7dcaf181e0d9f9816975654baa399c"

def _compute_sft_targets_ref(jsonl_path: Path):
    rows = load_jsonl(jsonl_path)
    ids = []
    h = hashlib.sha256()
    for idx, rec in enumerate(rows):
        rec_id = str(rec.get("id") or f"row_{idx:05d}")
        ids.append(rec_id)
        fld = "noisy_asr" if (rec.get("relabelled_clarify") or rec.get("arm_view_only") == "noisy_asr") else "clean_text"
        msgs = build_two_step_messages(rec, input_field=fld)
        asst_sig = "\x1f".join(m["content"] for m in msgs if m.get("role") == "assistant")
        h.update(f"{rec_id}\x1e{asst_sig}\n".encode("utf-8"))
    return ids, h.hexdigest()

for lbl, sha in (
    ("P2_V1_REV", p2_v1_rev),
    ("P1_ASR_REV", p1_rev),
    ("R1_CLEAN_REV", r1_clean_rev),
    ("R1_NOISY_REV", r1_noisy_rev),
    ("GEMMA_REV", gemma_rev),
    ("QWEN3_REV", qwen3_rev),
    ("GIT_FULL_SHA", git_sha),
):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"FATAL: {lbl} must be 40-char SHA, got {sha!r}")

if not torch.cuda.is_available():
    raise SystemExit("FATAL: No GPU detected!")
hip_ver = getattr(torch.version, "hip", None)
if not hip_ver and not allow_non_rocm:
    raise SystemExit("FATAL: Expected AMD ROCm HIP runtime.")
if not native_bf16_supported():
    raise SystemExit("FATAL: Native BF16 not supported.")
free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
hf_cache_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
hf_cache_root.mkdir(parents=True, exist_ok=True)
free_out_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
free_hf_gb = shutil.disk_usage(hf_cache_root).free / (1024 ** 3)
print(
    f"  Env: GPU={torch.cuda.get_device_name(0)} (hip={hip_ver}) | vram={free_vram_gb:.1f} GiB | "
    f"disk(out)={free_out_gb:.1f} GiB | disk(hf)={free_hf_gb:.1f} GiB | "
    f"torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}"
)
# Gemma-3-4B BF16 SFT peaked at 67.18 GiB in Round 1; require >=75 GiB headroom on MI300X
if free_vram_gb < 75.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=75 GiB free VRAM for BF16 4B SFT (Gemma peak 67.2 GiB), got {free_vram_gb:.1f} GiB.")
if min(free_out_gb, free_hf_gb) < 80.0 and not allow_non_rocm:
    raise SystemExit(f"FATAL: Need >=80 GiB free disk on BOTH out_root ({free_out_gb:.1f}) and HF cache ({free_hf_gb:.1f}).")

a = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
b = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
if not torch.isfinite(a @ b).all():
    raise SystemExit("FATAL: BF16 matmul check failed.")

# 1. Verify FULL Round-1 seed-42 adapter parity BEFORE reusing them in E1 (Codex B7 fixed via exact SHA-256!)
r1_mets = {}
for lbl, repo, rev, exp_field in (
    ("clean_s42", r1_clean_repo, r1_clean_rev, "clean_text"),
    ("noisy_s42", r1_noisy_repo, r1_noisy_rev, "noisy_asr"),
):
    m_p = hf_hub_download(repo_id=repo, filename="artifacts/sft_metrics.json", repo_type="model", revision=rev, force_download=True)
    raw_bytes = Path(m_p).read_bytes()
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    met = json.loads(raw_bytes.decode("utf-8"))
    pinned_sha = PINNED_R1_METRICS_SHA256.get((lbl, rev))
    if pinned_sha is not None:
        if got_sha != pinned_sha:
            raise SystemExit(f"FATAL: Historical Round-1 {lbl} sft_metrics.json SHA-256 mismatch: got {got_sha}, expected {pinned_sha}")
    else:
        if int(met.get("seed", -1)) != 42:
            raise SystemExit(f"FATAL: Non-historical {lbl}@{rev} requires explicit seed==42, got {met.get('seed')!r}")
    if met.get("model_id") != gemma_base:
        raise SystemExit(f"FATAL: {lbl} model_id={met.get('model_id')!r} != {gemma_base!r}")
    if met.get("dataset_revision") != p2_v1_rev:
        raise SystemExit(f"FATAL: {lbl} dataset_revision mismatch!")
    if met.get("input_field") != exp_field:
        raise SystemExit(f"FATAL: {lbl} input_field={met.get('input_field')!r} != {exp_field!r}")
    if met.get("seed") is not None and int(met["seed"]) != 42:
        raise SystemExit(f"FATAL: {lbl} explicit seed={met['seed']!r} != 42")
    if int(met.get("global_opt_steps", -1)) != 846 or int(met.get("selected_checkpoint_opt_step", -1)) != 846:
        raise SystemExit(f"FATAL: {lbl} step mismatch: {met.get('global_opt_steps')}/{met.get('selected_checkpoint_opt_step')}")
    if met.get("checkpoint_select") != "final":
        raise SystemExit(f"FATAL: {lbl} checkpoint_select={met.get('checkpoint_select')!r} != 'final'")
    if int(met.get("lora_r", -1)) != 32 or int(met.get("lora_alpha", -1)) != 64 or int(met.get("max_seq_len", -1)) != 1024:
        raise SystemExit(f"FATAL: {lbl} lora/seq mismatch!")
    if int(met.get("dropped_train_count", -1)) != 0 or int(met.get("dropped_val_count", -1)) != 0:
        raise SystemExit(f"FATAL: {lbl} non-zero dropped count!")
    if len(met.get("retained_train_ids", [])) != 4500 or len(met.get("retained_val_ids", [])) != 500:
        raise SystemExit(f"FATAL: {lbl} retained ID counts != 4500/500!")
    if met.get("train_targets_sha256") != PINNED_R1_TRAIN_TARGETS_SHA256 or met.get("val_targets_sha256") != PINNED_R1_VAL_TARGETS_SHA256:
        raise SystemExit(f"FATAL: {lbl} target SHA-256 mismatch vs pinned P2 v1!")
    r1_mets[lbl] = met
    print(f"  ✓ Verified Round-1 {lbl}@{rev[:12]} cryptographic parity (sha={got_sha[:12]}, steps=846, field={exp_field}, data={p2_v1_rev[:12]})")

for k in ("retained_train_ids", "retained_val_ids", "train_targets_sha256", "val_targets_sha256"):
    if r1_mets["clean_s42"][k] != r1_mets["noisy_s42"][k]:
        raise SystemExit(f"FATAL: Round-1 clean_s42 vs noisy_s42 mismatch on {k}!")
r1_parity_ref = {
    "retained_train_ids": r1_mets["clean_s42"]["retained_train_ids"],
    "retained_val_ids": r1_mets["clean_s42"]["retained_val_ids"],
    "train_targets_sha256": r1_mets["clean_s42"]["train_targets_sha256"],
    "val_targets_sha256": r1_mets["clean_s42"]["val_targets_sha256"],
}
(data_root / "r1_v1_parity_ref.json").write_text(json.dumps(r1_parity_ref) + "\n", encoding="utf-8")

# 2. Download pinned P2 v1 + SHA verify
v1_dir = data_root / "p2_v1"
v1_dir.mkdir(parents=True, exist_ok=True)
for fn in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json", "artifact_manifest.json"):
    shutil.copy2(hf_hub_download(repo_id=p2_v1_repo, filename=fn, repo_type="dataset", revision=p2_v1_rev, force_download=True), v1_dir / fn)
man1 = json.loads((v1_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
for fn in ("train.jsonl", "val.jsonl", "synth_test.jsonl"):
    if hashlib.sha256((v1_dir / fn).read_bytes()).hexdigest() != man1["files"][fn]["sha256"]:
        raise SystemExit(f"FATAL: P2 v1 SHA-256 mismatch on {fn}!")
print(f"  ✓ Verified pinned P2 v1@{p2_v1_rev[:12]}")

# 3. Build Arm C (Matched Random Devanagari Edits) for E1 & enforce strict parity gates (incl. Codex M1 op shares)
if stage in ("e1_causal", "all"):
    rep_c = build_matched_random_noise_dataset(p2_dir=v1_dir, out_dir=data_root / "p2_v1_arm_c_random", seed=42)
    if int(rep_c["gold_leakage_hits"]) != 0:
        raise SystemExit(f"FATAL: Arm C gold_leakage_hits={rep_c['gold_leakage_hits']} != 0")
    tr_c = rep_c["splits"]["train"]
    if float(tr_c["changed_frac"]) != 1.0:
        raise SystemExit(f"FATAL: Arm C changed_frac={tr_c['changed_frac']} != 1.0")
    if float(tr_c["cer_abs_diff"]) > 0.006:
        raise SystemExit(f"FATAL: Arm C CER parity diff {tr_c['cer_abs_diff']} > 0.006: {tr_c}")
    if abs(float(tr_c["random_mean_edits"]) - float(tr_c["p2_v1_mean_edits"])) > 0.25:
        raise SystemExit(f"FATAL: Arm C edit count parity failed: {tr_c}")
    if float(tr_c["max_op_share_diff"]) > 0.05:
        raise SystemExit(f"FATAL: Arm C op-share parity failed: max_op_share_diff={tr_c['max_op_share_diff']} > 0.05")
    print(
        f"  ✓ Built & parity-verified Arm C random noise (train SA-CER={tr_c['random_mean_sa_cer']} vs P2={tr_c['p2_v1_mean_sa_cer']}, "
        f"edits={tr_c['random_mean_edits']} vs {tr_c['p2_v1_mean_edits']}, max_op_diff={tr_c['max_op_share_diff']})"
    )

# 4. Stage P1 val errors, P2 v2, Arm D (v1+realistic), and Arm F (v2+realistic) as needed for E2 / e2_winner
need_vaani = stage in ("e2_factorial", "all") or (stage == "e2_winner" and winner_group in ("gemma_v1_realistic", "gemma_v2_realistic"))
need_p2_v2 = stage in ("e2_factorial", "all") or (stage == "e2_winner" and winner_group in ("gemma_v2_clean", "gemma_v2_mild", "gemma_v2_realistic"))
need_arm_d = stage in ("e2_factorial", "all") or (stage == "e2_winner" and winner_group == "gemma_v1_realistic")
need_arm_f = stage in ("e2_factorial", "all") or (stage == "e2_winner" and winner_group == "gemma_v2_realistic")

vaani_model = None
if need_vaani:
    p1_err = hf_hub_download(repo_id=p1_repo, filename="artifacts/heldout_val_asr_errors.jsonl", repo_type="model", revision=p1_rev, force_download=True)
    shutil.copy2(p1_err, data_root / "heldout_val_asr_errors.jsonl")
    if not hashlib.sha256((data_root / "heldout_val_asr_errors.jsonl").read_bytes()).hexdigest().startswith("8650ad739e299461"):
        raise SystemExit("FATAL: P1 heldout_val_asr_errors.jsonl SHA mismatch!")
    vaani_model = RealisticVAANINoiseModel.from_vaani_val_jsonl(data_root / "heldout_val_asr_errors.jsonl", source_revision=p1_rev)

v2_dir = data_root / "p2_v2"
if need_p2_v2:
    if not re.fullmatch(r"[0-9a-f]{40}", p2_v2_rev):
        raise SystemExit(f"FATAL: Stage {stage} (winner={winner_group}) requires exact 40-char P2_V2_REV, got {p2_v2_rev!r}")
    v2_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("train.jsonl", "val.jsonl", "synth_test.jsonl", "generation_report.json", "artifact_manifest.json"):
        shutil.copy2(hf_hub_download(repo_id=p2_v2_repo, filename=fn, repo_type="dataset", revision=p2_v2_rev, force_download=True), v2_dir / fn)
    man2 = json.loads((v2_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    for fn in ("train.jsonl", "val.jsonl", "synth_test.jsonl"):
        if hashlib.sha256((v2_dir / fn).read_bytes()).hexdigest() != man2["files"][fn]["sha256"]:
            raise SystemExit(f"FATAL: P2 v2 SHA-256 mismatch on {fn}!")
    v2_tr_ids, v2_tr_sha = _compute_sft_targets_ref(v2_dir / "train.jsonl")
    v2_va_ids, v2_va_sha = _compute_sft_targets_ref(v2_dir / "val.jsonl")
    (data_root / "v2_parity_ref.json").write_text(
        json.dumps(
            {
                "retained_train_ids": v2_tr_ids,
                "retained_val_ids": v2_va_ids,
                "train_targets_sha256": v2_tr_sha,
                "val_targets_sha256": v2_va_sha,
            }
        ) + "\n",
        encoding="utf-8",
    )
    print(f"  ✓ Verified pinned P2 v2@{p2_v2_rev[:12]} & computed exact target parity reference")

for nm, enabled, src_d, dst_d in (
    ("Arm D", need_arm_d, v1_dir, data_root / "p2_v1_arm_d_realistic"),
    ("Arm F", need_arm_f, v2_dir, data_root / "p2_v2_arm_f_realistic"),
):
    if not enabled:
        continue
    rep = build_realistic_vaani_noise_dataset(src_d, dst_d, vaani_model, seed=42, max_train_clarify_relabel_frac=0.08)
    if int(rep["gold_leakage_hits"]) != 0:
        raise SystemExit(f"FATAL: {nm} gold_leakage_hits={rep['gold_leakage_hits']} != 0")
    tr_cer = float(rep["splits"]["train"]["mean_cer_nospace"])
    if not (0.16 <= tr_cer <= 0.24):
        raise SystemExit(f"FATAL: {nm} train realistic CER={tr_cer} outside [0.16, 0.24]!")
    if int(rep["splits"]["val"]["relabelled_clarify_count"]) != 0:
        raise SystemExit(f"FATAL: {nm} val split was unexpectedly relabelled!")
    if float(rep["splits"]["train"]["relabelled_clarify_frac_of_action"]) > 0.0801:
        raise SystemExit(f"FATAL: {nm} train relabel frac > 0.08!")
    print(
        f"  ✓ Built & gated {nm} (CER={tr_cer}, relabel={rep['splits']['train']['relabelled_clarify_count']}, "
        f"mild_fb={rep['splits']['train']['mild_fallback_count']}, prot_fb={rep['splits']['train']['entity_protected_fallback_count']})"
    )

(out_root / "run_provenance.json").write_text(
    json.dumps(
        {
            "git_sha": git_sha,
            "allow_dirty": allow_dirty,
            "stage": stage,
            "winner_group": winner_group or None,
            "gemma_base": gemma_base,
            "gemma_rev": gemma_rev,
            "qwen3_base": qwen3_base,
            "qwen3_rev": qwen3_rev,
            "p2_v1_rev": p2_v1_rev,
            "p2_v2_rev": p2_v2_rev or None,
            "p1_asr_rev": p1_rev,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
EOF

train_and_push_arm() {
    local arm_label="$1"
    local arm_group="$2"
    local model_id="$3"
    local model_rev="$4"
    local data_dir="$5"
    local data_rev="$6"
    local input_field="$7"
    local max_seq_len="$8"
    local seed="$9"
    local hub_repo="${10}"
    local expected_steps="${11}"
    local parity_mode="${12}"   # exact_r1_v1 | realistic_v1 | v2_clean_mild | realistic_v2 | qwen3_v1
    local run_dir="$OUT_ROOT/runs/${arm_label}"

    echo ""
    echo "[R2-SFT] Training ${arm_label} (group=${arm_group}, model=${model_id}@${model_rev:0:12}, field=${input_field}, seed=${seed}, seq=${max_seq_len}, exp_steps=${expected_steps})..."
    python3 -u -m src.slm.sft_gemma \
        --mode lora_bf16 \
        --model-id "$model_id" \
        --model-revision "$model_rev" \
        --dtype bf16 \
        --device cuda \
        --train-jsonl "$data_dir/train.jsonl" \
        --val-jsonl "$data_dir/val.jsonl" \
        --gold-jsonl "$GOLD_PROMPTS" \
        --dataset-revision "$data_rev" \
        --input-field "$input_field" \
        --checkpoint-select final \
        --max-seq-len "$max_seq_len" \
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

    # FAIL-CLOSED PRE-PUBLICATION PARITY VERIFICATION (HARDCODED PREREGISTERED CONSTANTS; Codex B4, M12; Claude Major 9, N5)
    python3 - "$arm_label" "$arm_group" "$model_id" "$model_rev" "$data_dir" "$data_rev" "$input_field" "$max_seq_len" \
              "$seed" "$expected_steps" "$parity_mode" "$run_dir" "$OUT_ROOT/data" "$hub_repo" "$run_dir.train.log" "$LEDGER_JSONL" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from src.asr.train_whisper import push_artifacts_to_hub
from src.slm.sft_gemma import build_two_step_messages, load_jsonl

# Preregistered immutable SFT hyperparameters (never read from mutable env vars; Codex M12)
PREREG_LR = 2e-4
PREREG_BS = 8
PREREG_GA = 2
PREREG_EPOCHS = 3
PREREG_LORA_R = 32
PREREG_LORA_ALPHA = 64

(
    arm_label, arm_group, exp_model, exp_model_rev, data_dir_s, exp_data_rev, exp_field, exp_seq_s,
    exp_seed_s, exp_steps_s, parity_mode, run_dir_s, data_root_s, repo_id, log_p_s, ledger_p_s,
) = sys.argv[1:17]

data_dir = Path(data_dir_s)
run_dir = Path(run_dir_s)
data_root = Path(data_root_s)
log_p = Path(log_p_s)
ledger_p = Path(ledger_p_s)
best_dir = run_dir / "best_adapter"
metrics_p = run_dir / "sft_metrics.json"

if not metrics_p.exists() or not best_dir.exists():
    raise SystemExit(f"FATAL: Missing metrics or best_adapter for {arm_label}")

met = json.loads(metrics_p.read_text(encoding="utf-8"))

# 1. Core hyperparameter, dataset_revision, & step parity checks BEFORE publishing
checks = [
    ("model_id", met.get("model_id"), exp_model),
    ("model_revision", met.get("model_revision"), exp_model_rev),
    ("dataset_revision", met.get("dataset_revision"), exp_data_rev),
    ("input_field", met.get("input_field"), exp_field),
    ("max_seq_len", int(met.get("max_seq_len", -1)), int(exp_seq_s)),
    ("seed", int(met.get("seed", -1)), int(exp_seed_s)),
    ("global_opt_steps", int(met.get("global_opt_steps", -1)), int(exp_steps_s)),
    ("selected_checkpoint_opt_step", int(met.get("selected_checkpoint_opt_step", -1)), int(exp_steps_s)),
    ("checkpoint_select", met.get("checkpoint_select"), "final"),
    ("batch_size", int(met.get("batch_size", -1)), PREREG_BS),
    ("grad_accum", int(met.get("grad_accum", -1)), PREREG_GA),
    ("epochs", int(met.get("epochs", -1)), PREREG_EPOCHS),
    ("lora_r", int(met.get("lora_r", -1)), PREREG_LORA_R),
    ("lora_alpha", int(met.get("lora_alpha", -1)), PREREG_LORA_ALPHA),
    ("dropped_train_count", int(met.get("dropped_train_count", -1)), 0),
    ("dropped_val_count", int(met.get("dropped_val_count", -1)), 0),
    ("retained_train_dialogues", int(met.get("retained_train_dialogues", -1)), 4500),
    ("retained_val_dialogues", int(met.get("retained_val_dialogues", -1)), 500),
]
for k, got, exp in checks:
    if got != exp:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): {k}={got!r} != expected {exp!r}")
if abs(float(met.get("lr", -1.0)) - PREREG_LR) > 1e-12:
    raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): lr={met.get('lr')} != {PREREG_LR}")

def _expected_train_targets_sha(jsonl_path: Path, field: str) -> str:
    h = hashlib.sha256()
    for idx, rec in enumerate(load_jsonl(jsonl_path)):
        rec_id = str(rec.get("id") or f"row_{idx:05d}")
        msgs = build_two_step_messages(rec, input_field=field)
        asst_sig = "\x1f".join(m["content"] for m in msgs if m.get("role") == "assistant")
        h.update(f"{rec_id}\x1e{asst_sig}\n".encode("utf-8"))
    return h.hexdigest()

# 2. Ordered ID & Target Hash parity checks BEFORE publishing
if parity_mode == "exact_r1_v1":
    ref = json.loads((data_root / "r1_v1_parity_ref.json").read_text(encoding="utf-8"))
    for k in ("retained_train_ids", "retained_val_ids", "train_targets_sha256", "val_targets_sha256"):
        if met.get(k) != ref[k]:
            raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): {k} differs from Round-1 v1 baseline!")
elif parity_mode == "realistic_v1":
    ref = json.loads((data_root / "r1_v1_parity_ref.json").read_text(encoding="utf-8"))
    for k in ("retained_train_ids", "retained_val_ids", "val_targets_sha256"):
        if met.get(k) != ref[k]:
            raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): {k} differs from v1 baseline!")
    rep = json.loads((data_dir / "realistic_noise_report.json").read_text(encoding="utf-8"))
    if hashlib.sha256((data_dir / "train.jsonl").read_bytes()).hexdigest() != rep["splits"]["train"]["sha256"]:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): realistic train.jsonl SHA mismatch vs report!")
    exp_tr_sha = _expected_train_targets_sha(data_dir / "train.jsonl", exp_field)
    if met.get("train_targets_sha256") != exp_tr_sha:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): Arm D train_targets_sha256 mismatch!")
elif parity_mode == "v2_clean_mild":
    ref = json.loads((data_root / "v2_parity_ref.json").read_text(encoding="utf-8"))
    for k in ("retained_train_ids", "retained_val_ids", "train_targets_sha256", "val_targets_sha256"):
        if met.get(k) != ref[k]:
            raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): v2 {k} mismatch!")
elif parity_mode == "realistic_v2":
    ref = json.loads((data_root / "v2_parity_ref.json").read_text(encoding="utf-8"))
    for k in ("retained_train_ids", "retained_val_ids", "val_targets_sha256"):
        if met.get(k) != ref[k]:
            raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): realistic v2 {k} mismatch!")
    rep = json.loads((data_dir / "realistic_noise_report.json").read_text(encoding="utf-8"))
    if hashlib.sha256((data_dir / "train.jsonl").read_bytes()).hexdigest() != rep["splits"]["train"]["sha256"]:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): realistic v2 train.jsonl SHA mismatch vs report!")
    exp_tr_sha = _expected_train_targets_sha(data_dir / "train.jsonl", exp_field)
    if met.get("train_targets_sha256") != exp_tr_sha:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): Arm F train_targets_sha256 mismatch!")
elif parity_mode == "qwen3_v1":
    # Compare directly against pinned Round-1 v1 target/ID reference (tokenizer-independent assistant target hashes; Claude Minor 8)
    ref = json.loads((data_root / "r1_v1_parity_ref.json").read_text(encoding="utf-8"))
    for k in ("retained_train_ids", "retained_val_ids", "train_targets_sha256", "val_targets_sha256"):
        if met.get(k) != ref[k]:
            raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): qwen3 {k} differs from pinned v1 reference!")
    if int(met.get("retained_train_count", -1)) != 8460:
        raise SystemExit(f"FATAL PRE-PUBLISH PARITY FAILURE ({arm_label}): qwen3 retained_train_count={met.get('retained_train_count')} != 8460!")
else:
    raise SystemExit(f"FATAL: Unknown parity_mode={parity_mode!r}")

print(f"  ✓ Pre-publish parity verified for {arm_label} (group={arm_group}, steps={met['global_opt_steps']}, mode={parity_mode})")

# 3. Publish ONLY AFTER all parity invariants pass, then SHA-verify remotely!
push_artifacts_to_hub(best_checkpoint_dir=best_dir, artifact_files=[metrics_p, log_p], hub_repo=repo_id, private=True)

api = HfApi()
rev = api.repo_info(repo_id=repo_id, repo_type="model").sha
w_name = "adapter_model.safetensors" if (best_dir / "adapter_model.safetensors").exists() else "adapter_model.bin"
for local_p, remote_name in ((best_dir / w_name, w_name), (metrics_p, "artifacts/sft_metrics.json")):
    local_sha = hashlib.sha256(local_p.read_bytes()).hexdigest()
    remote_p = hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="model", revision=rev, force_download=True)
    if hashlib.sha256(Path(remote_p).read_bytes()).hexdigest() != local_sha:
        raise SystemExit(f"FATAL: Remote SHA-256 mismatch on {repo_id}:{remote_name}@{rev}")

# Ledger entry schema matches `validate_arm_manifest` directly (includes `group`; Claude N5)
entry = {
    "name": arm_label,
    "group": arm_group,
    "seed": met["seed"],
    "base_model": met["model_id"],
    "base_revision": met["model_revision"],
    "adapter": repo_id,
    "adapter_revision": rev,
    "dataset_revision": met["dataset_revision"],
    "input_field": met["input_field"],
    "global_opt_steps": met["global_opt_steps"],
    "train_targets_sha256": met["train_targets_sha256"],
    "val_targets_sha256": met["val_targets_sha256"],
    "val_clean": met.get("best_val_clean"),
    "val_noisy": met.get("best_val_noisy"),
}
with open(ledger_p, "a", encoding="utf-8") as f:
    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
print(f"✓ Verified private adapter {arm_label}@{rev[:12]} -> https://huggingface.co/{repo_id}")
PYEOF
}

GEMMA_SMOKE_DONE=0
run_gemma_smoke_once() {
    if [[ "$GEMMA_SMOKE_DONE" == "1" ]]; then
        return 0
    fi
    SMOKE_G="$(mktemp -d /tmp/r2_gemma_smoke_XXXXXX)"
    TMP_DIRS+=("$SMOKE_G")
    python3 -u -m src.slm.sft_gemma --mode dryrun --model-id "$GEMMA_BASE" --model-revision "$GEMMA_REV" \
        --dtype bf16 --device cuda --max-steps 1 --batch-size 2 --grad-accum 1 --lora-r 8 --output-dir "$SMOKE_G"
    rm -rf "$SMOKE_G"
    GEMMA_SMOKE_DONE=1
}

if [[ "$STAGE" == "e1_causal" || "$STAGE" == "all" ]]; then
    run_gemma_smoke_once
    for S in 43 44; do
        train_and_push_arm "gemma_v1_clean_s${S}" "gemma_v1_clean" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v1" "$P2_V1_REV" "clean_text" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v1-clean-s${S}" 846 "exact_r1_v1"
        train_and_push_arm "gemma_v1_learned_s${S}" "gemma_v1_learned" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v1" "$P2_V1_REV" "noisy_asr" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v1-learned-s${S}" 846 "exact_r1_v1"
    done
    for S in 42 43 44; do
        train_and_push_arm "gemma_v1_random_s${S}" "gemma_v1_random" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v1_arm_c_random" "${P2_V1_REV}_arm_c" "noisy_asr" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v1-random-s${S}" 846 "exact_r1_v1"
    done
fi

if [[ "$STAGE" == "e2_factorial" || "$STAGE" == "all" ]]; then
    run_gemma_smoke_once
    train_and_push_arm "gemma_v1_realistic_s42" "gemma_v1_realistic" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v1_arm_d_realistic" "${P2_V1_REV}_arm_d" "noisy_asr" 1024 42 "${HF_USER}/r2-gemma3-4b-v1-realistic-s42" 846 "realistic_v1"
    train_and_push_arm "gemma_v2_clean_s42" "gemma_v2_clean" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2" "$P2_V2_REV" "clean_text" 1024 42 "${HF_USER}/r2-gemma3-4b-v2-clean-s42" 846 "v2_clean_mild"
    train_and_push_arm "gemma_v2_mild_s42" "gemma_v2_mild" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2" "$P2_V2_REV" "noisy_asr" 1024 42 "${HF_USER}/r2-gemma3-4b-v2-mild-s42" 846 "v2_clean_mild"
    train_and_push_arm "gemma_v2_realistic_s42" "gemma_v2_realistic" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2_arm_f_realistic" "${P2_V2_REV}_arm_f" "noisy_asr" 1024 42 "${HF_USER}/r2-gemma3-4b-v2-realistic-s42" 846 "realistic_v2"
fi

if [[ "$STAGE" == "e2_winner" ]]; then
    run_gemma_smoke_once
    for S in 43 44; do
        case "$WINNER_GROUP" in
            gemma_v1_realistic)
                train_and_push_arm "gemma_v1_realistic_s${S}" "gemma_v1_realistic" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v1_arm_d_realistic" "${P2_V1_REV}_arm_d" "noisy_asr" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v1-realistic-s${S}" 846 "realistic_v1"
                ;;
            gemma_v2_clean)
                train_and_push_arm "gemma_v2_clean_s${S}" "gemma_v2_clean" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2" "$P2_V2_REV" "clean_text" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v2-clean-s${S}" 846 "v2_clean_mild"
                ;;
            gemma_v2_mild)
                train_and_push_arm "gemma_v2_mild_s${S}" "gemma_v2_mild" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2" "$P2_V2_REV" "noisy_asr" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v2-mild-s${S}" 846 "v2_clean_mild"
                ;;
            gemma_v2_realistic)
                train_and_push_arm "gemma_v2_realistic_s${S}" "gemma_v2_realistic" "$GEMMA_BASE" "$GEMMA_REV" "$OUT_ROOT/data/p2_v2_arm_f_realistic" "${P2_V2_REV}_arm_f" "noisy_asr" 1024 "$S" "${HF_USER}/r2-gemma3-4b-v2-realistic-s${S}" 846 "realistic_v2"
                ;;
        esac
    done
fi

if [[ "$STAGE" == "e3_qwen3" || "$STAGE" == "all" ]]; then
    SMOKE_Q="$(mktemp -d /tmp/r2_qwen3_smoke_XXXXXX)"
    TMP_DIRS+=("$SMOKE_Q")
    python3 -u -m src.slm.sft_gemma --mode dryrun --model-id "$QWEN3_BASE" --model-revision "$QWEN3_REV" \
        --dtype bf16 --device cuda --max-steps 1 --batch-size 2 --grad-accum 1 --lora-r 8 --max-seq-len 1280 --output-dir "$SMOKE_Q"
    rm -rf "$SMOKE_Q"

    for S in 42 43 44; do
        train_and_push_arm "qwen3_v1_clean_s${S}" "qwen3_v1_clean" "$QWEN3_BASE" "$QWEN3_REV" "$OUT_ROOT/data/p2_v1" "$P2_V1_REV" "clean_text" 1280 "$S" "${HF_USER}/r2-qwen3-4b-v1-clean-s${S}" 1587 "qwen3_v1"
        train_and_push_arm "qwen3_v1_learned_s${S}" "qwen3_v1_learned" "$QWEN3_BASE" "$QWEN3_REV" "$OUT_ROOT/data/p2_v1" "$P2_V1_REV" "noisy_asr" 1280 "$S" "${HF_USER}/r2-qwen3-4b-v1-learned-s${S}" 1587 "qwen3_v1"
    done
fi

echo ""
echo "========================================================================"
echo "  ✓ ROUND-2 SFT MATRIX STAGE '${STAGE}' COMPLETE & REMOTE SHA-256 VERIFIED ON HF!"
echo "  Ledger: $LEDGER_JSONL"
echo "  >>> VERIFY OFF-INSTANCE ON UBUNTU & DESTROY DROPLET TO STOP \$1.99/HR BILLING! <<<"
echo "========================================================================"
