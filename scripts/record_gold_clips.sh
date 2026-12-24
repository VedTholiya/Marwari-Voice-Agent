#!/usr/bin/env bash
set -euo pipefail

# Launch the Marwari Gold Eval Recording Studio.
# Default: starts local server + HTTPS shareable link (for phone mic & remote speakers).
# Pass `--local-only` to run strictly on localhost without opening a tunnel.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: ${PYTHON_BIN} not found. Activate or create .venv first." >&2
  exit 1
fi

MODE_FLAG="--share"
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--local-only" ]]; then
    MODE_FLAG=""
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

cd "${REPO_ROOT}"
if [[ -n "${MODE_FLAG}" ]]; then
  exec "${PYTHON_BIN}" -m src.data.gold_recorder_app "${MODE_FLAG}" "${EXTRA_ARGS[@]}"
else
  exec "${PYTHON_BIN}" -m src.data.gold_recorder_app "${EXTRA_ARGS[@]}"
fi
