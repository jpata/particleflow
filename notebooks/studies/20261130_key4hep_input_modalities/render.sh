#!/usr/bin/env bash
set -euo pipefail

study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$study_dir/../../.." && pwd)"
default_python="$repo_dir/.venv/bin/python"
if [[ ! -x "$default_python" ]]; then
  default_python=python3
fi
python_bin="${PYTHON_BIN:-$default_python}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/particleflow-key4hep-modalities-mpl}"
export TF_CPP_MIN_LOG_LEVEL=3

"$python_bin" "$study_dir/render_notebook.py" "$@"

chrome_bin="${CHROME_BIN:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$chrome_bin" ]]; then
  chrome_profile="$(mktemp -d)"
  trap 'rm -rf -- "$chrome_profile"' EXIT
  "$chrome_bin" --headless --no-sandbox --disable-gpu --disable-background-networking \
    --no-pdf-header-footer --allow-file-access-from-files --user-data-dir="$chrome_profile" \
    --print-to-pdf="$study_dir/output/key4hep_input_modalities.slides.pdf" \
    "file://$study_dir/output/key4hep_input_modalities.slides.html" > "$study_dir/output/chrome.log" 2>&1
  echo "$study_dir/output/key4hep_input_modalities.slides.pdf"
fi
