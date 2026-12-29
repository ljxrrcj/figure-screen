#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
if [[ "$(uname -s)" == Darwin ]]; then
    "$python_bin" -c 'import platform, sys
if platform.machine() != "arm64":
    sys.exit("Use native arm64 Python on Apple Silicon (disable Rosetta).")'
fi
"$python_bin" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import img_index, matching, torch
print(f"PyTorch {torch.__version__}, matching={matching.DEV}, SIFT={matching.FEATURE_DEVICE}, memory profile={matching.GB} GB")'
echo "source .venv/bin/activate"
