#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon). Creates .venv and installs dependencies.
set -euo pipefail
cd "$(dirname "$0")"
PY=""
for c in python3.12 python3.11 python3.10; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10-3.12 not found. Install it first, e.g.:  brew install python@3.12"
  exit 1
fi
echo "using $($PY --version)"
$PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
if not torch.backends.mps.is_available():
    print("WARNING: MPS not available -> training will run on CPU (very slow). Are you on Apple Silicon + macOS >= 12.3?")
PY
echo "setup done. Next:  source .venv/bin/activate && python -m halo.selftest"
