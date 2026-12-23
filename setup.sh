#!/usr/bin/env bash
# One-time setup for macOS / Linux:  bash setup.sh
set -e
cd "$(dirname "$0")"

PY=""
for candidate in python3.11 python3.12 python3.13 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && \
     "$candidate" -c 'import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)' >/dev/null 2>&1; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "No compatible Python found. Install Python 3.11, 3.12, or 3.13 (64-bit)." >&2
  exit 1
fi
echo "Using Python: $("$PY" --version)"

if [ -x .venv/bin/python ] && ! .venv/bin/python -c "import sys" >/dev/null 2>&1; then
  echo "Existing .venv is broken on this machine. Recreating it..."
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
[ -f .env ] || cp .env.example .env
echo "Setup finished. Put your GEMINI_API_KEY in .env if you want AI explanations, then run: bash run.sh"
