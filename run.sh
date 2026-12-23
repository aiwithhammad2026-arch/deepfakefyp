#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Run setup.sh first." >&2
  exit 1
fi
if ! .venv/bin/python -c "import sys" >/dev/null 2>&1; then
  echo "The virtual environment is broken on this machine. Run setup.sh to repair it." >&2
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py "$@"
