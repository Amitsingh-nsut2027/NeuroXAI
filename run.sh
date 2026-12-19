#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
  echo 'Create the Python environment first. See README.md.'
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py "$@"
