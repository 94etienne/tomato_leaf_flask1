#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Create and install the Python virtual environment using README.md first."
  exit 1
fi
exec .venv/bin/python app.py
