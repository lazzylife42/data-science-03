#!/usr/bin/env bash
set -euo pipefail

VENV_DIR=".venv"

# Recrée le venv s'il est cassé (ex: brew a mis à jour Python)
if [ -d "$VENV_DIR" ] && ! "$VENV_DIR/bin/python" -c "" 2>/dev/null; then
    echo "venv cassé, recréation avec $(python3 --version)"
    rm -rf "$VENV_DIR"
fi

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install -r requirements.txt

echo "Env prêt. Active avec : source .venv/bin/activate"
