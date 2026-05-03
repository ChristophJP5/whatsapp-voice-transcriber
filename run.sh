#!/bin/bash
# WhatsApp Voice Transcriber Launcher
# Sets up the environment and runs the daemon or single-file mode

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Run: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

source venv/bin/activate

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

python3 src/main.py "$@"
