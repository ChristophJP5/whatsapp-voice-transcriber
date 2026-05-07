#!/bin/bash
# WhatsApp Voice Transcriber Launcher
# Sets up the environment and runs the daemon or single-file mode

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating ./venv and installing Python dependencies..."
    python3 -m venv venv
    ./venv/bin/pip install -r requirements.txt
fi

source venv/bin/activate

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

python3 -m src.main "$@"
