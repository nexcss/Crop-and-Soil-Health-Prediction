#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Activate the virtual environment
source .venv/bin/activate

# Start the FastAPI server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000