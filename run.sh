#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${1:-8504}"
echo "Starting ML-Based Fraud Detection System on http://localhost:${PORT}"
exec streamlit run app.py --server.port "${PORT}" --server.headless true
