#!/usr/bin/env bash
# End-to-end reproduction script for the NVIDIA A100 (80GB) >=32B benchmark suite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/5] Validating >=32B model registry and benchmark configuration..."
python3 scripts/validate_config.py

echo "[2/5] Running evaluator and statistical unit tests..."
python3 -m unittest discover -s tests -p "test_*.py"

if [[ "${REPRODUCE_MODE:-full}" == "report-only" ]]; then
  echo "[3/5] REPRODUCE_MODE=report-only: skipping live GPU model execution."
else
  echo "[3/5] Executing live >=32B multi-model benchmark suite on NVIDIA A100..."
  PYTHONUNBUFFERED=1 python3 -m bench.runner --skip-completed
fi

echo "[4/5] Regenerating SVG/PNG figures, JSON dataset, and interactive Plotly dashboard..."
python3 scripts/generate_current_report.py

echo "[5/5] Running repository security & hygiene gate..."
./scripts/security_check.sh

echo "Reproduction complete."
