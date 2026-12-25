# NVIDIA A100 (80GB) Large-Scale (32B-72B) Open-Weight LLM Benchmark
# Dedicated branch: feature/A100 (standalone high-VRAM branch; do not merge into main)

SHELL := /bin/bash
PYTHON ?= python3

.PHONY: help validate test benchmark report security reproduce

help:
	@printf '%s\n' \
	  "NVIDIA A100 (80GB) Large-Scale (32B-72B) LLM Benchmark" \
	  "" \
	  "  make validate    Validate configs/models.json, benchmark.json, and tasks.jsonl" \
	  "  make test        Run unit tests for evaluators, config, and statistics" \
	  "  make benchmark   Run full 32B-72B benchmark suite on NVIDIA A100 (resumable)" \
	  "  make report      Regenerate docs/data/current.json, figures, and docs/index.html" \
	  "  make security    Run pre-push security, privacy, and hygiene gate" \
	  "  make reproduce   End-to-end A100 benchmark execution + dashboard build + gates"

validate:
	$(PYTHON) scripts/validate_config.py

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

benchmark:
	$(PYTHON) -m bench.runner --skip-completed

report:
	$(PYTHON) scripts/generate_current_report.py

security:
	./scripts/security_check.sh

reproduce: validate test benchmark report security
