SHELL := /bin/bash

ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
PARENT := $(abspath $(ROOT)/..)
VENV := $(PARENT)/.venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

# User-local static ffmpeg/ffprobe/exiftool live here (Phase 0).
export PATH := $(HOME)/.local/bin:$(VENV)/bin:$(PATH)
export PYTHONPATH := $(PARENT):$(PYTHONPATH)

.PHONY: help setup venv install fetch-models doctor lint test verify run db-init admin eval \
        download-data prepare-data leakage-check probes robustness train scan-demo \
        scan-smoke dataset-report tune-fusion clean-cache

help:
	@echo "DeepShield targets:"
	@echo "  make setup        Create venv, install pinned deps, fetch models, init DB"
	@echo "  make verify       ruff + pytest + model fetch + CUDA/tool smoke test"
	@echo "  make run          Launch Streamlit via ./run.sh"
	@echo "  make doctor       Environment/CUDA/tool checks only"
	@echo "  make lint|test    Individual checks"
	@echo "  make eval         Run the evaluation CLI (Phase 2)"
	@echo ""
	@echo "  make download-data   Fetch datasets (disk + checksum guarded)"
	@echo "  make prepare-data   Normalize datasets into train/val/test/external"
	@echo "  make leakage-check  SHA256 + generator split leakage report"
	@echo "  make probes         Format/geometry-only probes (must be near chance)"
	@echo "  make robustness     Generate JPEG/resize/social re-save slices"
	@echo "  make train          Fine-tune branch A (frozen backbone first)"
	@echo "  make scan-demo      CLI scan of a sample file"

setup: install fetch-models db-init
	@echo "Setup complete. Run: ./run.sh"

venv: $(VENV)/bin/python

$(VENV)/bin/python:
	cd $(PARENT) && python3 -m venv .venv

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r $(ROOT)/requirements.txt

fetch-models:
	$(PY) -m deepshield.scripts.fetch_models

db-init:
	$(PY) -m deepshield.core.db init

doctor:
	$(PY) -m deepshield.doctor

lint:
	cd $(PARENT) && $(VENV)/bin/ruff check deepshield

test:
	$(PY) -m pytest $(ROOT)/tests -q

# Mandatory phase-gate verification. Order matters: fetch the model first so
# the YuNet integrity check is meaningful.
verify: fetch-models lint test doctor scan-smoke
	@echo "VERIFY OK"

scan-smoke:
	$(PY) -m deepshield.scripts.verify_scan

run:
	cd $(PARENT) && ./deepshield/run.sh

admin:
	$(PY) -m deepshield.core.auth create-admin

eval:
	$(PY) -m deepshield.training.evaluate --model swin_smogy

download-data:
	$(PY) -m deepshield.training.download_data --all

prepare-data:
	$(PY) -m deepshield.training.prepare_data --dataset all --variant all

leakage-check:
	$(PY) -m deepshield.training.leakage_check

probes:
	$(PY) -m deepshield.training.probes

robustness:
	$(PY) -m deepshield.training.robustness

train:
	$(PY) -m deepshield.training.train

tune-fusion:
	$(PY) -m deepshield.training.tune_fusion

scan-demo:
	$(PY) -m deepshield.scan --help

clean-cache:
	find $(ROOT) -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf $(ROOT)/.pytest_cache $(ROOT)/.ruff_cache
