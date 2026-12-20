# Linux / WSL / macOS entry points (Windows: use scripts\*.ps1).
PYTHON ?= python3
OUT ?= results
SIZES ?= small medium large
WORKERS ?= 1 2 4 8 10 12
REPS ?= 5

.PHONY: install test verify verify-quick experiments plots env

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

verify:
	$(PYTHON) verify.py --report $(OUT)/verify_report.json

verify-quick:
	$(PYTHON) verify.py --quick

env:
	mkdir -p $(OUT)/env
	$(PYTHON) -VV > $(OUT)/env/python_VV.txt 2>&1
	$(PYTHON) -c "import os, psutil, sys; print('os.cpu_count', os.cpu_count()); print('physical', psutil.cpu_count(logical=False)); print('logical', psutil.cpu_count(logical=True)); print('gil_enabled', getattr(sys, '_is_gil_enabled', lambda: True)())" > $(OUT)/env/core_counts.txt
	-lscpu > $(OUT)/env/lscpu.txt 2>&1
	-uname -a > $(OUT)/env/uname.txt
	$(PYTHON) -m pip freeze > $(OUT)/env/pip_freeze.txt

experiments: env
	$(PYTHON) -m experiments.run_matrix --out $(OUT) --reps $(REPS) --sizes $(SIZES) --workers $(WORKERS) $(MATRIX_FLAGS)
	$(MAKE) plots

plots:
	$(PYTHON) -m experiments.plots --summary $(OUT)/summary.csv --out $(OUT)/plots
