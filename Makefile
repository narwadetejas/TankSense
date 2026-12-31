.PHONY: install sim eval test lint app all clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

sim:
	$(PYTHON) -m tanksense.sim.scenarios --split val --n-leak 30 --n-none 30 --seed 101
	$(PYTHON) -m tanksense.sim.scenarios --split test --n-leak 100 --n-none 100 --seed 11

eval:
	$(PYTHON) -m tanksense.eval.run_eval

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests app scripts

app:
	$(PYTHON) -m streamlit run app/main.py

all: sim eval test
	@echo "Done. Launch dashboard with: make app"

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('data/sim'), pathlib.Path('src/tanksense/eval/results')]]"
