PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
export PYTHONUTF8 := 1

.PHONY: verify prepare test notebooks figures measure
verify:
	$(PYTHON) -B -m scripts.verify
	$(PYTHON) -B -m unittest -v tests.test_offline tests.test_flow

prepare:
	$(PYTHON) -m scripts.prepare

test: verify
	$(PYTHON) -m unittest -v tests.test_local tests.test_extra

notebooks:
	$(PYTHON) -m scripts.build_notebooks

figures:
	$(PYTHON) -m scripts.figure

measure:
	$(PYTHON) -m experiments.local
	$(PYTHON) -m experiments.matched
	$(PYTHON) -m experiments.memory_profile
