VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(PYTHON) -m pip

.PHONY: venv install run run-best run-windows clean

venv:
	python3 -m venv $(VENV)

install: venv requirements.txt
	$(PIP) install -r requirements.txt

run: 
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py

run-best:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --best

run-windows:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --windows

clean:
	rm -rf $(VENV)