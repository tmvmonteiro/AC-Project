VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(PYTHON) -m pip

.PHONY: venv install run run-best run-windows run-task1 run-task1-best run-task1-windows run-task2 run-task3 clean

venv:
	python3 -m venv $(VENV)

install: venv requirements.txt
	$(PIP) install -r requirements.txt

run: run-task1

run-best: run-task1-best

run-windows: run-task1-windows

run-task1:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py

run-task1-best:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --best

run-task1-windows:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --windows

run-task2:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --task2

run-task3:
	PYTHONPATH=src/machine_learning $(PYTHON) src/machine_learning/main.py --task3

clean:
	rm -rf $(VENV)
