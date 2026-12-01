from pathlib import Path
import sys
import pandas as pd

from cleaning import clean_datasets
from task1.pipeline import run_task1
from task2.pipeline import run_task2
from task3.pipeline import run_task3


PROJECT_DIR = Path(__file__).resolve().parent


def load_data(folder_path):
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {folder}")

    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {folder}")

    datasets = {}
    for file_path in csv_files:
        datasets[file_path.stem] = pd.read_csv(file_path, encoding="utf-8-sig")
    return datasets


def main():
    data_dir = PROJECT_DIR / "data"
    results_root = PROJECT_DIR / "results"

    datasets = load_data(data_dir)
    cleaned = clean_datasets(datasets)

    if "--task2" in sys.argv:
        return run_task2(cleaned, results_root / "task2")

    if "--task3" in sys.argv:
        return run_task3(cleaned, results_root / "task3")

    run_best = False
    if "--best" in sys.argv:
        run_best = True

    run_windows = False
    if "--windows" in sys.argv:
        run_windows = True

    return run_task1(cleaned, results_root / "task1", run_best=run_best, run_windows=run_windows)


if __name__ == "__main__":
    raise SystemExit(main())