"""Control de parsimonia: autorregresión lineal por mínimos cuadrados (AR-OLS).

Mismos cortes que el benchmark principal.

    python benchmarks/run_complexity.py curated
    python benchmarks/run_complexity.py m4 --freq Hourly
"""

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_benchmark import RESULTS, _row, tasks_curated, tasks_m4  # noqa: E402
from svdforecast.forecasting import ar_ols_auto_forecast  # noqa: E402


def run_one(task):
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    f, p = ar_ols_auto_forecast(task["train"], task["h"], task["m"], return_params=True)
    return [_row(task, "AR-OLS", f, time.perf_counter() - t0, p)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["curated", "m4"])
    ap.add_argument("--freq", default="Hourly")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    tasks = tasks_curated() if a.suite == "curated" else tasks_m4(a.freq, a.n)
    name = "curated" if a.suite == "curated" else f"m4_{a.freq.lower()}"
    with Pool(os.cpu_count() or 1) as pool:
        rows = [r for rr in pool.map(run_one, tasks) for r in rr]
    pd.DataFrame(rows).to_csv(RESULTS / f"complexity_{name}_metrics.csv", index=False)
    print("->", name, len(rows))
