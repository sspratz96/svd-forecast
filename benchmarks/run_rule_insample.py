"""La regla 'método 2021 fijo o Naive2' sobre la muestra de desarrollo (semilla 2026).

Sirve de referencia para la validación fuera de muestra.

    python benchmarks/run_rule_insample.py
"""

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

from run_benchmark import RESULTS, _row, tasks_m4  # noqa: E402
from svdforecast import segment_svd_rule_forecast  # noqa: E402


def run_one(task):
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    f, p = segment_svd_rule_forecast(task["train"], task["h"], task["m"], return_params=True)
    return [_row(task, "SSA-2021-regla", f, time.perf_counter() - t0, p)]


if __name__ == "__main__":
    tasks = tasks_m4("Monthly", 600)
    with Pool(os.cpu_count() or 1) as pool:
        rows = [r for rr in pool.map(run_one, tasks) for r in rr]
    pd.DataFrame(rows).to_csv(RESULTS / "rule_insample_m4_monthly_metrics.csv", index=False)
    print("ok", len(rows))
