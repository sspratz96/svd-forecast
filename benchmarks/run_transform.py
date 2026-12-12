"""Etapa 1 del vuelco: la SVD como transformación para modelos tradicionales.

Pre-registro en docs/transformacion.md.

    python benchmarks/run_transform.py --freq Hourly
    python benchmarks/run_transform.py --freq Monthly --n 600
"""

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_benchmark import RESULTS, _row, tasks_m4  # noqa: E402
from svdforecast import naive2  # noqa: E402
from svdforecast.transforms import transformed_forecast  # noqa: E402

MODELS = ["ETS", "Theta", "ARIMA", "AR-OLS"]
TRANSFORMS = ["original", "stl", "subseries", "svd", "svd_robust"]


def run_one(task):
    warnings.filterwarnings("ignore")
    y, h, m = task["train"], task["h"], task["m"]
    rows = [_row(task, "Naive2", naive2(y, h, m), 0.0, None)]
    for mdl in MODELS:
        for tr in TRANSFORMS:
            if mdl == "ARIMA" and tr == "original" and m > 12:
                continue  # excluido por costo (pre-registrado)
            t0 = time.perf_counter()
            f, p = transformed_forecast(y, h, m, mdl, tr, return_params=True)
            rows.append(_row(task, f"{mdl}|{tr}", f, time.perf_counter() - t0, p))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="Hourly")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    tasks = tasks_m4(a.freq, a.n)
    rows = []
    with Pool(os.cpu_count() or 1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.extend(r)
            if k % 50 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    out = RESULTS / f"transform_m4_{a.freq.lower()}_metrics.csv"
    pd.DataFrame(rows).sort_values(["series", "method"]).to_csv(out, index=False)
    print("->", out, len(rows))
