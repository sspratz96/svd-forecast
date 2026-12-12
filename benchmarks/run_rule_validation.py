"""Validación fuera de muestra de la regla 'método 2021 fijo o Naive2'.

Muestra nueva de M4 Monthly (semilla 2027) que excluye las series del
benchmark principal. Pre-registro en docs/benchmark.md §5.1.

    python benchmarks/run_rule_validation.py
"""

from __future__ import annotations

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

from run_benchmark import RESULTS, _row, _sf  # noqa: E402
from svdforecast import datasets as D  # noqa: E402
from svdforecast import naive2, segment_svd_forecast_h, segment_svd_rule_forecast  # noqa: E402

SEED = 2027


def run_one(task):
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

    warnings.filterwarnings("ignore")
    y, h, m = task["train"], task["h"], task["m"]
    w = m if (m > 1 and len(y) // m >= 6) else h
    meths = {
        "Naive2": lambda: (naive2(y, h, m), None),
        "ETS": lambda: (_sf(AutoETS(season_length=m), y, h), None),
        "Theta": lambda: (_sf(AutoTheta(season_length=m), y, h), None),
        "ARIMA": lambda: (_sf(AutoARIMA(season_length=m), y, h), None),
        "SSA-2021": lambda: (segment_svd_forecast_h(y, w=w, k=3, h=h), {"w": w, "k": 3}),
        "SSA-2021-regla": lambda: segment_svd_rule_forecast(y, h, m, return_params=True),
    }
    rows, preds = [], {}
    for name, fn in meths.items():
        t0 = time.perf_counter()
        try:
            f, p = fn()
            f = np.asarray(f, float)[:h]
        except Exception as e:  # noqa: BLE001
            f, p = np.full(h, np.nan), {"error": str(e)[:100]}
        preds[name] = f
        rows.append(_row(task, name, f, time.perf_counter() - t0, p))
    comb = np.mean([preds["ETS"], preds["Theta"]], axis=0)
    rows.append(_row(task, "Comb(ETS,Theta)", comb, 0.0, None))
    return rows


def main():
    used = pd.read_csv(RESULTS / "m4_monthly_metrics.csv").series.unique()
    sample = D.load_m4("Monthly", n=600, seed=SEED, exclude=used)
    assert not set(s["id"] for s in sample) & set(used), "la muestra nueva repite series"
    tasks = [{"suite": "m4_monthly_val", "series": s["id"], "category": s["category"], "fold": 0,
              "origin": len(s["train"]), "train": s["train"], "test": s["test"], "h": s["h"], "m": s["m"]}
             for s in sample]
    print(f"muestra nueva: {len(tasks)} series, 0 repetidas de las {len(used)} usadas", flush=True)
    rows = []
    with Pool(os.cpu_count() or 1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.extend(r)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    out = RESULTS / "rule_validation_m4_monthly_metrics.csv"
    pd.DataFrame(rows).sort_values(["series", "method"]).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
