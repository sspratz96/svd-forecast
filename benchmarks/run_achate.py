"""Experimento: la idea del "achate" contra el método 2021 (SSA-2021).

Usa exactamente los mismos cortes que ``run_benchmark.py``; los baselines
se leen de esos resultados al comparar (``summarize_achate``).

    python benchmarks/run_achate.py curated
    python benchmarks/run_achate.py m4 --freq Hourly
"""

from __future__ import annotations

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

from run_benchmark import RESULTS, _row, tasks_curated, tasks_m4  # noqa: E402
from svdforecast import segment_svd_forecast_h  # noqa: E402
from svdforecast.experimental import achate_forecast, anchored_forecast  # noqa: E402

VARIANTS = {
    "Achate-k1": dict(k=1, align=True),
    "Achate-k3": dict(k=3, align=False),
    "Achate-k3-Procrustes": dict(k=3, align=True),
}


def run_one(task):
    warnings.filterwarnings("ignore")
    y, h, m = task["train"], task["h"], task["m"]
    w = m if (m > 1 and len(y) // m >= 6) else h  # misma convención que SSA-2021
    rows = []
    t0 = time.perf_counter()
    try:
        f = segment_svd_forecast_h(y, w=w, k=3, h=h)
        p = {"w": w, "k": 3}
    except Exception as e:  # noqa: BLE001
        f, p = np.full(h, np.nan), {"error": str(e)[:100]}
    rows.append(_row(task, "SSA-2021", np.asarray(f, float)[:h], time.perf_counter() - t0, p))
    for name, kw in VARIANTS.items():
        t0 = time.perf_counter()
        f, p = achate_forecast(y, w=w, h=h, return_params=True, **kw)
        rows.append(_row(task, name, f, time.perf_counter() - t0, p))
    for k in (2, 3):  # variante anclada en u1 (reparto beta_j)
        t0 = time.perf_counter()
        f, p = anchored_forecast(y, w=w, k=k, h=h, return_params=True)
        rows.append(_row(task, f"Anclado-k{k}", f, time.perf_counter() - t0, p))
    t0 = time.perf_counter()  # misma idea, con el pronosticador de SSA-2021
    f, p = anchored_forecast(y, w=w, k=3, h=h, model="sarima", return_params=True)
    rows.append(_row(task, "Anclado-k3-SARIMA", f, time.perf_counter() - t0, p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["curated", "m4"])
    ap.add_argument("--freq", default="Hourly")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    tasks = tasks_curated() if a.suite == "curated" else tasks_m4(a.freq, a.n)
    name = "curated" if a.suite == "curated" else f"m4_{a.freq.lower()}"
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.extend(r)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    out = RESULTS / f"achate_{name}_metrics.csv"
    pd.DataFrame(rows).sort_values(["series", "fold", "method"]).to_csv(out, index=False)
    print(f"-> {out} ({len(rows)} filas)")


if __name__ == "__main__":
    main()
