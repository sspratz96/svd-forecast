"""Método 2021 con selección automática (``segment_svd_auto_forecast``).

Mismos cortes que ``run_benchmark.py``. Además de la variante automática,
evalúa la combinación ETS + Theta + SSA-2021-auto usando los pronósticos
de ETS y Theta ya guardados por el benchmark principal.

    python benchmarks/run_ssa2021_auto.py curated
    python benchmarks/run_ssa2021_auto.py m4 --freq Hourly
"""

from __future__ import annotations

import argparse
import gzip
import json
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
from svdforecast import segment_svd_auto_forecast  # noqa: E402

_PREDS: dict = {}


def _base_preds(name):
    if name not in _PREDS:
        with gzip.open(RESULTS / f"{name}_preds.json.gz", "rt") as f:
            _PREDS[name] = {(p["series"], p["fold"]): p["preds"] for p in json.load(f)}
    return _PREDS[name]


def run_one(args):
    task, name = args
    warnings.filterwarnings("ignore")
    y, h, m = task["train"], task["h"], task["m"]
    t0 = time.perf_counter()
    f, p = segment_svd_auto_forecast(y, h, m, return_params=True)
    rows = [_row(task, "SSA-2021-auto", f, time.perf_counter() - t0, p)]
    base = _base_preds(name).get((task["series"], task["fold"]), {})
    if "ETS" in base and "Theta" in base:
        comb = np.mean([np.asarray(base["ETS"]), np.asarray(base["Theta"]), f], axis=0)
        if np.all(np.isfinite(comb)):
            rows.append(_row(task, "Comb(ETS,Theta,SSA-2021-auto)", comb, 0.0, None))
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
        for k, r in enumerate(pool.imap_unordered(run_one, [(t, name) for t in tasks]), 1):
            rows.extend(r)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    out = RESULTS / f"auto2021_{name}_metrics.csv"
    pd.DataFrame(rows).sort_values(["series", "fold", "method"]).to_csv(out, index=False)
    print(f"-> {out} ({len(rows)} filas)")


if __name__ == "__main__":
    main()
