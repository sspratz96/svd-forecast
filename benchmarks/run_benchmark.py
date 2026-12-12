"""Benchmark de svdforecast contra baselines estadísticos.

Tres suites:

- ``curated``: 13 series públicas elegidas por propiedad (ver
  ``svdforecast.datasets.CATALOG``), backtesting rolling-origin.
- ``m4``: subconjuntos de la competencia M4 con el split oficial y las
  métricas oficiales (sMAPE, MASE, OWA vs Naive2).
- ``retail``: panel de 133 series de retail australiano; compara SSA
  univariado contra mSSA (una regresión compartida por todas las series).

Uso (desde la raíz del repo):

    python benchmarks/run_benchmark.py curated
    python benchmarks/run_benchmark.py m4 --freq Hourly
    python benchmarks/run_benchmark.py m4 --freq Monthly --n 600
    python benchmarks/run_benchmark.py retail

Los resultados quedan en ``benchmarks/results/`` (métricas por serie y
fold en CSV, pronósticos en JSON comprimido).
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

from svdforecast import (  # noqa: E402
    mase,
    mssa_auto_forecast,
    naive,
    naive2,
    page_auto_forecast,
    seasonal_naive,
    segment_svd_forecast_h,
    smape,
    ssa_auto_forecast,
)
from svdforecast import datasets as D  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
SEASONS = {"taylor": [48, 336], "vic_elec": [7, 365]}  # estacionalidad múltiple


# ------------------------------------------------------------------ métodos


def _sf(model, y, h):
    warnings.filterwarnings("ignore")
    return np.asarray(model.forecast(y=np.asarray(y, float), h=h)["mean"], float)


def build_methods(m: int, n: int, seasons: list[int] | None, suite: str) -> dict:
    """Diccionario nombre -> f(train, h) -> (pronóstico, parámetros)."""
    from statsforecast.models import MSTL, AutoARIMA, AutoETS, AutoTheta

    seasons = seasons or ([m] if m > 1 else None)
    M: dict = {
        "Naive": lambda y, h: (naive(y, h), None),
        "Naive2": lambda y, h: (naive2(y, h, m), None),
    }
    if m > 1:
        M["SNaive"] = lambda y, h: (seasonal_naive(y, h, m), None)
    # ETS: estacional hasta m=24; con estacionalidad larga o múltiple,
    # MSTL con tendencia ETS (recomendación de statsforecast)
    if seasons and (max(seasons) > 24 or len(seasons) > 1):
        M["ETS"] = lambda y, h: (
            _sf(MSTL(season_length=seasons, trend_forecaster=AutoETS(model="ZZN")), y, h),
            {"model": f"MSTL{seasons}+ETS"},
        )
    else:
        M["ETS"] = lambda y, h: (_sf(AutoETS(season_length=max(m, 1)), y, h), None)
    M["Theta"] = lambda y, h: (_sf(AutoTheta(season_length=max(m, 1)), y, h), None)
    if m <= 12 and suite != "retail":
        M["ARIMA"] = lambda y, h: (_sf(AutoARIMA(season_length=max(m, 1)), y, h), None)
    if suite == "curated":
        w = m if (m > 1 and n // m >= 6) else None

        def seg(y, h, w=w):
            ww = w or h
            return segment_svd_forecast_h(y, w=ww, k=3, h=h), {"w": ww, "k": 3}

        M["SSA-2021"] = seg
    M["Page-SVD"] = lambda y, h: page_auto_forecast(y, h, m, embedding="page", return_params=True)
    M["Hankel-Reg"] = lambda y, h: page_auto_forecast(y, h, m, embedding="hankel", return_params=True)
    M["SSA"] = lambda y, h: ssa_auto_forecast(y, h, m, return_params=True)
    return M


COMBOS = {
    "Comb(ETS,Theta)": ["ETS", "Theta"],
    "Comb(ETS,Theta,SSA)": ["ETS", "Theta", "SSA"],
}


def run_one(task: dict) -> tuple[list[dict], dict]:
    """Corre todos los métodos sobre un (serie, fold)."""
    y_tr, y_te, h, m = task["train"], task["test"], task["h"], task["m"]
    methods = build_methods(m, len(y_tr), task.get("seasons"), task["suite"])
    rows, preds = [], {}
    for name, fn in methods.items():
        t0 = time.perf_counter()
        try:
            f, p = fn(y_tr, h)
            f = np.asarray(f, float)[:h]
            if not np.all(np.isfinite(f)):
                raise ValueError("pronóstico no finito")
        except Exception as e:  # noqa: BLE001 - se registra y se sigue
            f, p = np.full(h, np.nan), {"error": str(e)[:120]}
        dt = time.perf_counter() - t0
        preds[name] = f
        rows.append(_row(task, name, f, dt, p))
    for name, parts in COMBOS.items():
        if all(k in preds and np.all(np.isfinite(preds[k])) for k in parts):
            f = np.mean([preds[k] for k in parts], axis=0)
            preds[name] = f
            rows.append(_row(task, name, f, 0.0, None))
    pred_out = {
        "series": task["series"], "fold": task["fold"], "origin": task["origin"],
        "actual": y_te.tolist(), "preds": {k: v.tolist() for k, v in preds.items()},
    }
    return rows, pred_out


def _row(task, name, f, dt, params):
    y_tr, y_te, m = task["train"], task["test"], task["m"]
    ok = np.all(np.isfinite(f))
    return {
        "suite": task["suite"], "series": task["series"],
        "category": task.get("category", ""), "fold": task["fold"],
        "origin": task["origin"], "n_train": len(y_tr), "h": len(y_te), "m": m,
        "method": name,
        "mase": mase(y_te, f, y_tr, m=max(m, 1)) if ok else np.nan,
        "smape": smape(y_te, f) if ok else np.nan,
        "seconds": round(dt, 4),
        "params": json.dumps(params) if params else "",
    }


# -------------------------------------------------------------------- suites


def tasks_curated() -> list[dict]:
    out = []
    for key, spec in D.CATALOG.items():
        y = D.load(key)
        n = len(y)
        for i in range(spec.n_folds):
            o = n - spec.h * (spec.n_folds - i)
            out.append({
                "suite": "curated", "series": key, "fold": i, "origin": o,
                "train": y[:o], "test": y[o : o + spec.h], "h": spec.h, "m": spec.m,
                "seasons": SEASONS.get(key),
            })
    return out


def tasks_m4(freq: str, n: int | None) -> list[dict]:
    return [
        {
            "suite": f"m4_{freq.lower()}", "series": s["id"], "category": s["category"],
            "fold": 0, "origin": len(s["train"]), "train": s["train"], "test": s["test"],
            "h": s["h"], "m": s["m"],
        }
        for s in D.load_m4(freq, n=n)
    ]


def tasks_retail(h: int = 12, n_folds: int = 3) -> tuple[list[dict], pd.DataFrame]:
    P = D.load_aus_retail()
    Y = P.to_numpy()
    T = len(Y)
    out = []
    for i in range(n_folds):
        o = T - h * (n_folds - i)
        for j, sid in enumerate(P.columns):
            out.append({
                "suite": "retail", "series": sid, "category": P.attrs["meta"].loc[sid, "Industry"],
                "fold": i, "origin": o, "train": Y[:o, j], "test": Y[o : o + h, j],
                "h": h, "m": 12,
            })
    return out, P


def run_panel_methods(P: pd.DataFrame, h: int = 12, n_folds: int = 3):
    """mSSA (Page y Hankel) sobre el panel completo, por fold."""
    Y = P.to_numpy()
    T = len(Y)
    rows, preds = [], []
    for i in range(n_folds):
        o = T - h * (n_folds - i)
        for emb, name in [("page", "mSSA-Page"), ("hankel", "mSSA-Hankel")]:
            t0 = time.perf_counter()
            F, p = mssa_auto_forecast(Y[:o], h, m=12, embedding=emb, return_params=True)
            dt = (time.perf_counter() - t0) / Y.shape[1]  # tiempo por serie
            for j, sid in enumerate(P.columns):
                task = {
                    "suite": "retail", "series": sid,
                    "category": P.attrs["meta"].loc[sid, "Industry"], "fold": i,
                    "origin": o, "train": Y[:o, j], "test": Y[o : o + h, j], "m": 12,
                }
                rows.append(_row(task, name, F[:, j], dt, p))
                preds.append({"series": sid, "fold": i, "method": name, "pred": F[:, j].tolist()})
    return rows, preds


# ---------------------------------------------------------------------- main


def _run_pool(tasks, workers):
    rows, preds = [], []
    with Pool(workers) as pool:
        for k, (r, p) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            rows.extend(r)
            preds.append(p)
            if k % 25 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}", flush=True)
    return rows, preds


def _save(name, rows, preds):
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["series", "fold", "method"])
    df.to_csv(RESULTS / f"{name}_metrics.csv", index=False)
    with gzip.open(RESULTS / f"{name}_preds.json.gz", "wt") as f:
        json.dump(preds, f)
    print(f"-> {RESULTS / (name + '_metrics.csv')} ({len(df)} filas)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["curated", "m4", "retail"])
    ap.add_argument("--freq", default="Hourly")
    ap.add_argument("--n", type=int, default=None, help="muestra estratificada (M4)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    t0 = time.time()
    if a.suite == "curated":
        rows, preds = _run_pool(tasks_curated(), a.workers)
        _save("curated", rows, preds)
    elif a.suite == "m4":
        rows, preds = _run_pool(tasks_m4(a.freq, a.n), a.workers)
        _save(f"m4_{a.freq.lower()}", rows, preds)
    else:
        tasks, P = tasks_retail()
        rows, preds = _run_pool(tasks, a.workers)
        prow, ppred = run_panel_methods(P)
        _save("retail", rows + prow, preds + ppred)
    print(f"tiempo total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
