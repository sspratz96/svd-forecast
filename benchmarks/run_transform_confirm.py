"""Confirmación de H1 de la etapa 1 (pre-registro en docs/transformacion.md).

    python benchmarks/run_transform_confirm.py monthly_new
    python benchmarks/run_transform_confirm.py hourly_prev
    python benchmarks/run_transform_confirm.py electricity
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_benchmark import RESULTS  # noqa: E402
from run_transform import run_one  # noqa: E402
from svdforecast import datasets as D  # noqa: E402


def task(suite, sid, fold, y, o, h, m, cat=""):
    return {"suite": suite, "series": sid, "category": cat, "fold": fold, "origin": o,
            "train": np.asarray(y[:o], float), "test": np.asarray(y[o:o + h], float), "h": h, "m": m}


def tasks_monthly_new():
    used = pd.read_csv(RESULTS / "m4_monthly_metrics.csv").series.unique()
    S = D.load_m4("Monthly", n=600, seed=2027, exclude=used)
    assert not {s["id"] for s in S} & set(used)
    return [task("m4_monthly_new", s["id"], 0, np.r_[s["train"], s["test"]], len(s["train"]), 18, 12,
                 s["category"]) for s in S]


def tasks_hourly_prev():
    out = []
    for s in D.load_m4("Hourly"):
        y = s["train"]
        for fold, cut in enumerate((96, 48)):
            out.append(task("m4_hourly_prev", s["id"], fold, y, len(y) - cut, 48, 24, s["category"]))
    return out


def tasks_electricity():
    out = []
    y = D.load("taylor")
    n = len(y)
    for i in range(7):  # 7 días anteriores a los 7 del banco curado
        o = n - 48 * 14 + 48 * i
        out.append(task("electricity", "taylor", i, y, o, 48, 48))
    v = D._rdataset("tsibbledata", "vic_elec")["Demand"].to_numpy(float)
    v = v[: len(v) // 2 * 2].reshape(-1, 2).sum(axis=1)  # media hora -> hora
    for i in range(7):
        o = len(v) - 24 * 7 + 24 * i
        t = task("electricity", "vic_elec", i, v, o, 24, 24)
        t["train"] = t["train"][-1000:]  # 1.000 horas previas (pre-registrado)
        out.append(t)
    return out


def _regular(ts: "pd.Series", freq: str, max_gap: int = 3) -> "pd.Series":
    """Grilla regular; interpola huecos de hasta ``max_gap`` periodos (pre-registrado)."""
    ts = ts.sort_index()
    ts = ts[~ts.index.duplicated()]
    full = ts.reindex(pd.date_range(ts.index.min(), ts.index.max(), freq=freq))
    return full.interpolate(limit=max_gap, limit_area="inside")


def tasks_external():
    """Series reales de alta frecuencia fuera de M4 (pre-registro en docs/transformacion.md)."""
    out, skipped = [], []

    def add(name, y, m, h, n_orig, train_len=1000):
        y = np.asarray(y, float)
        n = len(y)
        for i in range(n_orig):
            o = n - h * (n_orig - i)
            lo = max(0, o - train_len)
            win = y[lo:o + h]
            if np.isnan(win).any():
                skipped.append((name, i))
                continue
            t = task("external", name, i, y, o, h, m)
            t["train"] = t["train"][lo:]
            out.append(t)

    p = D._rdataset("tsibble", "pedestrian")
    p["t"] = pd.to_datetime(p["Date_Time"])
    for sensor, g in p.groupby("Sensor"):
        add(f"pedestrian:{sensor}", _regular(g.set_index("t")["Count"].astype(float), "h"), 24, 24, 14)
    b = D._rdataset("fpp3", "bank_calls")
    b["t"] = pd.to_datetime(b["DateTime"])
    blocks = []
    for _, g in b.groupby(b["t"].dt.date):
        v = g.sort_values("t")["Calls"].to_numpy(float)
        if len(v) == 169:  # día hábil completo
            blocks.append(v.reshape(13, 13).sum(axis=1))
    add("bank_calls", np.concatenate(blocks), 13, 13, 14)
    z = D._rdataset("gt", "pizzaplace")
    daily = z.groupby(pd.to_datetime(z["date"])).size()
    daily = daily.reindex(pd.date_range("2015-01-01", "2015-12-31", freq="D"), fill_value=0)
    add("pizzaplace", daily.to_numpy(float), 7, 7, 8, train_len=10_000)
    w = D._rdataset("nycflights13", "weather")
    w["t"] = pd.to_datetime(w["time_hour"])
    for origin, g in w.groupby("origin"):
        add(f"weather:{origin}", _regular(g.set_index("t")["temp"].astype(float), "h"), 24, 24, 14)
    print(f"external: {len(out)} pronósticos; excluidos por huecos: {skipped or 'ninguno'}", flush=True)
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    tasks = {"monthly_new": tasks_monthly_new, "hourly_prev": tasks_hourly_prev,
             "electricity": tasks_electricity, "external": tasks_external}[name]()
    rows = []
    with Pool(os.cpu_count() or 1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.extend(r)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    out = RESULTS / f"transform_confirm_{name}_metrics.csv"
    pd.DataFrame(rows).sort_values(["series", "fold", "method"]).to_csv(out, index=False)
    print("->", out, len(rows))
