"""Oráculo de la variante anclada en u1: con c1 y beta_j REALES del paso
siguiente, ¿la ortogonalidad solo con u1 permite reconstruir el ciclo?

    python benchmarks/achate_anchored_oracle.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svdforecast import datasets as D, segment_embed  # noqa: E402
from svdforecast.experimental import _anchored_row, anchored_measure  # noqa: E402

print("| serie | k | MAE mejor posible en span(V) | MAE con c1 y beta reales | MAE solo u1 (k=1) | residuo medio de c1·beta+a1·a | |a_j| medio |")
print("|---|---|---|---|---|---|---|")
for key, w in [("co2", 12), ("nottem", 12), ("airpassengers", 12), ("a10", 12), ("auscafe", 12)]:
    X = segment_embed(D.load(key), w)
    xnext = X[-1]
    for k in (2, 3):
        real = anchored_measure(X, k, q=1)[-1]  # paso real Xtr -> X
        x = _anchored_row(X[:-1], k, 3, oracle={"c1": real["c1"], "beta": real["beta"]})
        x1 = _anchored_row(X[:-1], 1, 3, oracle={"c1": real["c1"], "beta": []})
        _, _, vh = np.linalg.svd(X[:-1], full_matrices=False)
        V = vh[:k].T
        mae = lambda z: np.mean(np.abs(z - xnext))  # noqa: E731
        hist = anchored_measure(X, k, q=6)
        res = np.mean([abs(r) for d in hist for r in d["resid"]])
        amag = np.mean([abs(a) for d in hist for a in d["a"]])
        print(f"| {key} | {k} | {mae(V @ (V.T @ xnext)):.3f} | {mae(x):.3f} | {mae(x1):.3f} | {res:.4f} | {amag:.4f} |")
