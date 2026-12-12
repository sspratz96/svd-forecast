"""Prueba de oráculo de la idea del achate.

Si se conociera la deformación REAL ``G`` del último paso (calculada con el
ciclo siguiente), ¿la restricción ``GᵀG + ggᵀ = I`` permitiría despejar la
fila nueva ``g`` y reconstruir el ciclo? Separa el error de la fórmula del
error de pronosticar ``G``.

    python benchmarks/achate_oracle.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svdforecast import datasets as D, segment_embed  # noqa: E402
from svdforecast.experimental import _thin_svd, achate_track, procrustes_rotation  # noqa: E402

print("| serie | k | MAE mejor posible en span(V) | MAE con G y g reales | MAE con G real y g despejado | residuo máx. de GᵀG+ggᵀ=I |")
print("|---|---|---|---|---|---|")
for key, w in [("co2", 12), ("nottem", 12), ("airpassengers", 12)]:
    X = segment_embed(D.load(key), w)
    Xtr, xnext = X[:-1], X[-1]
    for k in (1, 3):
        tr = achate_track(Xtr, k, q=3, align=True)
        U, M, V = tr["U"], tr["M"], tr["V"]
        U2, _, _ = _thin_svd(X, k)
        U2 = U2 @ procrustes_rotation(U, U2[:-1])
        G, g = U.T @ U2[:-1], U2[-1]
        C = np.eye(k) - G.T @ G
        lam, vec = np.linalg.eigh(0.5 * (C + C.T))
        gc = np.sqrt(max(lam[-1], 0)) * vec[:, -1]
        gc = gc if gc @ g > 0 else -gc
        B = np.linalg.solve(G, M)
        mae = lambda x: np.mean(np.abs(x - xnext))  # noqa: E731
        res = np.abs(np.eye(k) - G.T @ G - np.outer(g, g)).max()
        print(f"| {key} | {k} | {mae(V @ (V.T @ xnext)):.3f} | {mae(V @ (B.T @ g)):.3f} | "
              f"{mae(V @ (B.T @ gc)):.3f} | {res:.1e} |")
