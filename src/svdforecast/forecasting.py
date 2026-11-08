"""Pronóstico sobre componentes SVD.

Dos métodos:

1. ``segment_svd_forecast`` — el enfoque de los notebooks de 2021,
   corregido: embebe en ventanas no solapadas, descompone con SVD,
   pronostica solo las primeras ``k`` series de carga (columnas de U)
   con SARIMAX y reconstruye la SIGUIENTE fila completa (los próximos
   ``w`` puntos). Correcciones respecto del original:
   - alineación: la predicción del índice t se compara con la
     observación del índice t (en 2021 se comparaba contra t+1);
   - solo se pronostican las k componentes de señal, no las de ruido;
   - truncación vectorizada.
   Limitación documentada: con ventana w la matriz tiene N//w filas,
   de modo que cada componente se pronostica con muy pocos puntos.

2. ``ssa_forecast`` — SSA con matriz de Hankel y pronóstico recurrente
   (R-forecasting): proyecta sobre los primeros k vectores propios y
   extiende la serie con la recurrencia lineal que estos inducen. Usa
   N - L + 1 columnas en vez de N // w filas, resolviendo la escasez de
   puntos del método 1.
"""

from __future__ import annotations

import numpy as np

from .embedding import hankel_embed, hankelize, segment_embed


def segment_svd_forecast(
    series: np.ndarray,
    w: int,
    k: int,
    order: tuple[int, int, int] = (1, 1, 1),
) -> np.ndarray:
    """Pronostica los próximos ``w`` puntos con el método 2021 corregido.

    Requiere statsmodels. Devuelve un array de largo ``w``.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    X = segment_embed(series, w)  # (m, w)
    m = len(X)
    if m <= 3:
        raise ValueError(
            f"Solo {m} filas con w={w}; insuficiente para ajustar SARIMA. "
            "Use una ventana menor o ssa_forecast."
        )
    u, s, vh = np.linalg.svd(X, full_matrices=False)

    preds = np.zeros(k)
    for j in range(k):
        comp = u[:, j]  # serie de carga de la componente j, largo m
        mod = SARIMAX(
            comp,
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = mod.fit(disp=False)
        # pronóstico 1 paso: índice m (la fila siguiente, aún no observada)
        preds[j] = res.forecast(steps=1)[0]

    # reconstrucción de la próxima fila: preds @ diag(s_k) @ vh_k
    next_row = (preds * s[:k]) @ vh[:k]
    return next_row


def ssa_decompose(series: np.ndarray, L: int, k: int):
    """SVD de la matriz de Hankel y serie reconstruida de rango k."""
    X = hankel_embed(series, L)  # (L, K)
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    X_k = (u[:, :k] * s[:k]) @ vh[:k]
    reconstructed = hankelize(X_k)
    return u, s, vh, reconstructed


def ssa_forecast(series: np.ndarray, L: int, k: int, h: int) -> np.ndarray:
    """Pronóstico recurrente SSA (R-forecasting) a ``h`` pasos.

    Referencia: Golyandina & Zhigljavsky, "Singular Spectrum Analysis
    for Time Series" — fórmula recurrente basada en los primeros k
    vectores propios de la matriz de trayectoria.
    """
    series = np.asarray(series, dtype=float)
    u, s, vh, rec = ssa_decompose(series, L, k)

    P = u[:, :k]  # (L, k) vectores propios líderes
    pi = P[-1, :]  # últimas componentes
    nu2 = float(np.sum(pi**2))
    if nu2 >= 1.0 - 1e-12:
        raise ValueError(
            "nu^2 >= 1: la recurrencia no es válida (reduzca k o cambie L)."
        )
    # coeficientes de la recurrencia lineal de orden L-1
    R = (P[:-1, :] @ pi) / (1.0 - nu2)  # (L-1,)

    buf = list(rec)
    for _ in range(h):
        nxt = float(np.dot(R, buf[-(L - 1) :]))
        buf.append(nxt)
    return np.array(buf[len(series) :])
