"""Embedding de series de tiempo en matrices de trayectoria.

Dos estrategias:
- ``segment_embed``: ventanas NO solapadas (enfoque original de 2021),
  ancladas al final de la serie para que la última fila termine en la
  última observación.
- ``hankel_embed``: ventanas solapadas de paso 1 (matriz de Hankel),
  el embedding estándar de Singular Spectrum Analysis (SSA).

La contraparte de ``hankel_embed`` es ``hankelize`` (promedio por
antidiagonales), que proyecta una matriz arbitraria de vuelta al espacio
de matrices de Hankel y permite reconstruir una serie.
"""

from __future__ import annotations

import numpy as np


def segment_embed(series: np.ndarray, w: int) -> np.ndarray:
    """Matriz de segmentos no solapados de largo ``w``, anclada al final.

    Si ``len(series)`` no es múltiplo de ``w``, se descartan las primeras
    observaciones (las más antiguas), nunca las últimas.

    Equivale al ``split_sequence`` final de los notebooks de 2021.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    if w <= 0 or w > n:
        raise ValueError(f"w={w} inválido para una serie de largo {n}")
    n_rows = n // w
    return series[n - n_rows * w :].reshape(n_rows, w)


def segment_flatten(matrix: np.ndarray) -> np.ndarray:
    """Inversa de ``segment_embed`` (sin las observaciones descartadas)."""
    return np.asarray(matrix).ravel()


def hankel_embed(series: np.ndarray, L: int) -> np.ndarray:
    """Matriz de trayectoria de Hankel de dimensión L x K, K = N - L + 1.

    Cada columna es la ventana ``series[j : j + L]``. Es el embedding
    estándar de SSA; preserva la estructura de lags que ``segment_embed``
    pierde.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    if not 1 < L < n:
        raise ValueError(f"L={L} debe cumplir 1 < L < {n}")
    K = n - L + 1
    # sliding_window_view: columnas = ventanas desplazadas de a 1
    return np.lib.stride_tricks.sliding_window_view(series, L).T.copy()  # (L, K)


def hankelize(matrix: np.ndarray) -> np.ndarray:
    """Reconstruye una serie promediando las antidiagonales de ``matrix``.

    Si ``matrix`` es exactamente Hankel, devuelve la serie original.
    Si no (p. ej. una aproximación de rango k), devuelve la serie cuya
    matriz de Hankel es la más cercana en norma de Frobenius.
    """
    matrix = np.asarray(matrix, dtype=float)
    L, K = matrix.shape
    n = L + K - 1
    out = np.zeros(n)
    counts = np.zeros(n)
    # indices de antidiagonal: i + j = s
    idx = np.add.outer(np.arange(L), np.arange(K))
    np.add.at(out, idx, matrix)
    np.add.at(counts, idx, 1.0)
    return out / counts
