"""Descomposición SVD truncada y diagnósticos para elegir ventana y rango.

Reemplaza las ~10 copias del bloque "u_gorro / v_gorro / s_gorro_diag"
de los notebooks de 2021 por una sola función vectorizada.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding import segment_embed


@dataclass
class SVDResult:
    """Resultado de una SVD truncada a rango k."""

    u: np.ndarray  # (m, r) completa
    s: np.ndarray  # (r,) completa
    vh: np.ndarray  # (r, n) completa
    k: int
    approx: np.ndarray  # X_k: aproximación de rango k
    residual: np.ndarray  # X - X_k

    @property
    def singular_share(self) -> np.ndarray:
        """Participación de cada valor singular: s_i / sum(s)."""
        return self.s / self.s.sum()


def truncated_svd(X: np.ndarray, k: int) -> SVDResult:
    """SVD de ``X`` y aproximación de rango ``k``.

    Equivalente vectorizado del bloque repetido en los notebooks:
    ``X_k = u[:, :k] @ diag(s[:k]) @ vh[:k]``.
    """
    X = np.asarray(X, dtype=float)
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    if not 1 <= k <= len(s):
        raise ValueError(f"k={k} fuera de rango [1, {len(s)}]")
    X_k = (u[:, :k] * s[:k]) @ vh[:k]
    return SVDResult(u=u, s=s, vh=vh, k=k, approx=X_k, residual=X - X_k)


def singular_share_profile(
    series: np.ndarray,
    w_range: range,
    n_components: int = 5,
    embed=segment_embed,
) -> tuple[np.ndarray, np.ndarray]:
    """Participación de los primeros ``n_components`` valores singulares
    para cada ventana ``w`` en ``w_range``.

    Es el gráfico exploratorio central de los notebooks de junio de 2021:
    ventanas donde la participación de las primeras componentes se
    maximiza (o estabiliza) son candidatas a capturar la periodicidad.

    Devuelve ``(ws, shares)`` con ``shares`` de forma
    ``(len(ws), n_components)``.
    """
    ws, shares = [], []
    for w in w_range:
        try:
            X = embed(series, w)
        except ValueError:
            continue
        s = np.linalg.svd(X, compute_uv=False)
        if len(s) < n_components:
            continue
        ws.append(w)
        shares.append(s[:n_components] / s.sum())
    return np.array(ws), np.array(shares)


def power_profile(
    series: np.ndarray,
    w_range: range,
    k: int,
    embed=segment_embed,
) -> tuple[np.ndarray, np.ndarray]:
    """Perfil pi(w) = ||X - X_k||_F^2 / w para cada ventana candidata.

    Heurística de 2021 para elegir ``w``: mínimos locales del perfil
    indican ventanas donde el rango ``k`` captura bien la estructura.
    """
    ws, pis = [], []
    for w in w_range:
        try:
            X = embed(series, w)
        except ValueError:
            continue
        if min(X.shape) <= k:
            continue
        res = truncated_svd(X, k)
        err = np.linalg.norm(res.residual, ord="fro") ** 2
        ws.append(w)
        pis.append(err / w)
    return np.array(ws), np.array(pis)


def component_stability(
    series: np.ndarray,
    w: int,
    k: int,
    n_drops: int = 5,
    embed=segment_embed,
) -> np.ndarray:
    """Variación relativa de los primeros ``k`` vectores U al quitar las
    últimas filas de la matriz embebida, una a una.

    Formaliza el análisis de ``20210707 - Variacion vectores U``: mide
    cuán inestables son las componentes ante nueva información. Se
    corrigen los cambios de signo (ambigüedad inherente de la SVD) antes
    de comparar, cosa que el análisis original no hacía.

    Devuelve una matriz ``(n_drops, k)``: fila d = variación relativa de
    cada componente entre quitar d-1 y d filas.
    """
    X = embed(series, w)
    mats = [X[: len(X) - d] for d in range(n_drops + 1)]
    us = [np.linalg.svd(m, full_matrices=False)[0] for m in mats]
    out = np.zeros((n_drops, k))
    for d in range(1, n_drops + 1):
        u_prev, u_curr = us[d - 1], us[d]
        m = len(u_curr)
        for j in range(k):
            a, b = u_prev[:m, j], u_curr[:, j]
            if np.dot(a, b) < 0:  # corregir flip de signo
                b = -b
            out[d - 1, j] = np.linalg.norm(a - b) / np.linalg.norm(b)
    return out


def w_correlation(series: np.ndarray, L: int, n_components: int = 20):
    """Matriz de w-correlaciones entre las primeras componentes elementales SSA.

    Diagnóstico estándar de separabilidad (Golyandina et al., 2001):
    componentes con |rho_w| cercano a 0 están bien separadas; bloques de
    alta correlación indican pares que forman una misma oscilación (p. ej.
    seno/coseno de un periodo) y deben agruparse.

    Devuelve ``(W, elem)``: W es ``(n, n)`` y elem ``(n, N)`` contiene las
    series elementales reconstruidas.
    """
    from .embedding import hankel_embed
    from .forecasting import _elementary_series, _top_svd

    x = np.asarray(series, dtype=float)
    X = hankel_embed(x, L)
    K = X.shape[1]
    u, s, vh = _top_svd(X, n_components)
    elem = _elementary_series(u, s, vh)
    t = np.arange(len(x))
    w = np.minimum.reduce([t + 1, np.full_like(t, L), np.full_like(t, K), len(x) - t])
    G = (elem * w) @ elem.T
    d = np.sqrt(np.diag(G))
    return G / np.outer(d, d), elem
