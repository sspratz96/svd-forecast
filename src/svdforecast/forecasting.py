"""Pronóstico sobre componentes SVD.

Tres familias de métodos:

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

2. ``ssa_forecast`` / ``ssa_auto_forecast`` — SSA con matriz de Hankel y
   pronóstico recurrente (R-forecasting): proyecta sobre los primeros k
   vectores propios y extiende la serie con la recurrencia lineal que
   estos inducen. ``ssa_auto_forecast`` elige ``L``, ``k`` y la
   transformación (nivel o log) por validación sobre el último tramo.

3. ``page_forecast`` / ``mssa_forecast`` — la variante de Agarwal,
   Alomar & Shah (MIT, 2020-2022): embedding de *Page* (bloques NO
   solapados, el mismo embedding de 2021), umbralización de valores
   singulares y regresión lineal de la última fila sobre las anteriores.
   Con ``embedding='hankel'`` se obtiene la misma regresión sobre la
   matriz de Hankel, lo que permite aislar el efecto del embedding.
   ``mssa_forecast`` apila varias series (p. ej. tiendas o SKUs) en una
   sola matriz y comparte la regresión entre ellas.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from .embedding import hankel_embed, hankelize, segment_embed

# ------------------------------------------------------------ utilidades


def _top_svd(X: np.ndarray, k: int):
    """Primeros ``k`` tripletes singulares, ordenados de mayor a menor.

    Usa SVD completa en matrices chicas y Lanczos (``scipy.sparse.linalg.svds``)
    en matrices grandes, donde calcular todos los valores singulares es
    un desperdicio.
    """
    r = min(X.shape)
    k = min(k, r)
    if r <= 400 or k >= r - 1:
        u, s, vh = np.linalg.svd(X, full_matrices=False)
        return u[:, :k], s[:k], vh[:k]
    from scipy.sparse.linalg import svds

    u, s, vh = svds(X, k=k, random_state=0)
    order = np.argsort(s)[::-1]
    return u[:, order], s[order], vh[order]


def _elementary_series(u: np.ndarray, s: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """Hankelización de cada matriz elemental ``s_i u_i v_i^T``.

    Las sumas por antidiagonal de un producto externo ``u v^T`` son la
    convolución ``u * v``; así se evita materializar la matriz L x K.
    Devuelve un array ``(k, N)``.
    """
    L, K = u.shape[0], vh.shape[1]
    n = L + K - 1
    counts = np.convolve(np.ones(L), np.ones(K))
    out = np.empty((len(s), n))
    for i in range(len(s)):
        out[i] = s[i] * np.convolve(u[:, i], vh[i]) / counts
    return out


def _lrr_coefficients(P: np.ndarray) -> np.ndarray | None:
    """Coeficientes de la recurrencia lineal (orden L-1) inducida por la base ``P``.

    Golyandina & Zhigljavsky: R = (1 / (1 - nu^2)) * sum_i pi_i * P_i^nabla.
    Devuelve ``None`` si ``nu^2 >= 1`` (recurrencia no definida).
    """
    pi = P[-1, :]
    nu2 = float(np.sum(pi**2))
    if nu2 >= 1.0 - 1e-9:
        return None
    return (P[:-1, :] @ pi) / (1.0 - nu2)


def _apply_lrr(R: np.ndarray, history: np.ndarray, h: int) -> np.ndarray:
    """Extiende ``history`` ``h`` pasos con la recurrencia ``R`` (largo L-1)."""
    p = len(R)
    buf = np.empty(len(history) + h)
    buf[: len(history)] = history
    n0 = len(history)
    for t in range(n0, n0 + h):
        buf[t] = np.dot(R, buf[t - p : t])
    return buf[n0:]


def _plausible(f: np.ndarray, y: np.ndarray) -> bool:
    """Salvaguarda contra recurrencias explosivas.

    Una recurrencia lineal con raíces fuera del círculo unitario diverge
    exponencialmente. Se rechaza todo pronóstico no finito o que se salga
    del rango histórico en más de un rango completo.
    """
    if not np.all(np.isfinite(f)):
        return False
    lo, hi = float(np.min(y)), float(np.max(y))
    span = hi - lo if hi > lo else abs(hi) + 1.0
    return bool(np.min(f) >= lo - span and np.max(f) <= hi + span)


class _Transform:
    """Transformación invertible aplicada antes de descomponer."""

    def __init__(self, kind: str, y: np.ndarray):
        self.kind = kind
        if kind == "log" and np.any(y <= 0):
            raise ValueError("transformación log requiere valores > 0")

    def fwd(self, y):
        return np.log(y) if self.kind == "log" else np.asarray(y, float)

    def inv(self, z):
        return np.exp(z) if self.kind == "log" else z


# ------------------------------------------------------ 1. método 2021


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


def segment_svd_forecast_h(
    series: np.ndarray, w: int, k: int, h: int, order=(1, 1, 1)
) -> np.ndarray:
    """``segment_svd_forecast`` extendido a cualquier horizonte ``h``.

    Pronostica la fila siguiente, la agrega a la serie y repite hasta
    cubrir ``h`` puntos.
    """
    y = np.asarray(series, dtype=float)
    out = []
    while len(out) < h:
        nxt = segment_svd_forecast(y, w=w, k=k, order=order)
        out.extend(nxt)
        y = np.r_[y, nxt]
    return np.array(out[:h])


# ------------------------------------------------------ 2. SSA (Hankel)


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
    X = hankel_embed(series, L)
    u, s, vh = _top_svd(X, k)
    R = _lrr_coefficients(u[:, :k])
    if R is None:
        raise ValueError(
            "nu^2 >= 1: la recurrencia no es válida (reduzca k o cambie L)."
        )
    rec = _elementary_series(u, s, vh).sum(axis=0)
    return _apply_lrr(R, rec, h)


def _default_L_grid(n: int, m: int, max_L: int) -> list[int]:
    """Ventanas candidatas: múltiplos de ``m`` cerca de N/4, N/3 y N/2.

    Golyandina recomienda L <= N/2 y, si hay periodo conocido, múltiplo
    de él; N/3 es un valor recomendado para pronóstico.
    """
    cap = min(n // 2, max_L)
    out = set()
    for frac in (4, 3, 2):
        L = n // frac
        if m > 1:
            L = max(m, (L // m) * m)
        L = min(L, cap)
        if m > 1:
            L = (L // m) * m  # el tope también debe respetar el periodo
        if L >= 2 and (m <= 1 or L >= m):
            out.add(int(L))
    if not out:
        out.add(max(2, cap))
    return sorted(out)


DEFAULT_K_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50, 60, 80)


def _ssa_path(z: np.ndarray, L: int, ks: Iterable[int], h: int) -> dict:
    """Pronósticos SSA para varios ``k`` con una sola SVD."""
    X = hankel_embed(z, L)
    kmax = min(max(ks), min(X.shape) - 1)
    u, s, vh = _top_svd(X, kmax)
    elem = _elementary_series(u, s, vh)
    rec = np.cumsum(elem, axis=0)  # rec[j] = reconstrucción de rango j+1
    out = {}
    for k in ks:
        if k > kmax:
            continue
        R = _lrr_coefficients(u[:, :k])
        if R is None:
            continue
        f = _apply_lrr(R, rec[k - 1], h)
        if np.all(np.isfinite(f)):
            out[k] = f
    return out


def _auto_select(
    series: np.ndarray,
    h: int,
    path_fn: Callable[[np.ndarray, int, int], dict],
    L_grid: list[int],
    transforms: list[str],
    n_windows: int = 2,
    tolerance: float = 0.0,
):
    """Ordena (transformación, L, k) por MAE en los últimos ``h`` puntos.

    ``path_fn(z, L, h)`` devuelve ``{k: pronóstico}``. Si la serie es muy
    corta para reservar ``h`` puntos, valida con lo que haya disponible.
    """
    y = np.asarray(series, dtype=float)
    hv = min(h, max(1, len(y) // 4))
    # dos ventanas de validación si la serie lo permite: reduce la varianza
    # de la selección sin mirar nunca el periodo de test
    n_win = max(1, min(n_windows, len(y) // (4 * hv)))
    errs: dict[tuple, list[float]] = {}
    for w in range(n_win):
        end = len(y) - hv * w
        tr, va = y[: end - hv], y[end - hv : end]
        for t in transforms:
            T = _Transform(t, y)
            z = T.fwd(tr)
            for L in L_grid:
                if not 2 <= L < len(z) - 1:
                    continue
                try:
                    paths = path_fn(z, L, hv)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                for k, f in paths.items():
                    with np.errstate(over="ignore", invalid="ignore"):
                        pred = T.inv(f)
                    if not _plausible(pred, tr):
                        continue
                    errs.setdefault((t, L, k), []).append(
                        float(np.mean(np.abs(pred - va)))
                    )
    full = {p: np.mean(e) for p, e in errs.items() if len(e) == n_win}
    if not full:
        return []
    best = min(full.values())
    # regla de parsimonia: entre las configuraciones dentro de (1+tol) del
    # mejor error, elegir la de menor k (y luego menor L)
    ok = [p for p, e in full.items() if e <= best * (1.0 + tolerance)]
    first = min(ok, key=lambda p: (p[2], p[1], full[p]))
    # resto, por error: respaldo si la primera diverge al reajustar
    rest = sorted((p for p in full if p != first), key=full.get)
    return [first] + rest


def ssa_auto_forecast(
    series: np.ndarray,
    h: int,
    m: int = 1,
    L_grid: list[int] | None = None,
    k_grid: Iterable[int] = DEFAULT_K_GRID,
    transform: str = "auto",
    max_L: int = 1200,
    n_windows: int = 2,
    tolerance: float = 0.0,
    return_params: bool = False,
):
    """SSA recurrente con selección automática de ``L``, ``k`` y transformación.

    Valida sobre los últimos ``h`` puntos (pronóstico de origen fijo),
    elige la combinación de menor MAE y reajusta con la serie completa.
    ``transform='auto'`` prueba nivel y log (si la serie es positiva):
    Hassani et al. (2020) muestran que la transformación cambia de forma
    significativa la precisión de SSA según la frecuencia.
    """
    y = np.asarray(series, dtype=float)
    if transform == "auto":
        transforms = ["none", "log"] if np.all(y > 0) else ["none"]
    else:
        transforms = [transform]
    ks = list(k_grid)
    if L_grid is None:
        L_grid = _default_L_grid(len(y) - min(h, len(y) // 4), m, max_L)

    ranked = _auto_select(
        y, h, lambda z, L, hh: _ssa_path(z, L, ks, hh), L_grid, transforms,
        n_windows=n_windows, tolerance=tolerance,
    )
    return _refit(y, h, m, ranked, lambda z, L, k: _ssa_path(z, min(L, len(z) // 2), [k], h).get(k),
                  return_params)


def _refit(y, h, m, ranked, fc, return_params, max_tries: int = 10):
    """Reajusta con la serie completa probando las configuraciones en orden.

    Si ninguna de las ``max_tries`` mejores produce un pronóstico plausible,
    cae a Naive2 (naive sobre la serie desestacionalizada).
    """
    for i, (t, L, k) in enumerate(ranked[:max_tries]):
        T = _Transform(t, y)
        try:
            raw = fc(T.fwd(y), L, k)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if raw is None:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            f = T.inv(raw)
        if _plausible(f, y):
            p = {"transform": t, "L": L, "k": k, "rank": i}
            return (f, p) if return_params else f
    from .evaluation import naive2

    f = naive2(y, h, m)
    return (f, {"fallback": "naive2"}) if return_params else f


# ------------------------------------------ 3. Page / mSSA (Agarwal et al.)


def _embed_columns(z: np.ndarray, L: int, embedding: str) -> np.ndarray:
    """Matriz L x M con una ventana por columna (Page o Hankel)."""
    if embedding == "page":
        return segment_embed(z, L).T  # bloques no solapados, anclados al final
    if embedding == "hankel":
        return hankel_embed(z, L)
    raise ValueError(f"embedding desconocido: {embedding!r}")


def _regression_path(X: np.ndarray, ks: Iterable[int]) -> dict:
    """Coeficientes beta (largo L-1) para varios rangos ``k``.

    Regresión de la última fila sobre las L-1 anteriores, con la matriz
    de regresores des-ruidada a rango k (hard singular value thresholding):
    beta_k = U_k S_k^-1 V_k^T y  (solución de norma mínima).
    """
    A, y = X[:-1, :], X[-1, :]
    kmax = min(max(ks), min(A.shape))
    u, s, vh = _top_svd(A, kmax)
    coef = vh @ y / np.where(s > 1e-12, s, np.inf)  # (kmax,)
    out = {}
    for k in ks:
        if k <= kmax:
            out[k] = u[:, :k] @ coef[:k]
    return out


def page_forecast(
    series: np.ndarray, L: int, k: int, h: int, embedding: str = "page"
) -> np.ndarray:
    """Pronóstico por regresión sobre la matriz de Page (o Hankel) de rango k.

    Variante univariada del mSSA de Agarwal, Alomar & Shah. Con
    ``embedding='page'`` usa exactamente el embedding no solapado de 2021.
    """
    z = np.asarray(series, dtype=float)
    X = _embed_columns(z, L, embedding)
    paths = _regression_path(X, [k])
    if k not in paths:
        raise ValueError(f"k={k} excede el rango de la matriz {X.shape}")
    return _apply_lrr(paths[k], z, h)


def _page_path(z, L, ks, h, embedding):
    X = _embed_columns(z, L, embedding)
    if X.shape[1] < 2:
        raise ValueError("muy pocas columnas")
    return {k: _apply_lrr(b, z, h) for k, b in _regression_path(X, ks).items()}


def _page_L_grid(n: int, m: int, embedding: str, max_L: int) -> list[int]:
    """Ventanas candidatas para la regresión de Page/Hankel.

    Agarwal et al. usan L ~ sqrt(T) para una sola serie. La ventana debe
    cubrir al menos un periodo (L-1 >= m) para que la regresión vea la
    estacionalidad.
    """
    base = {int(np.sqrt(n)), 2 * int(np.sqrt(n))}
    if m > 1:
        base |= {m + 1, 2 * m + 1}
    if embedding == "hankel":
        base |= set(_default_L_grid(n, m, max_L))
    cap = n // 3 if embedding == "page" else min(n // 2, max_L)
    out = sorted(L for L in base if 3 <= L <= cap)
    return out or [max(3, min(cap, n // 3))]


def page_auto_forecast(
    series: np.ndarray,
    h: int,
    m: int = 1,
    embedding: str = "page",
    k_grid: Iterable[int] = DEFAULT_K_GRID,
    transform: str = "auto",
    max_L: int = 1200,
    n_windows: int = 2,
    tolerance: float = 0.0,
    return_params: bool = False,
):
    """``page_forecast`` con selección automática de L, k y transformación."""
    y = np.asarray(series, dtype=float)
    transforms = (["none", "log"] if np.all(y > 0) else ["none"]) if transform == "auto" else [transform]
    ks = list(k_grid)
    L_grid = _page_L_grid(len(y) - min(h, len(y) // 4), m, embedding, max_L)
    ranked = _auto_select(
        y, h, lambda z, L, hh: _page_path(z, L, ks, hh, embedding), L_grid, transforms,
        n_windows=n_windows, tolerance=tolerance,
    )
    return _refit(y, h, m, ranked, lambda z, L, k: _page_path(z, L, [k], h, embedding).get(k),
                  return_params)


def mssa_forecast(
    panel: np.ndarray,
    L: int,
    k: int,
    h: int,
    embedding: str = "page",
    transform: str = "none",
) -> np.ndarray:
    """mSSA (Agarwal, Alomar & Shah): una regresión compartida por todas las series.

    ``panel`` es ``(T, n_series)``. Cada serie se normaliza (media y
    desviación en la escala transformada), se embebe con la misma ventana
    ``L`` y las matrices se apilan por columnas. La regresión de rango k
    se estima sobre la matriz apilada y se aplica a cada serie.
    Devuelve ``(h, n_series)``.
    """
    Y = np.asarray(panel, dtype=float)
    if transform == "log":
        if np.any(Y <= 0):
            raise ValueError("log requiere valores > 0")
        Z = np.log(Y)
    else:
        Z = Y.copy()
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zn = (Z - mu) / sd
    X = np.hstack([_embed_columns(Zn[:, j], L, embedding) for j in range(Zn.shape[1])])
    paths = _regression_path(X, [k])
    if k not in paths:
        raise ValueError(f"k={k} excede el rango de la matriz {X.shape}")
    beta = paths[k]
    F = np.column_stack([_apply_lrr(beta, Zn[:, j], h) for j in range(Zn.shape[1])])
    F = F * sd + mu
    return np.exp(F) if transform == "log" else F


def mssa_auto_forecast(
    panel: np.ndarray,
    h: int,
    m: int = 1,
    embedding: str = "page",
    L_grid: list[int] | None = None,
    k_grid: Iterable[int] = DEFAULT_K_GRID,
    transform: str = "auto",
    return_params: bool = False,
):
    """``mssa_forecast`` con selección de (transformación, L, k) sobre el panel.

    El criterio es el MAE escalado (tipo MASE) promediado sobre todas las
    series en los últimos ``h`` puntos de entrenamiento, para que las
    series grandes no dominen la elección.
    """
    Y = np.asarray(panel, dtype=float)
    T_len = Y.shape[0]
    transforms = (["none", "log"] if np.all(Y > 0) else ["none"]) if transform == "auto" else [transform]
    if L_grid is None:
        base = {m + 1, 2 * m + 1, int(np.sqrt(T_len))} if m > 1 else {int(np.sqrt(T_len)), T_len // 10}
        L_grid = sorted(L for L in base if 3 <= L <= T_len // 3)
    ks = list(k_grid)
    tr, va = Y[:-h], Y[-h:]
    lag = m if m > 1 else 1
    scale = np.mean(np.abs(tr[lag:] - tr[:-lag]), axis=0)
    scale[scale == 0] = 1.0
    best = (np.inf, None)
    for t in transforms:
        Z = np.log(tr) if t == "log" else tr
        mu, sd = Z.mean(axis=0), Z.std(axis=0)
        sd[sd == 0] = 1.0
        Zn = (Z - mu) / sd
        for L in L_grid:
            try:
                X = np.hstack([_embed_columns(Zn[:, j], L, embedding) for j in range(Zn.shape[1])])
                betas = _regression_path(X, ks)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for k, b in betas.items():
                F = np.column_stack([_apply_lrr(b, Zn[:, j], h) for j in range(Zn.shape[1])]) * sd + mu
                F = np.exp(F) if t == "log" else F
                if not np.all(np.isfinite(F)):
                    continue
                err = float(np.mean(np.mean(np.abs(F - va), axis=0) / scale))
                if err < best[0]:
                    best = (err, (t, L, k))
    if best[1] is None:
        raise ValueError("ninguna combinación (L, k) válida")
    t, L, k = best[1]
    F = mssa_forecast(Y, L=L, k=k, h=h, embedding=embedding, transform="log" if t == "log" else "none")
    from .evaluation import naive2

    bad = [j for j in range(Y.shape[1]) if not _plausible(F[:, j], Y[:, j])]
    for j in bad:  # salvaguarda por serie, igual que en el caso univariado
        F[:, j] = naive2(Y[:, j], h, m)
    p = {"transform": t, "L": L, "k": k, "fallbacks": len(bad)}
    return (F, p) if return_params else F


# ------------------------------------------------ 1b. método 2021 automático


def _segment_paths(z: np.ndarray, w: int, ks: list[int], order, n_ahead: int) -> dict:
    """Pronósticos del método 2021 para varios ``k`` con un solo ajuste por componente.

    Proyecta ``n_ahead`` filas de cada columna de U con SARIMA (multi-paso
    directo, sin re-descomponer) y reconstruye ``U_k · S_k · V_kᵀ``.
    """
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    X = segment_embed(z, w)
    rows = len(X)
    kmax = min(max(ks), rows - 1, w)
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    P = np.zeros((n_ahead, kmax))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j in range(kmax):
            res = SARIMAX(u[:, j], order=order, enforce_stationarity=False,
                          enforce_invertibility=False).fit(disp=False)
            P[:, j] = res.forecast(steps=n_ahead)
    out = {}
    for k in ks:
        if k <= kmax:
            out[k] = ((P[:, :k] * s[:k]) @ vh[:k]).ravel()
    return out


SEGMENT_ORDERS = ((1, 1, 1), (0, 1, 1), (0, 1, 0))


def _segment_auto_ranked(y, h, m, w_grid, ks, orders, n_windows, min_rows):
    """Configuraciones (w, k, orden) ordenadas por MAE de validación."""
    hv = min(h, max(1, len(y) // 4))
    n_win = max(1, min(n_windows, len(y) // (4 * hv)))
    n_val = len(y) - hv * n_win
    if w_grid is None:
        cand = {h} | ({m, 2 * m} if m > 1 else set())
        w_grid = sorted(w for w in cand if w >= 2 and n_val // w >= min_rows)
    errs: dict[tuple, list[float]] = {}
    for wi in range(n_win):
        end = len(y) - hv * wi
        tr, va = y[: end - hv], y[end - hv: end]
        for w in w_grid:
            if len(tr) // w < min_rows:
                continue
            n_ahead = int(np.ceil(hv / w))
            for order in orders:
                try:
                    paths = _segment_paths(tr, w, ks, order, n_ahead)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                for k, f in paths.items():
                    f = f[:hv]
                    if _plausible(f, tr):
                        errs.setdefault((w, k, order), []).append(float(np.mean(np.abs(f - va))))
    full = {p: np.mean(e) for p, e in errs.items() if len(e) == n_win}
    return sorted(full, key=full.get)


def _segment_refit(y, h, ranked, n_avg, max_tries=6):
    """Reajusta las mejores configuraciones y promedia hasta ``n_avg`` plausibles."""
    fs, used = [], []
    for i, (w, k, order) in enumerate(ranked[:max_tries]):
        try:
            f = _segment_paths(y, w, [k], order, int(np.ceil(h / w)))[k][:h]
        except (ValueError, np.linalg.LinAlgError):
            continue
        if _plausible(f, y):
            fs.append(f)
            used.append({"w": w, "k": k, "order": list(order), "rank": i})
            if len(fs) == n_avg:
                break
    return fs, used


def segment_svd_auto_forecast(
    series: np.ndarray,
    h: int,
    m: int = 1,
    w_grid: list[int] | None = None,
    k_grid: Iterable[int] = (1, 2, 3, 4, 5),
    orders=SEGMENT_ORDERS,
    n_windows: int = 2,
    min_rows: int = 8,
    n_avg: int = 1,
    return_params: bool = False,
):
    """Método 2021 (Page + SARIMA por componente) con selección automática.

    Elige ``w`` (periodo, 2×periodo u horizonte), ``k`` y el orden SARIMA por
    MAE en las últimas ``n_windows`` ventanas de largo ``h`` del
    entrenamiento, y reajusta con la serie completa. Exige al menos
    ``min_rows`` ciclos para ajustar SARIMA. Con ``n_avg > 1`` promedia los
    pronósticos de las ``n_avg`` mejores configuraciones en vez de elegir una.
    """
    y = np.asarray(series, dtype=float)
    ranked = _segment_auto_ranked(y, h, m, w_grid, list(k_grid), orders, n_windows, min_rows)
    fs, used = _segment_refit(y, h, ranked, n_avg)
    if fs:
        f = np.mean(fs, axis=0)
        p = used[0] if n_avg == 1 else {"configs": used}
        return (f, p) if return_params else f
    from .evaluation import naive2

    f = naive2(y, h, m)
    return (f, {"fallback": "naive2"}) if return_params else f


def segment_svd_rule_forecast(
    series: np.ndarray, h: int, m: int = 1, min_rows: int = 8, n_windows: int = 2,
    return_params: bool = False,
):
    """Método 2021 fijo cuando hay ciclos suficientes; Naive2 cuando no.

    "Suficientes" es la misma condición con que ``segment_svd_auto_forecast``
    decide si cae al respaldo: reservando ``n_windows`` ventanas de
    validación de largo ``h``, alguna ventana candidata (``h``, ``m``,
    ``2m``) debe dejar al menos ``min_rows`` ciclos. Con ciclos suficientes
    usa la configuración de 2021: ``w = m`` (o ``h`` si m = 1), ``k = 3``,
    SARIMA(1,1,1). Regla pre-registrada en docs/benchmark.md §5.1.
    """
    from .evaluation import naive2

    y = np.asarray(series, dtype=float)
    hv = min(h, max(1, len(y) // 4))
    n_win = max(1, min(n_windows, len(y) // (4 * hv)))
    n_val = len(y) - hv * n_win
    cand = {h} | ({m, 2 * m} if m > 1 else set())
    ok = any(w >= 2 and n_val // w >= min_rows for w in cand)
    if ok:
        w = m if (m > 1 and len(y) // m >= 6) else h
        try:
            f = segment_svd_forecast_h(y, w=w, k=3, h=h)
            if _plausible(f, y):
                return (f, {"w": w, "k": 3}) if return_params else f
        except (ValueError, np.linalg.LinAlgError):
            pass
    f = naive2(y, h, m)
    return (f, {"fallback": "naive2"}) if return_params else f


def ar_ols_auto_forecast(series, h, m=1, transform="auto", max_L=1200, return_params=False):
    """Autorregresión lineal por mínimos cuadrados, sin truncar la SVD.

    Es ``Hankel-Reg`` con k = rango completo: misma ventana candidata, misma
    transformación y misma validación, pero sin la restricción de rango
    bajo. Sirve de control de parsimonia: mide cuánto aporta la SVD por
    sobre una regresión lineal común de los últimos L-1 valores. Cuando
    hay más rezagos que observaciones usa la solución de norma mínima.
    """
    y = np.asarray(series, dtype=float)
    transforms = (["none", "log"] if np.all(y > 0) else ["none"]) if transform == "auto" else [transform]

    def path(z, L, hh):
        X = _embed_columns(z, L, "hankel")
        kfull = min(L - 1, X.shape[1])
        b = _regression_path(X, [kfull])[kfull]
        return {kfull: _apply_lrr(b, z, hh)}

    L_grid = _page_L_grid(len(y) - min(h, len(y) // 4), m, "hankel", max_L)
    ranked = _auto_select(y, h, path, L_grid, transforms)
    return _refit(y, h, m, ranked, lambda z, L, k: path(z, L, h).get(min(L - 1, len(z) - L + 1)),
                  return_params)
