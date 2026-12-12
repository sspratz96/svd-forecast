"""Métodos experimentales: la idea del "achate" (2021, nunca desarrollada).

Idea original
-------------
Con la matriz de ciclos ``X`` (una fila por ciclo, embedding de Page), al
agregar un ciclo nuevo los vectores singulares ``u_j`` crecen en una
entrada. Para mantener norma 1, las entradas antiguas se acercan a cero:
el vector se "achata". La idea era pronosticar ese achate y, usando
norma 1 y ortogonalidad, despejar la entrada nueva de cada vector, es
decir, cuánto de cada forma ``v_j`` tendrá el ciclo siguiente.

Formulación exacta
------------------
Sea ``X_t ≈ U_t M_t V_tᵀ`` la SVD de rango k con los primeros t ciclos
(``M`` es diagonal salvo que se alineen los vectores, ver abajo). Al
agregar el ciclo t+1:

    U_{t+1}[:t] ≈ U_t G_t        (deformación: achates en la diagonal,
                                  mezclas entre vectores fuera de ella)
    U_{t+1}[t]  = g_t            (fila nueva)

Como ``U_{t+1}`` tiene columnas ortonormales:

    G_tᵀ G_t + g_t g_tᵀ = I

Dado un pronóstico de ``G``, la fila nueva queda determinada salvo un
signo global: ``g`` es el vector propio principal de ``I − GᵀG`` escalado
por la raíz de su valor propio. Si además ``V`` no cambia, el ciclo
siguiente es ``x = V (G⁻¹ M)ᵀ g``.

Flips
-----
La SVD de cada paso puede devolver un vector con el signo invertido (o
dos vectores con valores singulares parecidos rotados entre sí). Eso
aparece en ``G`` como un -1 en la diagonal y arruina cualquier pronóstico
de su evolución. ``align=True`` alinea cada SVD con la anterior con una
rotación de Procrustes (la rotación ortogonal que mejor superpone los
vectores), lo que absorbe flips y rotaciones dentro del subespacio.

Pronóstico de G
---------------
El achate decae como 1/t (con más ciclos, cada ciclo nuevo pesa menos).
Se pronostica ``t·(I − G_t)``, que es aproximadamente estable, con el
promedio de los últimos ``q`` pasos, y se reescala al paso siguiente.
Es una regla deliberadamente simple: lo que se evalúa es la idea, no un
modelo sofisticado de G.
"""

from __future__ import annotations

import numpy as np

from .embedding import segment_embed
from .forecasting import _plausible


def _thin_svd(X: np.ndarray, k: int):
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    return u[:, :k], np.diag(s[:k]), vh[:k].T  # U (t×k), M (k×k), V (w×k)


def procrustes_rotation(U_ref: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Rotación ortogonal R que minimiza ||U R − U_ref||_F (Procrustes ortogonal)."""
    a, _, bt = np.linalg.svd(U.T @ U_ref)
    return a @ bt


def achate_track(X: np.ndarray, k: int, q: int = 3, align: bool = True) -> dict:
    """Sigue la SVD de los últimos ``q+1`` prefijos de ``X`` y mide su deformación.

    Devuelve el último marco (U, M, V), las deformaciones ``G_t``, las filas
    nuevas ``g_t`` y cuántos flips de signo se observaron en la diagonal de G.
    """
    m = len(X)
    frames = []
    for t in range(m - q, m + 1):
        U, M, V = _thin_svd(X[:t], k)
        if align and frames:
            R = procrustes_rotation(frames[-1][1], U[: t - 1])
            U, V, M = U @ R, V @ R, R.T @ M @ R
        frames.append((t, U, M, V))
    Gs, gs, flips = [], [], 0
    for (t, U, _, _), (_, U2, _, _) in zip(frames[:-1], frames[1:]):
        G = U.T @ U2[:t]
        flips += int(np.sum(np.diag(G) < 0))
        Gs.append((t, G))
        gs.append(U2[t])
    _, U, M, V = frames[-1]
    return {"U": U, "M": M, "V": V, "Gs": Gs, "gs": gs, "flips": flips, "m": m}


def _next_row(X: np.ndarray, k: int, q: int, align: bool):
    tr = achate_track(X, k, q, align)
    m, M, V = tr["m"], tr["M"], tr["V"]
    I = np.eye(k)
    # achate escalado t·(I − G_t): aproximadamente estable en t
    E = np.mean([t * (I - G) for t, G in tr["Gs"]], axis=0)
    G_hat = I - E / m
    C = I - G_hat.T @ G_hat
    C = 0.5 * (C + C.T)
    lam, vec = np.linalg.eigh(C)
    if lam[-1] <= 0:
        raise ValueError("I − GᵀG sin valor propio positivo")
    g = np.sqrt(lam[-1]) * vec[:, -1]
    if np.dot(g, tr["gs"][-1]) < 0:  # signo global: continuidad con la última fila
        g = -g
    B = np.linalg.solve(G_hat, M)
    return V @ (B.T @ g), tr["flips"]


def achate_forecast(
    series: np.ndarray,
    w: int,
    k: int = 3,
    h: int | None = None,
    q: int = 3,
    align: bool = True,
    return_params: bool = False,
):
    """Pronóstico por achate: pronostica ciclos completos de largo ``w``.

    ``k=1`` es la idea original (solo el vector dominante); ``k>1`` usa
    además la ortogonalidad para los demás vectores. Si el resultado no
    es plausible (fuera del rango histórico en más de un rango completo),
    cae a Naive2 y lo informa en los parámetros.
    """
    y = np.asarray(series, dtype=float)
    h = w if h is None else h
    out, flips = [], 0
    z = y.copy()
    try:
        while len(out) < h:
            X = segment_embed(z, w)
            if len(X) < q + k + 2:
                raise ValueError(f"muy pocos ciclos ({len(X)}) para k={k}, q={q}")
            x, fl = _next_row(X, k, q, align)
            flips += fl
            out.extend(x)
            z = np.r_[z, x]
        f = np.array(out[:h])
        ok = _plausible(f, y)
    except (ValueError, np.linalg.LinAlgError):
        ok = False
    params = {"w": w, "k": k, "q": q, "align": align, "flips": flips}
    if not ok:
        from .evaluation import naive2

        f = naive2(y, h, w)
        params["fallback"] = "naive2"
    return (f, params) if return_params else f


# ---------------------------------------------------------------------------
# Variante "anclada en u1" (aclaración de la idea original, diciembre 2026)
#
# u1 se pronostica por su achate (c1, a1). Cada u_j (j >= 2) se relaciona SOLO
# con u1: sus entradas antiguas se achatan (alpha_j) y toman prestado algo de
# u1 (beta_j, el "reparto"). Ortogonalidad con u1 y norma 1 dan:
#     c1*beta_j + a1*a_j = 0      ->  a_j = -c1*beta_j/a1   (con signo)
#     alpha_j^2 + beta_j^2 + a_j^2 = 1
# Se pronostica beta_j (escalado por t, promedio de los últimos q pasos).
# ---------------------------------------------------------------------------


def _sign_aligned_svds(X: np.ndarray, k: int, q: int):
    """SVD de los prefijos t = m-q..m, con cada vector volteado para seguir al anterior."""
    m = len(X)
    frames = []
    for t in range(m - q, m + 1):
        U, M, V = _thin_svd(X[:t], k)
        if frames:
            Up = frames[-1][1]
            s = np.sign(np.sum(U[: t - 1] * Up, axis=0))
            s[s == 0] = 1.0
            U, V = U * s, V * s
        elif U[:, 0].sum() < 0:
            U[:, 0] *= -1
            V[:, 0] *= -1
        frames.append((t, U, M, V))
    return frames


def anchored_measure(X: np.ndarray, k: int, q: int = 3) -> list[dict]:
    """Mide, paso a paso, c1, a1 y para cada j>=2: alpha_j, beta_j, a_j y el
    residuo de la relación de ortogonalidad con u1 (lo que se 'filtra')."""
    frames = _sign_aligned_svds(X, k, q)
    out = []
    for (t, U, _, _), (_, U2, _, _) in zip(frames[:-1], frames[1:]):
        c1, a1 = float(U[:, 0] @ U2[:t, 0]), float(U2[t, 0])
        d = {"t": t, "c1": c1, "a1": a1, "beta": [], "alpha": [], "a": [], "resid": []}
        for j in range(1, k):
            beta = float(U[:, 0] @ U2[:t, j])
            a = float(U2[t, j])
            d["beta"].append(beta)
            d["alpha"].append(float(U[:, j] @ U2[:t, j]))
            d["a"].append(a)
            d["resid"].append(c1 * beta + a1 * a)  # 0 si solo interviene u1
        out.append(d)
    return out


def _sarima_next(z: np.ndarray, order=(1, 1, 1)) -> float:
    """Pronóstico a 1 paso con SARIMA, el mismo modelo que usa SSA-2021 sobre U."""
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(z, order=order, enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False)
    return float(res.forecast(1)[0])


def _anchored_row(X, k, q, oracle=None, model="mean"):
    m = len(X)
    if model == "sarima":
        q = m - max(k + 2, 4)  # toda la historia disponible
    frames = _sign_aligned_svds(X, k, q)
    hist = anchored_measure(X, k, q)
    _, U, M, V = frames[-1]
    if oracle is None and model == "sarima":
        # achate y reparto escalados por t: series aproximadamente estables
        c1 = 1.0 - _sarima_next(np.array([d["t"] * (1 - d["c1"]) for d in hist])) / m
        betas = [_sarima_next(np.array([d["t"] * d["beta"][j] for d in hist])) / m
                 for j in range(k - 1)]
    elif oracle is None:
        c1 = 1.0 - np.mean([d["t"] * (1 - d["c1"]) for d in hist]) / m
        betas = [np.mean([d["t"] * d["beta"][j] for d in hist]) / m for j in range(k - 1)]
    else:
        c1, betas = oracle["c1"], oracle["beta"]
    if not 0 < c1 < 1:
        raise ValueError("achate fuera de (0, 1)")
    a1 = np.sqrt(1 - c1 * c1)
    G = np.eye(k)
    G[0, 0] = c1
    g = np.zeros(k)
    g[0] = a1
    for j in range(1, k):
        a = -c1 * betas[j - 1] / a1
        rest = 1 - betas[j - 1] ** 2 - a * a
        if rest <= 0:
            raise ValueError("norma 1 imposible: el reparto pide más de lo disponible")
        G[0, j], G[j, j], g[j] = betas[j - 1], np.sqrt(rest), a
    return V @ (np.linalg.solve(G, M).T @ g)


def anchored_forecast(series, w, k=3, h=None, q=3, model="mean", return_params=False):
    """Pronóstico por achate anclado en u1 (ver comentario de la sección).

    ``model='mean'``: achate y reparto = promedio de los últimos ``q`` pasos.
    ``model='sarima'``: SARIMA(1,1,1) sobre toda su historia, el mismo modelo
    que SSA-2021 aplica a las columnas de U.
    """
    y = np.asarray(series, dtype=float)
    h = w if h is None else h
    out, z = [], y.copy()
    try:
        while len(out) < h:
            X = segment_embed(z, w)
            if len(X) < q + k + 2:
                raise ValueError(f"muy pocos ciclos ({len(X)})")
            x = _anchored_row(X, k, q, model=model)
            out.extend(x)
            z = np.r_[z, x]
        f = np.array(out[:h])
        ok = _plausible(f, y)
    except (ValueError, np.linalg.LinAlgError):
        ok = False
    params = {"w": w, "k": k, "q": q, "model": model}
    if not ok:
        from .evaluation import naive2

        f = naive2(y, h, w)
        params["fallback"] = "naive2"
    return (f, params) if return_params else f
