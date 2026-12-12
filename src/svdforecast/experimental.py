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
