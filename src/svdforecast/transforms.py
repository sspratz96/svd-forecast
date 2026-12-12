"""La SVD como transformación de los datos para modelos tradicionales.

En vez de proponer la SVD como un modelo de pronóstico más, se la usa para
cambiar lo que ve un modelo tradicional (ETS, Theta, ARIMA, AR-OLS):

- ``original``: la serie tal cual, con la estacionalidad del modelo.
- ``stl``: se quita la estacionalidad con STL (robusta); el modelo
  pronostica la serie desestacionalizada y la estacionalidad se proyecta
  repitiendo el último ciclo. Es el esquema estándar (p. ej. ``stlf`` de R).
- ``subseries``: se corta la serie en ciclos (matriz de Page, una fila por
  ciclo) y el modelo pronostica cada una de las ``m`` columnas por separado
  ("todas las 8:00", "todos los eneros").
- ``svd``: se hace la SVD de esa matriz y el modelo pronostica solo los
  ``k`` factores (columnas de U, un punto por ciclo); el ciclo siguiente es
  ``Σ ûⱼ · sⱼ · vⱼ``. Es el método de 2021 con el modelo intercambiable.

En ``stl``, ``subseries`` y ``svd`` el modelo se usa sin estacionalidad,
porque la transformación ya la absorbe. Si la serie tiene menos de
``min_cycles`` ciclos, la transformación no aplica y se usa ``original``.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from .embedding import segment_embed
from .forecasting import _plausible, ar_ols_auto_forecast

Model = Callable[[np.ndarray, int, int], np.ndarray]  # (serie, h, periodo) -> pronóstico


# ------------------------------------------------------------------- modelos


def _sf(model, y, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(model.forecast(y=np.asarray(y, float), h=h)["mean"], float)


def model_ets(y, h, season):
    from statsforecast.models import AutoETS

    return _sf(AutoETS(season_length=max(season, 1)), y, h)


def model_theta(y, h, season):
    from statsforecast.models import AutoTheta

    return _sf(AutoTheta(season_length=max(season, 1)), y, h)


def model_arima(y, h, season):
    from statsforecast.models import AutoARIMA

    return _sf(AutoARIMA(season_length=max(season, 1)), y, h)


def model_arols(y, h, season):
    return ar_ols_auto_forecast(y, h, m=max(season, 1))


MODELS: dict[str, Model] = {
    "ETS": model_ets, "Theta": model_theta, "ARIMA": model_arima, "AR-OLS": model_arols,
}


# -------------------------------------------------------------- transformaciones


def forecast_original(y, h, m, model: Model):
    return model(y, h, m)


def forecast_stl(y, h, m, model: Model):
    from statsmodels.tsa.seasonal import STL

    y = np.asarray(y, float)
    res = STL(y, period=m, robust=True).fit()
    s = res.seasonal
    adj = y - s
    f_adj = model(adj, h, 1)
    s_fc = np.tile(s[-m:], int(np.ceil(h / m)))[:h]  # estacionalidad: repetir el último ciclo
    return f_adj + s_fc


def forecast_subseries(y, h, m, model: Model):
    X = segment_embed(np.asarray(y, float), m)  # filas = ciclos, anclado al final
    n_ahead = int(np.ceil(h / m))
    P = np.column_stack([model(X[:, j], n_ahead, 1) for j in range(m)])
    return P.ravel()[:h]


def forecast_svd(y, h, m, model: Model, k: int = 3):
    X = segment_embed(np.asarray(y, float), m)
    k = min(k, X.shape[0] - 1, m)
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    n_ahead = int(np.ceil(h / m))
    P = np.column_stack([model(u[:, j], n_ahead, 1) for j in range(k)])
    return ((P * s[:k]) @ vh[:k]).ravel()[:h]


TRANSFORMS = {
    "original": forecast_original, "stl": forecast_stl,
    "subseries": forecast_subseries, "svd": forecast_svd,
}


def transformed_forecast(y, h, m, model: str | Model, transform: str,
                         min_cycles: int = 8, return_params: bool = False):
    """Pronóstico de ``model`` sobre la serie transformada con ``transform``.

    Aplica la misma salvaguarda que el resto del paquete: si el pronóstico
    no es plausible (fuera del rango histórico en más de un rango completo)
    usa Naive2 y lo informa.
    """
    from .evaluation import naive2

    y = np.asarray(y, float)
    fn = MODELS[model] if isinstance(model, str) else model
    used = transform
    if transform != "original" and len(y) // m < min_cycles:
        used = "original"  # muy pocos ciclos: la transformación no aplica
    p = {"transform": used}
    try:
        f = np.asarray(TRANSFORMS[used](y, h, m, fn), float)[:h]
        ok = len(f) == h and _plausible(f, y)
    except Exception as e:  # noqa: BLE001 - se informa y se cae al respaldo
        ok, p["error"] = False, str(e)[:100]
    if not ok:
        f = naive2(y, h, m)
        p["fallback"] = "naive2"
    return (f, p) if return_params else f


# --------------------------------------------------------- SVD robusta (etapa 1)


def robust_low_rank(X: np.ndarray, k: int, n_iter: int = 4, c: float = 6.0):
    """SVD de rango k con pesos de robustez, como el bucle externo de STL.

    En cada vuelta calcula el residuo de la aproximación de rango r, da a
    cada celda un peso bisquare ``(1 − (res / (c·mediana|res|))²)²`` y
    reemplaza las celdas por ``w·X + (1 − w)·X_r``: una celda atípica
    (promoción, quiebre de stock, error de registro) queda reemplazada por
    lo que la estructura de rango r predice para ella.

    El rango sube de 1 a k: si se partiera directo en k, un atípico grande
    podría ocupar una de las k componentes y su residuo sería cero.
    Devuelve la matriz limpia.
    """
    X = np.asarray(X, float)
    Z = X.copy()
    for r_ in range(1, k + 1):
        for _ in range(n_iter):
            u, s, vh = np.linalg.svd(Z, full_matrices=False)
            Zk = (u[:, :r_] * s[:r_]) @ vh[:r_]
            res = X - Zk
            scale = c * np.median(np.abs(res))
            if scale == 0:
                break
            w = np.clip(1 - (res / scale) ** 2, 0, None) ** 2
            Z = w * X + (1 - w) * Zk
    return Z


def forecast_svd_robust(y, h, m, model: Model, k: int = 3):
    X = robust_low_rank(segment_embed(np.asarray(y, float), m), k=min(k, m))
    k = min(k, X.shape[0] - 1, m)
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    n_ahead = int(np.ceil(h / m))
    P = np.column_stack([model(u[:, j], n_ahead, 1) for j in range(k)])
    return ((P * s[:k]) @ vh[:k]).ravel()[:h]


TRANSFORMS["svd_robust"] = forecast_svd_robust
