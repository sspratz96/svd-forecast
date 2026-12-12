"""Evaluación: baselines, métricas y backtesting rolling-origin.

Esta es la pieza que el trabajo de 2021 no tenía: ningún método se
considera útil hasta que gana, con backtesting honesto, a la naive
estacional. MASE < 1 significa que el método supera a la naive sobre el
conjunto de entrenamiento.

Incluye además las métricas oficiales de la competencia M4 (sMAPE,
MASE, OWA) y su benchmark ``naive2``, para que los resultados sobre M4
sean comparables con los publicados.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Forecaster = Callable[[np.ndarray, int], np.ndarray]
# firma: forecaster(train_series, h) -> array de largo h


# ---------------------------------------------------------------- baselines


def naive(train: np.ndarray, h: int) -> np.ndarray:
    """Repite el último valor."""
    return np.full(h, train[-1], dtype=float)


def seasonal_naive(train: np.ndarray, h: int, m: int) -> np.ndarray:
    """Repite el último ciclo estacional de periodo ``m``."""
    if len(train) < m:
        raise ValueError(f"serie más corta que el periodo m={m}")
    last_cycle = train[-m:]
    reps = int(np.ceil(h / m))
    return np.tile(last_cycle, reps)[:h]


def seasonality_test(y: np.ndarray, m: int, tcrit: float = 1.645) -> bool:
    """Test de estacionalidad de los benchmarks M4 (versión R).

    Estacional si ``|acf(m)|`` supera la banda al 90% construida con las
    autocorrelaciones de los lags previos (fórmula de Bartlett).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    yc = y - y.mean()
    denom = np.dot(yc, yc)
    if denom == 0:
        return False
    acf = np.array([np.dot(yc[k:], yc[:-k]) / denom for k in range(1, m + 1)])
    clim = tcrit / np.sqrt(n) * np.sqrt(np.cumsum(np.r_[1.0, 2.0 * acf[:-1] ** 2]))
    return bool(abs(acf[m - 1]) > clim[m - 1])


def seasonal_indices(y: np.ndarray, m: int) -> np.ndarray:
    """Índices estacionales multiplicativos clásicos (como ``decompose`` de R).

    Devuelve un array de largo ``len(y) + m`` indexable por posición
    absoluta ``t`` (``idx[t % m]`` también sirve: es periódico).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    # media móvil centrada 2xm (m par) o m (m impar)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        w = np.ones(m) / m
    trend = np.full(n, np.nan)
    half = len(w) // 2
    trend[half : n - half] = np.convolve(y, w, mode="valid")
    ratio = y / trend
    fig = np.array([np.nanmean(ratio[i::m]) for i in range(m)])
    fig = fig / fig.mean()
    return fig


def naive2(train: np.ndarray, h: int, m: int) -> np.ndarray:
    """Benchmark ``Naive2`` de M4: naive sobre la serie desestacionalizada.

    Si la serie pasa ``seasonality_test`` se desestacionaliza con
    descomposición multiplicativa clásica; si no, equivale a ``naive``.
    """
    y = np.asarray(train, dtype=float)
    n = len(y)
    if m > 1 and np.all(y > 0) and seasonality_test(y, m):
        si = seasonal_indices(y, m)
        des = y / si[np.arange(n) % m]
        out = np.full(h, des[-1]) * si[np.arange(n, n + h) % m]
        return out
    return naive(y, h)


# ------------------------------------------------------------------ métricas


def mase(
    y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, m: int = 1
) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler, 2006).

    Escala el MAE del pronóstico por el MAE in-sample de la naive
    estacional de periodo ``m`` (m=1 -> naive simple).
    """
    y_true, y_pred, y_train = map(np.asarray, (y_true, y_pred, y_train))
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if scale == 0:
        raise ValueError("escala cero: serie de entrenamiento constante")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """sMAPE en porcentaje, definición oficial de M4 (0 a 200)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    den = np.abs(y_true) + np.abs(y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den == 0, 0.0, 2.0 * np.abs(y_true - y_pred) / den)
    return float(100.0 * np.mean(r))


def owa(
    smape_method: float, mase_method: float, smape_naive2: float, mase_naive2: float
) -> float:
    """Overall Weighted Average de M4: promedio de sMAPE y MASE relativos a Naive2.

    Se calcula sobre los promedios agregados de un conjunto de series,
    no serie a serie. OWA < 1 significa que el método supera a Naive2.
    """
    return 0.5 * (smape_method / smape_naive2 + mase_method / mase_naive2)


# --------------------------------------------------------------- backtesting


def rolling_backtest(
    series: np.ndarray,
    forecaster: Forecaster,
    h: int,
    n_folds: int,
    min_train: int,
    m: int = 1,
) -> dict:
    """Backtesting rolling-origin.

    Genera ``n_folds`` cortes: en cada uno entrena con todo hasta el
    origen y pronostica ``h`` pasos; los orígenes avanzan de a ``h``
    desde el final hacia atrás. Devuelve MASE y sMAPE promedio y por fold.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    origins = [n - h * (i + 1) for i in range(n_folds)][::-1]
    if origins[0] < min_train:
        raise ValueError(
            f"n_folds={n_folds} con h={h} deja el primer origen en "
            f"{origins[0]} < min_train={min_train}"
        )

    fold_mase, fold_smape, preds_all, actuals = [], [], [], []
    for o in origins:
        train, test = series[:o], series[o : o + h]
        pred = np.asarray(forecaster(train, h), dtype=float)[: len(test)]
        fold_mase.append(mase(test, pred, train, m=m))
        fold_smape.append(smape(test, pred))
        preds_all.append(pred)
        actuals.append(test)

    return {
        "mase_mean": float(np.mean(fold_mase)),
        "mase_folds": fold_mase,
        "smape_mean": float(np.mean(fold_smape)),
        "smape_folds": fold_smape,
        "origins": origins,
        "preds": preds_all,
        "actuals": actuals,
    }
