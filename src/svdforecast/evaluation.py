"""Evaluación: baselines, MASE y backtesting rolling-origin.

Esta es la pieza que el trabajo de 2021 no tenía: ningún método se
considera útil hasta que gana, con backtesting honesto, a la naive
estacional. MASE < 1 significa que el método supera a la naive sobre el
conjunto de entrenamiento.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Forecaster = Callable[[np.ndarray, int], np.ndarray]
# firma: forecaster(train_series, h) -> array de largo h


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
    desde el final hacia atrás. Devuelve MASE promedio y por fold.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    origins = [n - h * (i + 1) for i in range(n_folds)][::-1]
    if origins[0] < min_train:
        raise ValueError(
            f"n_folds={n_folds} con h={h} deja el primer origen en "
            f"{origins[0]} < min_train={min_train}"
        )

    fold_mase, preds_all = [], []
    for o in origins:
        train, test = series[:o], series[o : o + h]
        pred = np.asarray(forecaster(train, h))[: len(test)]
        fold_mase.append(mase(test, pred, train, m=m))
        preds_all.append(pred)

    return {
        "mase_mean": float(np.mean(fold_mase)),
        "mase_folds": fold_mase,
        "origins": origins,
        "preds": preds_all,
    }
