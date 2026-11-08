"""Tests de sanidad del paquete svdforecast.

Ejecutar desde la raíz del repo:  python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svdforecast import (  # noqa: E402
    dwt_denoise,
    hankel_embed,
    hankelize,
    mase,
    power_profile,
    rolling_backtest,
    seasonal_naive,
    segment_embed,
    ssa_forecast,
    truncated_svd,
)


def _signal(n=1200, tau=50, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 * np.sin(2 * np.pi * t / tau) + rng.normal(0, sigma, n)


def test_segment_embed_anchors_at_end():
    s = np.arange(10)
    X = segment_embed(s, 3)
    assert X.shape == (3, 3)
    assert X[-1, -1] == 9  # última observación incluida
    assert X[0, 0] == 1  # se descarta la más antigua


def test_hankel_roundtrip():
    s = _signal(300)
    X = hankel_embed(s, 60)
    assert X.shape == (60, 241)
    np.testing.assert_allclose(hankelize(X), s, atol=1e-10)


def test_truncated_svd_rank():
    X = hankel_embed(_signal(sigma=0.0), 100)
    res = truncated_svd(X, 2)
    # una sinusoide pura tiene rango 2: el residuo debe ser ~0
    assert np.linalg.norm(res.residual) / np.linalg.norm(X) < 1e-8


def test_power_profile_runs():
    ws, pis = power_profile(_signal(), range(10, 200, 10), k=2)
    assert len(ws) == len(pis) > 0


def test_dwt_denoise_reduces_noise():
    clean = 10 * np.sin(2 * np.pi * np.arange(1024) / 64)
    noisy = clean + np.random.default_rng(1).normal(0, 2, 1024)
    den = dwt_denoise(noisy, level=4)
    assert len(den) == len(noisy)
    err_noisy = np.mean((noisy - clean) ** 2)
    err_den = np.mean((den - clean) ** 2)
    assert err_den < err_noisy  # el denoising debe acercarse a la señal


def test_ssa_forecast_beats_seasonal_naive_on_sine():
    s = _signal(n=1000, tau=50, sigma=1.0)
    train, test = s[:-50], s[-50:]
    pred = ssa_forecast(train, L=100, k=2, h=50)
    m_ssa = mase(test, pred, train, m=50)
    m_sn = mase(test, seasonal_naive(train, 50, m=50), train, m=50)
    assert m_ssa < m_sn  # en señal periódica + ruido, SSA debe ganar


def test_rolling_backtest_shapes():
    s = _signal(n=800)
    out = rolling_backtest(
        s, lambda tr, h: seasonal_naive(tr, h, m=50), h=50, n_folds=3,
        min_train=300, m=50,
    )
    assert len(out["mase_folds"]) == 3
    assert out["mase_mean"] > 0
