"""Tests de sanidad del paquete svdforecast.

Ejecutar desde la raíz del repo:  python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svdforecast import (  # noqa: E402
    segment_svd_forecast_h,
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


# ---------------------------------------------------------------- v0.2.0

from svdforecast import (  # noqa: E402
    mssa_forecast,
    naive2,
    owa,
    page_forecast,
    seasonality_test,
    smape,
    ssa_auto_forecast,
    w_correlation,
)


def test_fast_reconstruction_matches_hankelize():
    """La reconstrucción por convolución debe igualar a hankelize(X_k)."""
    from svdforecast import ssa_decompose
    from svdforecast.embedding import hankel_embed
    from svdforecast.forecasting import _elementary_series, _top_svd

    s = _signal(400, sigma=2.0)
    _, _, _, rec = ssa_decompose(s, 80, 4)
    u, sv, vh = _top_svd(hankel_embed(s, 80), 4)
    np.testing.assert_allclose(_elementary_series(u, sv, vh).sum(0), rec, atol=1e-9)


def test_smape_and_owa():
    assert smape([100, 100], [100, 100]) == 0.0
    assert abs(smape([100], [50]) - 100 * 2 * 50 / 150) < 1e-12
    assert owa(10, 1.0, 10, 1.0) == 1.0


def test_naive2_seasonal_and_not():
    t = np.arange(240)
    seasonal = 100 + 20 * np.sin(2 * np.pi * t / 12)
    assert seasonality_test(seasonal, 12)
    f = naive2(seasonal, 12, 12)
    # en una serie perfectamente estacional, Naive2 replica el ciclo
    assert np.max(np.abs(f - seasonal[-12:])) < 1.0
    rw = 100 + np.cumsum(np.random.default_rng(3).normal(0, 1, 240))
    if not seasonality_test(rw, 12):
        np.testing.assert_allclose(naive2(rw, 5, 12), rw[-1])


def test_ssa_auto_picks_valid_params_and_beats_snaive():
    s = _signal(n=900, tau=50, sigma=1.0) + 30
    train, test = s[:-50], s[-50:]
    f, p = ssa_auto_forecast(train, 50, m=50, return_params=True)
    assert p is not None and p["L"] % 50 == 0 and p["L"] <= len(train) // 2
    assert mase(test, f, train, m=50) < mase(test, seasonal_naive(train, 50, 50), train, m=50)


def test_page_forecast_on_sine():
    s = _signal(n=2000, tau=20, sigma=0.0)
    f = page_forecast(s[:-20], L=41, k=2, h=20)
    np.testing.assert_allclose(f, s[-20:], atol=1e-6)  # seno puro: recurrencia exacta


def test_mssa_shares_regression_across_series():
    t = np.arange(600)
    panel = np.column_stack([
        a * np.sin(2 * np.pi * t / 12 + ph) + 50 for a, ph in [(5, 0), (3, 1), (8, 2)]
    ])
    F = mssa_forecast(panel[:-12], L=25, k=3, h=12)
    assert F.shape == (12, 3)
    np.testing.assert_allclose(F, panel[-12:], atol=1e-6)


def test_w_correlation_pairs_sine_components():
    W, elem = w_correlation(_signal(600, tau=50, sigma=0.1), L=200, n_components=4)
    assert W.shape == (4, 4) and elem.shape == (4, 600)
    assert abs(W[0, 1]) > 0.5  # seno/coseno del mismo periodo van juntos


def test_divergent_forecast_falls_back_to_naive2():
    from svdforecast.forecasting import _plausible, _refit

    y = 100 + 10 * np.sin(2 * np.pi * np.arange(120) / 12)
    assert _plausible(y[-12:], y)
    assert not _plausible(np.full(12, 1e9), y)
    explode = lambda z, L, k: np.exp(np.arange(12.0)) * 1e6  # noqa: E731
    f, p = _refit(y, 12, 12, [("none", 24, 2)], explode, return_params=True)
    assert p == {"fallback": "naive2"}
    np.testing.assert_allclose(f, naive2(y, 12, 12))


# ------------------------------------------------------- experimental: achate

from svdforecast.experimental import (  # noqa: E402
    achate_forecast,
    achate_track,
    procrustes_rotation,
)


def test_achate_identity_norm_one():
    """La deformación medida cumple Gᵀ G + g gᵀ = I (sin truncar, k = w)."""
    X = segment_embed(_signal(600, tau=12, sigma=1.0) + 50, 12)
    tr = achate_track(X, k=12, q=3, align=False)
    for (_, G), g in zip(tr["Gs"], tr["gs"]):
        np.testing.assert_allclose(G.T @ G + np.outer(g, g), np.eye(12), atol=1e-8)


def test_procrustes_undoes_flip_and_rotation():
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.normal(size=(30, 3)))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q[:, 0] *= -1  # flip + rotación
    R = procrustes_rotation(U, U @ Q)
    np.testing.assert_allclose(U @ Q @ R, U, atol=1e-10)


def test_achate_reproduces_stable_cycle():
    t = np.arange(12 * 40)
    y = 100 + 10 * np.sin(2 * np.pi * t / 12)  # ciclo idéntico: rango 1
    for k, align in [(1, True), (1, False)]:
        f, p = achate_forecast(y[:-12], w=12, k=k, h=12, align=align, return_params=True)
        assert "fallback" not in p
        assert np.max(np.abs(f - y[-12:]) / y[-12:]) < 0.02


def test_anchored_orthogonality_with_u1_holds():
    """c1·beta_j + a1·a_j ≈ 0: la relación de cada u_j con u1 se cumple."""
    from svdforecast.experimental import anchored_measure

    t = np.arange(12 * 30)
    rng = np.random.default_rng(2)
    y = 100 + 0.2 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1, len(t))
    for d in anchored_measure(segment_embed(y, 12), k=3, q=5):
        assert max(abs(r) for r in d["resid"]) < 1e-2 * max(abs(a) for a in d["a"])


def test_anchored_forecast_reasonable_on_seasonal():
    from svdforecast.experimental import anchored_forecast

    t = np.arange(12 * 40)
    y = 100 + 10 * np.sin(2 * np.pi * t / 12) + 3 * np.cos(2 * np.pi * t / 6)
    f, p = anchored_forecast(y[:-12], w=12, k=2, h=12, return_params=True)
    assert "fallback" not in p
    assert np.max(np.abs(f - y[-12:]) / y[-12:]) < 0.05


def test_anchored_sarima_runs_and_tracks_2021_method():
    import warnings

    from svdforecast.experimental import anchored_forecast

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(5)
    t = np.arange(12 * 30)
    y = 100 + 0.3 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1, len(t))
    f, p = anchored_forecast(y[:-12], w=12, k=3, h=12, model="sarima", return_params=True)
    g = segment_svd_forecast_h(y[:-12], w=12, k=3, h=12)
    assert "fallback" not in p
    assert np.corrcoef(f, g)[0, 1] > 0.95


def test_segment_svd_auto_picks_period_window():
    import warnings

    from svdforecast import segment_svd_auto_forecast

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(7)
    t = np.arange(12 * 25)
    y = 50 + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.5, len(t))
    f, p = segment_svd_auto_forecast(y[:-12], 12, m=12, return_params=True)
    assert "fallback" not in p and p["w"] in (12, 24)
    assert mase(y[-12:], f, y[:-12], m=12) < 1.0


def test_segment_svd_auto_top3_averages_configs():
    import warnings

    from svdforecast import segment_svd_auto_forecast

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(7)
    t = np.arange(12 * 25)
    y = 50 + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.5, len(t))
    f, p = segment_svd_auto_forecast(y[:-12], 12, m=12, n_avg=3, return_params=True)
    assert len(p["configs"]) == 3
    assert mase(y[-12:], f, y[:-12], m=12) < 1.0


def test_transforms_recover_periodic_signal_and_flag_short_series():
    import warnings

    from svdforecast.transforms import robust_low_rank, transformed_forecast

    warnings.filterwarnings("ignore")
    t = np.arange(24 * 40)
    y = 100 + 0.01 * t + 10 * np.sin(2 * np.pi * t / 24)
    for tr in ("stl", "subseries", "svd"):
        f, p = transformed_forecast(y[:-48], 48, 24, "Theta", tr, return_params=True)
        assert p["transform"] == tr and np.max(np.abs(f - y[-48:])) < 1.0
    _, p = transformed_forecast(y[:24 * 5], 24, 24, "Theta", "svd", return_params=True)
    assert p["transform"] == "original"  # < 8 ciclos: no aplica
    rng = np.random.default_rng(1)
    X = segment_embed(y + rng.normal(0, 1, len(y)), 24)
    Xo = X.copy()
    Xo[10, 5] += 80
    assert abs(robust_low_rank(Xo, 3)[10, 5] - X[10, 5]) < 5
