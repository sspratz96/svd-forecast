"""Demo end-to-end del pipeline svdforecast.

Reproduce el flujo del trabajo de 2021 con datos sintéticos (dos
sinusoides + tendencia + ruido, como en los primeros notebooks) y
responde la pregunta que quedó abierta: ¿el método le gana a la naive
estacional?

Para usar datos reales, reemplace ``make_series()`` por la carga del
Excel/CSV correspondiente (ver README).

Ejecutar desde la raíz del repo:  python examples/demo.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svdforecast import (  # noqa: E402
    dwt_denoise,
    mase,
    naive,
    power_profile,
    rolling_backtest,
    seasonal_naive,
    singular_share_profile,
    ssa_forecast,
    segment_svd_forecast,
)

PERIOD = 60  # periodo dominante de la señal sintética
H = 60       # horizonte de pronóstico (un ciclo)


def make_series(n=1500, seed=7) -> np.ndarray:
    """Señal tipo notebooks 2021: dos periodicidades + tendencia + ruido."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    s1 = 10 * np.sin(2 * np.pi * t / PERIOD)
    s2 = 4 * np.sin(2 * np.pi * t / (PERIOD / 4))
    trend = 0.004 * t
    noise = rng.normal(0, 2.0, n)
    return s1 + s2 + trend + noise


def main() -> None:
    y = make_series()
    print(f"Serie sintética: n={len(y)}, periodo dominante={PERIOD}\n")

    # 1. Diagnóstico de ventana (análisis exploratorio de 2021)
    ws, shares = singular_share_profile(y, range(10, 300, 10), n_components=3)
    w_star = int(ws[np.argmax(shares[:, 0])])
    print(f"[1] Ventana con mayor participación de s1: w = {w_star}")

    ws2, pis = power_profile(y, range(10, 300, 10), k=4)
    print(f"[2] Power profile: mínimo en w = {int(ws2[np.argmin(pis)])}")

    # 2. Denoising DWT (umbral universal vs. pasa-bajos original)
    den = dwt_denoise(y, wavelet="db9", level=4, mode="universal")
    print(f"[3] DWT denoising: var(y)={y.var():.2f} -> var(den)={den.var():.2f}")

    # 3. Backtesting rolling-origin: 5 folds, horizonte H
    specs = {
        "naive": lambda tr, h: naive(tr, h),
        "seasonal_naive": lambda tr, h: seasonal_naive(tr, h, m=PERIOD),
        "ssa (L=2*periodo, k=5)": lambda tr, h: ssa_forecast(tr, L=2 * PERIOD, k=5, h=h),
        "segment_svd_2021 (w=periodo, k=3)": lambda tr, h: segment_svd_forecast(tr, w=h, k=3)[:h],
    }

    print(f"\n[4] Backtesting rolling-origin: 5 folds, h={H}, MASE (m={PERIOD})")
    print(f"    {'método':<36} {'MASE prom.':>10}")
    results = {}
    for name, fc in specs.items():
        try:
            out = rolling_backtest(y, fc, h=H, n_folds=5, min_train=600, m=PERIOD)
            results[name] = out["mase_mean"]
            print(f"    {name:<36} {out['mase_mean']:>10.3f}")
        except Exception as e:  # noqa: BLE001
            print(f"    {name:<36} {'ERROR':>10}  ({e})")

    best = min(results, key=results.get)
    print(f"\n    Mejor método: {best} (MASE={results[best]:.3f})")
    print(
        "    Interpretación: MASE < 1 supera a la naive in-sample; "
        "lo relevante es ganarle a seasonal_naive."
    )


if __name__ == "__main__":
    main()
