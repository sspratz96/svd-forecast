"""Denoising por Discrete Wavelet Transform.

Los notebooks de julio de 2021 "silenciaban" todos los coeficientes de
detalle (ponerlos en cero), lo que equivale a un filtro pasa-bajos duro.
Aquí ese comportamiento se conserva como ``mode='lowpass'`` para
reproducibilidad, pero el default es umbralización universal
(VisuShrink, Donoho & Johnstone) con soft-thresholding, que elimina
ruido conservando detalles de magnitud significativa.
"""

from __future__ import annotations

import numpy as np
import pywt


def dwt_denoise(
    series: np.ndarray,
    wavelet: str = "db9",
    level: int | None = None,
    mode: str = "universal",
) -> np.ndarray:
    """Devuelve la serie reconstruida tras filtrar coeficientes de detalle.

    Parameters
    ----------
    series : array
    wavelet : nombre pywt (los notebooks usaban 'db9').
    level : niveles de descomposición; ``None`` usa el máximo permitido.
    mode :
        - ``'universal'``: soft-threshold con umbral sigma*sqrt(2*log(n)),
          sigma estimado por MAD del detalle más fino (robusto).
        - ``'lowpass'``: cero en TODOS los detalles (comportamiento
          original de 2021).
    """
    x = np.asarray(series, dtype=float)
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    if level is None:
        level = max_level
    if level > max_level:
        raise ValueError(f"level={level} > máximo permitido {max_level}")

    coeffs = pywt.wavedec(x, wavelet, level=level)

    if mode == "lowpass":
        coeffs = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    elif mode == "universal":
        # sigma por Median Absolute Deviation del detalle más fino
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        thr = sigma * np.sqrt(2.0 * np.log(len(x)))
        coeffs = [coeffs[0]] + [
            pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]
        ]
    else:
        raise ValueError(f"mode desconocido: {mode!r}")

    rec = pywt.waverec(coeffs, wavelet)
    return rec[: len(x)]  # waverec puede devolver 1 muestra extra
