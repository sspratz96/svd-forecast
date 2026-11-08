"""svdforecast: pronóstico de series de tiempo vía SVD/SSA + DWT.

Consolidación del trabajo de título en Empresas Taylor (2021).
"""

from .embedding import segment_embed, segment_flatten, hankel_embed, hankelize
from .decomposition import (
    truncated_svd,
    singular_share_profile,
    power_profile,
    component_stability,
    SVDResult,
)
from .denoising import dwt_denoise
from .forecasting import segment_svd_forecast, ssa_decompose, ssa_forecast
from .evaluation import naive, seasonal_naive, mase, rolling_backtest

__version__ = "0.1.0"

__all__ = [
    "segment_embed", "segment_flatten", "hankel_embed", "hankelize",
    "truncated_svd", "singular_share_profile", "power_profile",
    "component_stability", "SVDResult",
    "dwt_denoise",
    "segment_svd_forecast", "ssa_decompose", "ssa_forecast",
    "naive", "seasonal_naive", "mase", "rolling_backtest",
]
