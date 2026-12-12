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
    w_correlation,
)
from .denoising import dwt_denoise
from .forecasting import (
    segment_svd_forecast,
    segment_svd_forecast_h,
    segment_svd_auto_forecast,
    segment_svd_rule_forecast,
    ssa_decompose,
    ssa_forecast,
    ssa_auto_forecast,
    page_forecast,
    page_auto_forecast,
    mssa_forecast,
    mssa_auto_forecast,
)
from .evaluation import (
    naive,
    seasonal_naive,
    naive2,
    seasonality_test,
    mase,
    smape,
    owa,
    rolling_backtest,
)

__version__ = "0.2.0"

__all__ = [
    "segment_embed", "segment_flatten", "hankel_embed", "hankelize",
    "truncated_svd", "singular_share_profile", "power_profile",
    "component_stability", "SVDResult", "w_correlation",
    "dwt_denoise",
    "segment_svd_forecast", "segment_svd_forecast_h", "segment_svd_auto_forecast", "segment_svd_rule_forecast", "ssa_decompose",
    "ssa_forecast", "ssa_auto_forecast", "page_forecast",
    "page_auto_forecast", "mssa_forecast", "mssa_auto_forecast",
    "naive", "seasonal_naive", "naive2", "seasonality_test",
    "mase", "smape", "owa", "rolling_backtest",
]
