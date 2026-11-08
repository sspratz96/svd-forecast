# taylor-demand-forecasting

Pronóstico de series de tiempo vía descomposición SVD/SSA y wavelets (DWT).

Consolidación del trabajo de título desarrollado durante la pasantía en
Empresas Taylor (junio–julio 2021). Los ~27 notebooks exploratorios
originales se conservan en `notebooks/legacy/` como registro histórico;
todo el código útil fue deduplicado, corregido y empaquetado en
`src/svdforecast/`.

## Estructura

```
├── src/svdforecast/        # Paquete consolidado
│   ├── embedding.py        # Embedding segmentado (2021) y Hankel (SSA)
│   ├── decomposition.py    # SVD truncada, power profile, estabilidad de U
│   ├── denoising.py        # Denoising DWT (umbral universal / pasa-bajos)
│   ├── forecasting.py      # Método 2021 corregido + SSA recurrente
│   └── evaluation.py       # MASE, baselines, backtesting rolling-origin
├── examples/demo.py        # Pipeline end-to-end con datos sintéticos
├── tests/test_basic.py     # Tests de sanidad
├── notebooks/legacy/       # Notebooks originales 2021 (ver su README)
└── docs/
    ├── metodologia.md      # El método explicado
    ├── hallazgos_revision_2026.md  # Errores encontrados al retomar
    └── roadmap.md          # Trabajo pendiente
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso rápido

```python
import sys; sys.path.insert(0, "src")   # o pip install -e .
import numpy as np
from svdforecast import ssa_forecast, rolling_backtest, seasonal_naive, mase

y = np.loadtxt("mi_serie.csv")          # serie 1D
pred = ssa_forecast(y, L=120, k=5, h=30)  # próximos 30 puntos

# ¿Le gana a la naive estacional? (la pregunta que importa)
out = rolling_backtest(
    y, lambda tr, h: ssa_forecast(tr, L=120, k=5, h=h),
    h=30, n_folds=5, min_train=400, m=30,
)
print(out["mase_mean"])  # < MASE de seasonal_naive => el método aporta
```

Para reproducir el pipeline completo:

```bash
python examples/demo.py
python -m pytest tests/ -q
```

## Datos

Los notebooks originales leían `Lol.xlsx` (serie `Fecha`/`Cantidad`)
desde una ruta local que no está en este repo. Para usar datos reales,
cargue cualquier serie 1D con pandas y pásela a las funciones del
paquete. No commitear datos de la empresa al repo (ver `.gitignore`).

## Resultado de referencia (demo sintético)

Backtesting rolling-origin, 5 folds, horizonte = 1 periodo:

| Método                         | MASE  |
|--------------------------------|-------|
| naive                          | 3.40  |
| seasonal naive                 | 1.13  |
| **SSA (Hankel, recurrente)**   | **0.84** |
| segment-SVD 2021 (corregido)   | 0.90  |

Ambas variantes del método superan a la naive estacional en señal
sintética; la validación sobre la serie real de demanda sigue pendiente
(ver `docs/roadmap.md`).
