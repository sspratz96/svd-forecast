# svd-forecast

Pronóstico de series de tiempo vía descomposición SVD/SSA y wavelets (DWT).

Consolidación del trabajo de título desarrollado durante la pasantía en
Empresas Taylor (junio–julio 2021), retomado en 2026 con un benchmark
público contra el estado del arte.

![Hankel vs Page](docs/img/embedding_hankel_vs_page.gif)

## Resultado en una línea

> **Vuelco (etapa 1, confirmado en datos no vistos):** usada como
> *transformación* para modelos tradicionales, la SVD sí aporta en alta
> frecuencia. Entregarle a ETS los 3 factores de la matriz de ciclos en vez
> de la serie horaria baja su error en ~39% y le gana a STL. Con
> `AR-OLS|svd` se obtiene el mejor OWA del proyecto en M4 Hourly (0,483).
> Fuera de M4, en series reales de demanda (peatones, llamadas, ventas), el
> efecto se confirma pero es menor (ETS −14% a −24%), y ahí la versión
> robusta de la SVD es la mejor. En datos mensuales no ayuda. Ver
> [`docs/transformacion.md`](docs/transformacion.md).
>
> **Actualización (análisis de complejidad):** una regresión lineal común
> sobre el pasado reciente (AR-OLS), con la misma elección automática de
> ventana, rinde igual o mejor que todas las variantes SVD: OWA 0,493 en
> Hourly y 0,746 en Weekly, el mejor del benchmark. La SVD vale para
> analizar series y para pronosticar muchas juntas; para pronosticar una,
> no se paga. Ver [`docs/complejidad.md`](docs/complejidad.md).


**En series largas y muy estacionales (M4 Hourly), la variante de
regresión sobre Hankel obtiene OWA 0,491: mejor que ARIMA (0,577) y que
la naive estacional (0,628), cerca del segundo lugar de M4 (0,484) y
detrás del ganador (0,440).
En series mensuales y semanales, SSA como método único pierde contra
ETS/Theta/ARIMA; agregado a una combinación la mejora en Weekly y en el
banco curado, no en las mensuales.**

| Suite | Mejor variante SVD | Referencia fuerte | Lectura |
|---|---|---|---|
| M4 Hourly (414) | Hankel-Reg, OWA **0,491** · método 2021: **0,506** fijo, **0,500** automático | ARIMA 0,577 · ganador M4 0,440 | SVD gana con claridad |
| M4 Weekly (359) | Comb(ETS,Theta,SSA), OWA **0,867** | ARIMA 0,868 | Aporta como miembro de combinación |
| M4 Monthly (599) | Hankel-Reg, OWA 0,981 | ARIMA 0,868 · Theta 0,890 | Pierde: pocos ciclos por serie |
| Retail AU (133 series) | mSSA-Hankel, 0,93× naive estacional | ETS 0,84× | El panel mejora mucho a SSA univariado, no alcanza a ETS |
| Banco curado (13) | Comb(ETS,Theta,SSA), 0,89× Theta | ARIMA 0,85× | Depende de la propiedad de cada serie |

Detalle, figuras y animaciones en [`docs/benchmark.md`](docs/benchmark.md).
La idea del "achate" de 2021 (pronosticar con norma 1 y ortogonalidad
anclada en u₁), desarrollada y evaluada, en
[`docs/idea_achate.md`](docs/idea_achate.md): con el mismo pronosticador
converge al método 2021 (OWA Hourly 0,520 vs 0,506).
Por qué estas series, en [`docs/investigacion_series.md`](docs/investigacion_series.md).

## Estructura

```
├── src/svdforecast/
│   ├── embedding.py        # Embedding Page (2021) y Hankel (SSA)
│   ├── decomposition.py    # SVD truncada, power profile, estabilidad de U, w-correlación
│   ├── denoising.py        # Denoising DWT (umbral universal / pasa-bajos)
│   ├── forecasting.py      # 2021 corregido, SSA (auto), regresión Page/Hankel, mSSA
│   ├── evaluation.py       # MASE, sMAPE, OWA, Naive2 (M4), backtesting rolling-origin
│   ├── datasets.py         # Banco curado, M4 y panel retail (descarga + caché)
│   ├── experimental.py     # Idea del achate (norma 1 + ortogonalidad, Procrustes)
│   └── transforms.py       # SVD/STL/sub-series como transformación para ETS, Theta, ARIMA, AR-OLS
├── benchmarks/
│   ├── run_benchmark.py    # curated | m4 --freq ... | retail
│   ├── make_figures.py     # PNG y GIF de docs/img/
│   ├── summarize.py        # tablas markdown desde los CSV
│   ├── run_achate.py       # experimento del achate (mismos cortes)
│   ├── run_ssa2021_auto.py # método 2021 con selección automática
│   ├── run_rule_validation.py  # validación pre-registrada fuera de muestra
│   ├── run_complexity.py   # control de parsimonia AR-OLS
│   ├── run_transform.py    # etapa 1 del vuelco
│   ├── run_transform_confirm.py  # confirmaciones pre-registradas (M4 y series externas)
│   ├── achate_oracle.py    # pruebas de oráculo de la idea
│   ├── achate_anchored_oracle.py
│   └── results/            # métricas por serie/fold (CSV) y pronósticos (JSON.gz)
├── examples/demo.py        # Pipeline end-to-end con datos sintéticos
├── tests/test_basic.py     # Tests de sanidad (24)
├── notebooks/legacy/       # Notebooks originales 2021 (ver su README)
└── docs/
    ├── investigacion_series.md     # Qué series usar y por qué (con literatura)
    ├── benchmark.md                # Protocolo y resultados
    ├── idea_achate.md              # La idea de 2021, desarrollada y evaluada
    ├── complejidad.md              # Costo, interpretabilidad y parsimonia
    ├── transformacion.md           # La SVD como transformación (vuelco, etapa 1)
    ├── metodologia.md              # El método explicado
    ├── hallazgos_revision_2026.md  # Errores encontrados al retomar
    ├── roadmap.md                  # Trabajo pendiente
    └── img/                        # Figuras y animaciones
```

## Instalación

```bash
pip install -r requirements.txt   # o: pip install -e .
```

`statsforecast` solo se necesita para correr los baselines del benchmark.

## Uso rápido

```python
import numpy as np
from svdforecast import ssa_auto_forecast, page_auto_forecast, rolling_backtest, mase

y = np.loadtxt("mi_serie.csv")    # serie 1D

# SSA con selección automática de ventana, rango y transformación
pred, params = ssa_auto_forecast(y, h=30, m=7, return_params=True)

# variante de regresión sobre Hankel (la mejor en el benchmark)
pred = page_auto_forecast(y, h=30, m=7, embedding="hankel")

# ¿le gana a la naive estacional? (la pregunta que importa)
out = rolling_backtest(
    y, lambda tr, h: page_auto_forecast(tr, h, m=7, embedding="hankel"),
    h=30, n_folds=5, min_train=400, m=7,
)
print(out["mase_mean"], out["smape_mean"])
```

Varias series a la vez (tiendas, SKUs):

```python
from svdforecast import mssa_auto_forecast
F = mssa_auto_forecast(panel, h=12, m=12, embedding="hankel")  # panel: (T, n_series)
```

## Reproducir el benchmark

```bash
python benchmarks/run_benchmark.py curated                     # ~3 min
python benchmarks/run_benchmark.py retail                      # ~2 min
python benchmarks/run_benchmark.py m4 --freq Hourly            # ~6 min
python benchmarks/run_benchmark.py m4 --freq Weekly            # ~10 min
python benchmarks/run_benchmark.py m4 --freq Monthly --n 600   # ~12 min
python benchmarks/summarize.py > benchmarks/results/summary.md
python benchmarks/make_figures.py
python -m pytest tests/ -q
```

Tiempos en 2 CPU. Los datos se descargan una vez desde Rdatasets y el
repositorio oficial de M4 (GitHub) a `~/.cache/svdforecast`. Los
resultados son deterministas: dos corridas completas dieron cifras
idénticas.

## Datos de la empresa

Los notebooks originales leían `Lol.xlsx` (serie `Fecha`/`Cantidad`)
desde una ruta local que no está en este repo. No commitear datos de la
empresa (ver `.gitignore`). Para evaluarlos, cargar la serie y pasarla
por los mismos métodos de `benchmarks/run_benchmark.py`; el benchmark
sugiere preferir granularidad diaria u horaria antes que mensual.
