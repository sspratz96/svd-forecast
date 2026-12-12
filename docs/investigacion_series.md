# Con qué series evaluar el método (investigación, diciembre 2026)

**Conclusión**: no hay "una" serie correcta para validar SSA. Hay que
evaluar en tres capas: (1) un banco curado de 13 series públicas, cada
una elegida para estresar *una* propiedad del método; (2) subconjuntos
de la competencia M4 con el protocolo oficial, para comparar con lo
publicado; y (3) un panel de retail (133 series) para probar la
extensión multiserie (mSSA), que es donde la SVD tiene más que aportar.
Todo es descargable sin registro y reproducible con
`svdforecast.datasets`.

Resultados en [`benchmark.md`](benchmark.md).

---

## 1. Qué dice la literatura sobre cómo evaluar SSA

| Fuente | Qué aporta a este repo |
|---|---|
| Golyandina & Korobeynikov (2014), *Basic SSA and forecasting with R*, CSDA | Para pronóstico conviene una ventana **menor que N/2; un valor recomendado es N/3**. Proponen elegir `L` y el grupo de componentes minimizando el error de pronóstico sobre subseries deslizantes, que es lo que hace `ssa_auto_forecast`. |
| Golyandina (2010), *On the choice of parameters in SSA* | `L ≈ N/2` funciona en la mayoría de los casos para *análisis*; indica qué clases de series requieren corregirlo. |
| Recomendación estándar (Golyandina et al. 2001, recogida en trabajos posteriores) | `L` grande, **múltiplo del periodo** y no mayor que N/2. Grupos por scree plot, pares de vectores singulares y matriz de **w-correlación**. |
| Hassani et al. (2020), *Signals* | En 100 series reales, la transformación (log, estandarización) **cambia de forma significativa** la precisión de SSA según la frecuencia de muestreo. Por eso el auto-SSA prueba nivel y log. |
| Ghodsi, Hassani et al., *Vector vs Recurrent SSA* | Comparan SSA-R y SSA-V en simulación y **100 series reales de estructura variada**: la evaluación seria de SSA es sobre muchas series, no una. |
| Knapik et al. (2024), arXiv 2403.16507 | Comparan reglas de selección de `L` contra la mejor elección *a posteriori* **y contra la naive**. Mismo espíritu que el roadmap P0. |
| **Agarwal, Alomar & Shah (MIT, 2020-2022)**, *On Multivariate SSA and its Variants* | Ver sección 2. Es el hallazgo más importante de esta revisión. |
| Makridakis et al., competencia **M4** (100.000 series) | Protocolo y métricas oficiales (sMAPE, MASE, OWA vs Naive2). Mínimo 700 observaciones en las series horarias: ideal para SSA. |

## 2. Hallazgo: el embedding de 2021 tiene nombre, y teoría

El `split_sequence` de los notebooks de 2021 (ventanas **no solapadas**)
se registró en `hallazgos_revision_2026.md` como una limitación frente a
la matriz de Hankel. La literatura reciente lo matiza: es exactamente la
**matriz de Page**, y es el embedding que eligen Agarwal, Alomar & Shah
para su mSSA.

- Construyen, por serie, una matriz `L × T/L` cuyas columnas son bloques
  consecutivos **sin solape**; con varias series, **concatenan las
  matrices por columnas**.
- Pronostican con una **regresión lineal de la última fila sobre las
  anteriores**, estimada sobre la matriz des-ruidada a rango `k` (no con
  SARIMA por componente, como en 2021).
- Eligen Page en vez de Hankel porque no repite entradas, lo que permite
  aplicar teoría de matrices aleatorias directamente.
- En su comparación Page vs Hankel, **Hankel gana con pocas
  observaciones** y Page gana o empata cuando la serie es muy larga,
  con un costo de cómputo varios órdenes menor.

Consecuencia práctica: la intuición de 2021 era razonable, pero le
faltaban dos piezas, el pronosticador lineal y el **apilado de muchas
series**. Ambas quedaron implementadas (`page_forecast`,
`mssa_forecast`), y el banco incluye la ablación que aísla cada pieza:

| Método en el benchmark | Embedding | Pronosticador | Series |
|---|---|---|---|
| `SSA-2021` | Page (2021) | SARIMA por componente de U | 1 |
| `Page-SVD` | Page | regresión de rango k (Agarwal et al.) | 1 |
| `Hankel-Reg` | Hankel | regresión de rango k | 1 |
| `SSA` | Hankel | recurrencia lineal (R-forecasting) | 1 |
| `mSSA-Page` / `mSSA-Hankel` | Page / Hankel | regresión compartida | panel |

![Hankel vs Page](img/embedding_hankel_vs_page.gif)

*La ventana azul avanza de a 1 y genera 85 columnas solapadas (Hankel);
los bloques naranjos generan solo 8 columnas (Page). Con la misma serie,
Hankel entrega ~10 veces más columnas para estimar.*

## 3. El banco curado: una serie por propiedad

Criterio de selección: cada serie debe responder una pregunta distinta
sobre el método. Si solo se evalúa en series "bonitas" (CO₂, sinusoides),
SSA siempre se ve bien; los controles negativos son tan importantes como
los casos ideales.

![Galería del banco](img/catalog_gallery.png)

| Serie | Propiedad que estresa | Hipótesis a priori |
|---|---|---|
| `sunspots` | Ciclo cuasi-periódico (~11 años), amplitud variable. **Es la serie del proof of concept de 2021** | SSA competitivo: es su terreno clásico |
| `co2` | Tendencia + estacionalidad estable | SSA separa todo limpio; debería ganar o empatar |
| `airpassengers` | Estacionalidad multiplicativa | Necesita log; sin él, SSA pierde |
| `nottem` | Periodicidad casi pura, sin tendencia | Todos los métodos estacionales cerca |
| `usaccdeaths` | Solo 72 puntos (6 ciclos) | SSA sufre: pocos ciclos para estimar el subespacio |
| `a10` | Demanda farmacéutica, tendencia y estacionalidad creciente | Caso de demanda real, multiplicativo |
| `auscafe` | Demanda retail agregada, tendencia que cambia de pendiente | Los cambios de régimen perjudican a métodos de estructura global |
| `gasoline` | **Periodo no entero** (52,18 semanas) | La naive estacional y ETS no lo representan; SSA sí puede |
| `taylor` | Demanda eléctrica media hora, **doble estacionalidad** (48 y 336) | SSA puede capturar ambas con un solo `L`; MSTL es el rival fuerte |
| `vic_elec` | Demanda diaria con calendario y temperatura | Feriados y clima: ningún método univariado lo captura bien |
| `lynx` | Ciclo aperiódico no lineal (~9,6 años) | Los modelos lineales de estructura fija (ETS) sufren |
| `nile` | **Control negativo**: sin estacionalidad, cambio de nivel | SSA no debería aportar nada |
| `dax` | **Control negativo**: paseo aleatorio | Nadie debería ganarle a la naive de forma consistente |

Fuente de todas: [Rdatasets](https://github.com/vincentarelbundock/Rdatasets)
(espejo en GitHub de los paquetes `datasets`, `forecast`, `fpp2`,
`tsibbledata` y `timeSeriesDataSets` de R).

### Cómo se ve SSA por dentro en el caso ideal

![Reconstrucción de CO2](img/co2_reconstruction.gif)

*Con k = 1 la reconstrucción es la tendencia; k = 2-3 agrega el ciclo
anual (un par seno/coseno); k = 4-6 el armónico semestral. Pasado k ≈ 10
las componentes nuevas ya son ruido.*

![Scree y w-correlación](img/co2_scree_wcorr.png)

*Izquierda: los pares de valores singulares casi iguales (2-3, 5-6) son
oscilaciones. Derecha: los bloques oscuros de la w-correlación indican
qué componentes agrupar; cerca de la diagonal y a partir de la 12, todo
se mezcla (ruido).*

## 4. M4: comparación contra el estado del arte publicado

- **Hourly (414 series, completas)**: 700 a 960 observaciones, `m = 24`,
  horizonte 48. Es la frecuencia más favorable para SSA: series largas y
  muy estacionales.
- **Weekly (359, completas)**: `m = 1` oficial (el año no tiene un número
  entero de semanas). Prueba si SSA encuentra estructura donde los
  métodos estacionales clásicos no pueden.
- **Monthly (muestra estratificada de 599 de 48.000)**: semilla fija
  2026, proporcional por dominio (Macro, Micro, Finance, Industry,
  Demographic). Es la frecuencia más parecida a la planificación
  mensual de demanda.

Métricas oficiales: sMAPE, MASE y **OWA** (promedio de ambos relativo a
Naive2). Datos del [repositorio oficial de M4](https://github.com/Mcompetitions/M4-methods).
Se excluyen Daily (mayormente paseos aleatorios), Quarterly y Yearly
(series de 13 a 40 puntos: insuficientes para una matriz de trayectoria).

## 5. El panel de retail: la prueba de mSSA

`tsibbledata::aus_retail` (Oficina de Estadísticas de Australia): ventas
mensuales por **estado × industria**, abril 1982 a diciembre 2018 (441
meses). Tras descartar series con faltantes quedan **133 series**. Es lo
más cercano, en datos públicos, a una matriz tienda × tiempo como la de
Empresas Taylor, y permite contestar el ítem P2 del roadmap: ¿una SVD
sobre todas las series juntas pronostica mejor que cada serie por
separado?

## 6. Lo que quedó fuera y por qué

| Candidata | Por qué no está |
|---|---|
| M5 (Walmart, ventas por tienda × SKU) | Es el benchmark ideal de retail, pero se distribuye por Kaggle (requiere cuenta); no es reproducible sin credenciales. Queda como siguiente paso (ver roadmap). |
| Archivo Monash / Zenodo | Muy completo, pero el host no fue accesible desde el entorno de trabajo. `datasets.py` acepta agregar fuentes nuevas con una línea. |
| Electricity / Traffic (UCI) | Usadas por Agarwal et al.; mismo problema de acceso. `taylor` y `vic_elec` cubren demanda eléctrica. |
| Series de la empresa (`Lol.xlsx`) | No están en el repo, por diseño. Para evaluarlas basta con cargar el array y pasarlo a `rolling_backtest` con los mismos métodos de `benchmarks/run_benchmark.py`. |

## Referencias

- Golyandina, N. & Korobeynikov, A. (2014). Basic Singular Spectrum Analysis and forecasting with R. *Computational Statistics & Data Analysis* 71. [arXiv:1206.6910](https://arxiv.org/abs/1206.6910)
- Golyandina, N. (2010). On the choice of parameters in Singular Spectrum Analysis and related subspace-based methods. [arXiv:1005.4374](https://arxiv.org/abs/1005.4374)
- Golyandina, N., Korobeynikov, A. & Zhigljavsky, A. (2018). *Singular Spectrum Analysis with R*. Springer.
- Agarwal, A., Alomar, A. & Shah, D. On Multivariate Singular Spectrum Analysis and its Variants. [arXiv:2006.13448](https://arxiv.org/abs/2006.13448) (versión en *Operations Research*, 2023).
- Hassani, H., Yeganegi, M. R., Khan, A. & Silva, E. S. (2020). The Effect of Data Transformation on Singular Spectrum Analysis for Forecasting. *Signals*. [PDF](https://ualresearchonline.arts.ac.uk/id/eprint/15648/1/Hassani%20et%20al.%20%282020%29.pdf)
- Ghodsi, M., Hassani, H., Rahmani, D. & Silva, E. S. Vector and Recurrent Singular Spectrum Analysis: Which is Better at Forecasting? [PDF](https://ualresearchonline.arts.ac.uk/id/eprint/12152/1/Download%20File.pdf)
- Knapik, T., Ratiarison, A. & Razafindralambo, H. (2024). An experimental evaluation of choices of SSA forecasting parameters. [arXiv:2403.16507](https://arxiv.org/abs/2403.16507)
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting* 36(1). Datos: [Mcompetitions/M4-methods](https://github.com/Mcompetitions/M4-methods)
- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *IJF* 22(4).
- Arel-Bundock, V. Rdatasets. [github.com/vincentarelbundock/Rdatasets](https://github.com/vincentarelbundock/Rdatasets)
