# Notebooks legacy (2021)

Registro histórico de la exploración original. **No ejecutar como código
de producción**: contienen los errores documentados en
`docs/hallazgos_revision_2026.md` y rutas locales que ya no existen.
Todo lo útil está consolidado en `src/svdforecast/`.

## Mapa cronológico

| Fecha | Notebooks | Qué se exploró | Consolidado en |
|-------|-----------|----------------|----------------|
| 06-15 a 06-18 | `20210615`, `20210617`, `20210618*` | Señales sintéticas (1 y 2 sinusoides + tendencia + ruido); comportamiento de valores singulares vs ventana `w` y vs ruido `σ`; primer power profile | `decomposition.singular_share_profile`, `decomposition.power_profile` |
| 06-22 a 06-23 | `20210622`, `20210623 - division en 2/4/8` | Primeros datos reales; efecto de dividir la serie en segmentos | — (exploratorio) |
| 06-29 a 07-02 | `20210629 - Estructura de Error`, `20210701/02 - Residuo*` | Análisis del residuo `X − X_k` con segunda SVD; bandas de confianza sobre componentes | `decomposition.truncated_svd` (`SVDResult.residual`) |
| 07-05 a 07-06 | `20210705 DWT`, `20210706 - DWT v2/v3` | Wavelets: descomposición multinivel, silenciado de detalles, elección de nivel y wavelet (db1–db15) | `denoising.dwt_denoise` |
| 07-06 a 07-07 | `20210706/07 - SVD F*`, `Var. Vects.*`, `Variacion vectores U` | Estabilidad de los vectores U al quitar filas; normalización de vectores | `decomposition.component_stability` |
| 07-08 | `20210708 - Modelo`, `SVD variando...`, `SVD con menos valores de k...` | Modelo de pronóstico: SARIMAX sobre componentes de U + reconstrucción; sensibilidad a `k`, ventana, filas y normalización | `forecasting.segment_svd_forecast` (corregido) |

## Notebooks vacíos

`20210707 - SVD F - vectores normalizados.ipynb` y
`20210708 - SVD variando tamano de ventanas.ipynb` quedaron guardados
sin contenido (solo el esqueleto del notebook).
