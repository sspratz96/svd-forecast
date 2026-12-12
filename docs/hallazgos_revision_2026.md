# Hallazgos de la revisión (noviembre 2026)

Registro de los problemas encontrados al retomar el código de 2021, con
su ubicación en los notebooks legacy y cómo se resolvieron en el paquete.

## Errores corregidos

### 1. Off-by-one en la evaluación del pronóstico
**Dónde**: `20210708 - Modelo.ipynb` y los notebooks
`20210708 - SVD variando cantidad de ultimas filas...`.
**Qué**: se entrenaba con `fila[0:largo_train]`, la predicción
correspondía al índice `largo_train`, pero se comparaba contra
`fila[largo_train + steps_ahead]` (índice `largo_train + 1`). Es decir,
pronóstico de *t* comparado con observación de *t+1*. Cualquier métrica
calculada así está contaminada.
**Fix**: `segment_svd_forecast` + `rolling_backtest` alinean pronóstico
y observación por construcción.

### 2. Pronóstico de componentes de ruido
**Dónde**: `20210708 - SVD variando cantidad de ultimas filas, data
normalizada.ipynb`.
**Qué**: el loop `for fila in comp_mean` pronosticaba *todas* las
componentes de `U`, incluidas las de ruido que la truncación buscaba
eliminar, y reconstruía con `s` y `Vh` completos.
**Fix**: `segment_svd_forecast` pronostica solo las `k` primeras.

### 3. Comparación de vectores U sin corregir signo
**Dónde**: `20210707 - Variacion vectores U.ipynb`.
**Qué**: el análisis de estabilidad comparaba vectores singulares entre
descomposiciones sin considerar que el signo de cada vector es
arbitrario; un flip de signo aparecía como "variación de 200%".
**Fix**: `component_stability` alinea signos (producto punto) antes de
medir la variación.

## Limitaciones metodológicas (no bugs)

### 4. Embedding no solapado
El `split_sequence` original genera `N // w` filas (24 con los datos
usados), dejando ~22 puntos para ajustar un SARIMA por componente:
demasiado poco. Además pierde la estructura de Hankel del SSA estándar.
**Mitigación**: se agregó `hankel_embed` + `ssa_forecast` (SSA formal),
que usa `N − L + 1` columnas. El método original se conserva corregido
para comparación.

**Actualización (diciembre 2026)**: este embedding no solapado es la
*matriz de Page*, que Agarwal, Alomar & Shah (MIT) usan deliberadamente
en su mSSA. El problema de 2021 no era el embedding en sí, sino usarlo
con una sola serie y con SARIMA por componente. Se agregaron
`page_forecast` (regresión de rango k) y `mssa_forecast` (varias series
apiladas). Ver `investigacion_series.md` §2 y la ablación en
`benchmark.md`.

### 5. Denoising DWT = pasa-bajos duro
Silenciar todos los coeficientes de detalle no es denoising sino filtrado
pasa-bajos. **Mitigación**: `dwt_denoise` usa umbral universal
(VisuShrink) por defecto; el comportamiento original queda como
`mode='lowpass'`.

### 6. Órdenes SARIMA fijos y sin justificar
Se usaba `(0,2,1)` en un notebook y `(1,0,1)` en otro, sin selección por
AIC/BIC. `d=2` es particularmente agresivo. Queda como parámetro
explícito y documentado en `segment_svd_forecast`.

### 7. Sin baseline ni backtesting
Ningún notebook comparaba contra naive estacional ni hacía validación
rolling-origin, por lo que nunca se respondió si el método aporta valor.
**Fix**: módulo `evaluation.py` completo; el demo reporta MASE contra
baselines.

## Observaciones menores

- La truncación SVD estaba copiada y pegada en ~10 celdas con loops en
  Python puro; ahora es `truncated_svd` vectorizado (una línea de
  álgebra: `(u[:, :k] * s[:k]) @ vh[:k]`).
- Rutas hardcodeadas a disco local (`D:/Respaldo/...`); el paquete no
  asume rutas.
- El dataset del proof of concept parece ser el clásico de manchas
  solares (etiqueta 'Sunspots' en `20210705 DWT.ipynb`; `w=121` calza con
  el ciclo solar de ~132 meses en datos mensuales). La validación con la
  serie de demanda real quedó pendiente (ver roadmap).
- `20210707 - SVD F - vectores normalizados.ipynb` y
  `20210708 - SVD variando tamano de ventanas.ipynb` están vacíos
  (555 bytes, sin celdas con contenido).
