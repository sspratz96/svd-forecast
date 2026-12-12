# Metodología

## Idea central

Separar una serie de tiempo en **estructura** (tendencia + periodicidades)
y **ruido** usando la descomposición en valores singulares (SVD) de una
matriz construida desde la serie, y pronosticar solo la estructura.

El enfoque desarrollado en 2021 es, en esencia, una variante de
**Singular Spectrum Analysis (SSA)**. La diferencia clave está en cómo se
construye la matriz (el *embedding*).

## 1. Embedding

**Variante 2021 (`segment_embed`)**: la serie se corta en ventanas
consecutivas **no solapadas** de largo `w`, ancladas al final. Una serie
de largo `N` produce una matriz de `N // w` filas. Es simple y cada fila
es un "ciclo" si `w` coincide con el periodo, pero:

- entrega pocas filas (p. ej. 24 filas con `N≈2900` y `w=121`), lo que
  deja muy pocos puntos para modelar cada componente;
- no tiene la estructura de Hankel, por lo que la reconstrucción de rango
  bajo no corresponde a una serie "limpia" bien definida.

**Variante SSA (`hankel_embed`)**: ventanas solapadas de paso 1. Una
serie de largo `N` con ventana `L` produce una matriz `L × (N-L+1)` de
Hankel. La reconstrucción se hace promediando antidiagonales
(`hankelize`). Es el estándar de la literatura y resuelve ambos
problemas anteriores.

## 2. Selección de ventana y rango

Dos diagnósticos (ambos del trabajo original, formalizados):

- **Perfil de participación** (`singular_share_profile`): participación
  `s_i / Σs` de los primeros valores singulares en función de `w`.
  Ventanas que maximizan la participación de las primeras componentes
  capturan la periodicidad dominante.
- **Power profile** (`power_profile`): `π(w) = ‖X − X_k‖²_F / w`.
  Mínimos locales indican ventanas donde el rango `k` explica bien la
  estructura.

El rango `k` se elige mirando el codo de los valores singulares y la
estabilidad de los vectores `U` (`component_stability`, que corrige los
cambios de signo propios de la SVD antes de comparar).

## 3. Denoising DWT (opcional)

Sobre el residuo (o la serie completa) se aplica transformada wavelet
discreta. El trabajo original silenciaba todos los coeficientes de
detalle (filtro pasa-bajos duro, disponible como `mode='lowpass'`);
la versión consolidada usa por defecto **umbral universal con
soft-thresholding** (VisuShrink), que atenúa ruido conservando detalles
significativos.

## 4. Pronóstico

**Método 2021 corregido (`segment_svd_forecast`)**: se pronostica cada
una de las `k` primeras columnas de `U` (series de carga) con SARIMAX y
se reconstruye la siguiente fila completa: `pred @ diag(s_k) @ Vh_k`
entrega los próximos `w` puntos de una vez. Limitación estructural:
cada componente tiene solo `N // w` observaciones.

**SSA recurrente (`ssa_forecast`)**: con el embedding de Hankel, los `k`
vectores propios líderes inducen una **recurrencia lineal de orden
`L−1`** (R-forecasting, Golyandina & Zhigljavsky). La serie reconstruida
de rango `k` se extiende aplicando la recurrencia `h` veces. No requiere
ajustar ningún modelo adicional y usa `N−L+1` columnas de información.

**Selección automática (`ssa_auto_forecast`)**: prueba ventanas `L`
múltiplos del periodo cerca de N/4, N/3 y N/2 (recomendaciones de
Golyandina), rangos `k` de 1 a 80 y la transformación (nivel o log).
Elige la combinación con menor MAE en las dos últimas ventanas de largo
`h` del *entrenamiento* (nunca mira el test) y reajusta con la serie
completa. Una sola SVD por ventana sirve para todos los `k`: la
reconstrucción de cada componente elemental se calcula como la
convolución `u_i * v_i` (las sumas por antidiagonal de un producto
externo), sin materializar la matriz `L × K`.

**Regresión de Page (`page_forecast`)** — Agarwal, Alomar & Shah:
embedding de Page (`L × N/L`, el de 2021), des-ruido por umbral de
valores singulares a rango `k` y regresión lineal de la última fila
sobre las `L−1` anteriores: `β = U_k S_k⁻¹ V_kᵀ y`. El pronóstico es
`x_{t} = βᵀ (x_{t−L+1}, …, x_{t−1})`, aplicado recursivamente. Con
`embedding='hankel'` se obtiene la misma regresión sobre Hankel.

**mSSA (`mssa_forecast`)**: se normaliza cada serie, se embeben todas con
la misma `L`, se apilan las matrices por columnas y se estima **una sola
β** para todas. La SVD ve todas las series a la vez: los factores
comunes (estacionalidad compartida, ciclo económico) se estiman con
mucha más información que en cualquier serie individual.

## 5. Evaluación

Ningún resultado se reporta sin:

1. **Backtesting rolling-origin** (`rolling_backtest`): múltiples cortes
   de entrenamiento/prueba avanzando el origen, nunca un único split.
2. **Baseline**: naive y naive estacional (`seasonal_naive`).
3. **MASE** (`mase`): error absoluto escalado por la naive estacional
   in-sample. El método "aporta" solo si su MASE es menor que el de la
   naive estacional en los mismos folds.
4. **Baselines fuertes**, no solo naive: ETS, Theta y ARIMA automáticos
   (`statsforecast`) y la combinación ETS+Theta, que es difícil de
   batir según la evidencia de M4.
5. En M4, las **métricas oficiales**: `smape`, `mase` y `owa` relativo a
   `naive2` (reimplementado a partir del código de referencia de M4).

El protocolo completo y los resultados están en `benchmark.md`.
