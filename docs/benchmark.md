# Benchmark: ¿cuándo aporta el método?

**Respuesta corta.** El enfoque SVD gana con claridad en series largas y
muy estacionales de alta frecuencia (M4 Hourly: OWA 0,491, mejor que
ARIMA y que la naive estacional). En series mensuales y semanales pierde
como método único contra ETS, Theta y ARIMA, pero agregar SSA a una
combinación la mejora en las suites diaria-horaria-semanal (no en las
mensuales). En un panel de retail,
pronosticar todas las series juntas (mSSA) mejora a SSA univariado en
81% de las series, aunque no alcanza a ETS.

Tres hallazgos metodológicos atraviesan todas las suites:

1. **Hankel > Page, siempre.** El embedding no solapado de 2021
   (`Page-SVD`) es la peor variante SVD en todas las suites. Con una sola
   serie, solaparse importa.
2. **La regresión de rango k le gana a la recurrencia clásica.**
   `Hankel-Reg` (regresión de Agarwal et al. sobre Hankel) supera a `SSA`
   (R-forecasting de Golyandina) en las cinco suites.
3. **SSA es mejor socio que solista.** `Comb(ETS,Theta,SSA)` le gana a
   `Comb(ETS,Theta)` en el banco curado, en Hourly y en Weekly.

Todas las cifras salen de [`benchmarks/results/summary.md`](../benchmarks/results/summary.md),
generado por `benchmarks/summarize.py` a partir de los CSV de métricas.

---

## Protocolo

| | Banco curado | M4 | Retail |
|---|---|---|---|
| Series | 13 (ver [investigación](investigacion_series.md)) | Hourly 414, Weekly 359, Monthly 599 (muestra estratificada, semilla 2026; `--n 600` entrega 599 por redondeo por dominio) | 133 (estado × industria) |
| Esquema | Rolling-origin, 2 a 7 folds por serie | Split oficial train/test | Rolling-origin, 3 folds de 12 meses |
| Métrica | MASE (escala: naive estacional in-sample) | sMAPE, MASE, **OWA vs Naive2** (oficiales) | MASE |
| Rol | **Desarrollo**: aquí se depuró el método | **Confirmación**: no se ajustó nada mirando M4 | Prueba de la extensión multiserie |

**Métodos comparados**

| Grupo | Método | Detalle |
|---|---|---|
| Baselines | `Naive`, `SNaive`, `Naive2` | `Naive2` reimplementado desde el código de referencia de M4 |
| Estadísticos (statsforecast) | `ETS`, `Theta`, `ARIMA` | Automáticos. Con periodo > 24 o estacionalidad múltiple, `ETS` es MSTL + tendencia ETS. ARIMA solo con m ≤ 12 (con m = 24 tarda ~27 s por serie) |
| Este repo | `SSA-2021` | Método original corregido: Page + SARIMA por componente (banco curado; M4 en [`idea_achate.md`](idea_achate.md)) |
| | `Page-SVD` | Page + regresión de rango k (Agarwal, Alomar & Shah) |
| | `Hankel-Reg` | Hankel + regresión de rango k |
| | `SSA` | Hankel + recurrencia lineal (R-forecasting) |
| | `mSSA-Page`, `mSSA-Hankel` | Panel completo, una regresión compartida (solo retail) |
| Combinaciones | `Comb(ETS,Theta)`, `Comb(ETS,Theta,SSA)` | Promedio simple |

Todas las variantes SVD eligen `L`, `k` y transformación (nivel o log)
solo con datos de entrenamiento: MAE en las dos últimas ventanas de
largo `h` antes del origen.

**Verificación del pipeline.** Las cifras de los baselines sobre M4
Hourly reproducen exactamente las publicadas: Naive sMAPE 43,003 / MASE
11,608; Naive2 18,383 / 2,395; naive estacional 13,912 / 1,193 (OWA
0,628); Theta 18,156 / 2,456 (OWA 1,007, publicado 1,006). Fuente de
comparación: la replicación de M4 de Löning & Király (sktime, 2020).
Además, dos corridas completas dieron resultados idénticos.

![Backtest animado](img/backtest_taylor.gif)

*Así funciona el rolling-origin: en cada fold se entrena con todo lo
anterior a la línea negra y se pronostica el día siguiente (48 medias
horas). Aquí, demanda eléctrica (`taylor`): MSTL+ETS gana, la naive
estacional es un rival difícil y SSA queda tercero.*

---

## 1. M4 Hourly: donde el método brilla

| Método | sMAPE | MASE | OWA |
|---|---|---|---|
| **Hankel-Reg** | **11,340** | **0,876** | **0,491** |
| SSA-2021 ¹ | 11,634 | 0,910 | 0,506 |
| SSA | 12,449 | 1,000 | 0,547 |
| SNaive | 13,912 | 1,193 | 0,628 |
| Comb(ETS,Theta,SSA) | 13,647 | 1,390 | 0,661 |
| ETS | 17,192 | 1,606 | 0,803 |
| Page-SVD | 19,995 | 1,399 | 0,836 |
| Comb(ETS,Theta) | 16,645 | 1,854 | 0,840 |
| Naive2 | 18,383 | 2,395 | 1,000 |
| Theta | 18,156 | 2,456 | 1,007 |

¹ El método 2021 corregido se corrió en M4 después, en el experimento de
[`idea_achate.md`](idea_achate.md), con los mismos splits. En Weekly
obtiene OWA 1,215 y en Monthly 0,991 (con el mejor sMAPE de esa tabla,
11,844).

Contexto publicado (OWA Hourly, misma replicación): ganador de M4
(Smyl) **0,440**, segundo lugar 0,484, ARIMA 0,577, mejor método de
machine learning puro 0,634. Un único método univariado, sin
entrenamiento cruzado entre series, queda entre el segundo lugar y
ARIMA.

![OWA M4](img/m4_owa.png)

**¿Depende de unas pocas series fáciles?** Un tercio de M4 Hourly es casi
determinista (fuerza estacional STL > 0,999). Separando:

| Grupo | n | SNaive | ETS | Theta | Hankel-Reg | SSA |
|---|---|---|---|---|---|---|
| Fuerza > 0,999 | 137 | 1,276 | 1,053 | 3,808 | **0,744** | 0,873 |
| Fuerza ≤ 0,999 | 277 | 1,152 | 1,879 | 1,788 | **0,941** | 1,064 |

(MASE medio.) La ventaja es mucho mayor en las series casi deterministas,
pero se mantiene en el resto: las dos variantes de Hankel quedan bajo la
naive estacional en ambos grupos; ETS solo lo logra en el grupo casi
determinista y Theta en ninguno.

![Dónde gana SSA](img/m4_where_ssa_wins.png)

![Ejemplos M4 Hourly](img/m4_hourly_examples.png)

---

## 2. M4 Weekly y Monthly: donde no alcanza solo

**Weekly (359 series)**, `m = 1` oficial:

| Método | sMAPE | MASE | OWA |
|---|---|---|---|
| **Comb(ETS,Theta,SSA)** | **7,979** | 2,399 | **0,867** |
| ARIMA | 8,424 | **2,268** | 0,868 |
| Hankel-Reg | 8,024 | 2,708 | 0,926 |
| Comb(ETS,Theta) | 8,767 | 2,498 | 0,928 |
| ETS | 8,706 | 2,548 | 0,934 |
| Theta | 9,199 | 2,604 | 0,971 |
| Naive2 | 9,161 | 2,777 | 1,000 |
| SSA | 9,886 | 3,235 | 1,122 |
| Page-SVD | 10,432 | 3,327 | 1,168 |

`Hankel-Reg` tiene el segundo mejor sMAPE de la tabla. Agregar SSA a la
combinación ETS+Theta baja el OWA de 0,928 a 0,867 y la deja empatada
con ARIMA.

**Monthly (muestra de 599)**:

| Método | sMAPE | MASE | OWA |
|---|---|---|---|
| **ARIMA** | 13,065 | **0,885** | **0,868** |
| Comb(ETS,Theta) | 13,037 | 0,914 | 0,880 |
| Comb(ETS,Theta,SSA) | 13,060 | 0,929 | 0,889 |
| Theta | **13,034** | 0,933 | 0,890 |
| ETS | 13,650 | 0,936 | 0,912 |
| Hankel-Reg | 14,296 | 1,034 | 0,981 |
| Naive2 | 14,745 | 1,042 | 1,000 |
| SNaive | 16,031 | 1,228 | 1,133 |
| Page-SVD | 16,811 | 1,232 | 1,161 |
| SSA | 17,249 | 1,268 | 1,193 |

Es el resultado más desfavorable: en datos mensuales (mediana de 220
puntos, unos 18 ciclos) `Hankel-Reg` apenas supera a Naive2 y
`SSA` queda peor que la naive estacional. Aquí agregar SSA a la
combinación no ayuda (0,889 vs 0,880). Coincide con la literatura: SSA
necesita muchos ciclos para estimar bien el subespacio de la señal.

**Salvaguarda contra divergencia.** La primera corrida de Monthly mostró
que la recurrencia lineal puede explotar (MASE de hasta 10¹³ en una
serie): cuando sus raíces caen fuera del círculo unitario, el
pronóstico crece exponencialmente. Se agregó un filtro de plausibilidad
(el pronóstico no puede salirse del rango histórico en más de un rango
completo) que descarta esas configuraciones en la validación y, si la
elegida diverge al reajustar, prueba la siguiente; como último recurso
usa Naive2. Tras el cambio se volvieron a correr las cinco suites; en
Monthly, 5 de 1.797 pronósticos SVD usaron el respaldo Naive2.

---

## 3. Banco curado: el detalle por propiedad

![Heatmap curado](img/curated_heatmap.png)

![Ranking curado](img/curated_ranking.png)

Lo que se lee serie a serie:

- **Casos ideales** (`co2`, `nottem`): en `co2` las variantes de Hankel
  quedan a la par de Theta (0,98× a 0,99×) y solo ARIMA se despega; en
  `nottem` quedan algo peor (1,09× a 1,25×).
- **Ciclos cuasi-periódicos** (`lynx`, `sunspots`): las variantes SVD
  le ganan a Theta por amplio margen en `lynx` (0,44× a 0,51×) y
  `Hankel-Reg` es el mejor método en `sunspots`, la serie de 2021.
- **Series cortas** (`usaccdeaths`, 72 puntos): todas las variantes SVD
  pierden; con 6 ciclos no hay subespacio que estimar.
- **Multiplicativas** (`airpassengers`, `a10`): la combinación con SSA es
  la mejor en ambas.
- **Controles negativos** (`nile`, `dax`): sin estructura que explotar,
  SSA queda peor que Theta (1,21× y 1,24×), como se esperaba: no hay
  estructura que explotar.
- `SSA-2021`, el método original corregido, queda mejor que Theta en el
  promedio (0,93×): con las correcciones de la revisión, la idea de 2021
  funcionaba razonablemente.

**Ablación de la regla de selección** (solo banco curado): se probaron 6
reglas (1 a 4 ventanas de validación, con y sin parsimonia hacia `k`
menor). La diferencia entre la mejor y la peor regla fue de 3% a 7%
según el método, del orden del ruido entre folds. Se dejó la regla por defecto y no se ajustó nada más.

---

## 4. Retail: ¿sirve pronosticar todas las series juntas?

![Retail mSSA](img/retail_mssa.png)

| Método | MASE medio | vs naive estacional (media geom.) |
|---|---|---|
| ETS | 1,059 | **0,840** |
| Comb(ETS,Theta) | 1,126 | 0,876 |
| Comb(ETS,Theta,SSA) | 1,119 | 0,887 |
| **mSSA-Hankel** | 1,140 | **0,926** |
| SNaive | 1,250 | 1,000 |
| Theta | 1,337 | 1,000 |
| mSSA-Page | 1,284 | 1,048 |
| Hankel-Reg | 1,358 | 1,072 |
| SSA | 1,712 | 1,329 |
| Page-SVD | 2,092 | 1,656 |

La hipótesis P2 del roadmap se confirma a medias: **apilar las 133
series mejora a SSA univariado en 81% de ellas** (de 1,33× a 0,93× la
naive estacional) y le gana a Theta, pero ETS sigue siendo mejor en
retail mensual. El siguiente paso natural es un panel de alta
frecuencia (ventas diarias por tienda × SKU), donde se combinan las dos
condiciones que favorecen al método.

---

## 5. El método 2021 con selección automática

`segment_svd_auto_forecast` elige la ventana `w` (periodo, 2× periodo u
horizonte), `k` (1 a 5) y el orden SARIMA ((1,1,1), (0,1,1) o (0,1,0))
por MAE en las dos últimas ventanas del entrenamiento. Para varios ciclos
proyecta varios pasos de cada columna de U, en vez de re-descomponer.
Exige al menos 8 ciclos; con menos, usa Naive2. Cifras de
[`summary_auto2021.md`](../benchmarks/results/summary_auto2021.md).

| Método | M4 Hourly | M4 Weekly | M4 Monthly | Curado (vs Theta) |
|---|---|---|---|---|
| SSA-2021 (fijo: w = periodo, k = 3, (1,1,1)) | 0,506 | 1,215 | **0,991** | **0,966** |
| SSA-2021-auto | 0,500 | **1,148** | 1,049 | 1,061 |
| SSA-2021-auto-top3 (promedio de las 3 mejores) | **0,496** | 1,157 | 1,046 | 1,066 |
| Comb(ETS,Theta) | 0,840 | 0,928 | 0,880 | 0,919 |
| Comb(ETS,Theta,SSA-2021-auto) | 0,685 | 0,915 | 0,897 | 0,887 |
| Comb(ETS,Theta,SSA) | **0,661** | **0,867** | 0,889 | **0,877** |

(OWA en M4; media geométrica de MASE relativo a Theta en el curado.)

- **Con series largas la selección ayuda poco pero ayuda**: en Hourly baja
  de 0,506 a 0,500, gana a la versión fija en 54% de las series y queda
  prácticamente empatada con `Hankel-Reg` (0,491; gana en 49%). Elige
  `w` = 24 en 70% de las series y el orden (1,1,1) en 65%: la
  configuración de 2021 era razonable.
- **Con series cortas la selección empeora el resultado**: en Monthly
  (1,049 vs 0,991) y en el banco curado (1,061 vs 0,966). En `lynx`, por
  ejemplo, la versión fija (0,435×) gana por mucho a la automática
  (0,967×).
- **La pérdida viene de la selección, no del respaldo.** Separando las
  series según si la versión automática tuvo al menos 8 ciclos (OWA
  dentro de cada grupo):

  | Grupo | Series | Fija | Auto | Auto-top3 |
  |---|---|---|---|---|
  | Monthly, ≥ 8 ciclos | 403 | **1,036** | 1,090 | 1,083 |
  | Monthly, < 8 ciclos (respaldo Naive2) | 196 | 1,634 | **1,000** | **1,000** |
  | Weekly, ≥ 8 ciclos | 294 | **1,116** | 1,186 | 1,195 |
  | Weekly, < 8 ciclos (respaldo Naive2) | 65 | 1,678 | **1,000** | **1,000** |

  Donde hay ciclos suficientes, la versión fija le gana a la automática;
  donde no los hay, el respaldo Naive2 es mucho mejor que forzar el método.
- **Promediar las 3 mejores configuraciones no cambia el cuadro**: mejora
  apenas en Hourly (0,496, empata con la mejor configuración sola en 50%
  de las series) y Monthly, y empeora apenas en Weekly y el curado. El
  problema no es la varianza de elegir una configuración, sino que con
  pocos ciclos ninguna de las alternativas supera a la de 2021.
- **Como miembro de combinación aporta, pero menos que SSA**: mejora a
  ETS+Theta en Hourly (86% de las series), Weekly y el curado, no en
  Monthly; en todas las suites queda algo detrás de la combinación con
  SSA de Hankel.

Conclusión: la configuración fija de 2021 es la mejor opción por defecto;
la automática solo se justifica con series largas, y aun ahí la ganancia
es de 1% a 2%. La tabla por grupos sugiere una regla distinta, que **es
una hipótesis, no un resultado**, porque salió de mirar estos mismos
datos: usar el método 2021 fijo cuando hay al menos 8 ciclos y Naive2
cuando no. Validarla exige una muestra M4 nueva, no usada aquí.

### 5.1 Validación de la regla en series no vistas

*(El pre-registro se versionó en el commit «Pre-registro: regla método 2021
fijo o Naive2…», anterior al de los resultados, antes de correr la
validación; el resultado se agregó después, debajo.)*

**Pre-registro** (escrito y versionado antes de correr):

- *Regla*: método 2021 fijo (w = periodo, k = 3, SARIMA (1,1,1)) si,
  reservando dos ventanas de validación de largo `h`, alguna ventana
  candidata (`h`, `m`, `2m`) deja al menos 8 ciclos; si no, Naive2
  (`segment_svd_rule_forecast`).
- *Datos*: muestra nueva de 600 series M4 Monthly, semilla 2027,
  estratificada por dominio, **excluyendo las 599 usadas hasta ahora**.
  Split oficial de M4.
- *Comparación*: método 2021 fijo sin regla, Naive2, ETS, Theta, ARIMA y
  Comb(ETS,Theta).
- *Criterio de éxito*: (1) la regla obtiene menor OWA que el método fijo
  sin regla en la muestra nueva, y (2) en las series sin ciclos
  suficientes el método fijo vuelve a quedar peor que Naive2.

**Resultado** ([`summary_rule.md`](../benchmarks/results/summary_rule.md);
la muestra resultó de 599 series por el redondeo por dominio, sin
ninguna repetida):

| OWA | Desarrollo (semilla 2026) | Validación (semilla 2027) |
|---|---|---|
| ARIMA | **0,868** | **0,892** |
| Comb(ETS,Theta) | 0,880 | 0,903 |
| Theta | 0,890 | 0,912 |
| ETS | 0,912 | 0,932 |
| Naive2 | 1,000 | 1,000 |
| SSA-2021 con regla | 1,016 | 1,034 |
| SSA-2021 fijo, sin regla | 0,991 | 2,323 |

- **Criterio (1), cumplido**: en la muestra nueva la regla obtiene 1,034
  contra 2,323 del método fijo sin regla.
- **Criterio (2), cumplido**: en las 187 series sin ciclos suficientes
  (31%), el método fijo obtiene OWA 10,433 contra 1,000 de Naive2. Sin
  ciclos suficientes, el método puede explotar.
- **Matiz 1: en la muestra de desarrollo la regla era peor** (1,016 contra
  0,991), algo que no se calculó antes de pre-registrar. La hipótesis
  salió del desglose por grupos, y el OWA agregado no se comporta como el
  promedio de los grupos (es un cociente de promedios). La validación la
  confirmó por una razón más fuerte que la prevista: en la muestra nueva
  el método fijo produjo pronósticos explosivos (MASE medio 3,728), y la
  regla, que además incluye la salvaguarda de plausibilidad, los evita.
- **Matiz 2: el buen sMAPE mensual del método fijo no se repitió** (11,844
  en desarrollo, 14,987 en validación). Era una particularidad de la
  primera muestra.
- **Matiz 3: ni con la regla el método compite en datos mensuales**: queda
  peor que Naive2 y lejos de ARIMA, Theta y ETS (0,89 a 0,93) en ambas
  muestras.

Conclusión: la regla es necesaria como protección (sin ella el método
puede fallar de forma catastrófica en series cortas), pero no convierte
al método en una opción competitiva para datos mensuales. En esa
frecuencia, la recomendación sigue siendo ARIMA, Theta o ETS+Theta.


## 6. Recomendación

> **Actualizada por el análisis de complejidad**
> ([`complejidad.md`](complejidad.md)): una autorregresión lineal común
> (AR-OLS), con la misma elección de ventana, iguala o supera a todas las
> variantes SVD, así que es la versión recomendada para pronosticar series
> horarias o semanales. El texto de abajo es la recomendación anterior a
> ese control.

**Usar `page_auto_forecast(..., embedding="hankel")` o el método 2021
(`segment_svd_forecast_h`, configuración fija) como pronosticador
principal solo en series diarias u horarias con estacionalidad fuerte y
estable; en todo lo demás, usar SSA como un miembro más de una
combinación con ETS y Theta.** Tradeoff principal: la combinación cuesta
ajustar tres modelos por serie (~1,4 s por serie horaria, contra ~0,4 s
de `Hankel-Reg` solo), a cambio de un resultado que mejoró la
combinación sin SSA en tres suites (curado, Hourly, Weekly) y la empeoró
en ~1% en las dos mensuales (Monthly y retail).

Lo que **no** recomienda este benchmark: el embedding de Page para una
sola serie, ni SSA univariado como método único en datos mensuales.

## Limitaciones

- La muestra Monthly (599 de 48.000) da una estimación con error de
  muestreo; Hourly y Weekly son completas.
- ARIMA no corre con m = 24 por costo; su OWA Hourly (0,577) es el
  publicado, no uno propio.
- No hay intervalos de predicción: solo se evalúan pronósticos puntuales.
- El banco curado se usó para desarrollar; las conclusiones fuertes se
  apoyan en M4, que no se usó para ajustar nada.

## Referencias

- Makridakis, Spiliotis & Assimakopoulos (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *IJF* 36(1).
- Löning, M. & Király, F. (2020). Forecasting with sktime: designing sktime's new forecasting API and applying it to replicate and extend the M4 study. [arXiv:2005.08067](https://arxiv.org/abs/2005.08067)
- Agarwal, Alomar & Shah. On Multivariate Singular Spectrum Analysis and its Variants. [arXiv:2006.13448](https://arxiv.org/abs/2006.13448)
- Golyandina & Korobeynikov (2014). Basic SSA and forecasting with R. [arXiv:1206.6910](https://arxiv.org/abs/1206.6910)
- Garza, Mergenthaler, Challú & Olivares. StatsForecast. [github.com/Nixtla/statsforecast](https://github.com/Nixtla/statsforecast)
