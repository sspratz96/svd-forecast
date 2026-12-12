# Complejidad: ¿vale la pena?

**Respuesta corta.** Para pronosticar una serie, la SVD no se paga sola.
Una regresión lineal común sobre los últimos `L` valores (**AR-OLS**), con
la misma elección automática de ventana, rinde igual o mejor que todas
las variantes SVD y cuesta lo mismo o menos. La SVD sí vale para
**analizar** una serie (separar tendencia, ciclos y ruido), para
**pronosticar muchas series juntas** (mSSA), y tu **método 2021 fijo** es
la opción más barata entre las buenas cuando hay datos horarios.

Cifras de [`summary_complexity.md`](../benchmarks/results/summary_complexity.md).

---

## 1. ¿Es intuitivo como una regresión lineal?

Sí, literalmente. Tres de los métodos SVD pronostican con la misma forma:

```
x̂ₜ = β₁·xₜ₋₁ + β₂·xₜ₋₂ + … + β_{L−1}·xₜ₋₍L−1₎
```

Es una autorregresión lineal: cada valor futuro es un promedio ponderado
del pasado reciente. Lo único que cambia entre métodos es **cómo se
eligen los pesos β**:

| Método | Cómo obtiene los pesos β | Nombre estándar |
|---|---|---|
| AR-OLS | Mínimos cuadrados sobre los rezagos, sin restricción | Autorregresión AR(L−1) |
| Hankel-Reg | Mínimos cuadrados usando solo las `k` componentes principales de los rezagos | **Regresión sobre componentes principales** (PCR) |
| SSA | Derivados de los vectores singulares, sin ajustar a los datos de salida | Fórmula recurrente de Golyandina |
| SSA-2021 (tu método) | No es una sola regresión: SVD de la matriz de ciclos + un SARIMA por componente | Factores + modelos por factor |

![Coeficientes por rezago](img/complexity_coefficients.png)

*En la serie H4 de M4 se ve qué aprende cada uno. Hankel-Reg (arriba)
reparte pesos suaves: mucho al pasado inmediato y picos cerca de las 24 h
anteriores. AR-OLS (abajo), sin la restricción, pone pesos grandes y de
signo alternado en los primeros rezagos (+1,8 y −1,2). Es lo típico de una
regresión sin regularizar, y aun así pronostica igual de bien.*

La interpretación es la de una regresión: un peso alto en el rezago 24
significa "la misma hora de ayer importa". La SVD agrega una capa
(componentes) que ayuda a **explicar** la serie, pero que el pronóstico no
necesita.

## 2. Costo computacional

Segundos por serie (mediana) con 2 núcleos, en Python. ETS, Theta y
ARIMA usan `statsforecast`, que está compilado; los métodos SVD son NumPy
puro.

| Método | Hourly: OWA | Hourly: s/serie | Weekly: OWA | Weekly: s/serie | Monthly: OWA | Monthly: s/serie |
|---|---|---|---|---|---|---|
| SNaive | 0,628 | ~0 | — | — | 1,133 | ~0 |
| Theta | 1,007 | 0,067 | 0,971 | 0,147 | 0,890 | **0,013** |
| ETS | 0,803 | 0,737 | 0,934 | 0,045 | 0,912 | 0,122 |
| ARIMA | (no corrido ¹) | ~27 | 0,868 | 0,406 | **0,868** | 0,723 |
| **AR-OLS** | 0,493 | 0,417 | **0,746** | 0,466 | 0,941 | 0,018 |
| Hankel-Reg | **0,491** | 0,468 | 0,926 | 0,511 | 0,981 | 0,021 |
| SSA | 0,547 | 0,473 | 1,122 | 0,531 | 1,193 | 0,019 |
| SSA-2021 (fijo) | 0,506 | **0,115** | 1,215 | 0,073 | 0,991 | 0,088 |
| SSA-2021-auto | 0,500 | 0,688 | 1,148 | 0,484 | 1,049 | 0,651 |
| Comb(ETS,Theta,SSA) | 0,661 | 1,279 | 0,867 | 0,726 | 0,889 | 0,157 |

¹ Con m = 24, AutoARIMA tardó ~27 s en una serie de prueba; por eso no se
corrió en Hourly. Su OWA publicado ahí es 0,577.

![Costo vs precisión](img/complexity_cost_accuracy.png)

*La línea negra es la frontera de Pareto: los métodos para los que no
existe otro más barato y más preciso a la vez. En Hourly la frontera es
naive estacional → SSA-2021 → AR-OLS → Hankel-Reg. En Monthly, ningún
método SVD está en la frontera: Theta da casi lo mismo que ARIMA a ~1/55
del costo.*

**Cómo escala** (orden de magnitud, `N` = largo de la serie):

| Método | Costo dominante | Con N = 1.000 | Con N = 100.000 |
|---|---|---|---|
| AR-OLS / Hankel-Reg / SSA | SVD de una matriz `L × (N−L)` con `L ∝ N`: ~`N³` por cada ventana candidata | décimas de segundo | inviable sin limitar `L` (el código lo topa en 1.200) o usar SVD truncada |
| SSA-2021 | SVD de una matriz `(N/w) × w`: ~`N·w`, más `k` ajustes SARIMA sobre `N/w` puntos | ~0,1 s | barato: crece casi lineal |
| ETS / Theta | ~`N` por cada evaluación de la verosimilitud | rápido | rápido |
| ARIMA estacional | ~`N·m²` por evaluación (el estado crece con el periodo) | caro con m grande | caro |

Tu método 2021 es el que mejor escala de todos los métodos SVD: como no
solapa las ventanas, su matriz es pequeña.

## 3. Parsimonia: ¿aporta la SVD algo por sobre la regresión?

AR-OLS es exactamente Hankel-Reg sin truncar: misma ventana candidata,
misma elección entre nivel y log, misma validación y misma salvaguarda
contra pronósticos absurdos. Lo único que se quita es la restricción de
rango `k`. Se diseñó como control de parsimonia y se corrió una sola vez,
sin ajustes.

| Suite | AR-OLS | Hankel-Reg | AR-OLS gana en | Razón mediana por serie |
|---|---|---|---|---|
| M4 Hourly (OWA) | 0,493 | 0,491 | 54,1% | 0,991 |
| M4 Weekly (OWA) | **0,746** | 0,926 | 60,7% | 0,953 |
| M4 Monthly (OWA) | **0,941** | 0,981 | 49,1% | 1,000 |
| Banco curado (vs Theta) | **1,001** | 1,082 | — | — |

**La restricción de rango no mejora el pronóstico en ninguna suite.**
Empata en Hourly y pierde en el resto. Agrega un hiperparámetro (`k`) y
una SVD sin ganancia medible. En estos datos, la versión parsimoniosa del
método es la regresión lineal.

Dos matices sobre qué significa "parsimonia" aquí:

- **En número de coeficientes, AR-OLS no es parsimonioso**: usa `L−1` pesos
  (143 en una serie horaria típica), frente a 2 o 3 de Theta. Lo que
  ocurre es que con 700 a 960 observaciones y una validación que elige
  `L`, el sobreajuste no alcanza a dañar. En series cortas (Monthly), el
  modelo de pocos parámetros (Theta) gana.
- **El resultado de Weekly (0,746) es el mejor de todo el benchmark** y le
  gana a ARIMA en 59% de las series. Es una sola corrida: antes de
  adoptarlo conviene confirmarlo en una muestra o un dataset distintos,
  como se hizo con la regla del método 2021.

## 4. Veredicto por caso

| Situación | Recomendación | Por qué |
|---|---|---|
| Serie horaria o diaria, larga y muy estacional | **AR-OLS** (o tu **SSA-2021 fijo** si el costo importa) | OWA 0,49 a 0,51 contra 0,80 de ETS, a igual o menor costo. Frente a ARIMA (~27 s en la serie de prueba), AR-OLS es ~65 veces más barato y SSA-2021 ~230 veces. SSA-2021 cuesta una cuarta parte de AR-OLS y pierde solo 3%. |
| Serie semanal | **AR-OLS**, a confirmar | Mejor OWA del benchmark (0,746) a 0,47 s por serie. |
| Serie mensual | **Theta** (o ARIMA si el costo no importa) | Theta queda a 2,5% de ARIMA y cuesta ~1/55. Ningún método SVD está en la frontera. |
| Muchas series relacionadas (tiendas × SKU) | mSSA como complemento, ETS como base | mSSA mejora mucho a SSA univariado, pero no alcanza a ETS en retail mensual. |
| Explicar la serie (tendencia, ciclos, ruido) | **SSA / SVD** | Es el uso donde la SVD no tiene reemplazo: descomposición, w-correlación, reconstrucción (ver la animación de CO₂). |

## 5. Qué significa para el trabajo de 2021

La idea central de tu tesis (separar formas de ciclo y pesos, y
pronosticar los pesos) funciona y es barata: tu método fijo queda a 3%
del mejor en datos horarios y es el que mejor escala. Pero el
benchmark también muestra que, para pronosticar, lo que hace el trabajo
es la estructura lineal sobre el pasado reciente, no la descomposición en
sí. La SVD es la mejor herramienta para **entender** una serie; para
**pronosticarla**, una regresión bien regularizada por la elección de
ventana basta.

**Pendiente**: medir cuánto aporta la propia selección automática, con
una AR-OLS de ventana fija (por ejemplo `L = 3m`) sin validación. Si rinde
parecido, el método recomendado se reduce a una regresión lineal con una
regla fija.
