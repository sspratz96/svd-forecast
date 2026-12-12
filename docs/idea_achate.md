# La idea del achate (2021 → 2026)

**Conclusión**: la idea es matemáticamente correcta en su forma
original, anclada en u₁. Para k = 1 la identidad de norma 1 se cumple con
exactitud numérica. Para k ≥ 2, relacionar cada vector **solo con u₁**
(achate + "reparto") también se cumple casi exactamente, y en M4 Hourly
lleva el método de OWA 0,788 a 0,629 (empata con la naive estacional y le
gana a ETS y a Theta). Exigir ortogonalidad entre todos los pares, en
cambio, falla por filtración del subespacio, no por los flips. Y cuando el
achate y el reparto se pronostican con el mismo SARIMA que usa el método
2021, **ambos convergen**: en M4 Hourly la versión anclada logra OWA 0,520
contra 0,506 de `SSA-2021`, con la mediana de la razón de error por serie
en 1,01. La idea de 2021 y el método de 2021 son, en esencia, el mismo
método visto desde dos ángulos (sección 5.1).

El hallazgo más útil del experimento es otro: **el método 2021 corregido
(`SSA-2021`) obtiene OWA 0,506 en M4 Hourly**, segundo de todo el
benchmark, solo detrás de `Hankel-Reg` (0,491).

![Animación del achate](img/achate.gif)

*Arriba: al agregar un ciclo, las entradas antiguas de u₁ se acercan a
cero (la marca negra es su valor anterior) para que la nueva quepa con
norma 1. Abajo: el tercer vector sin alinear se voltea en 7 de 12 pasos
(rojo) y las barras saltan lejos de sus marcas; alineado con Procrustes,
cada barra queda cerca de su valor anterior.*

---

## 1. La idea original

Con la matriz de ciclos `X` (una fila por ciclo), al agregar un ciclo
cada vector `uⱼ` gana una entrada. Como su norma debe seguir siendo 1,
las entradas antiguas se angostan hacia cero: el vector se *achata*. La
idea era:

1. Observar, iteración a iteración, cuánto se achata `u₁` (el más
   estable).
2. Pronosticar el siguiente achate y, por la regla de norma 1, generar
   la entrada nueva de `u₁`.
3. Usar además la ortogonalidad (`uᵢ · uⱼ = 0`) para encontrar la entrada
   nueva de los demás vectores, con la esperanza de que eso fuera robusto
   a los flips de signo que aparecían en `k ≥ 2`.

## 2. Formulación exacta

**k = 1.** Si `c` es el factor de achate de las entradas antiguas y `a`
la entrada nueva:

```
c² + a² = 1        →        |a| = √(1 − c²)
```

Si la forma `v₁` no cambia, el ciclo siguiente es `x = v₁ · s₁ · a / c`.
Pronosticar el achate equivale a pronosticar el nivel del ciclo siguiente,
expresado como una cantidad suave y acotada entre 0 y 1.

**k ≥ 2.** Las entradas antiguas se deforman como `U·G` (achates en la
diagonal, mezclas entre vectores fuera de ella) y la fila nueva es `g`.
La ortonormalidad de las columnas exige:

```
Gᵀ G + g gᵀ = I
```

Dado `G`, la fila nueva queda determinada **salvo un único signo
global**: `g` es el vector propio principal de `I − GᵀG`. Los signos
relativos entre componentes quedan fijados, que es justamente lo que se
buscaba para resistir los flips. Si además `V` no cambia, el ciclo
siguiente es `x = V (G⁻¹ M)ᵀ g`.

Dos consecuencias que no eran obvias en 2021:

- **La información está en las mezclas.** Si cada vector solo se achatara
  sin mezclarse con los otros (`G` diagonal), la ortogonalidad obligaría
  a que casi todas las entradas nuevas fueran cero.
- **El despeje amplifica el error.** La entrada nueva es del orden de
  `1/√t` y el achate está muy cerca de 1. En CO₂, un error de 0,001 en `c`
  se convierte en 1% de error en el punto nuevo con 10 ciclos y en 3,3%
  con 37: la sensibilidad crece con la historia.

Implementación: `src/svdforecast/experimental.py`. El pronóstico de `G`
usa una regla simple y explícita: `t·(I − G_t)` es aproximadamente
estable, así que se proyecta con el promedio de los últimos 3 pasos.

## 3. Por qué falla k ≥ 2: prueba de oráculo

Para separar el error de la fórmula del error de pronosticar `G`, se usó
la `G` **real** del último paso, calculada conociendo el ciclo siguiente
(`benchmarks/achate_oracle.py`). MAE del último ciclo:

| Serie | k | Mejor posible (proyección en V) | G y g reales | G real, g despejado | Residuo de GᵀG+ggᵀ=I |
|---|---|---|---|---|---|
| co2 | 1 | 0,298 | 0,298 | **0,298** | 6,4e-16 |
| co2 | 3 | 0,198 | 0,208 | **11,447** | 1,7e-02 |
| nottem | 1 | 1,479 | 1,479 | **1,479** | 7,7e-10 |
| nottem | 3 | 1,451 | 1,928 | **20,750** | 2,7e-01 |
| airpassengers | 1 | 11,839 | 11,815 | **11,815** | 5,4e-09 |
| airpassengers | 3 | 10,707 | 12,889 | **16,539** | 3,1e-02 |

Con k = 1 el despeje reproduce exactamente el ciclo. Con k = 3, incluso
conociendo `G` de antemano, el error se multiplica entre 1,3 y 55 veces.
La causa está en la última columna: al truncar a k < w componentes, el
subespacio de `U` se mueve cuando llega un ciclo nuevo (componentes que se
descartaron "se filtran" hacia las que se conservan), la identidad deja
de cumplirse por 0,02 a 0,27, y como `g` es pequeño ese residuo domina el
despeje. Ningún alineamiento lo corrige: no es un problema de signos sino
de subespacio.

## 4. Benchmark

Mismas series y cortes que [`benchmark.md`](benchmark.md). Para m = 1
(Weekly) el ciclo es el horizonte, igual que en `SSA-2021`. Si el
pronóstico no es plausible o faltan ciclos, cae a Naive2 y se cuenta como
*fallback*. Cifras de [`summary_achate.md`](../benchmarks/results/summary_achate.md).

**M4 Hourly (414 series)**

| Método | sMAPE | MASE | OWA | Fallback | Flips por serie |
|---|---|---|---|---|---|
| Hankel-Reg | 11,340 | 0,876 | **0,491** | — | — |
| **SSA-2021** | 11,634 | 0,910 | **0,506** | 0% | — |
| SSA | 12,449 | 1,000 | 0,547 | — | — |
| SNaive | 13,912 | 1,193 | 0,628 | — | — |
| Achate-k1 | 13,775 | 1,980 | 0,788 | 0% | 0 |
| ETS | 17,192 | 1,606 | 0,803 | — | — |
| Achate-k3 | 27,596 | 3,767 | 1,537 | 15,5% | 0,41 |
| Achate-k3-Procrustes | 28,508 | 7,892 | 2,423 | 3,6% | 0 |

**M4 Weekly (359)** y **Monthly (599)**, OWA:

| Método | Weekly | Monthly |
|---|---|---|
| Theta | 0,971 | **0,890** |
| Hankel-Reg | **0,926** | 0,981 |
| SSA-2021 | 1,215 | 0,991 |
| Achate-k1 | 1,504 | 1,217 |
| Achate-k3-Procrustes | 2,553 | 1,931 |
| Achate-k3 | 5,215 | 1,775 |

En Monthly, `SSA-2021` tiene el **mejor sMAPE de toda la tabla** (11,844,
contra 13,034 de Theta), pero un MASE peor (1,227 vs 0,933): acierta bien
en porcentaje y falla en las series donde el error escalado pesa más.

**Banco curado** (media geométrica de MASE relativo a Theta):
`SSA-2021` 0,966 · `Achate-k1` 1,132 · `Achate-k3-Procrustes` 3,022 ·
`Achate-k3` 4,288. `Achate-k1` es el segundo mejor método en `lynx` (0,41×, detrás de
ARIMA) y mejora a `SSA-2021` en `usaccdeaths`, `vic_elec` y `lynx`.

**Sobre los flips**, en números: sin alinear, `Achate-k3` registró 0,41
flips por serie en Hourly y 1,29 en Monthly; con Procrustes, cero. Pero
eliminar los flips no mejoró el resultado de forma consistente: Procrustes
gana en 40% de las series Hourly, 56% de las Weekly y 29% de las Monthly.

## 5. La versión anclada en u₁ (la idea tal como se pensó)

La idea original no era imponer ortogonalidad entre todos los pares,
sino **anclar todo en u₁** (el vector estable) y, para cada uⱼ, repartir
cuánto se achata y cuánto se mezcla con u₁:

```
u₁ nuevo = [ c₁·u₁ ; a₁ ]                 c₁² + a₁² = 1
uⱼ nuevo = [ αⱼ·uⱼ + βⱼ·u₁ ; aⱼ ]          αⱼ² + βⱼ² + aⱼ² = 1
ortogonalidad con u₁:   c₁·βⱼ + a₁·aⱼ = 0   →   aⱼ = −c₁·βⱼ / a₁
```

Son 3 incógnitas por vector y 2 ecuaciones: hay que pronosticar una sola
cantidad. Si es el achate αⱼ, la norma entrega |aⱼ| pero **no su signo**.
Si es el reparto βⱼ, la ortogonalidad con u₁ entrega aⱼ con signo. Se
implementó esta segunda (`anchored_forecast`), con corrección de flips
solo por signo para que cada uⱼ siga siendo el mismo vector.

**Oráculo** (`benchmarks/achate_anchored_oracle.py`): el residuo de
`c₁·βⱼ + a₁·aⱼ` es ≤ 0,0001 en las 5 series probadas, frente a entradas
nuevas |aⱼ| de 0,12 a 0,43. **La relación con u₁ se cumple casi
exactamente**: anclarse en u₁ evita la filtración que hizo fallar la
versión con todos los pares. Con c₁ y βⱼ reales, la reconstrucción queda
cerca del óptimo en `co2`, `nottem` (k = 2) y `auscafe`, y se degrada en
`a10` y `airpassengers`, donde los vectores j ≥ 2 también se mezclan
entre sí.

**Backtest** (mismos cortes; βⱼ y c₁ se pronostican con el promedio de los
últimos 3 pasos escalados):

| Método | M4 Hourly | M4 Weekly | M4 Monthly | Curado (vs Theta) |
|---|---|---|---|---|
| SSA-2021 | **0,506** | **1,215** | **0,991** | **0,966** |
| Anclado-k3 | 0,629 | 1,506 | 1,226 | 1,215 |
| Anclado-k2 | 0,656 | 1,502 | 1,237 | 1,218 |
| Achate-k1 | 0,788 | 1,504 | 1,217 | 1,132 |
| Achate-k3-Procrustes | 2,423 | 2,553 | 1,931 | 3,022 |
| *SNaive (referencia)* | *0,628* | — | *1,133* | *1,209* |

(OWA en M4; media geométrica de MASE relativo a Theta en el curado.)

- **En Hourly el anclaje funciona**: `Anclado-k3` mejora a `Achate-k1` en
  56% de las series, le gana a la naive estacional en 55% y su OWA (0,629)
  queda empatado con ella y por delante de ETS (0,803) y Theta (1,007).
- En Weekly y Monthly no mejora a k = 1, y cae a Naive2 en 18% y 27% de
  las series por falta de ciclos.

**Por qué no supera a `SSA-2021`.** Como `c₁·βⱼ + a₁·aⱼ = 0` se cumple casi
exactamente, la historia del reparto βⱼ es una transformación de la
historia de entradas nuevas aⱼ: **es la misma información**. Las entradas
nuevas, reescaladas por los achates posteriores, son precisamente las
columnas de U que `SSA-2021` pronostica con SARIMA. La diferencia entre
ambos no está en la información, sino en el modelo que proyecta: SARIMA
sobre toda la historia contra un promedio de los últimos 3 pasos.

### 5.1 Prueba de equivalencia: el mismo pronosticador

Si el reparto y las columnas de U son la misma información, pronosticar
el achate y el reparto con el mismo SARIMA(1,1,1) que usa `SSA-2021`,
sobre toda su historia, debería dar casi el mismo resultado.
`Anclado-k3-SARIMA` hace exactamente eso.

| Método | M4 Hourly | M4 Weekly | M4 Monthly | Curado (vs Theta) |
|---|---|---|---|---|
| SSA-2021 | **0,506** | 1,215 | **0,991** | **0,966** |
| Anclado-k3-SARIMA | 0,520 | 1,127 ² | 1,050 ² | 1,020 |
| Anclado-k3 (promedio de 3 pasos) | 0,629 | 1,506 | 1,226 | 1,215 |

² Incluye series que caen a Naive2 por falta de ciclos (18% en Weekly,
31% en Monthly); en esas series no compite el método sino Naive2.

Razón de MASE por serie, `Anclado-k3-SARIMA / SSA-2021`, solo en las
series sin respaldo:

| Suite | Series | Mediana | p10 | p90 |
|---|---|---|---|---|
| M4 Hourly | 414 | 1,010 | 0,873 | 1,234 |
| M4 Weekly | 293 | 1,012 | 0,809 | 1,472 |
| M4 Monthly | 413 | 1,073 | 0,741 | 1,600 |

**La hipótesis se confirma en lo esencial.** Con el mismo pronosticador,
la versión anclada pasa de 0,629 a 0,520 en Hourly, a 3% del método 2021,
y en la serie típica el error es prácticamente el mismo (mediana 1,01). En
una prueba inicial sobre `co2`, `auscafe` y `taylor`, los pronósticos de
ambos métodos tuvieron correlación de 0,998 a 1,000.

**No son idénticos, y la diferencia tiene explicación.** El 80% central
de las series queda entre 0,87× y 1,23× en Hourly y se abre más en
Monthly. Tres causas: la versión anclada ignora la mezcla entre los
vectores 2 y 3 (solo se relacionan con u₁); necesita varios ciclos de
historia para estimar el reparto, mientras `SSA-2021` usa todas las filas
desde el primer ajuste; y el reparto es una transformación no lineal de
los pesos (divide por `a₁`), lo que amplifica el ruido cuando hay pocos
ciclos.

## 6. Qué queda de la idea

- **Tu método 2021 corregido merece estar en primera línea en datos
  horarios** (OWA 0,506). Lo que lo hace funcionar es pronosticar los pesos
  `U` con un modelo de series de tiempo y no derivarlos de restricciones
  algebraicas.
- **El achate de k = 1 es correcto y utilizable**, y **el anclaje en u₁
  extiende la idea a k ≥ 2 de forma consistente** (la versión con todos
  los pares no). Como método único rinde menos que `SSA-2021`; no se
  probó como miembro de una combinación.
- **El achate y el reparto son una forma distinta de escribir la misma
  información que `SSA-2021` pronostica, y quedó comprobado**: con el
  mismo SARIMA ambos convergen (OWA Hourly 0,520 vs 0,506). La forma
  matricial de 2021 es la más directa de las dos: usa más historia y no
  necesita despejar nada.
- **Para los flips, la intuición de usar las propiedades ortonormales era
  correcta**, pero la versión robusta es otra. Lo que
  es invariante a flips y rotaciones es el **subespacio** que generan los
  vectores, no cada vector. La recurrencia de SSA depende solo del
  subespacio: rotar y voltear al azar los 5 vectores cambia sus
  coeficientes en 10⁻¹⁷.
- **Rescate posible, no probado**: usar k = w (sin truncar), donde la
  identidad es exacta, y aplicar el des-ruido después, sobre el ciclo
  reconstruido.

## Referencias

- Brand, M. (2006). Fast low-rank modifications of the thin singular value decomposition. *Linear Algebra and its Applications* 415(1). La actualización fila a fila de la SVD produce exactamente la matriz `G` de esta idea.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika* 31(1).
- Golyandina, N. & Korobeynikov, A. (2014). Basic SSA and forecasting with R. [arXiv:1206.6910](https://arxiv.org/abs/1206.6910)
