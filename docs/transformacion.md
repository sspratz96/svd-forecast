# La SVD como transformación de los datos

**Conclusión de la etapa 1.** En datos de alta frecuencia, reorganizar la
serie en ciclos y entregarle al modelo tradicional sus factores SVD mejora
mucho a ETS (−38% de error en desarrollo, −39% en la confirmación
pre-registrada, −14% en series reales fuera de M4) y algo a AR-OLS en M4
(~1% a 2%; fuera de M4 lo empeora). Se confirmó con tres pre-registros
sucesivos. La mayor parte de la ganancia
viene de la representación por ciclos; la compresión SVD agrega ~3% sobre
las sub-series sin comprimir. En datos mensuales, toda transformación
empeora, y eso se repitió en una muestra nueva. La SVD robusta no ayudó.

**Vuelco de la investigación (diciembre 2026).** El benchmark mostró que,
como modelo de pronóstico, el enfoque SVD equivale a una regresión lineal
sobre el pasado reciente. La pregunta nueva es otra: **¿mejora la SVD a
los modelos tradicionales si se usa para transformar lo que ellos ven?**
En vez de pronosticar la serie original, el modelo (ETS, Theta, ARIMA,
AR-OLS) pronostica los `k` factores de la matriz de ciclos, y el ciclo
siguiente se reconstruye con las formas `v`.

Implementación: `src/svdforecast/transforms.py`.

## Etapa 1: transformación por factores (pre-registro)

*Escrito y versionado antes de correr la etapa 1.*

**Versiones de cada modelo**

| Versión | Qué recibe el modelo | Estacionalidad del modelo |
|---|---|---|
| `original` | La serie tal cual | Sí (periodo m) |
| `stl` | La serie sin la estacionalidad de STL (robusta); la estacionalidad se proyecta repitiendo el último ciclo | No |
| `subseries` | Las `m` columnas de la matriz de ciclos, cada una por separado | No |
| `svd` | Los `k = 3` factores de U (fijo, el de 2021) | No |
| `svd_robust` | Igual, pero la matriz se limpia antes con una SVD robusta (pesos bisquare, rango creciente de 1 a k, como el bucle externo de STL) | No |

**Modelos:** ETS, Theta, ARIMA y AR-OLS (automáticos). ARIMA sobre la serie
original horaria (m = 24) se excluye por costo (~27 s por serie).

**Datos:** M4 Hourly (414 series, m = 24) y M4 Monthly (las 599 series de
desarrollo, semilla 2026, m = 12), con el split oficial.

**Reglas comunes:** si la serie tiene menos de 8 ciclos, la transformación
no aplica y se usa `original` (se reporta cuántas series). A todas las
versiones se les aplica la misma salvaguarda: si el pronóstico se sale del
rango histórico en más de un rango completo, se usa Naive2.

**Hipótesis y criterios**

- **H1 (principal):** en M4 Hourly, `svd` mejora el OWA de `original` en
  al menos 2 de los 4 modelos (de 3 en el caso de ARIMA, que no tiene
  `original`), **y** con esos mismos modelos le gana a `stl` y a
  `subseries`.
- **H2 (secundaria):** en M4 Hourly, `svd_robust` mejora el OWA de `svd`
  en al menos 2 de los 4 modelos.
- **Monthly** se reporta como evidencia adicional, sin criterio propio.
- **Si H1 se cumple**, se confirma en la muestra Monthly nueva (semilla
  2027) y en otro conjunto horario antes de darla por establecida.

### Resultados de la etapa 1

Cifras de [`summary_transform.md`](../benchmarks/results/summary_transform.md).

![OWA por modelo y transformación](img/transform_owa.png)

**M4 Hourly (414 series)**

| Modelo (OWA) | Original | STL | Sub-series | **SVD** | SVD robusta |
|---|---|---|---|---|---|
| ETS | 0,803 | 0,718 | 0,509 | **0,496** | 0,573 |
| Theta | 1,008 | 0,712 | **0,543** | 0,561 | 0,616 |
| ARIMA | — | 0,704 | 0,495 | **0,491** | 0,574 |
| AR-OLS | 0,493 | 0,702 | 0,521 | **0,483** | 0,586 |

- **H1 se cumple con ETS, ARIMA y AR-OLS.** La transformación SVD mejora a
  la serie original y le gana a STL y a las sub-series. ETS pasa de 0,803
  a 0,496 (−38%) y gana a su versión original en 79% de las series; Theta,
  de 1,008 a 0,561. `AR-OLS|svd` (0,483) es el mejor OWA de todo el
  proyecto.
- **La ventaja sobre las sub-series sin comprimir es pequeña** (1% a 3%; la
  SVD gana en 53% a 71% de las series), y con Theta las sub-series son
  mejores. Lo que más aporta es cambiar la representación a una fila por
  ciclo; comprimir a 3 factores agrega un poco más.
- **Con AR-OLS la mejora del promedio no es de la serie típica:** SVD gana a
  la original solo en 46% de las series, así que la mejora viene de pocas
  series con errores grandes.
- **H2 no se cumple:** la SVD robusta empeora en los 4 modelos. En M4 Hourly
  casi no hay atípicos, y la limpieza recorta estructura real.

**M4 Monthly (599 series de desarrollo; sin criterio)**

| Modelo (OWA) | Original | STL | Sub-series | SVD | SVD robusta |
|---|---|---|---|---|---|
| ETS | **0,912** | 0,951 | 1,063 | 0,998 | 1,018 |
| Theta | **0,890** | 0,927 | 1,033 | 0,994 | 1,005 |
| ARIMA | **0,866** | 0,932 | 1,042 | 0,961 | 0,989 |
| AR-OLS | **0,941** | 0,996 | 1,204 | 1,099 | 1,108 |

En datos mensuales ninguna transformación ayuda: la serie original gana
con los 4 modelos, y en 28% de las series la transformación ni siquiera
aplica (menos de 8 ciclos). Con ~18 ciclos por serie, los factores
mensuales son series de ~18 puntos, demasiado cortas para que el modelo
aprenda algo que no viera ya en la serie original.

### Confirmación de H1 (pre-registro, escrito tras ver Hourly y antes de correrla)

H1 se cumplió en M4 Hourly con ETS, ARIMA y AR-OLS. La confirmación usa
datos que no se miraron para formularla:

1. **M4 Monthly, muestra nueva** (semilla 2027, 599 series que excluyen las
   de desarrollo), mismas cinco versiones y cuatro modelos.
2. **M4 Hourly en orígenes anteriores**: las mismas 414 series, pero
   pronosticando las 48 horas *anteriores* al test oficial (se descartan
   las últimas 48 y 96 horas del entrenamiento: dos orígenes nuevos).
   Mismas series, otros periodos.
3. **Demanda eléctrica de alta frecuencia fuera de M4**: `taylor` (media
   hora, m = 48, h = 48) y `vic_elec` agregada a horas (m = 24, h = 24),
   con 7 orígenes rolling de un día cada uno. En `taylor` se usan los 7
   días *anteriores* a los que usó el banco curado; en `vic_elec`, los
   últimos 7 días, entrenando con las 1.000 horas previas a cada origen
   (un largo comparable a M4 Hourly).

**Criterio**: se juntan todos los pronósticos de las confirmaciones 2 y 3
(cada serie y origen es una fila) y se calcula un OWA único relativo a
Naive2. H1 se confirma si en ese conjunto `svd` mejora a `original` y le
gana a `stl` y `subseries` con al menos 2 de los 3 modelos que la
cumplieron (ETS, ARIMA, AR-OLS). La confirmación 1 (Monthly) se reporta sin criterio,
porque H1 se formuló para alta frecuencia.

### Resultado de la confirmación

Cifras de [`summary_transform_confirm.md`](../benchmarks/results/summary_transform_confirm.md).

**Alta frecuencia, conjunto de confirmación** (842 pronósticos: M4 Hourly
en dos orígenes anteriores, `taylor` y `vic_elec`):

| Modelo (OWA) | Original | STL | Sub-series | **SVD** | SVD robusta |
|---|---|---|---|---|---|
| ETS | 0,869 | 0,733 | 0,543 | **0,526** | 0,585 |
| Theta | 0,999 | 0,735 | **0,567** | 0,613 | 0,657 |
| ARIMA | — | 0,720 | **0,511** | 0,515 | 0,571 |
| AR-OLS | 0,497 | 0,735 | 0,510 | **0,491** | 0,568 |

- **H1 se confirma con ETS y AR-OLS** (se requerían 2 de 3). Con ARIMA,
  SVD y sub-series quedan prácticamente empatadas (0,515 contra 0,511).
- **El efecto grande es en ETS**: −39% de error frente a la serie original
  en la confirmación (−38% en desarrollo). En AR-OLS la mejora es de ~1%.
- **Las dos series eléctricas fuera de M4 no la apoyan** (solo 14
  pronósticos): allí rinden mejor STL con ETS o Theta (0,981 / 0,980) y
  AR-OLS sobre la serie original (0,557 contra 0,661 con SVD). Con dos
  series no se puede concluir, pero sí indica que el resultado debe
  probarse en más series reales fuera de M4 antes de generalizarlo.

**M4 Monthly, muestra nueva** (semilla 2027, 599 series no usadas antes):

| Modelo (OWA) | Original | STL | Sub-series | SVD | SVD robusta |
|---|---|---|---|---|---|
| ETS | **0,930** | 0,993 | 1,101 | 1,043 | 1,056 |
| Theta | **0,912** | 0,940 | 1,068 | 1,035 | 1,034 |
| ARIMA | **0,892** | 0,961 | 1,101 | 1,039 | 1,044 |
| AR-OLS | **0,934** | 1,033 | 1,184 | 1,139 | 1,163 |

El patrón mensual se repite: la serie original gana con los 4 modelos y
toda transformación empeora.

**Lectura de la etapa 1.** En alta frecuencia, entregarle a un modelo
tradicional la serie reorganizada en ciclos, y en particular sus factores
SVD, mejora mucho a ETS y Theta, y algo a AR-OLS. La mayor parte de la
ganancia viene de cambiar a la representación por ciclos (las sub-series
logran casi lo mismo); comprimir a 3 factores con SVD agrega ~3% en ETS y
AR-OLS. En datos mensuales, ninguna transformación ayuda.

### Confirmación externa (pre-registro, escrito antes de correrla)

Las 2 series eléctricas de la confirmación anterior no apoyaron H1, y M4
podría tener rasgos propios. Esta prueba usa solo series reales de alta
frecuencia de fuera de M4, la mayoría de tipo demanda, ninguna usada
antes en el proyecto (fuente: Rdatasets):

| Serie | Qué mide | m | h | Orígenes |
|---|---|---|---|---|
| `pedestrian` × 4 sensores | Peatones por hora, Melbourne (2015-2016) | 24 | 24 | últimos 14 días |
| `bank_calls` | Llamadas a un banco, agregadas a bloques de 65 min (13 por día hábil) | 13 | 13 | últimos 14 días hábiles |
| `pizzaplace` | Pizzas vendidas por día, una pizzería (2015); días sin ventas = 0 | 7 | 7 | últimas 8 semanas |
| `weather` × 3 aeropuertos | Temperatura horaria, Nueva York (2013); **control, no es demanda** | 24 | 24 | últimos 14 días |

- Entrenamiento: las 1.000 observaciones previas a cada origen (todas las
  disponibles en `pizzaplace`).
- Faltantes: la serie se completa a una grilla regular; huecos de hasta 3
  periodos se rellenan por interpolación lineal. Un origen cuya ventana
  (entrenamiento + test) tenga huecos mayores se excluye y se informa.
- Mismas cinco versiones y cuatro modelos que en la etapa 1.

**Criterio** (el mismo de la confirmación anterior): se juntan todos los
pronósticos (cada serie y origen es una fila) y se calcula un OWA único
relativo a Naive2. H1 se confirma externamente si `svd` mejora a
`original` y le gana a `stl` y `subseries` con al menos 2 de ETS, ARIMA
y AR-OLS (en ARIMA solo se exige ganarle a `stl` y `subseries`, porque su
versión original no corre con m > 12). Como resultado secundario se
informa si se mantiene el efecto principal: `ETS|svd` mejor que
`ETS|original`.

### Resultado de la confirmación externa

Cifras de [`summary_transform_external.md`](../benchmarks/results/summary_transform_external.md).
El sensor `Birrarung Marr` quedó excluido por la regla de huecos (sus 14
orígenes tienen huecos de más de 3 horas); quedan 106 pronósticos en 8
series.

| Modelo (OWA) | Original | STL | Sub-series | **SVD** | SVD robusta |
|---|---|---|---|---|---|
| ETS | 0,884 | 0,857 | 0,816 | 0,758 | **0,748** |
| Theta | 0,912 | 0,863 | 0,793 | 0,741 | **0,734** |
| ARIMA | (0,679) ³ | 0,864 | 0,714 | **0,690** | **0,690** |
| AR-OLS | **0,733** | 0,843 | 0,850 | 0,799 | 0,864 |

³ ARIMA sobre la serie original solo corre con m ≤ 12, es decir, solo en
`pizzaplace`; esa cifra no es comparable con el resto de la fila.

- **El criterio se cumple con ETS y ARIMA: H1 se confirma fuera de M4.**
- **El efecto es menor que en M4**: ETS mejora 14% sobre la serie original
  (0,884 a 0,758), contra ~39% en M4 Hourly. Con AR-OLS la transformación
  empeora (0,733 a 0,799).
- **Solo las series de demanda** (sin las 3 de temperatura): ETS mejora 24%
  (0,832 a 0,633), pero ahí las sub-series sin comprimir rinden igual que
  la SVD (0,628 frente a 0,633). En demanda real, lo que aporta es la
  representación por ciclos, no la compresión.
- **El control funcionó como se esperaba**: en temperatura, la serie
  original gana con casi todos los modelos. La transformación ayuda donde
  hay un ciclo de actividad estable (personas, llamadas, ventas), no en
  una variable física que deriva con el clima.
- **Hallazgo exploratorio, no pre-registrado:** en las series de demanda la
  **SVD robusta es la mejor versión** de ETS, Theta y ARIMA (0,613, 0,590 y
  0,560), justo al revés que en M4, donde empeoraba. Las series reales
  tienen feriados, eventos y días atípicos que M4 casi no tiene, y la
  robustez existe para eso. Hay que confirmarlo con su propio pre-registro.

## Etapa 2: diagnóstico SVD (pendiente de diseño)

Usar la SVD para decidir qué estructura darle al modelo tradicional
(tendencia, estacionalidad y sus periodos, o ninguna), y medir si esa
decisión supera a la selección automática por AIC de ETS.
