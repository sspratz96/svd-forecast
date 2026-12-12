# La SVD como transformación de los datos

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

## Etapa 2: diagnóstico SVD (pendiente de diseño)

Usar la SVD para decidir qué estructura darle al modelo tradicional
(tendencia, estacionalidad y sus periodos, o ninguna), y medir si esa
decisión supera a la selección automática por AIC de ETS.
