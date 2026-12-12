# Confirmación de H1 (generado por benchmarks/summarize.py transform_confirm)

## Alta frecuencia, conjunto de confirmación (842 pronósticos: M4 Hourly en orígenes anteriores + taylor + vic_elec)

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.869 | 0.733 | 0.543 | 0.526 | 0.585 |
| Theta | 0.999 | 0.735 | 0.567 | 0.613 | 0.657 |
| ARIMA | — | 0.720 | 0.511 | 0.515 | 0.571 |
| AR-OLS | 0.497 | 0.735 | 0.510 | 0.491 | 0.568 |

**Confirmación de H1**: ['ETS', 'AR-OLS'] -> SE CONFIRMA (se requieren 2 de ETS, ARIMA, AR-OLS)

### Solo hourly_prev

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.854 | 0.731 | 0.538 | 0.520 | 0.581 |
| Theta | 0.999 | 0.733 | 0.563 | 0.609 | 0.653 |
| ARIMA | — | 0.717 | 0.507 | 0.511 | 0.568 |
| AR-OLS | 0.497 | 0.735 | 0.508 | 0.490 | 0.565 |

### Solo electricity

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 2.957 | 0.981 | 1.262 | 1.269 | 1.238 |
| Theta | 0.998 | 0.980 | 1.201 | 1.103 | 1.248 |
| ARIMA | — | 1.100 | 1.036 | 0.978 | 0.965 |
| AR-OLS | 0.557 | 0.724 | 0.765 | 0.661 | 0.882 |

## M4 Monthly, muestra nueva (semilla 2027; sin criterio)

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.930 | 0.993 | 1.101 | 1.043 | 1.056 |
| Theta | 0.912 | 0.940 | 1.068 | 1.035 | 1.034 |
| ARIMA | 0.892 | 0.961 | 1.101 | 1.039 | 1.044 |
| AR-OLS | 0.934 | 1.033 | 1.184 | 1.139 | 1.163 |
