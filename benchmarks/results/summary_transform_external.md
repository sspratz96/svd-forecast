# Confirmación externa (generado por benchmarks/summarize.py transform_external)

## Conjunto completo (106 pronósticos, 8 series)

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.884 | 0.857 | 0.816 | 0.758 | 0.748 |
| Theta | 0.912 | 0.863 | 0.793 | 0.741 | 0.734 |
| ARIMA | 0.679 | 0.864 | 0.714 | 0.690 | 0.690 |
| AR-OLS | 0.733 | 0.843 | 0.850 | 0.799 | 0.864 |

**Criterio H1 externo**: ['ETS', 'ARIMA'] -> SE CONFIRMA (se requieren 2)
**Secundario** ETS|svd < ETS|original: sí (0.758 vs 0.884)

## Solo series de demanda (sin el control de temperatura)

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.832 | 0.792 | 0.628 | 0.633 | 0.613 |
| Theta | 0.893 | 0.794 | 0.597 | 0.604 | 0.590 |
| ARIMA | 0.490 | 0.799 | 0.590 | 0.573 | 0.560 |
| AR-OLS | 0.642 | 0.728 | 0.592 | 0.600 | 0.590 |

## Por serie: mejor versión de cada modelo (OWA dentro de la serie)

| serie | ETS | Theta | ARIMA | AR-OLS |
|---|---|---|---|---|
| bank_calls | subseries (0.62) | svd_robust (0.59) | svd_robust (0.54) | svd_robust (0.52) |
| pedestrian:Bourke Street Mall (North) | svd_robust (0.41) | svd (0.43) | subseries (0.41) | svd (0.43) |
| pedestrian:QV Market-Elizabeth St (West) | svd_robust (0.85) | svd_robust (0.83) | svd_robust (0.91) | original (0.87) |
| pedestrian:Southern Cross Station | stl (0.87) | subseries (0.79) | svd_robust (0.62) | subseries (0.56) |
| pizzaplace | svd_robust (0.57) | svd_robust (0.58) | svd_robust (0.57) | svd_robust (0.62) |
| weather:EWR | original (1.15) | original (1.01) | svd (1.17) | original (1.25) |
| weather:JFK | stl (1.09) | original (1.01) | stl (1.09) | original (1.01) |
| weather:LGA | original (1.07) | original (1.01) | stl (1.25) | original (1.32) |
