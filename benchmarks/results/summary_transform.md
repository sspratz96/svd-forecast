# Etapa 1: la SVD como transformación (generado por benchmarks/summarize.py transform)

## M4 Hourly · 414 series

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.803 | 0.718 | 0.509 | 0.496 | 0.573 |
| Theta | 1.008 | 0.712 | 0.543 | 0.561 | 0.616 |
| ARIMA | — | 0.704 | 0.495 | 0.491 | 0.574 |
| AR-OLS | 0.493 | 0.702 | 0.521 | 0.483 | 0.586 |

- Series donde la transformación no aplica (< 8 ciclos): 0.0%
- Respaldo Naive2 por pronóstico no plausible (%): Theta|original 0.7
- ETS|svd: vs original gana 79%, vs stl gana 62%, vs subseries gana 55%
- Theta|svd: vs original gana 73%, vs stl gana 52%, vs subseries gana 53%
- ARIMA|svd: vs stl gana 59%, vs subseries gana 55%
- AR-OLS|svd: vs original gana 46%, vs stl gana 64%, vs subseries gana 71%

**H1**: modelos donde svd mejora a original y le gana a stl y subseries: ['ETS', 'ARIMA', 'AR-OLS'] -> SE CUMPLE (se requieren 2)
**H2**: modelos donde svd_robust mejora a svd: ninguno -> NO SE CUMPLE (se requieren 2)

## M4 Monthly · muestra 599

| modelo (OWA) | original | stl | subseries | svd | svd_robust |
|---|---|---|---|---|---|
| ETS | 0.912 | 0.951 | 1.063 | 0.998 | 1.018 |
| Theta | 0.890 | 0.927 | 1.033 | 0.994 | 1.005 |
| ARIMA | 0.866 | 0.932 | 1.042 | 0.961 | 0.989 |
| AR-OLS | 0.941 | 0.996 | 1.204 | 1.099 | 1.108 |

- Series donde la transformación no aplica (< 8 ciclos): 28.0%
- Respaldo Naive2 por pronóstico no plausible (%): ARIMA|original 0.2, ARIMA|stl 0.2, ARIMA|subseries 0.2, ARIMA|svd 0.2, ARIMA|svd_robust 0.2
- ETS|svd: vs original gana 28%, vs stl gana 35%, vs subseries gana 51%
- Theta|svd: vs original gana 25%, vs stl gana 31%, vs subseries gana 44%
- ARIMA|svd: vs original gana 27%, vs stl gana 36%, vs subseries gana 52%
- AR-OLS|svd: vs original gana 25%, vs stl gana 30%, vs subseries gana 49%
