# Complejidad (generado por benchmarks/summarize.py complexity)

## M4 Hourly · 414 series

| método | owa | seg_mediana |
|---|---|---|
| Hankel-Reg | 0.4913 | 0.4684 |
| AR-OLS | 0.4932 | 0.4168 |
| SSA-2021-auto | 0.4999 | 0.6882 |
| SSA-2021 | 0.5063 | 0.1147 |
| SSA | 0.5475 | 0.4733 |
| SNaive | 0.6275 | 0.0000 |
| Comb(ETS,Theta,SSA) | 0.6614 | 1.2793 |
| ETS | 0.8029 | 0.7370 |
| Page-SVD | 0.8359 | 0.0115 |
| Comb(ETS,Theta) | 0.8397 | 0.8068 |
| Naive2 | 1.0000 | 0.0005 |
| Theta | 1.0066 | 0.0667 |
- AR-OLS vs Hankel-Reg: gana en 54.1% de las series, razón mediana 0.991
- AR-OLS vs ETS: gana en 73.7% de las series, razón mediana 0.629

## M4 Weekly · 359 series

| método | owa | seg_mediana |
|---|---|---|
| AR-OLS | 0.7462 | 0.4657 |
| Comb(ETS,Theta,SSA) | 0.8674 | 0.7262 |
| ARIMA | 0.8680 | 0.4058 |
| Hankel-Reg | 0.9255 | 0.5107 |
| Comb(ETS,Theta) | 0.9281 | 0.2036 |
| ETS | 0.9339 | 0.0446 |
| Theta | 0.9708 | 0.1468 |
| Naive2 | 1.0000 | 0.0000 |
| SSA | 1.1219 | 0.5308 |
| SSA-2021-auto | 1.1482 | 0.4839 |
| Page-SVD | 1.1684 | 0.0041 |
| SSA-2021 | 1.2148 | 0.0731 |
- AR-OLS vs Hankel-Reg: gana en 60.7% de las series, razón mediana 0.953
- AR-OLS vs ARIMA: gana en 59.3% de las series, razón mediana 0.920
- AR-OLS vs ETS: gana en 57.7% de las series, razón mediana 0.928

## M4 Monthly · muestra 599

| método | owa | seg_mediana |
|---|---|---|
| ARIMA | 0.8677 | 0.7231 |
| Comb(ETS,Theta) | 0.8805 | 0.1374 |
| Comb(ETS,Theta,SSA) | 0.8889 | 0.1573 |
| Theta | 0.8898 | 0.0127 |
| ETS | 0.9119 | 0.1223 |
| AR-OLS | 0.9405 | 0.0176 |
| Hankel-Reg | 0.9810 | 0.0210 |
| SSA-2021 | 0.9906 | 0.0884 |
| Naive2 | 1.0000 | 0.0002 |
| SSA-2021-auto | 1.0489 | 0.6507 |
| SNaive | 1.1327 | 0.0000 |
| Page-SVD | 1.1612 | 0.0033 |
| SSA | 1.1933 | 0.0194 |
- AR-OLS vs Hankel-Reg: gana en 49.1% de las series, razón mediana 1.000
- AR-OLS vs ARIMA: gana en 42.9% de las series, razón mediana 1.046
- AR-OLS vs ETS: gana en 49.2% de las series, razón mediana 1.014

Banco curado, media geométrica vs Theta: AR-OLS 1.001, Hankel-Reg 1.082, SSA 1.163
