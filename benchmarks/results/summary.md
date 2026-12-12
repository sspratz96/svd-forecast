# Resumen de resultados (generado por benchmarks/summarize.py)

## Banco curado: MASE promedio por serie (rolling-origin)

| series | SNaive | Naive2 | ETS | Theta | ARIMA | SSA-2021 | Page-SVD | Hankel-Reg | SSA | Comb(ETS,Theta) | Comb(ETS,Theta,SSA) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a10 | 2.430 | 1.442 | 1.430 | 1.356 | 1.501 | 1.518 | 1.716 | 1.405 | 1.284 | 1.393 | 1.268 |
| airpassengers | 1.213 | 1.226 | 1.109 | 0.876 | 0.946 | 0.705 | 1.296 | 1.085 | 1.219 | 0.972 | 0.549 |
| auscafe | 1.677 | 1.055 | 0.824 | 0.949 | 1.022 | 0.768 | 1.778 | 1.351 | 1.636 | 0.772 | 0.932 |
| co2 | 1.918 | 1.288 | 0.613 | 0.616 | 0.486 | 0.786 | 0.738 | 0.601 | 0.609 | 0.612 | 0.550 |
| dax | 12.949 | 12.949 | 12.807 | 12.455 | 10.978 | 12.643 | 20.606 | 13.238 | 15.464 | 12.630 | 11.008 |
| gasoline | 1.141 | 0.958 | 0.934 | 0.922 | — | 1.041 | 1.157 | 1.263 | 1.139 | 0.907 | 0.944 |
| lynx | 1.133 | 2.587 | 2.320 | 2.614 | 0.789 | 1.138 | 1.311 | 1.344 | 1.346 | 2.383 | 1.712 |
| nile | 0.941 | 0.941 | 0.681 | 0.743 | 0.790 | 0.659 | 1.234 | 0.834 | 0.900 | 0.702 | 0.751 |
| nottem | 0.872 | 1.365 | 0.592 | 0.605 | 0.595 | 0.593 | 0.909 | 0.662 | 0.758 | 0.593 | 0.580 |
| sunspots | 0.850 | 1.347 | 0.825 | 0.738 | — | 0.808 | 1.205 | 0.597 | 0.814 | 0.628 | 0.609 |
| taylor | 0.643 | 0.881 | 0.473 | 0.879 | — | 0.890 | 4.519 | 0.826 | 0.865 | 0.640 | 0.598 |
| usaccdeaths | 0.517 | 0.591 | 0.414 | 0.549 | 0.410 | 0.947 | 1.647 | 1.138 | 1.258 | 0.478 | 0.700 |
| vic_elec | 0.991 | 0.921 | 0.723 | 0.931 | 0.871 | 0.774 | 0.847 | 1.001 | 0.992 | 0.744 | 0.804 |

### Resumen (subconjunto común = 10 series)

| método | geo_rel_theta_comun | geo_rel_theta_todas | series_disponibles | gana_a_theta | seg_por_fold |
|---|---|---|---|---|---|
| ARIMA | 0.850 | 0.850 | 10 | 6 | 2.450 |
| Comb(ETS,Theta,SSA) | 0.892 | 0.877 | 13 | 10 | 0.000 |
| SSA-2021 | 0.935 | 0.966 | 13 | 6 | 0.077 |
| Comb(ETS,Theta) | 0.942 | 0.919 | 13 | 10 | 0.000 |
| ETS | 0.943 | 0.920 | 13 | 8 | 0.448 |
| Theta | 1.000 | 1.000 | 13 | 0 | 0.559 |
| Hankel-Reg | 1.103 | 1.082 | 13 | 4 | 1.169 |
| SSA | 1.182 | 1.163 | 13 | 4 | 0.952 |
| Naive2 | 1.269 | 1.262 | 13 | 2 | 0.001 |
| SNaive | 1.274 | 1.209 | 13 | 3 | 0.000 |
| Page-SVD | 1.373 | 1.529 | 13 | 2 | 0.007 |

### Mejor método por serie

| series | mejor | MASE |
|---|---|---|
| a10 | Comb(ETS,Theta,SSA) | 1.268 |
| airpassengers | Comb(ETS,Theta,SSA) | 0.549 |
| auscafe | SSA-2021 | 0.768 |
| co2 | ARIMA | 0.486 |
| dax | ARIMA | 10.978 |
| gasoline | Comb(ETS,Theta) | 0.907 |
| lynx | ARIMA | 0.789 |
| nile | SSA-2021 | 0.659 |
| nottem | Comb(ETS,Theta,SSA) | 0.580 |
| sunspots | Hankel-Reg | 0.597 |
| taylor | ETS | 0.473 |
| usaccdeaths | ARIMA | 0.410 |
| vic_elec | ETS | 0.723 |

## M4 Hourly · 414 series

| método | smape | mase | owa | fallas |
|---|---|---|---|---|
| Hankel-Reg | 11.340 | 0.876 | 0.491 | 0 |
| SSA | 12.449 | 1.000 | 0.547 | 0 |
| SNaive | 13.912 | 1.193 | 0.628 | 0 |
| Comb(ETS,Theta,SSA) | 13.647 | 1.390 | 0.661 | 0 |
| ETS | 17.192 | 1.606 | 0.803 | 0 |
| Page-SVD | 19.995 | 1.399 | 0.836 | 0 |
| Comb(ETS,Theta) | 16.645 | 1.854 | 0.840 | 0 |
| Naive2 | 18.383 | 2.395 | 1.000 | 0 |
| Theta | 18.156 | 2.456 | 1.007 | 0 |
| Naive | 43.003 | 11.608 | 3.593 | 0 |

- SSA gana a Theta en 70.3% de las series

- SSA gana a ETS en 66.9% de las series

- Comb(ETS,Theta,SSA) gana a Comb(ETS,Theta) en 89.6% de las series
- SSA: transformación log elegida en 57% de las series; k mediano = 40

## M4 Weekly · 359 series

| método | smape | mase | owa | fallas |
|---|---|---|---|---|
| Comb(ETS,Theta,SSA) | 7.979 | 2.399 | 0.867 | 0 |
| ARIMA | 8.424 | 2.268 | 0.868 | 0 |
| Hankel-Reg | 8.024 | 2.708 | 0.926 | 0 |
| Comb(ETS,Theta) | 8.767 | 2.498 | 0.928 | 0 |
| ETS | 8.706 | 2.548 | 0.934 | 0 |
| Theta | 9.199 | 2.604 | 0.971 | 0 |
| Naive2 | 9.161 | 2.777 | 1.000 | 0 |
| Naive | 9.161 | 2.777 | 1.000 | 0 |
| SSA | 9.886 | 3.235 | 1.122 | 0 |
| Page-SVD | 10.432 | 3.327 | 1.168 | 0 |

- SSA gana a Theta en 46.8% de las series

- SSA gana a ETS en 41.5% de las series

- Comb(ETS,Theta,SSA) gana a Comb(ETS,Theta) en 57.1% de las series
- SSA: transformación log elegida en 51% de las series; k mediano = 12

## M4 Monthly · muestra 600

| método | smape | mase | owa | fallas |
|---|---|---|---|---|
| ARIMA | 13.065 | 0.885 | 0.868 | 0 |
| Comb(ETS,Theta) | 13.037 | 0.914 | 0.880 | 0 |
| Comb(ETS,Theta,SSA) | 13.060 | 0.929 | 0.889 | 0 |
| Theta | 13.034 | 0.933 | 0.890 | 0 |
| ETS | 13.650 | 0.936 | 0.912 | 0 |
| Hankel-Reg | 14.296 | 1.034 | 0.981 | 0 |
| Naive2 | 14.745 | 1.042 | 1.000 | 0 |
| Naive | 15.402 | 1.165 | 1.081 | 0 |
| SNaive | 16.031 | 1.228 | 1.133 | 0 |
| Page-SVD | 16.811 | 1.232 | 1.161 | 0 |
| SSA | 17.249 | 1.268 | 1.193 | 0 |

- SSA gana a Theta en 34.4% de las series

- SSA gana a ETS en 35.6% de las series

- Comb(ETS,Theta,SSA) gana a Comb(ETS,Theta) en 49.1% de las series
- SSA: transformación log elegida en 51% de las series; k mediano = 6

### M4 Hourly: MASE medio según fuerza estacional (STL)

| grupo | SNaive | ETS | Theta | Comb(ETS,Theta) | Page-SVD | Hankel-Reg | SSA | Comb(ETS,Theta,SSA) | n_series |
|---|---|---|---|---|---|---|---|---|---|
| fuerza > 0.999 | 1.276 | 1.053 | 3.808 | 2.124 | 1.196 | 0.744 | 0.873 | 1.538 | 137 |
| fuerza <= 0.999 | 1.152 | 1.879 | 1.788 | 1.720 | 1.499 | 0.941 | 1.064 | 1.317 | 277 |

## Retail Australia (133 series, 3 folds x 12 meses)

| método | MASE_medio | geo_rel_snaive | gana_a_SSA_univariado_% |
|---|---|---|---|
| ETS | 1.059 | 0.840 | 81.955 |
| Comb(ETS,Theta) | 1.126 | 0.876 | 83.459 |
| Comb(ETS,Theta,SSA) | 1.119 | 0.887 | 91.729 |
| mSSA-Hankel | 1.140 | 0.926 | 81.203 |
| SNaive | 1.250 | 1.000 | 72.932 |
| Theta | 1.337 | 1.000 | 71.429 |
| mSSA-Page | 1.284 | 1.048 | 69.173 |
| Hankel-Reg | 1.358 | 1.072 | 72.932 |
| Naive2 | 1.837 | 1.284 | 52.632 |
| SSA | 1.712 | 1.329 | 0.000 |
| Page-SVD | 2.092 | 1.656 | 30.827 |
| Naive | 7.729 | 5.032 | 5.263 |

Parámetros mSSA elegidos por fold:

- mSSA-Hankel fold 0: {"transform": "none", "L": 20, "k": 16, "fallbacks": 0}
- mSSA-Hankel fold 1: {"transform": "none", "L": 20, "k": 16, "fallbacks": 0}
- mSSA-Hankel fold 2: {"transform": "none", "L": 25, "k": 12, "fallbacks": 0}
- mSSA-Page fold 0: {"transform": "log", "L": 25, "k": 20, "fallbacks": 0}
- mSSA-Page fold 1: {"transform": "log", "L": 25, "k": 20, "fallbacks": 0}
- mSSA-Page fold 2: {"transform": "log", "L": 25, "k": 20, "fallbacks": 0}
