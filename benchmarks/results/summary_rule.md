# Validación de la regla (generado por benchmarks/summarize.py rule)

## Desarrollo: muestra semilla 2026 (599 series)

| método | smape | mase | owa |
|---|---|---|---|
| ARIMA | 13.065 | 0.885 | 0.868 |
| Comb(ETS,Theta) | 13.037 | 0.914 | 0.880 |
| Theta | 13.034 | 0.933 | 0.890 |
| ETS | 13.650 | 0.936 | 0.912 |
| SSA-2021 | 11.844 | 1.227 | 0.991 |
| Naive2 | 14.745 | 1.042 | 1.000 |
| SSA-2021-regla | 15.071 | 1.052 | 1.016 |

- series sin ciclos suficientes (regla usa Naive2): 196 (32.7%)
- OWA en series con ciclos suficientes: SSA-2021 1.036, SSA-2021-regla 1.036, Theta 0.935
- OWA en series sin ciclos suficientes: SSA-2021 1.634, SSA-2021-regla 1.000, Theta 0.844
- SSA-2021-regla gana a Theta en 41.2% de las series

## Validación: muestra nueva semilla 2027 (599 series)

| método | smape | mase | owa |
|---|---|---|---|
| ARIMA | 13.363 | 0.879 | 0.892 |
| Comb(ETS,Theta) | 13.242 | 0.910 | 0.903 |
| Theta | 13.193 | 0.932 | 0.912 |
| ETS | 13.712 | 0.936 | 0.932 |
| Naive2 | 14.266 | 1.037 | 1.000 |
| SSA-2021-regla | 15.001 | 1.054 | 1.034 |
| SSA-2021 | 14.987 | 3.728 | 2.323 |

- series sin ciclos suficientes (regla usa Naive2): 187 (31.2%)
- OWA en series con ciclos suficientes: SSA-2021 1.072, SSA-2021-regla 1.072, Theta 0.919
- OWA en series sin ciclos suficientes: SSA-2021 10.433, SSA-2021-regla 1.000, Theta 0.909
- SSA-2021-regla gana a Theta en 42.6% de las series

