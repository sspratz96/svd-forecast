# Método 2021 automático (generado por benchmarks/summarize.py auto2021)

## Banco curado: MASE relativo a Theta

| series | SSA-2021 | SSA-2021-auto | SSA-2021-auto-top3 | Comb(ETS,Theta) | Comb(ETS,Theta,SSA) | Comb(ETS,Theta,SSA-2021-auto) | Comb(ETS,Theta,SSA-2021-auto-top3) | ARIMA |
|---|---|---|---|---|---|---|---|---|
| a10 | 1.119 | 0.968 | 1.138 | 1.027 | 0.935 | 0.958 | 1.002 | 1.107 |
| airpassengers | 0.805 | 1.085 | 1.069 | 1.109 | 0.626 | 1.085 | 1.079 | 1.079 |
| auscafe | 0.809 | 0.903 | 0.892 | 0.814 | 0.982 | 0.713 | 0.724 | 1.077 |
| co2 | 1.276 | 1.270 | 1.267 | 0.994 | 0.893 | 0.975 | 0.977 | 0.789 |
| dax | 1.015 | 1.275 | 1.275 | 1.014 | 0.884 | 1.026 | 1.026 | 0.881 |
| gasoline | 1.129 | 1.214 | 1.122 | 0.983 | 1.024 | 1.001 | 0.980 | — |
| lynx | 0.435 | 0.967 | 0.962 | 0.912 | 0.655 | 0.905 | 0.904 | 0.302 |
| nile | 0.887 | 1.267 | 1.267 | 0.946 | 1.011 | 1.035 | 1.035 | 1.063 |
| nottem | 0.979 | 0.983 | 0.985 | 0.980 | 0.958 | 0.976 | 0.980 | 0.984 |
| sunspots | 1.096 | 1.082 | 1.111 | 0.852 | 0.825 | 0.787 | 0.797 | — |
| taylor | 1.013 | 1.006 | 0.999 | 0.729 | 0.680 | 0.714 | 0.727 | — |
| usaccdeaths | 1.727 | 1.078 | 1.078 | 0.871 | 1.276 | 0.705 | 0.705 | 0.747 |
| vic_elec | 0.831 | 0.821 | 0.814 | 0.799 | 0.864 | 0.777 | 0.776 | 0.935 |

Media geométrica (13 series; ARIMA solo 10): SSA-2021 0.966, SSA-2021-auto 1.061, SSA-2021-auto-top3 1.066, Comb(ETS,Theta) 0.919, Comb(ETS,Theta,SSA) 0.877, Comb(ETS,Theta,SSA-2021-auto) 0.887, Comb(ETS,Theta,SSA-2021-auto-top3) 0.891, ARIMA 0.850

## M4 Hourly · 414 series

| método | smape | mase | owa |
|---|---|---|---|
| Hankel-Reg | 11.340 | 0.876 | 0.491 |
| SSA-2021-auto-top3 | 11.458 | 0.883 | 0.496 |
| SSA-2021-auto | 11.537 | 0.892 | 0.500 |
| SSA-2021 | 11.634 | 0.910 | 0.506 |
| SSA | 12.449 | 1.000 | 0.547 |
| SNaive | 13.912 | 1.193 | 0.628 |
| Comb(ETS,Theta,SSA) | 13.647 | 1.390 | 0.661 |
| Comb(ETS,Theta,SSA-2021-auto) | 14.244 | 1.427 | 0.685 |
| Comb(ETS,Theta,SSA-2021-auto-top3) | 14.255 | 1.428 | 0.686 |
| ETS | 17.192 | 1.606 | 0.803 |
| Comb(ETS,Theta) | 16.645 | 1.854 | 0.840 |
| Naive2 | 18.383 | 2.395 | 1.000 |
| Theta | 18.156 | 2.456 | 1.007 |
- SSA-2021-auto gana a SSA-2021 en 54.3% de las series
- SSA-2021-auto gana a SNaive en 71.7% de las series
- SSA-2021-auto gana a Hankel-Reg en 49.0% de las series
- Comb(ETS,Theta,SSA-2021-auto) gana a Comb(ETS,Theta) en 86.2% de las series
- SSA-2021-auto-top3 gana a SSA-2021-auto en 50.2% de las series
- SSA-2021-auto-top3 gana a SSA-2021 en 57.0% de las series
- SSA-2021-auto-top3 gana a Hankel-Reg en 48.8% de las series
- Comb(ETS,Theta,SSA-2021-auto-top3) gana a Comb(ETS,Theta) en 88.2% de las series
- OWA en series con >= 8 ciclos (n=414): SSA-2021 0.506, SSA-2021-auto 0.500, SSA-2021-auto-top3 0.496
- top3: configuraciones promediadas por serie, media 3.00
- respaldo Naive2: 0.0% · w elegido: {24: 0.7, 48: 0.3} · k: {1: 0.23, 2: 0.11, 3: 0.14, 4: 0.15, 5: 0.37} · orden: {'(1, 1, 1)': 0.65, '(0, 1, 0)': 0.21, '(0, 1, 1)': 0.15}

## M4 Weekly · 359 series

| método | smape | mase | owa |
|---|---|---|---|
| Comb(ETS,Theta,SSA) | 7.979 | 2.399 | 0.867 |
| ARIMA | 8.424 | 2.268 | 0.868 |
| Comb(ETS,Theta,SSA-2021-auto) | 8.791 | 2.417 | 0.915 |
| Comb(ETS,Theta,SSA-2021-auto-top3) | 8.859 | 2.431 | 0.921 |
| Hankel-Reg | 8.024 | 2.708 | 0.926 |
| Comb(ETS,Theta) | 8.767 | 2.498 | 0.928 |
| ETS | 8.706 | 2.548 | 0.934 |
| Theta | 9.199 | 2.604 | 0.971 |
| Naive2 | 9.161 | 2.777 | 1.000 |
| SSA | 9.886 | 3.235 | 1.122 |
| SSA-2021-auto | 10.842 | 3.091 | 1.148 |
| SSA-2021-auto-top3 | 10.859 | 3.132 | 1.157 |
| SSA-2021 | 11.481 | 3.267 | 1.215 |
- SSA-2021-auto gana a SSA-2021 en 51.0% de las series
- SSA-2021-auto gana a Hankel-Reg en 42.9% de las series
- Comb(ETS,Theta,SSA-2021-auto) gana a Comb(ETS,Theta) en 57.1% de las series
- SSA-2021-auto-top3 gana a SSA-2021-auto en 39.8% de las series
- SSA-2021-auto-top3 gana a SSA-2021 en 56.3% de las series
- SSA-2021-auto-top3 gana a Hankel-Reg en 43.2% de las series
- Comb(ETS,Theta,SSA-2021-auto-top3) gana a Comb(ETS,Theta) en 58.5% de las series
- OWA en series con >= 8 ciclos (n=294): SSA-2021 1.116, SSA-2021-auto 1.186, SSA-2021-auto-top3 1.195
- OWA en series con respaldo Naive2 (n=65): SSA-2021 1.678, SSA-2021-auto 1.000, SSA-2021-auto-top3 1.000
- top3: configuraciones promediadas por serie, media 3.00
- respaldo Naive2: 18.1% · w elegido: {13: 1.0} · k: {1: 0.31, 2: 0.12, 3: 0.14, 4: 0.17, 5: 0.26} · orden: {'(1, 1, 1)': 0.43, '(0, 1, 0)': 0.32, '(0, 1, 1)': 0.26}

## M4 Monthly · muestra 599

| método | smape | mase | owa |
|---|---|---|---|
| ARIMA | 13.065 | 0.885 | 0.868 |
| Comb(ETS,Theta) | 13.037 | 0.914 | 0.880 |
| Comb(ETS,Theta,SSA) | 13.060 | 0.929 | 0.889 |
| Theta | 13.034 | 0.933 | 0.890 |
| Comb(ETS,Theta,SSA-2021-auto) | 13.228 | 0.935 | 0.897 |
| Comb(ETS,Theta,SSA-2021-auto-top3) | 13.226 | 0.935 | 0.897 |
| ETS | 13.650 | 0.936 | 0.912 |
| Hankel-Reg | 14.296 | 1.034 | 0.981 |
| SSA-2021 | 11.844 | 1.227 | 0.991 |
| Naive2 | 14.745 | 1.042 | 1.000 |
| SSA-2021-auto-top3 | 15.190 | 1.106 | 1.046 |
| SSA-2021-auto | 15.252 | 1.108 | 1.049 |
| SNaive | 16.031 | 1.228 | 1.133 |
| SSA | 17.249 | 1.268 | 1.193 |
- SSA-2021-auto gana a SSA-2021 en 36.6% de las series
- SSA-2021-auto gana a SNaive en 64.6% de las series
- SSA-2021-auto gana a Hankel-Reg en 42.9% de las series
- Comb(ETS,Theta,SSA-2021-auto) gana a Comb(ETS,Theta) en 46.4% de las series
- SSA-2021-auto-top3 gana a SSA-2021-auto en 34.4% de las series
- SSA-2021-auto-top3 gana a SSA-2021 en 37.4% de las series
- SSA-2021-auto-top3 gana a Hankel-Reg en 43.6% de las series
- Comb(ETS,Theta,SSA-2021-auto-top3) gana a Comb(ETS,Theta) en 46.2% de las series
- OWA en series con >= 8 ciclos (n=403): SSA-2021 1.036, SSA-2021-auto 1.090, SSA-2021-auto-top3 1.083
- OWA en series con respaldo Naive2 (n=196): SSA-2021 1.634, SSA-2021-auto 1.000, SSA-2021-auto-top3 1.000
- top3: configuraciones promediadas por serie, media 3.00
- respaldo Naive2: 32.7% · w elegido: {12: 0.66, 18: 0.2, 24: 0.14} · k: {1: 0.41, 2: 0.2, 3: 0.17, 4: 0.1, 5: 0.12} · orden: {'(1, 1, 1)': 0.45, '(0, 1, 1)': 0.32, '(0, 1, 0)': 0.23}
