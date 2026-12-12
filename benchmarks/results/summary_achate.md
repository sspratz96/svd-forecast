# Experimento: idea del achate (generado por benchmarks/summarize.py achate)

Chequeo: máx. diferencia SSA-2021 vs benchmark principal = 0.00e+00

## Banco curado: MASE relativo a Theta

| series | SSA-2021 | Anclado-k3-SARIMA | Achate-k1 | Anclado-k2 | Anclado-k3 | Achate-k3 | Achate-k3-Procrustes | SNaive/Theta |
|---|---|---|---|---|---|---|---|---|
| a10 | 1.119 | 1.088 | 1.396 | 1.447 | 1.439 | 8.429 | 7.742 | 1.792 |
| airpassengers | 0.805 | 0.939 | 0.805 | 0.774 | 0.768 | 7.999 | 3.585 | 1.384 |
| auscafe | 0.809 | 0.716 | 0.887 | 0.901 | 0.880 | 18.913 | 1.508 | 1.768 |
| co2 | 1.276 | 1.163 | 2.941 | 2.941 | 2.940 | 44.348 | 15.495 | 3.115 |
| dax | 1.015 | 1.014 | 1.425 | 1.466 | 1.467 | 3.091 | 2.204 | 1.040 |
| gasoline | 1.129 | 1.121 | 1.295 | 1.308 | 1.324 | 3.060 | 5.007 | 1.238 |
| lynx | 0.435 | 0.693 | 0.411 | 0.596 | 0.614 | 0.659 | 0.599 | 0.433 |
| nile | 0.887 | 1.361 | 1.075 | 1.071 | 1.292 | 1.287 | 1.316 | 1.267 |
| nottem | 0.979 | 1.029 | 0.998 | 1.023 | 1.085 | 7.948 | 5.075 | 1.441 |
| sunspots | 1.096 | 1.168 | 1.386 | 1.584 | 1.302 | 3.392 | 1.512 | 1.152 |
| taylor | 1.013 | 1.317 | 1.702 | 2.350 | 2.260 | 6.659 | 20.509 | 0.731 |
| usaccdeaths | 1.727 | 1.078 | 1.078 | 1.078 | 1.078 | 1.078 | 1.078 | 0.942 |
| vic_elec | 0.831 | 0.833 | 0.824 | 0.871 | 0.832 | 1.889 | 1.830 | 1.065 |

Media geométrica: SSA-2021 0.966, Anclado-k3-SARIMA 1.020, Achate-k1 1.132, Anclado-k2 1.218, Anclado-k3 1.215, Achate-k3 4.288, Achate-k3-Procrustes 3.022, SNaive/Theta 1.209

## M4 Hourly · 414 series

| método | smape | mase | owa | fallback_% | flips_por_serie |
|---|---|---|---|---|---|
| Hankel-Reg | 11.340 | 0.876 | 0.491 | — | — |
| SSA-2021 | 11.634 | 0.910 | 0.506 | 0.000 | 0.000 |
| Anclado-k3-SARIMA | 11.916 | 0.939 | 0.520 | 0.000 | 0.000 |
| SSA | 12.449 | 1.000 | 0.547 | — | — |
| SNaive | 13.912 | 1.193 | 0.628 | — | — |
| Anclado-k3 | 13.813 | 1.215 | 0.629 | 0.000 | 0.000 |
| Anclado-k2 | 13.978 | 1.319 | 0.656 | 0.000 | 0.000 |
| Achate-k1 | 13.775 | 1.980 | 0.788 | 0.000 | 0.000 |
| ETS | 17.192 | 1.606 | 0.803 | — | — |
| Naive2 | 18.383 | 2.395 | 1.000 | — | — |
| Theta | 18.156 | 2.456 | 1.007 | — | — |
| Achate-k3 | 27.596 | 3.767 | 1.537 | 15.459 | 0.408 |
| Achate-k3-Procrustes | 28.508 | 7.892 | 2.423 | 3.623 | 0.000 |
- Anclado-k3-SARIMA / SSA-2021 (MASE por serie, 414 series sin respaldo): mediana 1.010, p10 0.873, p90 1.234
- Achate-k1 gana a SSA-2021 en 25.8% de las series
- Achate-k1 gana a SNaive en 38.6% de las series
- SSA-2021 gana a SNaive en 72.0% de las series
- Achate-k3-Procrustes gana a Achate-k3 en 40.3% de las series
- Anclado-k2 gana a Achate-k1 en 56.3% de las series
- Anclado-k3 gana a Achate-k1 en 55.8% de las series
- Anclado-k2 gana a SSA-2021 en 23.4% de las series
- Anclado-k2 gana a SNaive en 57.7% de las series
- Anclado-k3 gana a SNaive en 54.6% de las series
- Anclado-k3-SARIMA gana a Anclado-k3 en 73.9% de las series
- Anclado-k3-SARIMA gana a SSA-2021 en 45.9% de las series

## M4 Weekly · 359 series

| método | smape | mase | owa | fallback_% | flips_por_serie |
|---|---|---|---|---|---|
| Hankel-Reg | 8.024 | 2.708 | 0.926 | — | — |
| ETS | 8.706 | 2.548 | 0.934 | — | — |
| Theta | 9.199 | 2.604 | 0.971 | — | — |
| Naive2 | 9.161 | 2.777 | 1.000 | — | — |
| SSA | 9.886 | 3.235 | 1.122 | — | — |
| Anclado-k3-SARIMA | 9.654 | 3.331 | 1.127 | 18.384 | 0.000 |
| SSA-2021 | 11.481 | 3.267 | 1.215 | 0.000 | 0.000 |
| Anclado-k2 | 11.548 | 4.842 | 1.502 | 18.106 | 0.000 |
| Achate-k1 | 11.750 | 4.792 | 1.504 | 0.000 | 0.000 |
| Anclado-k3 | 11.617 | 4.845 | 1.506 | 18.106 | 0.000 |
| Achate-k3-Procrustes | 18.779 | 8.489 | 2.553 | 20.056 | 0.000 |
| Achate-k3 | 29.780 | 19.940 | 5.215 | 22.563 | 0.136 |
- Anclado-k3-SARIMA / SSA-2021 (MASE por serie, 293 series sin respaldo): mediana 1.012, p10 0.809, p90 1.472
- Achate-k1 gana a SSA-2021 en 36.8% de las series
- Achate-k3-Procrustes gana a Achate-k3 en 55.7% de las series
- Anclado-k2 gana a Achate-k1 en 46.2% de las series
- Anclado-k3 gana a Achate-k1 en 45.7% de las series
- Anclado-k2 gana a SSA-2021 en 34.5% de las series
- Anclado-k3-SARIMA gana a Anclado-k3 en 57.4% de las series
- Anclado-k3-SARIMA gana a SSA-2021 en 50.7% de las series

## M4 Monthly · muestra 599

| método | smape | mase | owa | fallback_% | flips_por_serie |
|---|---|---|---|---|---|
| Theta | 13.034 | 0.933 | 0.890 | — | — |
| ETS | 13.650 | 0.936 | 0.912 | — | — |
| Hankel-Reg | 14.296 | 1.034 | 0.981 | — | — |
| SSA-2021 | 11.844 | 1.227 | 0.991 | 0.000 | 0.000 |
| Naive2 | 14.745 | 1.042 | 1.000 | — | — |
| Anclado-k3-SARIMA | 15.673 | 1.080 | 1.050 | 31.052 | 0.000 |
| SNaive | 16.031 | 1.228 | 1.133 | — | — |
| SSA | 17.249 | 1.268 | 1.193 | — | — |
| Achate-k1 | 16.680 | 1.357 | 1.217 | 22.204 | 0.000 |
| Anclado-k3 | 16.940 | 1.357 | 1.226 | 28.214 | 0.000 |
| Anclado-k2 | 17.035 | 1.374 | 1.237 | 27.212 | 0.000 |
| Achate-k3 | 22.004 | 2.144 | 1.775 | 62.771 | 1.289 |
| Achate-k3-Procrustes | 23.780 | 2.343 | 1.931 | 36.394 | 0.000 |
- Anclado-k3-SARIMA / SSA-2021 (MASE por serie, 413 series sin respaldo): mediana 1.073, p10 0.741, p90 1.600
- Achate-k1 gana a SSA-2021 en 29.4% de las series
- Achate-k1 gana a SNaive en 49.1% de las series
- SSA-2021 gana a SNaive en 52.3% de las series
- Achate-k3-Procrustes gana a Achate-k3 en 28.5% de las series
- Anclado-k2 gana a Achate-k1 en 25.0% de las series
- Anclado-k3 gana a Achate-k1 en 26.0% de las series
- Anclado-k2 gana a SSA-2021 en 28.4% de las series
- Anclado-k2 gana a SNaive en 47.7% de las series
- Anclado-k3 gana a SNaive en 48.6% de las series
- Anclado-k3-SARIMA gana a Anclado-k3 en 46.6% de las series
- Anclado-k3-SARIMA gana a SSA-2021 en 32.6% de las series
