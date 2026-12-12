# Roadmap

Ordenado por prioridad. El criterio: primero demostrar valor sobre datos
reales, después refinar. Estado actualizado en diciembre de 2026 tras el
benchmark público (`benchmark.md`).

## P0 — Validación sobre datos reales
- [x] Banco de series públicas por propiedad + M4 + panel retail
      (`svdforecast.datasets`, `investigacion_series.md`).
- [x] Backtesting rolling-origin contra naive, naive estacional, Naive2,
      ETS, Theta, ARIMA y combinaciones (`benchmarks/run_benchmark.py`).
- [x] Decisión go/no-go sobre datos públicos: **go para series largas y
      muy estacionales (alta frecuencia) y como miembro de una
      combinación; no-go como método único en series mensuales cortas.**
- [ ] Conseguir la serie de demanda real (el `Lol.xlsx` original o una
      extracción nueva) y correr el mismo benchmark. Definir granularidad:
      los resultados sugieren que **diaria u horaria** favorece al método
      mucho más que mensual.

## P1 — Robustez del método
- [x] Selección automática de `L`, `k` y transformación por validación
      (`ssa_auto_forecast`, `page_auto_forecast`). La ablación mostró que
      la regla exacta de selección importa poco (±5%).
- [ ] Intervalos de pronóstico (bootstrap sobre residuos SSA).
- [ ] Manejo de calendario: feriados y quiebres (`vic_elec` muestra que
      ningún método univariado los captura).
- [ ] Probar SSA vectorial (V-forecasting) y la variante de regresión con
      regularización ridge en vez de truncación dura.

- [x] Idea del achate (2021) desarrollada y evaluada (`idea_achate.md`):
      funciona para k = 1 y, anclada en u₁, para k ≥ 2 (OWA Hourly 0,629);
      la versión con todos los pares falla por filtración del subespacio.
- [x] Pronosticar el reparto βⱼ con SARIMA: converge a `SSA-2021`
      (OWA Hourly 0,520 vs 0,506; razón mediana por serie 1,01).
- [ ] Probar `SSA-2021` y `Achate-k1` como miembros de una combinación.
- [x] Selección automática de `w`, `k` y orden SARIMA para `SSA-2021`
      (`segment_svd_auto_forecast`): mejora poco en Hourly (0,500), empeora
      en series cortas. La configuración fija queda como default.
- [x] Promediar las 3 mejores configuraciones de `SSA-2021`: no cambia el
      cuadro (Hourly 0,496; peor en Weekly y el curado).
- [x] Validar en una muestra M4 Monthly nueva la regla 'método 2021 fijo
      con ≥ 8 ciclos, Naive2 con menos': cumple el criterio pre-registrado
      (1,034 vs 2,323), pero sigue sin competir en datos mensuales.

- [x] Análisis de complejidad (`complejidad.md`): AR-OLS iguala o supera a
      las variantes SVD; la restricción de rango no aporta al pronóstico.
- [ ] AR-OLS con ventana fija (sin validación) para medir cuánto aporta la
      selección automática.
- [ ] Confirmar el resultado de AR-OLS en Weekly (0,746) en otra muestra.

- [x] Vuelco, etapa 1 (`transformacion.md`): la SVD como transformación
      mejora a ETS ~39% en alta frecuencia (confirmado en datos no vistos);
      no ayuda en mensual; la versión robusta no aporta.
- [x] Probar la transformación en series reales de alta frecuencia fuera
      de M4: se confirma con ETS y ARIMA (efecto menor que en M4).
- [ ] Pre-registrar y confirmar que la SVD robusta es mejor en series reales
      de demanda (exploratorio: fue la mejor versión de ETS, Theta y ARIMA en el
      agregado de las 5 series de demanda).
- [ ] Etapa 2: diagnóstico SVD para elegir la estructura del modelo
      (tendencia, estacionalidades) frente a la selección por AIC.
- [ ] Elegir k por datos (hoy fijo en 3) y combinar SVD con STL.

## P2 — Extensión natural del enfoque
- [x] **mSSA cross-seccional** (`mssa_forecast`): en el panel de retail
      gana al SSA univariado en 81% de las series, pero no a ETS.
- [ ] Probar mSSA en un panel de **alta frecuencia** (ventas diarias por
      tienda × SKU, tipo M5), donde se combinan las dos condiciones que
      favorecen al método.
- [ ] Combinación ETS + mSSA en el panel de retail.
- [ ] Comparar contra gradient boosting con features de calendario
      (benchmark fuerte y barato en retail).

## P3 — Ingeniería
- [x] `pyproject.toml` con dependencias completas.
- [x] CI simple (GitHub Actions: pytest).
- [x] Documentación con figuras y animaciones reproducibles
      (`benchmarks/make_figures.py`).
- [ ] Publicar resultados como dashboard interactivo.
