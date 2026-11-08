# Roadmap

Ordenado por prioridad. El criterio: primero demostrar valor sobre datos
reales, después refinar.

## P0 — Validación sobre datos reales
- [ ] Conseguir la serie de demanda real (el `Lol.xlsx` original o una
      extracción nueva). Definir granularidad (diaria/semanal) y periodo
      estacional `m`.
- [ ] Correr `rolling_backtest` con ≥5 folds comparando: naive,
      seasonal naive, `ssa_forecast`, `segment_svd_forecast` y un
      AutoARIMA de referencia (p. ej. `statsforecast`).
- [ ] Decisión go/no-go: si SSA no supera a seasonal naive en MASE,
      el valor del enfoque está en la descomposición (análisis), no en
      el pronóstico.

## P1 — Robustez del método
- [ ] Selección automática de `L` y `k`: grid pequeño validado por
      backtesting, en lugar de inspección visual de perfiles.
- [ ] Intervalos de pronóstico (bootstrap sobre residuos SSA).
- [ ] Manejo de calendario: feriados y quiebres (la demanda de retail
      rara vez es una sinusoide limpia).

## P2 — Extensión natural del enfoque
- [ ] **SVD cross-seccional**: si existen datos tienda × SKU, la
      factorización de la matriz tiendas×tiempo (o SKU×tiempo) es donde
      la SVD aporta más que en una serie univariada: pronosticar los
      factores comunes y reconstruir por tienda. Es la evolución más
      prometedora del trabajo original.
- [ ] Comparar contra gradient boosting con features de calendario
      (benchmark fuerte y barato en retail).

## P3 — Ingeniería
- [ ] `pyproject.toml` con build completo y publicación interna
      (`pip install -e .` ya funciona con el layout actual).
- [ ] CI simple (GitHub Actions: pytest + ruff).
- [ ] Notebook demo renderizado para documentación (hoy el demo es
      `examples/demo.py`).
