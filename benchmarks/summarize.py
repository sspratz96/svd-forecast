"""Tablas en markdown a partir de los CSV de ``benchmarks/results/``.

Todas las cifras de ``docs/benchmark.md`` salen de aquí: si se vuelve a
correr el benchmark, regenerar con

    python benchmarks/summarize.py > benchmarks/results/summary.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT / "benchmarks"))
from make_figures import CURATED_ORDER, M4_SUITES, _geo, curated_table, m4_table  # noqa: E402


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = [df.index.name or ""] + list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, *row in df.itertuples(index=True, name=None):
        vals = [str(int(v)) if isinstance(v, (int, np.integer)) else
                fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                else ("—" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        out.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(out)


def curated():
    d = pd.read_csv(RES / "curated_metrics.csv")
    t = curated_table()[CURATED_ORDER]
    print("## Banco curado: MASE promedio por serie (rolling-origin)\n")
    print(md(t))
    rel = t.div(t["Theta"], axis=0)
    common = rel.dropna()
    summ = pd.DataFrame({  # noqa: E501
        "geo_rel_theta_comun": common.apply(_geo),
        "geo_rel_theta_todas": rel.apply(_geo),
        "series_disponibles": rel.notna().sum(),
        "gana_a_theta": (rel < 1).sum(),
        "seg_por_fold": d.groupby("method").seconds.mean(),
    }).loc[CURATED_ORDER].sort_values("geo_rel_theta_comun")
    for c in ("series_disponibles", "gana_a_theta"):
        summ[c] = summ[c].astype("int64")
    summ.index.name = "método"
    print(f"\n### Resumen (subconjunto común = {len(common)} series)\n")
    print(md(summ))
    best = t.idxmin(axis=1)
    print("\n### Mejor método por serie\n")
    print(md(pd.DataFrame({"mejor": best, "MASE": t.min(axis=1)}), "{:.3f}"))


def m4():
    for s, title in M4_SUITES:
        if not (RES / f"{s}_metrics.csv").exists():
            continue
        g = m4_table(s)
        g.index.name = "método"
        print(f"\n## M4 {title}\n")
        print(md(g))
        d = pd.read_csv(RES / f"{s}_metrics.csv")
        t = d.pivot_table(index="series", columns="method", values="mase")
        for a, b in [("SSA", "Theta"), ("SSA", "ETS"), ("Comb(ETS,Theta,SSA)", "Comb(ETS,Theta)")]:
            if a in t and b in t:
                w = (t[a] < t[b]).mean()
                print(f"\n- {a} gana a {b} en {100 * w:.1f}% de las series")
        if "SSA" in d.method.values:
            p = d[d.method == "SSA"].params.dropna()
            p = p[p != ""].apply(json.loads)
            print(f"- SSA: transformación log elegida en {100 * np.mean([x.get('transform') == 'log' for x in p]):.0f}% "
                  f"de las series; k mediano = {np.median([x['k'] for x in p if 'k' in x]):.0f}")


def m4_hourly_split(threshold: float = 0.999):
    """M4 Hourly separado por fuerza estacional: ¿el resultado depende de las series casi deterministas?"""
    from make_figures import _seasonal_strength
    from svdforecast import datasets as D

    if not (RES / "m4_hourly_metrics.csv").exists():
        return
    H = D.load_m4("Hourly")
    fs = pd.Series({x["id"]: _seasonal_strength(x["train"], 24) for x in H})
    d = pd.read_csv(RES / "m4_hourly_metrics.csv")
    t = d.pivot_table(index="series", columns="method", values="mase")
    cols = ["SNaive", "ETS", "Theta", "Comb(ETS,Theta)", "Page-SVD", "Hankel-Reg", "SSA", "Comb(ETS,Theta,SSA)"]
    rows = {}
    for name, idx in [(f"fuerza > {threshold}", fs[fs > threshold].index), (f"fuerza <= {threshold}", fs[fs <= threshold].index)]:
        r = t.loc[idx, cols].mean()
        r["n_series"] = len(idx)
        rows[name] = r
    out = pd.DataFrame(rows).T
    out["n_series"] = out["n_series"].astype("int64")
    out.index.name = "grupo"
    print(f"\n### M4 Hourly: MASE medio según fuerza estacional (STL)\n")
    print(md(out))


def retail():
    if not (RES / "retail_metrics.csv").exists():
        return
    d = pd.read_csv(RES / "retail_metrics.csv")
    t = d.groupby(["series", "method"]).mase.mean().unstack()
    rel = t.div(t["SNaive"], axis=0)
    out = pd.DataFrame({
        "MASE_medio": t.mean(),
        "geo_rel_snaive": rel.apply(_geo),
        "gana_a_SSA_univariado_%": 100 * (t.lt(t["SSA"], axis=0)).mean(),
    }).sort_values("geo_rel_snaive")
    out.index.name = "método"
    print(f"\n## Retail Australia ({t.shape[0]} series, 3 folds x 12 meses)\n")
    print(md(out))
    p = d[d.method.str.startswith("mSSA")].groupby(["method", "fold"]).params.first()
    print("\nParámetros mSSA elegidos por fold:\n")
    for (m, f), v in p.items():
        print(f"- {m} fold {f}: {v}")




ACHATE = ["SSA-2021", "Anclado-k3-SARIMA", "Achate-k1", "Anclado-k2", "Anclado-k3", "Achate-k3", "Achate-k3-Procrustes"]


def achate():
    """Experimento del achate: mismas series y cortes que el benchmark principal."""
    print("# Experimento: idea del achate (generado por benchmarks/summarize.py achate)\n")
    a = pd.read_csv(RES / "achate_curated_metrics.csv")
    t = a.pivot_table(index="series", columns="method", values="mase", aggfunc="mean")[ACHATE]
    base = curated_table()
    # consistencia: el SSA-2021 de este experimento debe coincidir con el del benchmark
    diff = float(np.nanmax(np.abs(t["SSA-2021"] - base["SSA-2021"])))
    print(f"Chequeo: máx. diferencia SSA-2021 vs benchmark principal = {diff:.2e}\n")
    rel = t.div(base["Theta"], axis=0)
    rel["SNaive/Theta"] = base["SNaive"] / base["Theta"]
    print("## Banco curado: MASE relativo a Theta\n")
    print(md(rel))
    g = rel.apply(_geo)
    print("\nMedia geométrica: " + ", ".join(f"{k} {v:.3f}" for k, v in g.items()))
    for s, title in M4_SUITES:
        f = RES / f"achate_{s}_metrics.csv"
        if not f.exists():
            continue
        d = pd.concat([pd.read_csv(RES / f"{s}_metrics.csv"), pd.read_csv(f)])
        gg = d.groupby("method")[["smape", "mase"]].mean()
        gg["owa"] = 0.5 * (gg.smape / gg.loc["Naive2", "smape"] + gg.mase / gg.loc["Naive2", "mase"])
        ach = pd.read_csv(f)
        gg["fallback_%"] = 100 * ach.groupby("method").params.apply(lambda p: p.str.contains("fallback", na=False).mean())
        gg["flips_por_serie"] = ach.groupby("method").params.apply(
            lambda p: np.mean([json.loads(x).get("flips", 0) for x in p if isinstance(x, str) and x.startswith("{")]))
        keep = ["Naive2", "SNaive", "ETS", "Theta", "SSA", "Hankel-Reg"] + ACHATE
        gg = gg.loc[[m for m in keep if m in gg.index]].sort_values("owa")
        gg.index.name = "método"
        print(f"\n## M4 {title}\n")
        print(md(gg, "{:.3f}"))
        tt = d.pivot_table(index="series", columns="method", values="mase")
        # equivalencia: ¿la versión anclada con SARIMA pronostica lo mismo que SSA-2021?
        pf = RES / f"achate_{s}_preds_corr.csv"
        if "Anclado-k3-SARIMA" in tt and "SSA-2021" in tt:
            x = ach[ach.method == "Anclado-k3-SARIMA"]
            ok = x[~x.params.str.contains("fallback", na=False)].series
            rel = (tt.loc[ok, "Anclado-k3-SARIMA"] / tt.loc[ok, "SSA-2021"])
            print(f"- Anclado-k3-SARIMA / SSA-2021 (MASE por serie, {len(ok)} series sin respaldo): "
                  f"mediana {rel.median():.3f}, p10 {rel.quantile(0.1):.3f}, p90 {rel.quantile(0.9):.3f}")
        for x, y in [("Achate-k1", "SSA-2021"), ("Achate-k1", "SNaive"), ("SSA-2021", "SNaive"),
                     ("Achate-k3-Procrustes", "Achate-k3"), ("Anclado-k2", "Achate-k1"),
                     ("Anclado-k3", "Achate-k1"), ("Anclado-k2", "SSA-2021"), ("Anclado-k2", "SNaive"), ("Anclado-k3", "SNaive"), ("Anclado-k3-SARIMA", "Anclado-k3"),
                     ("Anclado-k3-SARIMA", "SSA-2021")]:
            if x in tt and y in tt:
                print(f"- {x} gana a {y} en {100 * (tt[x] < tt[y]).mean():.1f}% de las series")


def auto2021():
    """Método 2021 con selección automática vs fijo, y como miembro de combinación."""
    print("# Método 2021 automático (generado por benchmarks/summarize.py auto2021)\n")
    a = pd.read_csv(RES / "auto2021_curated_metrics.csv")
    t = pd.concat([curated_table(), a.pivot_table(index="series", columns="method", values="mase", aggfunc="mean")], axis=1)
    cols = ["SSA-2021", "SSA-2021-auto", "SSA-2021-auto-top3", "Comb(ETS,Theta)", "Comb(ETS,Theta,SSA)",
            "Comb(ETS,Theta,SSA-2021-auto)", "Comb(ETS,Theta,SSA-2021-auto-top3)", "ARIMA"]
    rel = t[cols].div(t["Theta"], axis=0)
    print("## Banco curado: MASE relativo a Theta\n")
    print(md(rel))
    print("\nMedia geométrica (13 series; ARIMA solo 10): " + ", ".join(f"{k} {v:.3f}" for k, v in rel.apply(_geo).items()))
    for s_, title in M4_SUITES:
        f = RES / f"auto2021_{s_}_metrics.csv"
        if not f.exists():
            continue
        parts = [pd.read_csv(RES / f"{s_}_metrics.csv"), pd.read_csv(f)]
        if (RES / f"achate_{s_}_metrics.csv").exists():
            ach = pd.read_csv(RES / f"achate_{s_}_metrics.csv")
            parts.append(ach[ach.method == "SSA-2021"])
        d = pd.concat(parts)
        gg = d.groupby("method")[["smape", "mase"]].mean()
        gg["owa"] = 0.5 * (gg.smape / gg.loc["Naive2", "smape"] + gg.mase / gg.loc["Naive2", "mase"])
        keep = ["Naive2", "SNaive", "ETS", "Theta", "ARIMA", "SSA", "Hankel-Reg", "SSA-2021", "SSA-2021-auto",
                "SSA-2021-auto-top3", "Comb(ETS,Theta)", "Comb(ETS,Theta,SSA)", "Comb(ETS,Theta,SSA-2021-auto)",
                "Comb(ETS,Theta,SSA-2021-auto-top3)"]
        gg = gg.loc[[m for m in keep if m in gg.index]].sort_values("owa")
        gg.index.name = "método"
        print(f"\n## M4 {title}\n")
        print(md(gg))
        tt = d.pivot_table(index="series", columns="method", values="mase")
        for x, y in [("SSA-2021-auto", "SSA-2021"), ("SSA-2021-auto", "SNaive"), ("SSA-2021-auto", "Hankel-Reg"),
                     ("Comb(ETS,Theta,SSA-2021-auto)", "Comb(ETS,Theta)"),
                     ("SSA-2021-auto-top3", "SSA-2021-auto"), ("SSA-2021-auto-top3", "SSA-2021"),
                     ("SSA-2021-auto-top3", "Hankel-Reg"),
                     ("Comb(ETS,Theta,SSA-2021-auto-top3)", "Comb(ETS,Theta)")]:
            if x in tt and y in tt:
                print(f"- {x} gana a {y} en {100 * (tt[x] < tt[y]).mean():.1f}% de las series")
        p = pd.read_csv(f)
        # ¿la diferencia viene de la selección o del respaldo Naive2? separar por grupo
        fbs = set(p[(p.method == "SSA-2021-auto") & p.params.str.contains("fallback", na=False)].series)
        for lab, mask in [("con >= 8 ciclos", ~d.series.isin(fbs)), ("con respaldo Naive2", d.series.isin(fbs))]:
            sub = d[mask].groupby("method")[["smape", "mase"]].mean()
            if "Naive2" not in sub.index or sub.empty:
                continue
            o = 0.5 * (sub.smape / sub.loc["Naive2", "smape"] + sub.mase / sub.loc["Naive2", "mase"])
            n_s = d[mask].series.nunique()
            vals = ", ".join(f"{mm} {o[mm]:.3f}" for mm in ["SSA-2021", "SSA-2021-auto", "SSA-2021-auto-top3"] if mm in o)
            print(f"- OWA en series {lab} (n={n_s}): {vals}")
        top3 = p[p.method == "SSA-2021-auto-top3"].params.apply(json.loads)
        n_cfg = [len(x["configs"]) for x in top3 if "configs" in x]
        if n_cfg:
            print(f"- top3: configuraciones promediadas por serie, media {np.mean(n_cfg):.2f}")
        p = p[p.method == "SSA-2021-auto"].params.apply(json.loads)
        fb = np.mean(["fallback" in x for x in p])
        ok = [x for x in p if "fallback" not in x]
        ws = pd.Series([x["w"] for x in ok]).value_counts(normalize=True).round(2).to_dict()
        kk = pd.Series([x["k"] for x in ok]).value_counts(normalize=True).sort_index().round(2).to_dict()
        oo = pd.Series([str(tuple(x["order"])) for x in ok]).value_counts(normalize=True).round(2).to_dict()
        print(f"- respaldo Naive2: {100 * fb:.1f}% · w elegido: {ws} · k: {kk} · orden: {oo}")


def rule():
    """Regla 'método 2021 fijo o Naive2': desarrollo (semilla 2026) y validación (semilla 2027)."""
    print("# Validación de la regla (generado por benchmarks/summarize.py rule)\n")

    def owa_table(d):
        g = d.groupby("method")[["smape", "mase"]].mean()
        g["owa"] = 0.5 * (g.smape / g.loc["Naive2", "smape"] + g.mase / g.loc["Naive2", "mase"])
        return g

    dev = pd.concat([pd.read_csv(RES / "m4_monthly_metrics.csv"),
                     pd.read_csv(RES / "achate_m4_monthly_metrics.csv").query("method == 'SSA-2021'"),
                     pd.read_csv(RES / "rule_insample_m4_monthly_metrics.csv")])
    val = pd.read_csv(RES / "rule_validation_m4_monthly_metrics.csv")
    keep = ["Naive2", "ETS", "Theta", "ARIMA", "Comb(ETS,Theta)", "SSA-2021", "SSA-2021-regla"]
    for lab, d in [("Desarrollo: muestra semilla 2026", dev), ("Validación: muestra nueva semilla 2027", val)]:
        g = owa_table(d)
        g = g.loc[[m for m in keep if m in g.index]].sort_values("owa")
        g.index.name = "método"
        print(f"## {lab} ({d.series.nunique()} series)\n")
        print(md(g))
        r = d[d.method == "SSA-2021-regla"]
        short = set(r[r.params.str.contains("fallback", na=False)].series)
        print(f"\n- series sin ciclos suficientes (regla usa Naive2): {len(short)} ({100 * len(short) / r.series.nunique():.1f}%)")
        for glab, mask in [("con ciclos suficientes", ~d.series.isin(short)), ("sin ciclos suficientes", d.series.isin(short))]:
            sub = owa_table(d[mask])
            vals = ", ".join(f"{m} {sub.loc[m, 'owa']:.3f}" for m in ["SSA-2021", "SSA-2021-regla", "Theta"] if m in sub.index)
            print(f"- OWA en series {glab}: {vals}")
        tt = d.pivot_table(index="series", columns="method", values="mase")
        print(f"- SSA-2021-regla gana a Theta en {100 * (tt['SSA-2021-regla'] < tt['Theta']).mean():.1f}% de las series\n")


def complexity():
    """Costo (segundos por serie) y precisión (OWA) por método, más el control AR-OLS."""
    from make_figures import _cost_table

    print("# Complejidad (generado por benchmarks/summarize.py complexity)\n")
    keep = ["SNaive", "Naive2", "Theta", "ETS", "ARIMA", "Comb(ETS,Theta)", "AR-OLS", "Hankel-Reg", "SSA",
            "Page-SVD", "SSA-2021", "SSA-2021-auto", "Comb(ETS,Theta,SSA)"]
    for s_, title in M4_SUITES:
        g = _cost_table(s_)
        g = g.loc[[m for m in keep if m in g.index], ["owa", "seg_mediana"]].sort_values("owa")
        g.index.name = "método"
        print(f"## M4 {title}\n")
        print(md(g, "{:.4f}"))
        a = pd.read_csv(RES / f"complexity_{s_}_metrics.csv")
        t = pd.concat([a, pd.read_csv(RES / f"{s_}_metrics.csv")]).pivot_table(index="series", columns="method", values="mase")
        for ref in ["Hankel-Reg", "ARIMA", "ETS"]:
            if ref in t:
                r = t["AR-OLS"] / t[ref]
                print(f"- AR-OLS vs {ref}: gana en {100 * (r < 1).mean():.1f}% de las series, razón mediana {r.median():.3f}")
        print()
    c = pd.read_csv(RES / "complexity_curated_metrics.csv").groupby("series").mase.mean()
    t = curated_table()
    print(f"Banco curado, media geométrica vs Theta: AR-OLS {_geo(c / t['Theta']):.3f}, "
          f"Hankel-Reg {_geo(t['Hankel-Reg'] / t['Theta']):.3f}, SSA {_geo(t['SSA'] / t['Theta']):.3f}")


def transform():
    """Etapa 1 del vuelco: OWA por modelo y transformación, y evaluación de H1/H2."""
    print("# Etapa 1: la SVD como transformación (generado por benchmarks/summarize.py transform)\n")
    models = ["ETS", "Theta", "ARIMA", "AR-OLS"]
    trs = ["original", "stl", "subseries", "svd", "svd_robust"]
    for s_, title in [("m4_hourly", "M4 Hourly · 414 series"), ("m4_monthly", "M4 Monthly · muestra 599")]:
        f = RES / f"transform_{s_}_metrics.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        g = d.groupby("method")[["smape", "mase"]].mean()
        g["owa"] = 0.5 * (g.smape / g.loc["Naive2", "smape"] + g.mase / g.loc["Naive2", "mase"])
        tab = pd.DataFrame({tr: [g.owa.get(f"{m}|{tr}", np.nan) for m in models] for tr in trs}, index=models)
        tab.index.name = "modelo (OWA)"
        print(f"## {title}\n")
        print(md(tab))
        prm = d[d.method.str.contains("[|]svd$")].params.fillna("")
        na = prm.str.contains('"transform": "original"').mean()
        fb = d[d.method.str.contains("[|]")].groupby("method").params.apply(
            lambda p: 100 * p.fillna("").str.contains("fallback").mean())
        print(f"\n- Series donde la transformación no aplica (< 8 ciclos): {100 * na:.1f}%")
        print("- Respaldo Naive2 por pronóstico no plausible (%): " + ", ".join(
            f"{k} {v:.1f}" for k, v in fb.items() if v > 0) or "ninguno")
        t = d.pivot_table(index="series", columns="method", values="mase")
        for m in models:
            parts = []
            for ref in ["original", "stl", "subseries"]:
                a_, b_ = f"{m}|svd", f"{m}|{ref}"
                if a_ in t and b_ in t:
                    parts.append(f"vs {ref} gana {100 * (t[a_] < t[b_]).mean():.0f}%")
            print(f"- {m}|svd: " + ", ".join(parts))
        if s_ == "m4_hourly":
            ok = []
            for m in models:
                beats_orig = (m == "ARIMA") or tab.loc[m, "svd"] < tab.loc[m, "original"]
                if beats_orig and tab.loc[m, "svd"] < tab.loc[m, "stl"] and tab.loc[m, "svd"] < tab.loc[m, "subseries"]:
                    ok.append(m)
            print(f"\n**H1**: modelos donde svd mejora a original y le gana a stl y subseries: {ok or 'ninguno'} "
                  f"-> {'SE CUMPLE' if len(ok) >= 2 else 'NO SE CUMPLE'} (se requieren 2)")
            ok2 = [m for m in models if tab.loc[m, "svd_robust"] < tab.loc[m, "svd"]]
            print(f"**H2**: modelos donde svd_robust mejora a svd: {ok2 or 'ninguno'} "
                  f"-> {'SE CUMPLE' if len(ok2) >= 2 else 'NO SE CUMPLE'} (se requieren 2)\n")


def _transform_tab(d, models=("ETS", "Theta", "ARIMA", "AR-OLS"),
                   trs=("original", "stl", "subseries", "svd", "svd_robust")):
    g = d.groupby("method")[["smape", "mase"]].mean()
    g["owa"] = 0.5 * (g.smape / g.loc["Naive2", "smape"] + g.mase / g.loc["Naive2", "mase"])
    tab = pd.DataFrame({tr: [g.owa.get(f"{m}|{tr}", np.nan) for m in models] for tr in trs}, index=list(models))
    tab.index.name = "modelo (OWA)"
    return tab


def transform_confirm():
    """Confirmación pre-registrada de H1 (docs/transformacion.md)."""
    print("# Confirmación de H1 (generado por benchmarks/summarize.py transform_confirm)\n")
    parts = {k: RES / f"transform_confirm_{k}_metrics.csv" for k in ("hourly_prev", "electricity", "monthly_new")}
    have = {k: pd.read_csv(f) for k, f in parts.items() if f.exists()}
    if "hourly_prev" in have and "electricity" in have:
        pooled = pd.concat([have["hourly_prev"], have["electricity"]])
        tab = _transform_tab(pooled)
        n = pooled.groupby(["series", "fold"]).ngroups
        print(f"## Alta frecuencia, conjunto de confirmación ({n} pronósticos: M4 Hourly en orígenes anteriores + taylor + vic_elec)\n")
        print(md(tab))
        ok = [m for m in ("ETS", "ARIMA", "AR-OLS")
              if (m == "ARIMA" or tab.loc[m, "svd"] < tab.loc[m, "original"])
              and tab.loc[m, "svd"] < tab.loc[m, "stl"] and tab.loc[m, "svd"] < tab.loc[m, "subseries"]]
        print(f"\n**Confirmación de H1**: {ok or 'ninguno'} -> {'SE CONFIRMA' if len(ok) >= 2 else 'NO SE CONFIRMA'} (se requieren 2 de ETS, ARIMA, AR-OLS)\n")
        for k in ("hourly_prev", "electricity"):
            print(f"### Solo {k}\n")
            print(md(_transform_tab(have[k])))
            print()
    if "monthly_new" in have:
        print("## M4 Monthly, muestra nueva (semilla 2027; sin criterio)\n")
        print(md(_transform_tab(have["monthly_new"])))


def transform_external():
    """Confirmación externa pre-registrada (series reales de alta frecuencia fuera de M4)."""
    print("# Confirmación externa (generado por benchmarks/summarize.py transform_external)\n")
    d = pd.read_csv(RES / "transform_confirm_external_metrics.csv")
    tab = _transform_tab(d)
    print(f"## Conjunto completo ({d.groupby(['series', 'fold']).ngroups} pronósticos, {d.series.nunique()} series)\n")
    print(md(tab))
    ok = [m for m in ("ETS", "ARIMA", "AR-OLS")
          if (m == "ARIMA" or tab.loc[m, "svd"] < tab.loc[m, "original"])
          and tab.loc[m, "svd"] < tab.loc[m, "stl"] and tab.loc[m, "svd"] < tab.loc[m, "subseries"]]
    print(f"\n**Criterio H1 externo**: {ok or 'ninguno'} -> {'SE CONFIRMA' if len(ok) >= 2 else 'NO SE CONFIRMA'} (se requieren 2)")
    sec = tab.loc["ETS", "svd"] < tab.loc["ETS", "original"]
    print(f"**Secundario** ETS|svd < ETS|original: {'sí' if sec else 'no'} ({tab.loc['ETS', 'svd']:.3f} vs {tab.loc['ETS', 'original']:.3f})\n")
    demand = d[~d.series.str.startswith("weather")]
    print("## Solo series de demanda (sin el control de temperatura)\n")
    print(md(_transform_tab(demand)))
    print("\n## Por serie: mejor versión de cada modelo (OWA dentro de la serie)\n")
    rows = {}
    for sname, g in d.groupby("series"):
        t = _transform_tab(g)
        rows[sname] = {m: f"{t.loc[m].idxmin()} ({t.loc[m].min():.2f})" for m in t.index if t.loc[m].notna().any()}
    out = pd.DataFrame(rows).T
    out.index.name = "serie"
    print(md(out))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "transform_external":
    transform_external()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "transform_confirm":
    transform_confirm()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "transform":
    transform()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "complexity":
    complexity()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "rule":
    rule()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "auto2021":
    auto2021()
    sys.exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "achate":
    achate()
    sys.exit(0)


if __name__ == "__main__":
    print("# Resumen de resultados (generado por benchmarks/summarize.py)\n")
    curated()
    m4()
    m4_hourly_split()
    retail()
