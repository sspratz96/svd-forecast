"""Figuras y animaciones de la documentación.

Genera PNG y GIF en ``docs/img/``. Las figuras de resultados leen los
CSV de ``benchmarks/results/`` (correr antes ``run_benchmark.py``).

    python benchmarks/make_figures.py            # todo
    python benchmarks/make_figures.py gallery embedding   # algunas
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svdforecast import datasets as D  # noqa: E402
from svdforecast import hankel_embed, segment_embed, w_correlation  # noqa: E402
from svdforecast.forecasting import _elementary_series, _top_svd  # noqa: E402

IMG = ROOT / "docs" / "img"
RES = ROOT / "benchmarks" / "results"

# ---- paleta de referencia (skill dataviz, modo claro) -----------------------
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5b5b5"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIV = LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f7b9b9", "#ec4647", "#a82425"]
)
# color fijo por método (el color sigue a la entidad, nunca al ranking)
METHOD_COLOR = {
    "SSA": BLUE, "ETS": ORANGE, "Theta": AQUA, "SNaive": MUTED, "Naive2": MUTED,
    "Hankel-Reg": VIOLET, "Page-SVD": MAGENTA, "SSA-2021": YELLOW, "ARIMA": GREEN,
    "Comb(ETS,Theta,SSA)": RED, "AR-OLS": GREEN, "SSA-2021-auto": YELLOW, "mSSA-Page": MAGENTA, "mSSA-Hankel": VIOLET,
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _save(fig, name, **kw):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, dpi=kw.pop("dpi", 150), bbox_inches="tight", **kw)
    plt.close(fig)
    print("  ", IMG / name)


def _save_gif(anim, name, fps=10, dpi=90):
    IMG.mkdir(parents=True, exist_ok=True)
    anim.save(IMG / name, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(anim._fig)
    print("  ", IMG / name, f"{(IMG / name).stat().st_size / 1e6:.1f} MB")


# ============================================================ figuras estáticas


def fig_gallery():
    """Small multiples del catálogo: una mirada a cada serie."""
    keys = list(D.CATALOG)
    fig, axes = plt.subplots(5, 3, figsize=(12, 12))
    for ax, key in zip(axes.flat, keys):
        spec, y = D.CATALOG[key], D.load(key)
        ax.plot(y, color=BLUE, lw=0.7 if len(y) > 1000 else 1.1)
        ax.set_title(f"{key}  ·  {spec.freq}, n={len(y)}", fontsize=10)
        ax.text(0.0, 1.0, " · ".join(spec.tags), transform=ax.transAxes, fontsize=8,
                color=INK2, va="bottom", ha="left", position=(0, 1.13))
        ax.tick_params(labelsize=8)
        ax.set_xticks([])
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.suptitle("Banco de series: cada una estresa una propiedad distinta",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(h_pad=2.2)
    _save(fig, "catalog_gallery.png", dpi=110)


def fig_wcorr():
    """Scree + w-correlación sobre CO2: así se agrupan componentes."""
    y = D.load("co2")
    L = 120
    W, elem = w_correlation(y, L=L, n_components=20)
    s = np.linalg.svd(hankel_embed(y, L), compute_uv=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    a1.semilogy(np.arange(1, 31), s[:30], "o-", color=BLUE, ms=5, lw=1.2)
    for i, lab, dy in [(1, "tendencia", 0.35), (2, "ciclo anual\n(par seno/coseno)", 2.2), (4, "armónico\nsemestral", 1.8)]:
        a1.annotate(lab, (i, s[i - 1]), xytext=(i + 3, s[i - 1] * dy), fontsize=9,
                    color=INK2, arrowprops=dict(arrowstyle="-", color=AXIS))
    a1.set_title("Valores singulares de la matriz de Hankel (L=120)")
    a1.set_xlabel("componente")
    a1.set_ylabel("valor singular (log)")
    im = a2.imshow(np.abs(W), cmap=SEQ, vmin=0, vmax=1)
    a2.set_title("|w-correlación| entre componentes elementales")
    a2.set_xticks(range(0, 20, 2), range(1, 21, 2))
    a2.set_yticks(range(0, 20, 2), range(1, 21, 2))
    a2.grid(False)
    fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, "co2_scree_wcorr.png")


# ================================================================ animaciones


def anim_embedding():
    """Hankel (SSA) vs Page (método 2021): cómo se llena cada matriz."""
    y = D.load("nottem")[:96]
    L = 12
    H = hankel_embed(y, L)  # 12 x 85
    P = segment_embed(y, L).T  # 12 x 8
    K = H.shape[1]
    frames = list(range(0, K, 2)) + [K - 1] * 12
    vmin, vmax = y.min(), y.max()

    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[K, 8 * 3.2], hspace=0.45, wspace=0.12)
    ax0 = fig.add_subplot(gs[0, :])
    axH = fig.add_subplot(gs[1, 0])
    axP = fig.add_subplot(gs[1, 1])
    ax0.plot(y, color=INK2, lw=1.2)
    for b in range(0, 97, L):
        ax0.axvline(b - 0.5, color=AXIS, lw=0.6, zorder=0)
    ax0.set_xlim(-1, 96)
    ax0.set_title("Temperatura mensual (nottem), 8 años · ventana L = 12")
    span = ax0.axvspan(0, L, color=BLUE, alpha=0.18, lw=0)
    page_spans = [ax0.axvspan(b - 0.5, b + L - 0.5, color=ORANGE, alpha=0.0, lw=0) for b in range(0, 96, L)]
    for ax in (axH, axP):
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    Hm = np.ma.masked_all(H.shape)
    Pm = np.ma.masked_all(P.shape)
    imH = axH.imshow(Hm, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    imP = axP.imshow(Pm, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    tH = axH.set_title("")
    tP = axP.set_title("")
    axH.set_ylabel("lag (filas = L)")
    for ax in (axH, axP):
        for sp in ax.spines.values():
            sp.set_visible(True)

    def update(j):
        span.set_x(j - 0.5)
        span.set_width(L)
        Hm = np.ma.array(H, mask=np.zeros_like(H, bool))
        Hm.mask[:, j + 1:] = True
        imH.set_data(Hm)
        nb = (j + L) // L  # bloques completos vistos
        Pm = np.ma.array(P, mask=np.zeros_like(P, bool))
        Pm.mask[:, nb:] = True
        imP.set_data(Pm)
        for i, ps in enumerate(page_spans):
            ps.set_alpha(0.16 if i < nb else 0.0)
        tH.set_text(f"Hankel (SSA): solapadas, paso 1 → {j + 1} de {K} columnas")
        tP.set_text(f"Page (2021): {min(nb, 8)} de 8")
        tH.set_color(BLUE)
        tP.set_color(ORANGE)
        return imH, imP, span

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    _save_gif(anim, "embedding_hankel_vs_page.gif", fps=8)


def anim_reconstruction():
    """CO2: la serie reconstruida con k componentes, k = 1..14."""
    y = D.load("co2")
    L = 120
    u, s, vh = _top_svd(hankel_embed(y, L), 30)
    elem = _elementary_series(u, s, vh)
    rec = np.cumsum(elem, axis=0)
    s_all = np.linalg.svd(hankel_embed(y, L), compute_uv=False)
    t = 1959 + np.arange(len(y)) / 12
    ks = list(range(1, 15)) + [14] * 8
    labels = {1: "tendencia", 3: "+ ciclo anual", 5: "+ armónico semestral",
              7: "+ detalle de la tendencia", 10: "empieza a entrar ruido"}

    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], width_ratios=[3, 1.1], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[1, 0], sharex=ax)
    axs = fig.add_subplot(gs[:, 1])
    ax.plot(t, y, color=MUTED, lw=2.2, label="observado")
    (lr,) = ax.plot(t, rec[0], color=BLUE, lw=1.4, label="reconstrucción rango k")
    ax.legend(loc="upper left")
    ax.set_ylabel("ppm")
    (lres,) = axr.plot(t, y - rec[0], color=INK2, lw=0.8)
    axr.set_ylabel("residuo")
    axr.set_ylim(-4, 4)
    bars = axs.barh(np.arange(1, 21), s_all[:20], color=MUTED, height=0.75)
    axs.set_xscale("log")
    axs.invert_yaxis()
    axs.set_title("valores singulares", loc="left", fontsize=10)
    axs.set_ylabel("componente")
    axs.set_yticks([1, 5, 10, 15, 20])
    axs.grid(axis="y", visible=False)
    title = fig.suptitle("", x=0.12, ha="left", fontsize=12, fontweight="bold", color=INK)

    def update(k):
        lr.set_ydata(rec[k - 1])
        lres.set_ydata(y - rec[k - 1])
        for i, b in enumerate(bars):
            b.set_color(BLUE if i < k else MUTED)
        lab = max((kk for kk in labels if kk <= k), default=1)
        rms = np.sqrt(np.mean((y - rec[k - 1]) ** 2))
        title.set_text(f"k = {k:2d}  ·  error RMS del residuo {rms:.2f} ppm  ·  {labels[lab]}")
        return lr, lres

    anim = FuncAnimation(fig, update, frames=ks, blit=False)
    _save_gif(anim, "co2_reconstruction.gif", fps=3)


def anim_backtest(series="taylor", methods=("SSA", "ETS", "SNaive")):
    """Rolling-origin animado: cada fold pronostica el día siguiente."""
    with gzip.open(RES / "curated_preds.json.gz", "rt") as f:
        P = [p for p in json.load(f) if p["series"] == series]
    P.sort(key=lambda p: p["fold"])
    y = D.load(series)
    spec = D.CATALOG[series]
    o0 = P[0]["origin"]
    ctx = 2 * 48
    x0 = o0 - ctx
    x1 = P[-1]["origin"] + spec.h
    labels = {"ETS": "MSTL+ETS", "SSA": "SSA", "SNaive": "Naive estacional"}
    steps = list(range(4, spec.h + 1, 4))
    frames = [(fi, s) for fi in range(len(P)) for s in steps] + [(len(P) - 1, spec.h)] * 10

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(np.arange(x0, x1), y[x0:x1], color=GRID, lw=1.0)
    (obs,) = ax.plot([], [], color=INK2, lw=1.1, label="observado")
    lines = {m: ax.plot([], [], color=METHOD_COLOR[m], lw=1.6, label=labels[m])[0] for m in methods}
    vline = ax.axvline(o0, color=INK, lw=0.8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y[x0:x1].min() * 0.95, y[x0:x1].max() * 1.04)
    ax.set_xticks(np.arange(x0, x1 + 1, 48), [f"día {i}" for i in range(len(np.arange(x0, x1 + 1, 48)))])
    ax.set_ylabel("MW")
    fig.subplots_adjust(bottom=0.2, top=0.9, left=0.07, right=0.98)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4)
    title = ax.set_title("")
    box = ax.text(0.995, 0.98, "", transform=ax.transAxes, ha="right", va="top", fontsize=9,
                  color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
    hist = {m: ([], []) for m in methods}

    def update(fr):
        fi, s = fr
        p = P[fi]
        o = p["origin"]
        vline.set_xdata([o, o])
        obs.set_data(np.arange(x0, o + s), y[x0 : o + s])
        for m in methods:
            xs, ys = [], []
            for q in P[:fi]:
                xs += list(range(q["origin"], q["origin"] + spec.h)) + [np.nan]
                ys += q["preds"][m] + [np.nan]
            xs += list(range(o, o + s))
            ys += p["preds"][m][:s]
            lines[m].set_data(xs, ys)
        # MASE acumulado de los folds terminados
        done = P[: fi + (1 if s == spec.h else 0)]
        txt = []
        for m in methods:
            if done:
                v = np.mean([np.mean(np.abs(np.array(q["preds"][m]) - np.array(q["actual"]))) for q in done])
                txt.append(f"{labels[m]:<17s}{v:>6,.0f} MW")
        title.set_text(f"Demanda eléctrica (taylor): pronóstico del día siguiente · fold {fi + 1}/{len(P)}")
        box.set_text("MAE promedio de folds cerrados\n" + "\n".join(txt) if txt else "MAE: esperando el primer fold")
        box.set_family("DejaVu Sans Mono")
        return list(lines.values())

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    _save_gif(anim, f"backtest_{series}.gif", fps=12)


# ===================================================================== resultados


def _geo(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else np.nan


CURATED_ORDER = ["SNaive", "Naive2", "ETS", "Theta", "ARIMA", "SSA-2021", "Page-SVD",
                 "Hankel-Reg", "SSA", "Comb(ETS,Theta)", "Comb(ETS,Theta,SSA)"]


def curated_table() -> pd.DataFrame:
    """MASE promedio por serie y método. Con m=1 la naive estacional ES la naive."""
    d = pd.read_csv(RES / "curated_metrics.csv")
    t = d.pivot_table(index="series", columns="method", values="mase", aggfunc="mean")
    t["SNaive"] = t["SNaive"].fillna(t["Naive"])
    return t


def fig_curated_heatmap():
    t = curated_table()
    ref = t["Theta"]
    rel = t[CURATED_ORDER].div(ref, axis=0)
    order = list(D.CATALOG)
    rel = rel.loc[order]
    fig, ax = plt.subplots(figsize=(12, 6.8))
    v = np.log2(rel.to_numpy())
    im = ax.imshow(np.ma.masked_invalid(v), cmap=DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(CURATED_ORDER)), CURATED_ORDER, rotation=35, ha="right")
    ax.set_yticks(range(len(order)), [f"{k}  ({D.CATALOG[k].tags[0]})" for k in order])
    ax.grid(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            r = rel.iat[i, j]
            if np.isfinite(r):
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(np.log2(r)) > 0.9 else INK)
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color=MUTED)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["½× (mejor)", "= Theta", "2× (peor)"])
    ax.set_title("MASE relativo a Theta, promedio de folds rolling-origin (azul = mejor que Theta)")
    fig.tight_layout()
    _save(fig, "curated_heatmap.png")


def fig_curated_rank():
    t = curated_table()
    rel = t[CURATED_ORDER].div(t["Theta"], axis=0).dropna()  # series con todos los métodos
    g = rel.apply(_geo).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_xlim(0.7, max(1.6, g.max() + 0.08))
    cols = [METHOD_COLOR.get(m, MUTED) if m in ("SSA", "Comb(ETS,Theta,SSA)", "SSA-2021", "Hankel-Reg", "Page-SVD") else MUTED for m in g.index]
    ax.barh(range(len(g)), g.values - 1, left=1, color=cols, height=0.6)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_yticks(range(len(g)), g.index)
    ax.invert_yaxis()
    for i, v in enumerate(g.values):
        ax.text(v + (0.01 if v >= 1 else -0.01), i, f"{v:.2f}", va="center",
                ha="left" if v >= 1 else "right", fontsize=9, color=INK)
    ax.set_xlabel(f"media geométrica de MASE / MASE(Theta) en las {len(rel)} series donde corren todos\n"
                  "los métodos (ARIMA no corre con periodo > 12; < 1 = mejor que Theta)")
    ax.set_title("Ranking global del banco curado")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "curated_ranking.png")


ALL = {
    "gallery": fig_gallery, "wcorr": fig_wcorr, "embedding": anim_embedding,
    "reconstruction": anim_reconstruction, "backtest": anim_backtest,
    "curated_heatmap": fig_curated_heatmap, "curated_rank": fig_curated_rank,
}


# ======================================================================== M4

M4_SUITES = [("m4_hourly", "Hourly · 414 series"), ("m4_weekly", "Weekly · 359 series"),
             ("m4_monthly", "Monthly · muestra 599")]
OURS = {"SSA", "Hankel-Reg", "Page-SVD", "Comb(ETS,Theta,SSA)"}


def m4_table(suite: str) -> pd.DataFrame:
    """sMAPE, MASE y OWA (vs Naive2) agregados, como en el paper de M4."""
    d = pd.read_csv(RES / f"{suite}_metrics.csv")
    g = d.groupby("method")[["smape", "mase"]].mean()
    n_fail = d.groupby("method")["mase"].apply(lambda x: x.isna().sum())
    g["owa"] = 0.5 * (g.smape / g.loc["Naive2", "smape"] + g.mase / g.loc["Naive2", "mase"])
    g["fallas"] = n_fail
    return g.sort_values("owa")


def fig_m4_owa():
    suites = [(s, t) for s, t in M4_SUITES if (RES / f"{s}_metrics.csv").exists()]
    fig, axes = plt.subplots(1, len(suites), figsize=(5 * len(suites), 4.8), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, (s, title) in zip(axes, suites):
        g = m4_table(s)
        g = g.drop(index=[m for m in ["Naive"] if m in g.index])
        cols = [METHOD_COLOR.get(m, MUTED) if m in OURS else MUTED for m in g.index]
        ax.barh(range(len(g)), g.owa - 1, left=1, color=cols, height=0.62)
        ax.axvline(1, color=INK, lw=0.8)
        ax.set_yticks(range(len(g)), g.index)
        ax.invert_yaxis()
        lo, hi = g.owa.min(), g.owa.max()
        ax.set_xlim(min(0.8, lo - 0.14), max(1.1, hi + 0.12))
        if s == "m4_hourly":  # contexto publicado (replicación sktime de M4)
            for v in (0.440, 0.577):
                ax.axvline(v, color=INK2, lw=0.7)
            ax.set_xlim(0.30, max(1.1, hi + 0.12))
        for i, v in enumerate(g.owa):
            ax.text(v + (0.008 if v >= 1 else -0.008), i, f"{v:.3f}", va="center",
                    ha="left" if v >= 1 else "right", fontsize=8.5, color=INK)
        ax.set_title(f"M4 {title}")
        ax.set_xlabel("OWA (< 1 = mejor que Naive2)" + (
            "\nlíneas: ganador M4 0.440 y ARIMA 0.577 (publicados)" if s == "m4_hourly" else ""))
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "m4_owa.png")


def _seasonal_strength(y, m):
    from statsmodels.tsa.seasonal import STL

    try:
        r = STL(y, period=m, robust=True).fit()
        return max(0.0, 1 - np.var(r.resid) / np.var(r.resid + r.seasonal))
    except Exception:  # noqa: BLE001
        return np.nan


def fig_m4_where():
    """¿Dónde gana SSA? Ratio de MASE SSA/Theta vs fuerza estacional."""
    suites = [(s, t) for s, t in M4_SUITES if s != "m4_weekly" and (RES / f"{s}_metrics.csv").exists()]
    fig, axes = plt.subplots(1, len(suites), figsize=(6 * len(suites), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, title) in zip(axes, suites):
        freq = s.split("_")[1].capitalize()
        series = {x["id"]: x for x in D.load_m4(freq)}
        d = pd.read_csv(RES / f"{s}_metrics.csv")
        t = d.pivot_table(index="series", columns="method", values="mase")
        r = np.log2(t["SSA"] / t["Theta"]).replace([np.inf, -np.inf], np.nan).dropna()
        m = int(d.m.iloc[0])
        fs = pd.Series({i: _seasonal_strength(series[i]["train"], m) for i in r.index}).dropna()
        r = r.loc[fs.index]
        # escala "número de nueves": separa 0.9, 0.99, 0.999 (casi todo M4 Hourly está cerca de 1)
        xs = -np.log10(np.clip(1 - fs, 1e-4, 1))
        ax.scatter(xs, r.clip(-4, 3), s=9, color=BLUE, alpha=0.35, lw=0)
        bins = pd.qcut(xs, 6, duplicates="drop")
        med = r.groupby(bins, observed=True).median()
        mid = xs.groupby(bins, observed=True).median()
        win = (r < 0).groupby(bins, observed=True).mean()
        ax.plot(mid, med, "o-", color=INK, ms=5, lw=1.6, label="mediana por sextil")
        last = -9.0
        for x, yv, w in zip(mid, med, win):
            if x - last > 0.25:
                ax.text(x, 2.55, f"{100 * w:.0f}%", ha="center", fontsize=8, color=INK2)
                last = x
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-4.15, 3.1)
        ax.set_yticks([-4, -3, -2, -1, 0, 1, 2], ["≤¹⁄₁₆×", "⅛×", "¼×", "½×", "=", "2×", "4×"])
        tk = [0, 0.5, 0.9, 0.99, 0.999, 0.9999]
        ax.set_xticks([-np.log10(1 - v) if v < 1 else 4 for v in tk], [str(v) for v in tk])
        ax.set_xlabel("fuerza estacional STL (escala de 'nueves': 0.99 = 99% de la variación es estacional)")
        ax.set_title(f"M4 {title}")
        ax.text(0.0, 2.85, "% de series donde SSA gana a Theta, por sextil:", fontsize=8, color=INK2)
    axes[0].set_ylabel("MASE(SSA) / MASE(Theta)  (abajo = gana SSA)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    _save(fig, "m4_where_ssa_wins.png")


def fig_m4_examples(n=4, seed=3):
    with gzip.open(RES / "m4_hourly_preds.json.gz", "rt") as f:
        P = {p["series"]: p for p in json.load(f)}
    series = {x["id"]: x for x in D.load_m4("Hourly")}
    rng = np.random.default_rng(seed)
    ids = rng.choice(sorted(P), size=n, replace=False)
    fig, axes = plt.subplots(n // 2, 2, figsize=(12, 2.9 * (n // 2)))
    for ax, i in zip(axes.flat, ids):
        tr = series[i]["train"][-24 * 7:]
        x0 = -len(tr)
        ax.plot(np.arange(x0, 0), tr, color=INK2, lw=1)
        ax.plot(np.arange(0, 48), P[i]["actual"], color=INK, lw=2.6, alpha=0.18, label="real")
        for mth in ["ETS", "Theta", "SSA"]:
            ax.plot(np.arange(0, 48), P[i]["preds"][mth], color=METHOD_COLOR[mth], lw=1.5, label=mth)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_title(f"{i} ({series[i]['category']})", fontsize=10)
        ax.set_xticks([])
    axes.flat[0].legend(ncol=4, loc="upper left")
    fig.suptitle("M4 Hourly: última semana + 48 h pronosticadas",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "m4_hourly_examples.png")


# ==================================================================== retail


def fig_retail():
    d = pd.read_csv(RES / "retail_metrics.csv")
    t = d.groupby(["series", "method"]).mase.mean().unstack()
    rel = t.div(t["SNaive"], axis=0)
    order = ["Naive2", "ETS", "Theta", "Page-SVD", "Hankel-Reg", "SSA", "mSSA-Page",
             "mSSA-Hankel", "Comb(ETS,Theta)", "Comb(ETS,Theta,SSA)"]
    order = [m for m in order if m in rel]
    g = rel[order].apply(_geo).sort_values()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    hl = {"SSA", "mSSA-Page", "mSSA-Hankel", "Comb(ETS,Theta,SSA)", "Page-SVD", "Hankel-Reg"}
    a1.barh(range(len(g)), g - 1, left=1, color=[METHOD_COLOR.get(m, MUTED) if m in hl else MUTED for m in g.index], height=0.6)
    a1.axvline(1, color=INK, lw=0.8)
    a1.text(1.0, len(g) - 0.45, " = naive estacional", fontsize=8.5, color=INK2, va="top")
    a1.set_yticks(range(len(g)), g.index)
    a1.invert_yaxis()
    a1.set_xlim(min(0.7, g.min() - 0.08), max(1.15, g.max() + 0.1))
    for i, v in enumerate(g):
        a1.text(v + (0.006 if v >= 1 else -0.006), i, f"{v:.3f}", va="center", ha="left" if v >= 1 else "right", fontsize=9)
    a1.set_xlabel("media geométrica MASE / MASE(naive estacional)")
    a1.set_title(f"Retail Australia: {t.shape[0]} series, 3 folds de 12 meses")
    a1.grid(axis="y", visible=False)
    x, yv = t["SSA"], t["mSSA-Hankel"]
    a2.scatter(x, yv, s=16, color=VIOLET, alpha=0.6, lw=0)
    lim = [min(x.min(), yv.min()) * 0.9, max(x.max(), yv.max()) * 1.1]
    a2.plot(lim, lim, color=INK2, lw=0.8)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlim(lim)
    a2.set_ylim(lim)
    a2.set_xlabel("MASE SSA univariado (una serie a la vez)")
    a2.set_ylabel("MASE mSSA-Hankel (panel completo)")
    from matplotlib.ticker import FuncFormatter, LogLocator
    for axis in (a2.xaxis, a2.yaxis):
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    a2.text(lim[1] * 0.95, lim[1] * 0.8, "mSSA peor", ha="right", va="top", fontsize=9, color=INK2)
    a2.text(lim[1] * 0.95, lim[0] * 1.1, "mSSA mejor", ha="right", va="bottom", fontsize=9, color=INK2)
    w = (yv < x).mean()
    a2.set_title(f"Cada punto es una serie · mSSA-Hankel gana a SSA en {100 * w:.0f}%")
    fig.tight_layout()
    _save(fig, "retail_mssa.png")


ALL.update({"m4_owa": fig_m4_owa, "m4_where": fig_m4_where, "m4_examples": fig_m4_examples,
            "retail": fig_retail})


def anim_achate(series="a10", w=12, t0=5):
    """La idea del achate: u1 se angosta para dar cabida al ciclo nuevo; u_j (j>=2) puede voltearse."""
    from svdforecast.experimental import procrustes_rotation

    X = segment_embed(D.load(series), w)
    T = len(X)
    raw, ali = {}, {}
    prev = None
    for t in range(t0, T + 1):
        u, _, _ = np.linalg.svd(X[:t], full_matrices=False)
        u = u[:, :3].copy()
        if u[:, 0].sum() < 0:  # u1: signo positivo (datos positivos)
            u[:, 0] *= -1
        raw[t] = u.copy()
        a = u.copy()
        if prev is not None:
            a = a @ procrustes_rotation(prev, a[: t - 1])
        ali[t] = a
        prev = a
    flips = {t: [np.dot(raw[t][: t - 1, j], raw[t - 1][:, j]) < 0 for j in range(3)] for t in range(t0 + 1, T + 1)}
    j = 1 + int(np.argmax([sum(f[jj] for f in flips.values()) for jj in (1, 2)]))
    sub = 8
    frames = [(t, s_) for t in range(t0 + 1, T + 1) for s_ in range(1, sub + 1)] + [(T, sub)] * 10

    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.5, wspace=0.18)
    a0 = fig.add_subplot(gs[0, :])
    a1 = fig.add_subplot(gs[1, 0])
    a2 = fig.add_subplot(gs[1, 1], sharey=a1)
    lim1 = max(np.abs(raw[t][:, 0]).max() for t in raw) * 1.15
    limj = max(np.abs(raw[t][:, j]).max() for t in raw) * 1.15
    sup = fig.suptitle("", x=0.07, ha="left", fontsize=12, fontweight="bold", color=INK)

    def bars(ax, old, new, s_, color, ylim, title, newcolor=ORANGE):
        ax.clear()
        n = len(new)
        lam = s_ / sub
        ys = np.r_[(1 - lam) * old + lam * new[:-1], lam * new[-1]]
        ax.bar(np.arange(n - 1), ys[:-1], color=color, width=0.75)
        ax.bar([n - 1], [ys[-1]], color=newcolor, width=0.75)
        ax.plot(np.arange(n - 1), old, "_", color=INK, ms=9, mew=1.2)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-0.8, T - 0.2)
        ax.set_ylim(-ylim if ylim else None, ylim)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)

    def update(fr):
        t, s_ = fr
        c = np.linalg.norm(raw[t][: t - 1, 0])
        aa = raw[t][t - 1, 0]
        bars(a0, raw[t - 1][:, 0], raw[t][:, 0], s_, BLUE, lim1,
             f"u₁ (forma dominante) · marca negra = valor antes de agregar el ciclo\n"
             f"achate c = {c:.4f}   ·   entrada nueva a = {aa:.3f}   ·   c² + a² = {c * c + aa * aa:.6f}")
        a0.set_ylim(0, lim1)
        fl = flips[t][j]
        old_raw = raw[t - 1][:, j]
        bars(a1, old_raw, raw[t][:, j], s_, RED if fl else MUTED, limj,
             f"u{'₂₃'[j - 1]} sin alinear" + ("  ·  ¡flip!" if fl else ""))
        bars(a2, ali[t - 1][:, j], ali[t][:, j], s_, VIOLET, limj, f"u{'₂₃'[j - 1]} alineado (Procrustes)")
        sup.set_text(f"La idea del achate · {series}, ciclos de {w} meses · se agrega el ciclo {t} de {T}")
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    _save_gif(anim, "achate.gif", fps=12)
    print("   flips en u%d sin alinear:" % (j + 1), sum(f[j] for f in flips.values()), "de", len(flips), "pasos")


ALL["achate"] = anim_achate


# ================================================================ complejidad

def _cost_table(suite):
    """OWA y segundos por serie (mediana) de cada método en una suite M4."""
    parts = [pd.read_csv(RES / f"{suite}_metrics.csv")]
    for pre in ("achate", "auto2021", "complexity"):
        f = RES / f"{pre}_{suite}_metrics.csv"
        if f.exists():
            d = pd.read_csv(f)
            parts.append(d[~d.method.isin(parts[0].method.unique())])
    d = pd.concat(parts)
    g = d.groupby("method")[["smape", "mase"]].mean()
    g["owa"] = 0.5 * (g.smape / g.loc["Naive2", "smape"] + g.mase / g.loc["Naive2", "mase"])
    sec = d.groupby(["method", "series"]).seconds.sum().groupby("method").median()
    comb = {"Comb(ETS,Theta)": ["ETS", "Theta"], "Comb(ETS,Theta,SSA)": ["ETS", "Theta", "SSA"],
            "Comb(ETS,Theta,SSA-2021-auto)": ["ETS", "Theta", "SSA-2021-auto"],
            "Comb(ETS,Theta,SSA-2021-auto-top3)": ["ETS", "Theta", "SSA-2021-auto"]}
    per = d.groupby(["method", "series"]).seconds.sum().unstack(0)
    for c, parts_ in comb.items():
        if c in g.index and all(p_ in per for p_ in parts_):
            sec[c] = per[parts_].sum(axis=1).median()
    g["seg_mediana"] = sec
    return g


def fig_cost_accuracy():
    """Frontera costo-precisión: ¿cuánto cuesta cada punto de OWA?"""
    suites = [("m4_hourly", "M4 Hourly"), ("m4_monthly", "M4 Monthly")]
    show = ["SNaive", "Naive2", "ETS", "Theta", "ARIMA", "Comb(ETS,Theta)", "SSA", "Hankel-Reg",
            "Page-SVD", "AR-OLS", "SSA-2021", "SSA-2021-auto", "Comb(ETS,Theta,SSA)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (s_, title) in zip(axes, suites):
        g = _cost_table(s_)
        g = g.loc[[m for m in show if m in g.index]].dropna(subset=["seg_mediana"])
        x = np.maximum(g.seg_mediana, 1e-4)
        ours = {"SSA", "Hankel-Reg", "Page-SVD", "SSA-2021", "SSA-2021-auto", "Comb(ETS,Theta,SSA)", "AR-OLS"}
        for mth in g.index:
            ax.scatter(x[mth], g.owa[mth], s=46, color=METHOD_COLOR.get(mth, INK2) if mth in ours else MUTED,
                       zorder=3, edgecolor="white", lw=1.5)
            off = {"AR-OLS": (-46, -13), "Hankel-Reg": (8, -12), "SSA-2021-auto": (8, 5), "SSA-2021": (-20, 8),
                   "Comb(ETS,Theta)": (8, -10)}.get(mth, (6, 3))
            ax.annotate(mth, (x[mth], g.owa[mth]), xytext=off, textcoords="offset points", fontsize=8, color=INK)
        # frontera de Pareto (menos tiempo y menos OWA)
        order = np.argsort(x.values)
        best, fx, fy = np.inf, [], []
        for i in order:
            if g.owa.iloc[i] < best:
                best = g.owa.iloc[i]
                fx.append(x.iloc[i])
                fy.append(best)
        ax.step(fx, fy, where="post", color=INK, lw=0.9, zorder=2)
        ax.set_xscale("log")
        ax.set_xlabel("segundos por serie (mediana, escala log; 0 se dibuja en 10⁻⁴)")
        ax.set_ylabel("OWA (menor = mejor)")
        ax.set_title(f"{title}: costo vs precisión (línea = frontera de Pareto)")
    METHOD_COLOR.setdefault("AR-OLS", GREEN)
    fig.tight_layout()
    _save(fig, "complexity_cost_accuracy.png")


def fig_coefficients(series_id="H4"):
    """La 'regresión' que aprende cada método: coeficientes por rezago."""
    from svdforecast.forecasting import (_embed_columns, _lrr_coefficients, _regression_path,
                                         _top_svd, page_auto_forecast, ssa_auto_forecast)
    from svdforecast.forecasting import ar_ols_auto_forecast

    x = {s_["id"]: s_ for s_ in D.load_m4("Hourly")}[series_id]
    y = x["train"]
    _, pr = page_auto_forecast(y, 48, 24, embedding="hankel", return_params=True)
    _, ps = ssa_auto_forecast(y, 48, 24, return_params=True)
    _, po = ar_ols_auto_forecast(y, 48, 24, return_params=True)

    def zt(p):
        return np.log(y) if p["transform"] == "log" else y

    def beta_reg(p):
        X = _embed_columns(zt(p), p["L"], "hankel")
        return _regression_path(X, [p["k"]])[p["k"]]

    def beta_ssa(p):
        u, _, _ = _top_svd(hankel_embed(zt(p), p["L"]), p["k"])
        return _lrr_coefficients(u[:, : p["k"]])

    panels = [(f"Hankel-Reg (L={pr['L']}, k={pr['k']})", beta_reg(pr), VIOLET),
              (f"SSA recurrente (L={ps['L']}, k={ps['k']})", beta_ssa(ps), BLUE),
              (f"AR-OLS, sin SVD (L={po['L']})", beta_reg(po), GREEN)]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    lmax = max(len(b) for _, b, _ in panels)
    for ax, (title, b, col) in zip(axes, panels):
        lags = np.arange(1, len(b) + 1)
        ax.bar(lags, b[::-1], color=col, width=0.8)  # b[-1] pondera el valor más reciente (rezago 1)
        for d_ in range(24, lmax + 1, 24):
            ax.axvline(d_, color=AXIS, lw=0.6, zorder=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("peso")
    axes[-1].set_xlabel("rezago (horas hacia atrás); líneas = múltiplos de 24 h")
    fig.suptitle(f"Los tres pronostican x̂ₜ = Σ βᵢ·xₜ₋ᵢ: una regresión lineal sobre el pasado · serie {series_id}",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "complexity_coefficients.png")


ALL.update({"cost_accuracy": fig_cost_accuracy, "coefficients": fig_coefficients})


# ============================================================ transformación

TR_COLOR = {"original": INK2, "stl": ORANGE, "subseries": AQUA, "svd": BLUE, "svd_robust": VIOLET}
TR_LABEL = {"original": "serie original", "stl": "STL", "subseries": "sub-series",
            "svd": "SVD (k = 3)", "svd_robust": "SVD robusta"}


def fig_transform():
    """OWA de cada modelo según lo que recibe: original, STL, sub-series o SVD."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from summarize import _transform_tab

    panels = [("transform_m4_hourly_metrics.csv", "M4 Hourly (desarrollo)")]
    hp, el = RES / "transform_confirm_hourly_prev_metrics.csv", RES / "transform_confirm_electricity_metrics.csv"
    if hp.exists() and el.exists():
        panels.append(((hp, el), "Alta frecuencia (confirmación)"))
    panels.append(("transform_m4_monthly_metrics.csv", "M4 Monthly (desarrollo)"))
    if (RES / "transform_confirm_monthly_new_metrics.csv").exists():
        panels.append(("transform_confirm_monthly_new_metrics.csv", "M4 Monthly (muestra nueva)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    models = ["ETS", "Theta", "ARIMA", "AR-OLS"]
    for ax, (f, title) in zip(axes, panels):
        d = pd.concat([pd.read_csv(x) for x in f]) if isinstance(f, tuple) else pd.read_csv(RES / f)
        tab = _transform_tab(d)
        for i, mdl in enumerate(models):
            vals = tab.loc[mdl].dropna()
            ax.plot([vals.min(), vals.max()], [i, i], color=GRID, lw=2.5, zorder=1)
            for tr, v in vals.items():
                ax.scatter(v, i, s=70 if tr == "svd" else 44, color=TR_COLOR[tr], zorder=3,
                           edgecolor="white", lw=1.5, marker="D" if tr == "svd" else "o",
                           label=TR_LABEL[tr] if i == 0 else None)
        ax.axvline(1, color=INK2, lw=0.7, ls=(0, (2, 2)))
        ax.set_yticks(range(len(models)), models)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("OWA (menor = mejor)")
        ax.grid(axis="y", visible=False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.suptitle("¿Qué le conviene ver al modelo tradicional?", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h_, l_, loc="lower center", ncol=5, frameon=False)
    _save(fig, "transform_owa.png")


ALL["transform"] = fig_transform


if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        print(n)
        ALL[n]()
