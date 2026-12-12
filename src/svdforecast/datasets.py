"""Banco de series públicas para evaluar el método.

Cada serie del catálogo está elegida para estresar UNA propiedad
concreta del método (periodicidad limpia, periodo no entero,
estacionalidad múltiple, quiebre estructural, paseo aleatorio...). La
idea es saber *dónde* aporta SSA y dónde no, no solo un promedio.

Fuentes (todas reproducibles, sin registro):
- Rdatasets (Arel-Bundock): espejo en GitHub de los datasets de R
  (``datasets``, ``forecast``, ``fpp2``, ``tsibbledata``...).
- Repositorio oficial de la competencia M4 (Makridakis et al.) en GitHub.

Los archivos se descargan una vez y quedan en caché local
(``$SVDFORECAST_DATA`` o ``~/.cache/svdforecast``). La caché no se
versiona.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RDATASETS = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"
M4_BASE = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset"


def cache_dir() -> Path:
    d = Path(os.environ.get("SVDFORECAST_DATA", Path.home() / ".cache" / "svdforecast"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(url: str, name: str) -> Path:
    """Descarga ``url`` a la caché si no existe y devuelve la ruta local."""
    path = cache_dir() / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(path)
    return path


def _rdataset(pkg: str, item: str) -> pd.DataFrame:
    return pd.read_csv(_fetch(f"{RDATASETS}/{pkg}/{item}.csv", f"{pkg}__{item}.csv"))


# ------------------------------------------------------------------ catálogo


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    title: str
    source: str  # "pkg/item" en Rdatasets
    freq: str
    m: int  # periodo para naive estacional y escala MASE (1 = sin estacionalidad)
    h: int  # horizonte de pronóstico
    n_folds: int  # folds rolling-origin
    tests: str  # qué propiedad del método estresa
    column: str = "value"
    url_doc: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


CATALOG: dict[str, SeriesSpec] = {
    s.key: s
    for s in [
        SeriesSpec(
            "sunspots", "Manchas solares mensuales (1749-2024)", "datasets/sunspot.month",
            "mensual", 132, 60, 5,
            "Ciclo cuasi-periódico (~11 años) de amplitud variable. Es la serie "
            "del proof of concept de 2021 (w=121).",
            tags=("cuasi-periódica", "larga", "2021"),
        ),
        SeriesSpec(
            "co2", "CO₂ Mauna Loa mensual (1959-1997)", "timeSeriesDataSets/co2_ts",
            "mensual", 12, 24, 5,
            "Tendencia suave + estacionalidad estable: el caso de libro donde SSA "
            "separa todo limpio.",
            tags=("tendencia", "estacional", "caso ideal"),
        ),
        SeriesSpec(
            "airpassengers", "Pasajeros aéreos (1949-1960)", "datasets/AirPassengers",
            "mensual", 12, 12, 3,
            "Estacionalidad multiplicativa (crece con el nivel): prueba si la "
            "transformación log es necesaria.",
            tags=("multiplicativa", "corta"),
        ),
        SeriesSpec(
            "nottem", "Temperatura en Nottingham (1920-1939)", "datasets/nottem",
            "mensual", 12, 12, 5,
            "Periodicidad casi pura sin tendencia: SSA debería brillar; la naive "
            "estacional también es fuerte.",
            tags=("periódica", "sin tendencia"),
        ),
        SeriesSpec(
            "usaccdeaths", "Muertes accidentales EE.UU. (1973-1978)", "datasets/USAccDeaths",
            "mensual", 12, 12, 2,
            "Serie muy corta (72 puntos): estresa la estimación con pocos ciclos.",
            tags=("corta",),
        ),
        SeriesSpec(
            "a10", "Venta de antidiabéticos, Australia", "fpp2/a10",
            "mensual", 12, 12, 4,
            "Demanda farmacéutica con tendencia y estacionalidad creciente "
            "(retail de salud).",
            tags=("demanda", "multiplicativa"),
        ),
        SeriesSpec(
            "auscafe", "Gasto en comer fuera, Australia", "fpp2/auscafe",
            "mensual", 12, 12, 5,
            "Demanda de retail agregada con estacionalidad y una tendencia que "
            "cambia de pendiente.",
            tags=("demanda", "retail", "cambio de régimen"),
        ),
        SeriesSpec(
            "gasoline", "Gasolina EE.UU., semanal (1991-2017)", "fpp2/gasoline",
            "semanal", 52, 52, 4,
            "Periodo NO entero (52,18 semanas): la naive estacional y ETS no lo "
            "representan; SSA sí puede.",
            tags=("periodo no entero", "larga"),
        ),
        SeriesSpec(
            "taylor", "Demanda eléctrica media hora, Inglaterra (2000)", "forecast/taylor",
            "media hora", 336, 48, 7, "Estacionalidad múltiple (diaria 48 y semanal "
            "336). Demanda real de alta frecuencia; pronóstico del día siguiente.",
            column="x", tags=("demanda", "estacionalidad múltiple"),
        ),
        SeriesSpec(
            "vic_elec", "Demanda eléctrica diaria, Victoria (2012-2014)", "tsibbledata/vic_elec",
            "diaria", 7, 14, 5,
            "Demanda diaria con estacionalidad semanal + anual, feriados y "
            "dependencia de temperatura.",
            tags=("demanda", "calendario"),
        ),
        SeriesSpec(
            "lynx", "Linces capturados, Canadá (1821-1934)", "datasets/lynx",
            "anual", 10, 10, 3,
            "Ciclo aperiódico (~9,6 años) y no lineal: clásico de la literatura "
            "de series no lineales.",
            tags=("cuasi-periódica", "corta"),
        ),
        SeriesSpec(
            "nile", "Caudal del Nilo (1871-1970)", "datasets/Nile",
            "anual", 1, 10, 3,
            "Control negativo: sin estacionalidad, con un cambio de nivel en "
            "1898. No hay estructura que SSA pueda explotar.",
            tags=("control negativo", "quiebre"),
        ),
        SeriesSpec(
            "dax", "Índice DAX diario (1991-1998)", "datasets/EuStockMarkets",
            "diaria hábil", 1, 20, 5,
            "Control negativo: paseo aleatorio. Nadie debería ganarle a la naive.",
            column="DAX", tags=("control negativo", "paseo aleatorio"),
        ),
    ]
}


def load(key: str) -> np.ndarray:
    """Carga una serie del catálogo como array 1D de floats."""
    spec = CATALOG[key]
    pkg, item = spec.source.split("/")
    df = _rdataset(pkg, item)
    if key == "vic_elec":
        # media hora -> demanda diaria total en GWh
        daily = df.groupby("Date")["Demand"].sum() * 0.5 / 1000.0
        return daily.to_numpy(dtype=float)
    return df[spec.column].to_numpy(dtype=float)


def load_all() -> dict[str, np.ndarray]:
    return {k: load(k) for k in CATALOG}


# ------------------------------------------------------------- panel retail


def load_aus_retail(min_value: float = 0.0) -> pd.DataFrame:
    """Panel de ventas retail de Australia: meses x (estado, industria).

    152 series mensuales (1982-2018) de la ABS vía ``tsibbledata``. Es lo
    más parecido a una matriz tienda x tiempo que existe en datos
    públicos, y sirve para probar mSSA (la extensión cross-seccional del
    roadmap). Se descartan series con valores faltantes o <= ``min_value``.
    """
    df = _rdataset("tsibbledata", "aus_retail")
    df["Month"] = pd.PeriodIndex(df["Month"].str.replace(" ", "-"), freq="M")
    wide = df.pivot_table(index="Month", columns="Series ID", values="Turnover")
    wide = wide.dropna(axis=1)
    wide = wide.loc[:, (wide > min_value).all()]
    meta = df.drop_duplicates("Series ID").set_index("Series ID")[["State", "Industry"]]
    wide.attrs["meta"] = meta.loc[wide.columns]
    return wide


# ------------------------------------------------------------------------ M4

M4_FREQ = {
    # frecuencia: (m oficial, horizonte oficial)
    "Hourly": (24, 48),
    "Daily": (1, 14),
    "Weekly": (1, 13),
    "Monthly": (12, 18),
    "Quarterly": (4, 8),
    "Yearly": (1, 6),
}


def load_m4(freq: str, n: int | None = None, seed: int = 2026, exclude=None) -> list[dict]:
    """Series M4 de una frecuencia, con el split oficial train/test.

    Si ``n`` se indica, toma una muestra estratificada por dominio
    (Macro, Micro, Finance...) con semilla fija, proporcional al tamaño
    de cada dominio. ``exclude`` quita ids antes de muestrear (para validar
    en series no vistas). Cada elemento: ``{"id", "category", "train", "test", "m", "h"}``.
    """
    m, h = M4_FREQ[freq]
    tr = pd.read_csv(_fetch(f"{M4_BASE}/Train/{freq}-train.csv", f"m4_{freq}-train.csv"), index_col=0)
    te = pd.read_csv(_fetch(f"{M4_BASE}/Test/{freq}-test.csv", f"m4_{freq}-test.csv"), index_col=0)
    info = pd.read_csv(_fetch(f"{M4_BASE}/M4-info.csv", "m4_M4-info.csv"), index_col=0)
    ids = tr.index.to_numpy()
    if exclude is not None:
        ex = set(exclude)
        ids = np.array([i for i in ids if i not in ex])
    if n is not None and n < len(ids):
        cats = info.loc[ids, "category"]
        rng = np.random.default_rng(seed)
        picked = []
        for cat, grp in cats.groupby(cats):
            k = max(1, round(n * len(grp) / len(ids)))
            picked.extend(rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False))
        picked = list(rng.permutation(np.array(picked))[:n])
        ids = np.array(sorted(picked, key=lambda s: int(s[1:])))
    out = []
    for i in ids:
        y = tr.loc[i].dropna().to_numpy(dtype=float)
        out.append({
            "id": i,
            "category": info.loc[i, "category"],
            "train": y,
            "test": te.loc[i].to_numpy(dtype=float),
            "m": m,
            "h": h,
        })
    return out
