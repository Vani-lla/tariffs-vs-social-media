"""Główne rundy ceł wchodzących w życie (Milestone 2): świece 5-min, oś zdarzeń i istotność per runda.

A = tweet z zapowiedzią (dokładny czas), B = wejście cła w życie (00:01 ET dla USA, 00:00 czasu Pekinu dla Chin).
Istotność jednej rundy: |zwrot| po A/B na tle chwil kontrolnych, p empiryczne = (1 + #{|tło| >= |zdarzenie|}) / (n + 1),
korekta BH w obrębie rundy (A/B x instrumenty x horyzonty). Rynek otwarty: zwrot od pierwszej świecy, tło = k chwil
z tego samego dnia tygodnia i godziny NY (HorizonTools.matched_placebo). Rynek zamknięty: zwrot od ostatniej ceny
przed zdarzeniem do otwarcia + h, tło = inne przerwy tego samego typu (closed_gap).
★ = q < 0,05 po BH, ° = p < 0,05 bez korekty.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cleaning_data.base import Config
from cleaning_data.dukascopy_src import DukascopyFetcher
from cleaning_data.horizons import HorizonTools
from . import closed_gap as cg
from .events import NY
from .loaders import tag_of
from .merge import fdr_bh
from .panel import _fwd

ET_US, ET_CN = "00:01 America/New_York", "00:00 Asia/Shanghai"
HORIZONS = {"5m": "5min", "1h": "1h", "3h": "3h", "6h": "6h", "1d": "1D"}
KIND_LABEL = {"trump_episode": "tweet", "gta_announced": "GTA ogłoszenie", "fr": "Rejestr Federalny",
              "gta_implemented": "GTA wdrożenie", "fr_effective": "FR wejście w życie", "B": "wejście w życie"}
KIND_COLOR = {"tweet": "#1f77b4", "GTA ogłoszenie": "#6a51d3", "Rejestr Federalny": "#1aa37a",
              "GTA wdrożenie": "#9467bd", "FR wejście w życie": "#2ca02c", "wejście w życie": "#111111"}

ROUNDS = pd.DataFrame([
    ("2018-03-23", ET_US, "Stal i aluminium (232)", "ep_969183644756660224",
     ["gtaa_20180308_USA", "fr_2018-05761", "gtai_20180323_USA"]),
    ("2018-04-02", ET_CN, "Chiny: odwet za 232 (128 produktów)", None,
     ["gtaa_20180401_CHN", "gtai_20180402_CHN"]),
    ("2018-06-01", ET_US, "232 na UE, Kanadę i Meksyk", None, ["gtai_20180601_USA"]),
    ("2018-07-06", ET_US, "Lista 1: 25% na 34 mld + odwet Chin", None,
     ["gtaa_20180615_CHN", "fr_2018-13248", "gtai_20180706_CHN"]),
    ("2018-08-23", ET_US, "Lista 2: 25% na 16 mld + odwet Chin", None,
     ["gtaa_20180803_CHN", "fr_2018-17709", "fre_2018-17709", "gtai_20180823_CHN"]),
    ("2018-09-24", ET_US, "Lista 3: 10% na 200 mld + odwet Chin 60 mld", "ep_1041630722413527040",
     ["gtaa_20180918_CHN", "fr_2018-20610", "gtai_20180924_CHN"]),
    ("2019-05-10", ET_US, "Podwyżka 10 → 25% na 200 mld", "ep_1125069836088950784", ["fr_2019-09681"]),
    ("2019-06-01", ET_CN, "Chiny: podwyżka odwetu na 60 mld", None, ["gtaa_20190513_CHN", "gtai_20190601_CHN"]),
    ("2019-09-01", ET_US, "Lista 4A: 15% na 112 mld + odwet Chin 75 mld", "ep_1156979443900067841",
     ["fr_2019-17865", "gtaa_20190823_CHN", "fr_2019-18838", "fre_2019-18838", "gtai_20190901_CHN"]),
], columns=["day", "at", "name", "tweet_id", "event_ids"])


def round_id(r) -> str:
    return f"{r['day']}_" + re.sub(r"\W+", "_", r["name"])[:40].strip("_")


def effective_time(r) -> pd.Timestamp:
    hm, tz = r["at"].split()
    return pd.Timestamp(f"{r['day']} {hm}", tz=tz).tz_convert("UTC")


# ------------------------------------------------------------------ dane
def download_m5(cfg: Config, instrument: str, prefix: str, start: str, end: str, out_dir="data/m5") -> list[Path]:
    """Świece 5-min bid i ask z Dukascopy zapisane w formacie plików FinanceAI (timestamp w ms + OHLCV)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fetcher, paths = DukascopyFetcher(cfg), []
    for side in ("bid", "ask"):
        p = out_dir / f"{prefix}-m5-{side}-{start}-{end}.csv"
        if not p.exists():
            d = fetcher.fetch(instrument, start, end, interval="MIN_5", side=side.upper())
            d.index = d.index.as_unit("ms").asi8
            d.to_csv(p, index_label="timestamp")
        paths.append(p)
    return paths


def load_ohlc(cfg: Config, label: str) -> pd.DataFrame:
    """OHLC środka (bid+ask)/2 z plików *_clean.csv zapisanych przez MarketCleaner."""
    sides = {}
    for side in ("bid", "ask"):
        d = pd.read_csv(Path(cfg.out_root) / "market" / f"{tag_of(label)}_{side}_clean.csv", index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        sides[side] = d[["open", "high", "low", "close"]]
    b, a = sides["bid"].align(sides["ask"], join="inner")
    return ((b + a) / 2).dropna()


# ------------------------------------------------------------------ oś zdarzeń
def round_markers(r, events: pd.DataFrame, pad_days: int = 2) -> pd.DataFrame:
    """Zdarzenia rundy: tweet A, powiązane GTA/FR oraz chwila B. GTA i FR mają tylko datę: stawiamy je o 9:00 NY tego dnia
    (FR publikuje ok. 8:45 ET), a nie o 00:00 UTC, które wypada wieczorem dnia poprzedniego w NY."""
    ids = list(r["event_ids"]) + ([r["tweet_id"]] if pd.notna(r["tweet_id"]) else [])
    m = events[events["event_id"].isin(ids)][["event_id", "kind", "t", "precision", "title"]].copy()
    m["t"] = pd.to_datetime(m["t"], utc=True)
    day = m["precision"] == "day"
    m.loc[day, "t"] = [pd.Timestamp(f"{t:%Y-%m-%d} 09:00", tz=NY).tz_convert("UTC") for t in m.loc[day, "t"]]
    m.loc[day, "title"] = "(tylko data, 9:00 ET umownie) " + m.loc[day, "title"].astype(str)
    b = pd.DataFrame([{"event_id": "B", "kind": "B", "t": effective_time(r), "precision": "exact",
                       "title": f"{r['name']}: wejście w życie ({r['at'].split()[0]} {r['at'].split()[1]})"}])
    m = pd.concat([m, b], ignore_index=True).sort_values("t")
    m["label"] = m["kind"].map(KIND_LABEL)
    return m.reset_index(drop=True)


# ------------------------------------------------------------------ istotność
def _first_open(t: pd.Timestamp, price: pd.Series, wait="3D"):
    i = price.index.searchsorted(t)
    return price.index[i] if i < len(price) and price.index[i] - t <= pd.Timedelta(wait) else pd.NaT


def round_significance(rounds: pd.DataFrame, events: pd.DataFrame, markets: dict, bounds, k: int = 1000,
                       seed: int = 0) -> pd.DataFrame:
    """Wiersz = runda x moment (A/B) x instrument x horyzont: zwrot, średnia |tła|, nadwyżka [pb], p, q.
    markets: etykieta -> DataFrame z mid_open i mid_close (CleanLoader.market).
    Rynek otwarty: zwrot od pierwszej świecy po zdarzeniu, tło = matched_placebo (ta sama pora tygodnia).
    Rynek zamknięty (weekend, noc, przerwa): zwrot od ostatniej ceny przed zdarzeniem do otwarcia + h, tło = inne
    przerwy tego samego typu w okresie badania, bez tweetów o cłach i bez kotwic rund (closed_gap)."""
    ev_t = events.set_index("event_id")["t"].pipe(pd.to_datetime, utc=True)
    anchors = []
    for _, r in rounds.iterrows():
        if pd.notna(r["tweet_id"]):
            anchors.append((round_id(r), "A", ev_t[r["tweet_id"]]))
        anchors.append((round_id(r), "B", effective_time(r)))
    busy = pd.concat([events.loc[events["kind"] == "trump_episode", "t"].pipe(pd.to_datetime, utc=True),
                      pd.Series([t for _, _, t in anchors])])
    rows = []
    for inst, d in markets.items():
        price = d["mid_open"].dropna()
        cr = cg.closure_returns(cg.closures(d), price, HORIZONS)
        ctl = cr[cg.control_mask(cr, bounds, busy)]
        for anchor in ("A", "B"):
            sub = [(rid, t) for rid, a, t in anchors if a == anchor]
            pos = cg.locate([t for _, t in sub], cr)
            closed = [(rid, cr.iloc[j]) for (rid, _), j in zip(sub, pos) if j >= 0]
            for rid, c in closed:
                pool = ctl[ctl["type"] == c["type"]]
                for h in HORIZONS:
                    x, cc = c[f"full_{h}"], pool[f"full_{h}"].dropna().abs().to_numpy()
                    rows.append({"round": rid, "anchor": anchor, "t_rynek": c["t_open"], "instrument": inst,
                                 "horizon": h, "closed": c["type"], "ret": x, "abs_ret": abs(x),
                                 "ctl_abs": cc.mean() if len(cc) else np.nan, "ctl_n": len(cc),
                                 "p": (1 + (cc >= abs(x)).sum()) / (len(cc) + 1) if len(cc) and np.isfinite(x) else np.nan})
            sub = [(rid, _first_open(t, price)) for (rid, t), j in zip(sub, pos) if j < 0]
            sub = [(rid, t) for rid, t in sub if pd.notna(t)]
            if not sub:
                continue
            times = pd.DatetimeIndex([t for _, t in sub])
            R = _fwd(times, price, HORIZONS)
            pl = HorizonTools.matched_placebo(times, price, bounds, k=k, seed=seed, exclude="1D")
            C = _fwd(pl["time"], price, HORIZONS).abs()
            order = np.argsort(times.asi8, kind="stable")   # matched_placebo numeruje zdarzenia po sortowaniu
            for pos_, i in enumerate(order):
                c = C[pl["event_pos"].to_numpy() == pos_]
                for h in HORIZONS:
                    r_abs, cc = abs(R[h].iat[i]), c[h].dropna().to_numpy()
                    rows.append({"round": sub[i][0], "anchor": anchor, "t_rynek": times[i], "instrument": inst,
                                 "horizon": h, "closed": "", "ret": R[h].iat[i], "abs_ret": r_abs,
                                 "ctl_abs": cc.mean() if len(cc) else np.nan, "ctl_n": len(cc),
                                 "p": (1 + (cc >= r_abs).sum()) / (len(cc) + 1) if len(cc) and np.isfinite(r_abs) else np.nan})
    out = pd.DataFrame(rows)
    out["excess_pb"] = 1e4 * (out["abs_ret"] - out["ctl_abs"])
    out["q"] = out.groupby("round")["p"].transform(lambda x: fdr_bh(x.to_numpy(float), floor=1 / (k + 1)))
    out["sig"] = out["q"] < 0.05
    return out


def mark(p, q) -> str:
    return "★" if q < 0.05 else "°" if p < 0.05 else ""


def sig_summary(sig: pd.DataFrame) -> pd.DataFrame:
    """Dla każdej rundy: pola istotne po BH (★) oraz tylko bez korekty (°)."""
    lab = sig["anchor"] + ":" + sig["instrument"] + " " + sig["horizon"] + " (" + sig["excess_pb"].round(1).astype(str) + " pb)"
    fdr = lab[sig["sig"]].groupby(sig["round"]).agg(", ".join).rename("istotne_fdr")
    raw = lab[~sig["sig"] & (sig["p"] < 0.05)].groupby(sig["round"]).agg(", ".join).rename("tylko_p<0,05")
    return pd.concat([fdr, raw], axis=1).fillna("")


def summary_text(row) -> str:
    if row["istotne_fdr"]:
        return "★ istotne po BH: " + row["istotne_fdr"]
    if row["tylko_p<0,05"]:
        return "brak istotnych po BH; ° p < 0,05 bez korekty: " + row["tylko_p<0,05"]
    return "brak istotnego efektu"


# ------------------------------------------------------------------ wykres
def _resample(d: pd.DataFrame, freq: str) -> pd.DataFrame:
    return d.resample(freq).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def _ny(t) -> str:
    return pd.Timestamp(t).tz_convert(NY).strftime("%Y-%m-%d %H:%M ET")


def round_figure(r, markers: pd.DataFrame, ohlc: dict, rows: list, before_days: int = 7, after_days: int = 7,
                 freq: str = "1h") -> go.Figure:
    """Jedna oś czasu rundy: na górze pasek zdarzeń, pod nim po jednym wierszu świec na instrument (rows = etykiety
    z `ohlc`). Pionowe linie zdarzeń przechodzą przez wszystkie wiersze. Świece 1h (przybliżaj myszką)."""
    lo, hi = markers["t"].min() - pd.Timedelta(days=before_days), markers["t"].max() + pd.Timedelta(days=after_days)
    n = len(rows) + 1
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.012,
                        row_heights=[1] + [1] * len(rows))
    for lab, g in markers.groupby("label", sort=False):
        fig.add_trace(go.Scatter(x=g["t"], y=[lab] * len(g), mode="markers", name=lab,
                                 marker=dict(size=13, color=KIND_COLOR.get(lab, "#888"),
                                             symbol="diamond" if lab == "wejście w życie" else "circle"),
                                 customdata=np.stack([g["t"].map(_ny), g["title"].str.slice(0, 160)], axis=-1),
                                 hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra>" + lab + "</extra>"),
                      row=1, col=1)
    for i, lab in enumerate(rows, start=2):
        d = ohlc[lab].loc[lo:hi]
        d = _resample(d, freq)
        fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                     name=lab, showlegend=False), row=i, col=1)
        fig.update_yaxes(title_text=lab, title_font=dict(size=11), row=i, col=1)
    for _, e in markers.iterrows():
        fig.add_shape(type="line", x0=e["t"], x1=e["t"], xref="x", yref="paper", y0=0, y1=1,
                      line=dict(color=KIND_COLOR.get(e["label"], "#888"), width=2 if e["kind"] == "B" else 1,
                                dash="solid" if e["kind"] in ("B", "trump_episode") else "dot"))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(KIND_COLOR), tickmode="linear", dtick=1,
                     range=[-0.5, len(KIND_COLOR) - 0.5], row=1, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(title=dict(text=f"<b>{r['day']} · {r['name']}</b><br><sup>świece {freq} (przybliżaj myszką), "
                                      "linie = zdarzenia, najedź na punkt w górnym pasku, żeby zobaczyć treść; "
                                      "ceny akcji skorygowane o późniejsze splity (np. Apple 4:1 i Tesla 5:1 w 2020)</sup>"),
                      height=150 + 170 * n, template="plotly_white", margin=dict(t=110, l=150),
                      legend=dict(orientation="h", x=0, y=-0.01, yanchor="top"))
    return fig
