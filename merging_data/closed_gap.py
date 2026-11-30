"""Zdarzenia przy zamkniętym rynku: luka między ostatnią ceną przed zdarzeniem a pierwszą po otwarciu.

round_significance liczy zwrot od pierwszej świecy po zdarzeniu, więc gdy tweet pada w weekend albo w przerwie,
cały ruch na otwarciu (luka) wypada z pomiaru. Tu: zwrot pełny = luka + zwrot od otwarcia, a tłem są inne przerwy
tego samego typu (weekend / noc / przerwa śróddzienna) w okresie badania, bez przerw z tweetami o cłach.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .panel import _fwd

STEP = pd.Timedelta("5min")
MIN_CLOSED = pd.Timedelta("30min")


def closures(d: pd.DataFrame) -> pd.DataFrame:
    """Każda przerwa w notowaniach dłuższa niż MIN_CLOSED: cena zamknięcia przed, cena otwarcia po, luka (log)."""
    d = d[["mid_open", "mid_close"]].dropna()
    t = d.index
    i = np.flatnonzero((t[1:] - t[:-1]) > MIN_CLOSED)
    cl = pd.DataFrame({"t_close": t[i] + STEP, "t_open": t[i + 1],
                       "p_close": d["mid_close"].to_numpy()[i], "p_open": d["mid_open"].to_numpy()[i + 1]})
    dur = cl["t_open"] - cl["t_close"]
    cl["type"] = np.select([dur > pd.Timedelta("36h"), dur > pd.Timedelta("3h")], ["weekend", "noc"], "przerwa")
    cl["gap"] = np.log(cl["p_open"] / cl["p_close"])
    return cl


def closure_returns(cl: pd.DataFrame, price: pd.Series, horizons: dict) -> pd.DataFrame:
    """Dla każdej przerwy: luka oraz zwrot pełny od ceny przed przerwą do otwarcia + h."""
    R = _fwd(pd.DatetimeIndex(cl["t_open"]), price, horizons)
    full = R.add(cl["gap"].to_numpy(), axis=0)
    return pd.concat([cl.reset_index(drop=True), full.add_prefix("full_"), R.add_prefix("open_")], axis=1)


def locate(times, cl: pd.DataFrame) -> np.ndarray:
    """Indeks przerwy, w którą wpada każda chwila (-1 = rynek otwarty)."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), utc=True))
    j = pd.DatetimeIndex(cl["t_open"]).searchsorted(t, side="right")
    jj = np.minimum(j, len(cl) - 1)
    inside = (j < len(cl)) & (pd.DatetimeIndex(cl["t_close"])[jj] <= t)
    return np.where(inside, jj, -1)


def control_mask(cr: pd.DataFrame, bounds, busy_times) -> np.ndarray:
    """Przerwy w okresie badania, w których nie było żadnego zdarzenia z `busy_times`."""
    m = np.zeros(len(cr), dtype=bool)
    for a, b in bounds:
        m |= ((cr["t_open"] >= a) & (cr["t_open"] < b)).to_numpy()
    busy = locate(busy_times, cr)
    m[busy[busy >= 0]] = False
    return m


def event_table(anchors: pd.DataFrame, d: pd.DataFrame, horizons: dict, bounds, busy_times) -> pd.DataFrame:
    """anchors: kolumny `name`, `t`. Wiersz = zdarzenie x horyzont: zwrot od otwarcia (jak w round_significance),
    zwrot pełny z luką, p empiryczne pełnego |zwrotu| na tle przerw tego samego typu bez tweetów o cłach."""
    cr = closure_returns(closures(d), d["mid_open"].dropna(), horizons)
    ctl = cr[control_mask(cr, bounds, busy_times)]
    pos = locate(anchors["t"], cr)
    rows = []
    for (_, a), j in zip(anchors.iterrows(), pos):
        if j < 0:
            rows.append({"name": a["name"], "t": a["t"], "closed": False})
            continue
        c, pool = cr.iloc[j], ctl[ctl["type"] == cr.iloc[j]["type"]]
        for h in ["luka", *horizons]:
            x = c["gap"] if h == "luka" else c[f"full_{h}"]
            ref = (pool["gap"] if h == "luka" else pool[f"full_{h}"]).dropna().abs().to_numpy()
            rows.append({"name": a["name"], "t": a["t"], "closed": True, "type": c["type"],
                         "t_close": c["t_close"], "t_open": c["t_open"], "horizon": h,
                         "od_otwarcia_pct": np.nan if h == "luka" else 100 * c[f"open_{h}"],
                         "z_luką_pct": 100 * x, "tło_|ret|_pct": 100 * ref.mean(), "n_tła": len(ref),
                         "p": (1 + (ref >= abs(x)).sum()) / (len(ref) + 1) if np.isfinite(x) else np.nan})
    return pd.DataFrame(rows)


def pooled_test(times, d: pd.DataFrame, horizons: dict, bounds, n_perm: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Czy przerwy z tweetem o cłach mają większą |lukę| / |zwrot pełny| niż przerwy bez? Test permutacyjny w typie."""
    cr = closure_returns(closures(d), d["mid_open"].dropna(), horizons)
    inb = control_mask(cr, bounds, [])
    hit = np.zeros(len(cr), dtype=bool)
    pos = locate(times, cr)
    hit[pos[pos >= 0]] = True
    rng, rows = np.random.default_rng(seed), []
    for typ in ("weekend", "noc", "przerwa"):
        sel = inb & (cr["type"] == typ).to_numpy()
        for h in ["luka", *horizons]:
            v = (cr["gap"] if h == "luka" else cr[f"full_{h}"]).to_numpy()[sel]
            lab, ok = hit[sel], np.isfinite(v)
            v, lab = np.abs(v[ok]), lab[ok]
            if lab.sum() == 0 or (~lab).sum() == 0:
                continue
            obs = v[lab].mean() - v[~lab].mean()
            perm = np.array([v[p].mean() - v[~p].mean() for p in (rng.permutation(lab) for _ in range(n_perm))])
            rows.append({"type": typ, "horizon": h, "n_tweet": lab.sum(), "n_bez": (~lab).sum(),
                         "|ret| z tweetem [%]": 100 * v[lab].mean(), "|ret| bez [%]": 100 * v[~lab].mean(),
                         "p": (1 + (perm >= obs).sum()) / (n_perm + 1)})
    return pd.DataFrame(rows)


def case_figure(markets: dict, t_event: pd.Timestamp, lo, hi, title: str) -> go.Figure:
    """Cena środka w % względem ostatniej ceny przed zdarzeniem; linia = tweet, kropki = pierwsza świeca po nim."""
    fig = make_subplots(rows=len(markets), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=list(markets))
    for i, (lab, d) in enumerate(markets.items(), start=1):
        x = d.loc[lo:hi, "mid_close"].resample("5min").last()
        ref = x[x.index < t_event].dropna().iloc[-1]
        y = 100 * (x / ref - 1)
        fig.add_trace(go.Scatter(x=x.index, y=y, mode="lines", name=lab, line=dict(width=1.2), connectgaps=False,
                                 showlegend=False), row=i, col=1)
        t0 = x.dropna().index[x.dropna().index > t_event][0]
        fig.add_trace(go.Scatter(x=[t0], y=[y[t0]], mode="markers", marker=dict(size=9, color="#d62728"),
                                 name="pierwsza świeca (start pomiaru)", showlegend=i == 1), row=i, col=1)
        fig.add_hline(y=0, line=dict(dash="dot", color="grey"), row=i, col=1)
        fig.update_yaxes(title_text="% vs przed tweetem", row=i, col=1)
    fig.add_vline(x=t_event, line=dict(color="#1f77b4", width=2))
    fig.update_layout(title=title, height=260 * len(markets), template="plotly_white", hovermode="x unified")
    return fig
