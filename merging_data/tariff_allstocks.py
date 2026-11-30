"""Wszystkie spółki (FinanceAI + pobrane do 04) wokół zdarzeń z 9 rund ceł, na danych dziennych.

Dzień spółki kończy się jej ostatnią świecą sesji (czas giełdy macierzystej); indeks macierzysty bierzemy w tej samej chwili.
Zwrot ponad rynek = r_spółki - beta * r_indeksu, beta z 2018-2019; z = zwrot ponad rynek / jego odchylenie standardowe.
Zdarzenie trafia do pierwszego zamknięcia spółki PO jego czasie: tweet i wejście w życie mają dokładny czas, ogłoszenia GTA
i dokumenty FR tylko datę, więc przyjmujemy 9:00 NY (FR publikuje ok. 8:45 ET).
Tło: ta sama miara dla każdego dnia 2018-2019 (zdarzenie o 9:00 NY), więc percentyl mówi, jak nietypowy był dzień zdarzenia.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .tariff_rounds import ROUNDS, effective_time, round_id, round_markers
from .tariff_stocks import STOCKS

HOME = {"ususd": ("usa500idxusd", "America/New_York", "USA"), "hkhkd": ("hkgidxhkd", "Asia/Hong_Kong", "Hongkong"),
        "jpjpy": ("jpnidxjpy", "Asia/Tokyo", "Japonia"), "deeur": ("deuidxeur", "Europe/Berlin", "Niemcy"),
        "freur": ("eusidxeur", "Europe/Paris", "Francja"), "eseur": ("eusidxeur", "Europe/Madrid", "Hiszpania"),
        "beeur": ("eusidxeur", "Europe/Brussels", "Belgia"), "dkdkk": ("eusidxeur", "Europe/Copenhagen", "Dania"),
        "gbgbx": ("gbridxgbp", "Europe/London", "W. Brytania"), "chchf": ("cheidxchf", "Europe/Zurich", "Szwajcaria")}
EXTRA_SECTOR = {"xususd": "materials", "aaususd": "materials", "tkadeeur": "materials", "fususd": "consumer_discretionary",
                "catususd": "industrials", "tsnususd": "consumer_staples", "stzususd": "consumer_staples",
                "deususd": "industrials", "vkfreur": "energy", "gmususd": "consumer_discretionary",
                "bmwdeeur": "consumer_discretionary", "daideeur": "consumer_discretionary", "tslaususd": "consumer_discretionary",
                "muususd": "technology", "amdususd": "technology", "amatususd": "technology", "bbyususd": "consumer_discretionary",
                "2018hkhkd": "technology", "ppgususd": "materials", "adsdeeur": "consumer_discretionary",
                "vfcususd": "consumer_discretionary"}
TYPES = {"trump_episode": "tweet", "gta_announced": "ogłoszenie", "fr": "ogłoszenie", "B": "wejście w życie"}
NY = "America/New_York"


def universe(financeai_data: Path) -> pd.DataFrame:
    """Spółki z FinanceAI (companies.csv + sectors.csv) i spółki dobrane do rund, które pobraliśmy osobno."""
    c = pd.read_csv(financeai_data / "companies.csv", sep="\t")
    s = pd.read_csv(financeai_data / "sectors.csv", sep="\t")
    u = c.merge(s, on="instrument", how="left").rename(columns={"company": "name"})
    extra = pd.DataFrame([(p, lab, EXTRA_SECTOR[p]) for lab, (p, _, _) in STOCKS.items() if p not in set(u["instrument"])],
                         columns=["instrument", "name", "sector"])
    u = pd.concat([u.assign(source="FinanceAI"), extra.assign(source="pobrane w 04")], ignore_index=True)
    u["suffix"] = u["instrument"].str[-5:]
    u[["index", "tz", "country"]] = pd.DataFrame(u["suffix"].map(HOME).tolist(), index=u.index)
    u["name"] = u["name"].str.replace(r"\s+(INC|CORP|CO|PLC|AG|SA|SE|LTD|Ltd|Corp|Holdings|HOLDING|GROUP).*$", "", regex=True).str.title()
    return u.reset_index(drop=True)


# ------------------------------------------------------------------ dane dzienne
def _read_close(path: Path, lo, hi) -> pd.Series:
    d = pd.read_csv(path, usecols=["timestamp", "close"])
    t = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    s = pd.Series(d["close"].to_numpy(float), index=t).sort_index()
    return s[(s.index >= lo) & (s.index < hi)]


def daily_panel(u: pd.DataFrame, m5_dirs: list, lo="2017-12-01", hi="2020-01-15") -> pd.DataFrame:
    """Wiersz = spółka x dzień sesji: chwila zamknięcia (ostatnia świeca), cena spółki i indeksu w tej chwili.
    Ceny bid (do zwrotów dziennych spread nie ma znaczenia)."""
    lo, hi = pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")
    find = lambda p: next(f for d in m5_dirs for f in sorted(Path(d).glob(f"{p}-m5-bid-*.csv")))
    idx = {i: _read_close(find(i), lo, hi) for i in u["index"].unique()}
    rows = []
    for _, x in u.iterrows():
        s = _read_close(find(x["instrument"]), lo, hi)
        last = s.groupby(s.index.tz_convert(x["tz"]).date).tail(1)
        m = idx[x["index"]].reindex(last.index, method="ffill", tolerance=pd.Timedelta("2h"))
        rows.append(pd.DataFrame({"instrument": x["instrument"], "close_t": last.index, "stock": last.to_numpy(),
                                  "index": m.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def abnormal(panel: pd.DataFrame, lo="2018-01-01", hi="2020-01-01") -> pd.DataFrame:
    """Zwrot spółki, indeksu, beta, zwrot ponad rynek i z (dla dni 2018-2019)."""
    out = []
    for inst, g in panel.groupby("instrument", sort=False):
        g = g.sort_values("close_t").copy()
        g["r_s"], g["r_m"] = np.log(g["stock"]).diff(), np.log(g["index"]).diff()
        g = g[(g["close_t"] >= pd.Timestamp(lo, tz="UTC")) & (g["close_t"] < pd.Timestamp(hi, tz="UTC"))].dropna(subset=["r_s", "r_m"])
        g = g[g["r_s"].abs() < 0.5]                                     # pojedyncze błędy cen (np. split bez korekty)
        beta = g["r_s"].cov(g["r_m"]) / g["r_m"].var()
        g["beta"], g["abn"] = beta, g["r_s"] - beta * g["r_m"]
        g["z"] = g["abn"] / g["abn"].std()
        g["z_m"] = g["r_m"] / g["r_m"].std()
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ zdarzenia
def event_list(events: pd.DataFrame, rounds: pd.DataFrame = ROUNDS) -> pd.DataFrame:
    """Zdarzenia 9 rund: tweet (dokładny czas), ogłoszenie GTA / dokument FR (data, 9:00 NY), wejście w życie (00:01 ET).
    Jeden wiersz na rundę x typ x dzień."""
    rows = []
    for _, r in rounds.iterrows():
        m = round_markers(r, events)
        m = m[m["kind"].isin(list(TYPES))]
        for _, e in m.iterrows():
            t = e["t"] if e["precision"] == "exact" else pd.Timestamp(e["t"].strftime("%Y-%m-%d") + " 09:00", tz=NY).tz_convert("UTC")
            rows.append({"round": round_id(r), "round_name": r["name"], "type": TYPES[e["kind"]], "t": t,
                         "title": str(e["title"])[:120]})
    ev = pd.DataFrame(rows)
    ev["day"] = ev["t"].dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    ev = ev.groupby(["round", "type", "day"], sort=False).agg(round_name=("round_name", "first"), t=("t", "min"),
                                                               title=("title", "first")).reset_index()
    ev["event"] = ev["day"] + " · " + ev["type"] + " · " + ev["round_name"].str.slice(0, 28)
    return ev.sort_values("t").reset_index(drop=True)


def _first_close_after(t, abn: pd.DataFrame, days: int = 1) -> pd.DataFrame:
    """Dla każdej spółki suma zwrotów z `days` pierwszych sesji zamkniętych po chwili t."""
    a = abn[abn["close_t"] > t].sort_values("close_t").groupby("instrument").head(days)
    g = a.groupby("instrument")
    return pd.DataFrame({"abn": g["abn"].sum(), "z": g["z"].sum() / np.sqrt(days), "r_s": g["r_s"].sum(),
                         "r_m": g["r_m"].sum(), "close_t": g["close_t"].first()})


def event_matrix(ev: pd.DataFrame, abn: pd.DataFrame, days: int = 1) -> pd.DataFrame:
    """Wiersz = zdarzenie x spółka: zwrot ponad rynek i z w pierwszej sesji (albo sumie `days` sesji) po zdarzeniu."""
    parts = [_first_close_after(e["t"], abn, days).assign(event=e["event"], type=e["type"], round=e["round"])
             for _, e in ev.iterrows()]
    return pd.concat(parts).reset_index()


def background(abn: pd.DataFrame, u: pd.DataFrame, days: int = 1, sp_index="usa500idxusd") -> pd.DataFrame:
    """Te same miary dla każdego dnia roboczego 2018-2019 ze 'zdarzeniem' o 9:00 NY: rozkład odniesienia."""
    us = set(u.loc[u["index"] == sp_index, "instrument"])
    out = []
    for d in pd.bdate_range("2018-01-08", "2019-12-20"):
        t = pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:00", tz=NY).tz_convert("UTC")
        x = _first_close_after(t, abn, days)
        out.append({"t": t, "mean_abs_z": x["z"].abs().mean(), "share_big": (x["z"].abs() > 2).mean(),
                    "sp": x.loc[x.index.isin(us), "r_m"].median()})
    return pd.DataFrame(out)


def event_summary(ev: pd.DataFrame, mat: pd.DataFrame, bg: pd.DataFrame, u: pd.DataFrame, sp_index="usa500idxusd") -> pd.DataFrame:
    """Na zdarzenie: ruch S&P 500, średnie |z| spółek i jego percentyl na tle wszystkich dni, odsetek spółek z |z| > 2,
    trzy największe ruchy ponad rynek."""
    names = u.set_index("instrument")["name"]
    us = set(u.loc[u["index"] == sp_index, "instrument"])
    sp_all = bg["sp"].dropna()
    rows = []
    for e, g in mat.groupby("event", sort=False):
        m_abs = g["z"].abs().mean()
        top = g.reindex(g["z"].abs().sort_values(ascending=False).index).head(3)
        sp = g.loc[g["instrument"].isin(us), "r_m"].median()
        rows.append({"event": e, "S&P 500 [%]": 100 * sp, "percentyl |S&P|": 100 * (sp_all.abs() < abs(sp)).mean(),
                     "średnie |z| spółek": m_abs, "percentyl dnia": 100 * (bg["mean_abs_z"] < m_abs).mean(),
                     "spółki z |z|>2 [%]": 100 * (g["z"].abs() > 2).mean(),
                     "największe ruchy ponad rynek": ", ".join(f"{names[i]} {100 * a:+.1f}%" for i, a in zip(top["instrument"], top["abn"]))})
    s = pd.DataFrame(rows)
    return ev[["event", "type", "round"]].merge(s, on="event")


def exposure_ranking(mat: pd.DataFrame, abn: pd.DataFrame, u: pd.DataFrame, n_sim: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Na spółkę i typ zdarzenia: średnie z po wszystkich zdarzeniach tego typu i p (dwustronne) z losowych dni sesyjnych
    (tyle samo dni, n_sim losowań). Ujemne = spółka zwykle traci względem rynku po zdarzeniach celnych."""
    rng = np.random.default_rng(seed)
    zs = abn.pivot_table(index="close_t", columns="instrument", values="z")
    rows = []
    for (inst, typ), g in mat.groupby(["instrument", "type"]):
        pool = zs[inst].dropna().to_numpy()
        k = len(g)
        sims = pool[rng.integers(0, len(pool), (n_sim, k))].mean(1)
        obs = g["z"].mean()
        rows.append({"instrument": inst, "type": typ, "n": k, "średnie z": obs, "średnio ponad rynek [%]": 100 * g["abn"].mean(),
                     "p": min(1.0, 2 * min((sims <= obs).mean(), (sims >= obs).mean()))})
    r = pd.DataFrame(rows).merge(u[["instrument", "name", "sector", "country"]], on="instrument")
    return r


def heatmap(mat: pd.DataFrame, ev: pd.DataFrame, u: pd.DataFrame) -> go.Figure:
    """Spółki (wiersze, pogrupowane po kraju i sektorze) x zdarzenia (kolumny, w czasie): z ruchu ponad rynek."""
    order = u.sort_values(["country", "sector", "name"])
    lab = order.set_index("instrument").apply(lambda x: f"{x['name']} · {x['sector']} · {x['country']}", axis=1)
    z = mat.pivot_table(index="instrument", columns="event", values="z").reindex(index=order["instrument"], columns=ev["event"])
    a = mat.pivot_table(index="instrument", columns="event", values="abn").reindex(index=z.index, columns=z.columns)
    fig = go.Figure(go.Heatmap(z=z.clip(-4, 4), x=z.columns, y=lab.reindex(z.index), customdata=100 * a, zmid=0,
                               colorscale="RdBu", colorbar_title="z",
                               hovertemplate="%{y}<br>%{x}<br>ponad rynek %{customdata:+.1f}%<br>z = %{z:.1f}<extra></extra>"))
    fig.update_layout(title="Ruch ponad rynek w pierwszej sesji po zdarzeniu (z: ile typowych dziennych odchyleń; "
                            "niebieski = wzrost, czerwony = spadek względem indeksu)",
                      height=16 * len(z) + 300, template="plotly_white", margin=dict(l=330, b=260),
                      xaxis=dict(tickangle=-60, tickfont=dict(size=9)), yaxis=dict(tickfont=dict(size=9), autorange="reversed"))
    return fig


def market_test(summary: pd.DataFrame, bg: pd.DataFrame, n_sim: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Czy w dni zdarzeń rynek (|S&P 500|) i spółki względem rynku (średnie |z|) ruszają się mocniej niż w zwykły dzień?
    p jednostronne z losowania tylu samo zwykłych dni (n_sim razy)."""
    rng = np.random.default_rng(seed)
    sp, disp = bg["sp"].abs().dropna().to_numpy(), bg["mean_abs_z"].dropna().to_numpy()
    rows = []
    for typ, g in summary.groupby("type", sort=False):
        k = len(g)
        obs_sp, obs_d = (g["S&P 500 [%]"] / 100).abs().mean(), g["średnie |z| spółek"].mean()
        sim_sp = sp[rng.integers(0, len(sp), (n_sim, k))].mean(1)
        sim_d = disp[rng.integers(0, len(disp), (n_sim, k))].mean(1)
        rows.append({"typ": typ, "dni": k, "|S&P 500| [%]": 100 * obs_sp, "zwykły dzień [%]": 100 * sp.mean(),
                     "p rynek": (sim_sp >= obs_sp).mean(), "średnie |z| spółek": obs_d, "zwykły dzień": disp.mean(),
                     "p spółki": (sim_d >= obs_d).mean()})
    return pd.DataFrame(rows)


def top_movers(mat: pd.DataFrame, u: pd.DataFrame, round_id: str, z_min: float = 3.0, n: int = 6) -> pd.DataFrame:
    """Spółki, które w którymś zdarzeniu rundy ruszyły się względem rynku o |z| >= z_min (najwyżej n, malejąco po |z|).
    |z| >= 3 to ok. 0,3% zwykłych dni, czyli przy 112 spółkach mniej niż jedna przypadkowa spółka na zdarzenie."""
    d = mat[mat["round"] == round_id].dropna(subset=["z"])
    d = d.loc[d["z"].abs().groupby(d["instrument"]).idxmax()]
    d = d[d["z"].abs() >= z_min].sort_values("z", key=np.abs, ascending=False).head(n)
    d = d.merge(u[["instrument", "name", "sector", "country"]], on="instrument")
    if d.empty:
        return d.assign(label=pd.Series(dtype=str))[["instrument", "name", "sector", "country", "event", "z", "abn", "label"]]
    d["day"] = d["event"].str.slice(0, 10)
    d["label"] = d["name"] + " · z " + d["z"].map(lambda z: f"{z:+.1f}").str.replace(".", ",") + " (" + d["day"] + ")"
    return d[["instrument", "name", "sector", "country", "event", "z", "abn", "label"]]


def load_m5(instrument: str, m5_dirs: list, lo, hi) -> pd.DataFrame:
    """Świece 5-min (strona bid) spółki z plików Dukascopy, do wykresu."""
    path = next(f for d in m5_dirs for f in sorted(Path(d).glob(f"{instrument}-m5-bid-*.csv")))
    d = pd.read_csv(path)
    d.index = pd.to_datetime(d.pop("timestamp"), unit="ms", utc=True)
    return d.loc[pd.Timestamp(lo):pd.Timestamp(hi), ["open", "high", "low", "close"]]
