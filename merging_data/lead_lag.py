"""Czy rynek rusza się PRZED tweetem o cłach albo przed oficjalnym ogłoszeniem (wyciek, albo Trump reaguje na rynek)?

1. Profil godzinowy wokół tweetów: w każdym przedziale (np. co 1h od t-24h do t+6h) |zwrot| i zwrot ze znakiem minus średnia
   z k chwil placebo o tej samej porze tygodnia (ten sam offset od chwili placebo). CI z bootstrapu po dniach NY.
2. Test okien przed tweetem: zwrot z ostatnich 1h / 4h / 24h przed tweetem na tle placebo. Ujemny = tweety o cłach przychodzą
   po spadkach (Trump reaguje na rynek albo rynek zna wiadomość wcześniej).
3. Dni wokół ogłoszeń GTA i dokumentów FR (tylko data): dzienny zwrot S&P 500 w dniach -3..+3 na tle zwykłego dnia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cleaning_data.horizons import HorizonTools
from .events import NY


def _bin_returns(t_ns: np.ndarray, edges_ns: np.ndarray, pi, px, tol) -> np.ndarray:
    """log P(t+b) - log P(t+a) dla kolejnych przedziałów [a, b); NaN gdy brak świeżej ceny na którymkolwiek końcu."""
    P = np.stack([HorizonTools._last(t_ns + e, pi, px, tol) for e in edges_ns], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.diff(np.log(P), axis=1)


def _cluster_ci(X: np.ndarray, days: np.ndarray, n_boot: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = pd.factorize(days)[0]
    G = codes.max() + 1
    ok = np.isfinite(X)
    S = np.zeros((G, X.shape[1]))
    N = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, np.where(ok, X, 0))
    np.add.at(N, codes, ok)
    idx = rng.integers(0, G, (n_boot, G))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S.sum(0) / N.sum(0)
        b = S[idx].sum(1) / N[idx].sum(1)
    return mean, np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)


def profile(times, price: pd.Series, bounds, before="24h", after="6h", step="1h", k: int = 200, n_boot: int = 2000,
            seed: int = 0) -> pd.DataFrame:
    """Przedział x (nadwyżka |zwrotu|, nadwyżka zwrotu ze znakiem) [pb] wokół zdarzeń, z 95% CI."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), utc=True)).sort_values()
    st, b, a = pd.Timedelta(step), pd.Timedelta(before), pd.Timedelta(after)
    edges = np.arange(-int(b / st), int(a / st) + 1) * st.value
    pi, px, pstep = HorizonTools._prep_price(price.dropna())
    tol = 2 * pstep
    R = _bin_returns(HorizonTools._ns(t), edges, pi, px, tol)
    pl = HorizonTools.matched_placebo(t, price, bounds, k=k, seed=seed, exclude="1D")
    Rp = _bin_returns(HorizonTools._ns(pl["time"]), edges, pi, px, tol)
    pos = pl["event_pos"].to_numpy()
    C_abs = pd.DataFrame(np.abs(Rp)).groupby(pos).mean().reindex(range(len(t))).to_numpy()
    C_sgn = pd.DataFrame(Rp).groupby(pos).mean().reindex(range(len(t))).to_numpy()
    days = t.tz_convert(NY).strftime("%Y-%m-%d").to_numpy()
    rng = np.random.default_rng(seed)
    out = {"od_h": edges[:-1] / 3.6e12}
    for name, X in (("|zwrot|", 1e4 * (np.abs(R) - C_abs)), ("zwrot", 1e4 * (R - C_sgn))):
        m, lo, hi = _cluster_ci(X, days, n_boot, rng)
        out.update({f"{name} [pb]": m, f"{name} lo": lo, f"{name} hi": hi})
    out["zdarzeń z ceną"] = np.isfinite(R).sum(0)
    return pd.DataFrame(out)


def pre_test(times, price: pd.Series, bounds, windows=("1h", "4h", "1D"), k: int = 1000, n_sim: int = 5000,
             seed: int = 0) -> pd.DataFrame:
    """Zwrot z okna tuż przed zdarzeniem: średnia [pb] i odsetek ujemnych, na tle placebo (losujemy po jednej chwili
    placebo na zdarzenie, n_sim razy). p dwustronne."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), utc=True)).sort_values()
    pl = HorizonTools.matched_placebo(t, price, bounds, k=k, seed=seed, exclude="1D")
    rng = np.random.default_rng(seed)
    rows = []
    for w in windows:
        h = pd.Timedelta(w)
        r = HorizonTools.returns_at(t - h, price, {"r": h}, end_fill="last")["r"].to_numpy()
        rp = HorizonTools.returns_at(pl["time"] - h, price, {"r": h}, end_fill="last")["r"].to_numpy()
        pos = pl["event_pos"].to_numpy()
        ok = np.isfinite(r)
        groups = [rp[(pos == i) & np.isfinite(rp)] for i in np.flatnonzero(ok)]
        keep = [len(g) > 0 for g in groups]
        r_ok = r[ok][keep]
        groups = [g for g, kk in zip(groups, keep) if kk]
        sims = np.array([g[rng.integers(0, len(g), n_sim)] for g in groups])
        obs, obs_abs = r_ok.mean(), np.abs(r_ok).mean()
        sim, sim_abs = sims.mean(0), np.abs(sims).mean(0)
        rows.append({"okno przed": w, "zdarzeń": len(r_ok), "średni zwrot [pb]": 1e4 * obs, "placebo [pb]": 1e4 * sim.mean(),
                     "p (znak)": min(1.0, 2 * min((sim <= obs).mean(), (sim >= obs).mean())),
                     "odsetek spadków": (r_ok < 0).mean(), "średni |zwrot| [pb]": 1e4 * obs_abs,
                     "placebo |zwrot| [pb]": 1e4 * sim_abs.mean(), "p (|zwrot|)": (sim_abs >= obs_abs).mean()})
    return pd.DataFrame(rows)


def daily_close(price: pd.Series) -> pd.Series:
    """Zamknięcie dnia NY (ostatnia cena przed 16:00 NY) z serii 5-min."""
    p = price.dropna()
    ny = p.index.tz_convert(NY)
    p = p[(ny.hour < 16)]
    return p.groupby(p.index.tz_convert(NY).date).last()


def day_profile(days, close: pd.Series, lags=range(-3, 4), n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Dzienny zwrot S&P 500 w dniach sesyjnych -3..+3 wokół dnia zdarzenia (dzień 0 = pierwsza sesja w dniu zdarzenia
    lub po nim). |zwrot| i zwrot ze znakiem minus średnia ze wszystkich dni; CI z bootstrapu po zdarzeniach."""
    r = np.log(close).diff().dropna()
    idx = pd.DatetimeIndex(pd.to_datetime(r.index))
    pos0 = idx.searchsorted(pd.DatetimeIndex(pd.to_datetime(pd.Series(days))))
    rng = np.random.default_rng(seed)
    rows = []
    for L in lags:
        p = pos0 + L
        v = r.to_numpy()[p[(p >= 0) & (p < len(r))]]
        b = v[rng.integers(0, len(v), (n_boot, len(v)))]
        for name, x, base in (("|zwrot|", np.abs(v), r.abs().mean()), ("zwrot", v, r.mean())):
            bx = np.abs(b) if name == "|zwrot|" else b
            rows.append({"dzień": L, "miara": name, "nadwyżka [pb]": 1e4 * (x.mean() - base),
                         "lo": 1e4 * (np.percentile(bx.mean(1), 2.5) - base), "hi": 1e4 * (np.percentile(bx.mean(1), 97.5) - base),
                         "n": len(v)})
    return pd.DataFrame(rows)


def profile_figure(profiles: dict, title: str):
    """profiles: etykieta -> wynik profile(). Dwa panele: nadwyżka |zwrotu| i zwrotu ze znakiem, pasmo = 95% CI."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("|zwrot| ponad placebo [pb]: czy rynek jest niespokojny", "zwrot ponad placebo [pb]: czy rynek spada / rośnie"))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for i, (lab, p) in enumerate(profiles.items()):
        x = p["od_h"] + 0.5
        for row, m in ((1, "|zwrot|"), (2, "zwrot")):
            c = colors[i % 4]
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[p[f"{m} hi"], p[f"{m} lo"][::-1]], fill="toself",
                                     fillcolor=c, opacity=0.15, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=row, col=1)
            fig.add_trace(go.Scatter(x=x, y=p[f"{m} [pb]"], mode="lines+markers", name=lab, legendgroup=lab, showlegend=row == 1,
                                     line=dict(color=c)), row=row, col=1)
            fig.add_hline(y=0, line=dict(color="#999", width=1), row=row, col=1)
    fig.add_vline(x=0, line=dict(color="#111", width=2))
    fig.update_xaxes(title_text="godziny względem tweeta (0 = tweet)", row=2, col=1)
    fig.update_layout(title=title, height=700, template="plotly_white")
    return fig
