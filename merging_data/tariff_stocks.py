"""Spółki najbardziej narażone na każdą rundę ceł: zwrot ponad rynek (model rynkowy) wokół A (tweet) i B (wejście w życie).

Zwrot nadzwyczajny = log S - beta * log M, gdzie M to indeks rynku macierzystego spółki (S&P 500, Hang Seng, DAX, Euro Stoxx 50),
beta z dziennych zwrotów 2018-2019. Zwrot liczony od ostatniej ceny PRZED pierwszą świecą spółki po zdarzeniu, więc obejmuje lukę
na otwarciu (wejście w życie o 00:01 ET rynek akcji USA widzi dopiero o 9:30). Placebo: wszystkie dni sesyjne z tą samą godziną
NY pierwszej świecy (np. otwarcie 9:30), poza +-1 dniem wokół zdarzeń rundy. p empiryczne, BH w obrębie rundy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .events import NY
from .merge import fdr_bh
from .tariff_rounds import ROUNDS, effective_time, round_id

HORIZONS = {"5m": "5min", "1h": "1h", "3h": "3h", "1d": "1D", "3d": "3D"}
INDEX = {"US": "S&P 500", "HK": "Hang Seng", "DE": "DAX", "FR": "Euro Stoxx 50"}
INDEX_FILES = {"DAX": "deuidxeur", "Euro Stoxx 50": "eusidxeur"}

# etykieta: (plik / prefiks, nazwa Dukascopy, rynek)
STOCKS = {
    "US Steel": ("xususd", "X.US/USD", "US"), "Alcoa": ("aaususd", "AA.US/USD", "US"),
    "ThyssenKrupp": ("tkadeeur", "TKA.DE/EUR", "DE"), "Ford": ("fususd", "F.US/USD", "US"),
    "Caterpillar": ("catususd", "CAT.US/USD", "US"), "Tyson Foods": ("tsnususd", "TSN.US/USD", "US"),
    "Constellation Brands": ("stzususd", "STZ.US/USD", "US"), "Deere": ("deususd", "DE.US/USD", "US"),
    "Vallourec": ("vkfreur", "VK.FR/EUR", "FR"), "GM": ("gmususd", "GM.US/USD", "US"),
    "BMW": ("bmwdeeur", "BMW.DE/EUR", "DE"), "Daimler": ("daideeur", "DAI.DE/EUR", "DE"),
    "Tesla": ("tslaususd", "TSLA.US/USD", "US"), "Micron": ("muususd", "MU.US/USD", "US"),
    "Texas Instruments": ("txnususd", "TXN.US/USD", "US"), "Intel": ("intcususd", "INTC.US/USD", "US"),
    "AMD": ("amdususd", "AMD.US/USD", "US"), "Applied Materials": ("amatususd", "AMAT.US/USD", "US"),
    "Apple": ("aaplususd", "AAPL.US/USD", "US"), "Best Buy": ("bbyususd", "BBY.US/USD", "US"),
    "Home Depot": ("hdususd", "HD.US/USD", "US"), "AAC Technologies": ("2018hkhkd", "2018.HK/HKD", "HK"),
    "Alibaba": ("babaususd", "BABA.US/USD", "US"), "Tencent": ("0700hkhkd", "0700.HK/HKD", "HK"),
    "ExxonMobil": ("xomususd", "XOM.US/USD", "US"), "PPG Industries": ("ppgususd", "PPG.US/USD", "US"),
    "Sinopec": ("0386hkhkd", "0386.HK/HKD", "HK"), "Nike": ("nkeususd", "NKE.US/USD", "US"),
    "Adidas": ("adsdeeur", "ADS.DE/EUR", "DE"), "VF Corp": ("vfcususd", "VFC.US/USD", "US"),
}

# dzień wejścia rundy -> rynki ogólne, na które runda może działać
MARKETS = {
    "S&P 500": "szeroki rynek akcji USA", "Nasdaq": "technologia z łańcuchami dostaw w Chinach",
    "Hang Seng": "rynek chiński (Hongkong)", "USDCNH": "juan offshore, kanał walutowy wojny handlowej",
    "DAX": "Niemcy: eksporterzy stali i aut", "Euro Stoxx 50": "strefa euro", "EURUSD": "reakcja walutowa UE",
}
ROUND_MARKETS = {
    "2018-03-23": ["S&P 500", "DAX", "EURUSD"],
    "2018-04-02": ["S&P 500", "Hang Seng", "USDCNH"],
    "2018-06-01": ["S&P 500", "DAX", "Euro Stoxx 50", "EURUSD"],
    "2018-07-06": ["S&P 500", "Nasdaq", "Hang Seng", "USDCNH", "DAX"],
    "2018-08-23": ["S&P 500", "Nasdaq", "Hang Seng", "USDCNH"],
    "2018-09-24": ["S&P 500", "Nasdaq", "Hang Seng", "USDCNH"],
    "2019-05-10": ["S&P 500", "Nasdaq", "Hang Seng", "USDCNH"],
    "2019-06-01": ["S&P 500", "Hang Seng", "USDCNH"],
    "2019-09-01": ["S&P 500", "Nasdaq", "Hang Seng", "USDCNH", "DAX"],
}

# dzień wejścia rundy -> [(spółka, oczekiwany kierunek: -1 spadek, +1 wzrost, 0 niejednoznaczny, dlaczego)]
ROUND_STOCKS = {
    "2018-03-23": [("US Steel", 1, "główny beneficjent cła 25% na stal"),
                   ("Alcoa", 0, "huty w USA chronione, huty w Kanadzie objęte cłem"),
                   ("ThyssenKrupp", -1, "eksporter stali z UE do USA"),
                   ("Ford", -1, "stal i aluminium to duży koszt (~1 mld USD wg Forda)"),
                   ("Caterpillar", -1, "maszyny ze stali, droższy wsad")],
    "2018-04-02": [("Tyson Foods", -1, "wieprzowina z USA: 25% cła w Chinach"),
                   ("Constellation Brands", -1, "wino z USA: 15% cła w Chinach"),
                   ("Alcoa", -1, "złom aluminiowy: 25% cła w Chinach"),
                   ("Deere", -1, "dochody farmerów, pierwszy odwet rolny"),
                   ("US Steel", -1, "rury stalowe na liście odwetowej")],
    "2018-06-01": [("ThyssenKrupp", -1, "koniec zwolnienia UE, stal do USA z cłem 25%"),
                   ("Vallourec", -1, "francuskie rury stalowe dla sektora naftowego USA"),
                   ("Alcoa", -1, "huty w Kanadzie zaopatrują USA"),
                   ("GM", -1, "łańcuchy dostaw przez Kanadę i Meksyk, droższa stal"),
                   ("US Steel", 1, "ochrona przed największymi importerami")],
    "2018-07-06": [("BMW", -1, "eksport SUV-ów z USA do Chin, cło 40%"),
                   ("Daimler", -1, "eksport SUV-ów z Alabamy, ostrzeżenie o zyskach (VI 2018)"),
                   ("Tesla", -1, "wszystkie auta do Chin importowane z USA"),
                   ("Deere", -1, "soja: główny cel odwetu Chin"),
                   ("Tyson Foods", -1, "wieprzowina: kolejne cło")],
    "2018-08-23": [("Micron", -1, "chipy na liście 2, >50% przychodów z Chin"),
                   ("Texas Instruments", -1, "chipy z montowni i testów w Chinach"),
                   ("Intel", -1, "montaż i testy w Chinach"),
                   ("AMD", -1, "montaż i testy w Chinach i Malezji"),
                   ("Applied Materials", -1, "sprzęt do produkcji chipów, sprzedaż w Chinach")],
    "2018-09-24": [("Apple", -1, "części na liście 3, sprzedaż w Chinach"),
                   ("Best Buy", -1, "sprzedawca elektroniki importowanej z Chin"),
                   ("Home Depot", -1, "meble, narzędzia, materiały z listy 3"),
                   ("AAC Technologies", -1, "chiński dostawca części dla Apple"),
                   ("Alibaba", -1, "nastroje wokół chińskiej konsumpcji i eksportu")],
    "2019-05-10": [("Apple", -1, "montaż w Chinach i popyt w Chinach"),
                   ("Caterpillar", -1, "sprzedaż zależna od budownictwa w Chinach"),
                   ("Micron", -1, "największy udział Chin w przychodach wśród chipów USA"),
                   ("Alibaba", -1, "chińska spółka notowana w USA"),
                   ("Tencent", -1, "największa spółka Hang Seng")],
    "2019-06-01": [("Deere", -1, "eksport rolny znowu pod cłem"),
                   ("Tyson Foods", -1, "mięso i produkty rolne na liście"),
                   ("ExxonMobil", -1, "LNG i chemia z USA: 25% w Chinach"),
                   ("PPG Industries", -1, "eksport chemii i farb"),
                   ("Sinopec", 0, "chiński rafiner, importer energii z USA")],
    "2019-09-01": [("Nike", -1, "obuwie i odzież to rdzeń listy 4A"),
                   ("Adidas", -1, "te same produkty, produkcja w Chinach"),
                   ("Apple", -1, "Apple Watch, AirPods, HomePod na liście 4A"),
                   ("VF Corp", -1, "odzież i obuwie (The North Face, Vans)"),
                   ("Best Buy", -1, "elektronika użytkowa pod cłem")],
}


def round_instruments(day: str) -> pd.DataFrame:
    """Lista instrumentów, na które runda może działać: rynki ogólne i 5 spółek."""
    rows = [(m, "rynek", "", MARKETS[m]) for m in ROUND_MARKETS[day]]
    rows += [(s, "spółka", {-1: "↓", 1: "↑", 0: "↕"}[d], why) for s, d, why in ROUND_STOCKS[day]]
    return pd.DataFrame(rows, columns=["instrument", "typ", "oczekiwany kierunek", "dlaczego"])


# ------------------------------------------------------------------ dane
def register_missing(names) -> list[str]:
    """Spółki usunięte z katalogu dukascopy-python (np. X, PPG) wciąż są w feedzie v1 pod nazwą 'X.US/USD'.
    Dopisuje je do katalogu biblioteki, żeby DukascopyFetcher.resolve je znalazł (feed v2 zwróci błąd, v1 zadziała)."""
    from dukascopy_python import instruments as ins
    added = []
    for name in names:
        code = name.replace("/", "-")
        if code in ins.INSTRUMENT_CODE_TO_DATA:
            continue
        ins.INSTRUMENT_CODE_TO_DATA[code] = {**ins.INSTRUMENT_CODE_TO_DATA["AA.US-USD"], "code": code, "name": name}
        setattr(ins, "I_" + code.replace(".", "_").replace("-", "_"), code)
        added.append(name)
    return added


def link_existing(src_dir: Path, prefixes, out_dir="data/m5") -> list[str]:
    out, linked = Path(out_dir), []
    for prefix in prefixes:
        for src in Path(src_dir).glob(f"{prefix}-m5-*.csv"):
            dst = out / src.name
            if not dst.exists():
                dst.symlink_to(src)
            linked.append(prefix)
    return sorted(set(linked))


def instruments() -> dict:
    return {**{lab: p for lab, (p, _, _) in STOCKS.items()}, **INDEX_FILES}


# ------------------------------------------------------------------ zwroty
def _beta(s: pd.Series, m: pd.Series) -> float:
    d = pd.concat([s, m], axis=1, keys=["s", "m"]).resample("1D").last().dropna()
    r = np.log(d).diff().dropna()
    return float(r["s"].cov(r["m"]) / r["m"].var())


def _first_bar(t, idx: pd.DatetimeIndex, wait="4D"):
    i = idx.searchsorted(t)
    return idx[i] if i < len(idx) and idx[i] - t <= pd.Timedelta(wait) else pd.NaT


def _gap_returns(t0: pd.DatetimeIndex, logp: pd.Series, horizons: dict, stale="4D") -> pd.DataFrame:
    """log P(koniec) - log P(przed t0): start = zamknięcie ostatniej świecy przed t0 (z luką), koniec = zamknięcie
    ostatniej świecy rozpoczętej przed t0 + h (gdy sesja się skończy, zostaje ostatnia cena sesji)."""
    idx, v = logp.index.as_unit("ns").asi8, logp.to_numpy(float)
    tn, st, step = t0.as_unit("ns").asi8, pd.Timedelta(stale).value, pd.Timedelta("5min").value

    def last(x, strict):
        j = np.searchsorted(idx, x, side="left" if strict else "right") - 1
        ok = (j >= 0) & (x - idx[np.clip(j, 0, None)] <= st)
        return np.where(ok, v[np.clip(j, 0, None)], np.nan)

    p0 = last(tn, strict=True)
    return pd.DataFrame({h: last(tn + pd.Timedelta(d).value - step, strict=False) - p0 for h, d in horizons.items()},
                        index=t0)


def _placebo_times(t0, idx: pd.DatetimeIndex, bounds, avoid, exclude="1D") -> pd.DatetimeIndex:
    """Wszystkie świece o tej samej godzinie i minucie NY co t0 (w okresie badania), dalej niż `exclude` od zdarzeń."""
    ny, tny = idx.tz_convert(NY), t0.tz_convert(NY)[0]
    m = (ny.hour == tny.hour) & (ny.minute == tny.minute)
    m &= np.any([(idx >= a) & (idx < b) for a, b in bounds], axis=0)
    for t in avoid:
        m &= np.abs(idx - t) > pd.Timedelta(exclude)
    return idx[m]


def stock_effects(events: pd.DataFrame, close: dict, bounds, rounds: pd.DataFrame = ROUNDS) -> tuple[pd.DataFrame, dict]:
    """Wiersz = runda x spółka x moment (A/B) x horyzont: zwrot spółki, rynku, nadzwyczajny, p, q.
    Zwraca też rozkłady placebo zwrotu nadzwyczajnego (do testu zbiorczego)."""
    ev_t = pd.to_datetime(events.set_index("event_id")["t"], utc=True)
    rows, null = [], {}
    for _, r in rounds.iterrows():
        anchors = {"B": effective_time(r)}
        if pd.notna(r["tweet_id"]):
            anchors["A"] = ev_t[r["tweet_id"]]
        for name, direction, _ in ROUND_STOCKS[r["day"]]:
            s = close[name].dropna()
            mkt = INDEX[STOCKS[name][2]]
            m = close[mkt].dropna().reindex(s.index, method="ffill", tolerance=pd.Timedelta("1h"))
            beta = _beta(s, m)
            ls, lm = np.log(s), np.log(m)
            series = {"spółka": ls, "rynek": lm, "nadzw": (ls - beta * lm).dropna()}
            for a, t in anchors.items():
                t0 = _first_bar(t, s.index)
                if pd.isna(t0):
                    continue
                t0i = pd.DatetimeIndex([t0])
                R = {k: _gap_returns(t0i, v, HORIZONS).iloc[0] for k, v in series.items()}
                pl = _placebo_times(t0i, series["nadzw"].index, bounds, list(anchors.values()))
                C = _gap_returns(pl, series["nadzw"], HORIZONS)
                null[(round_id(r), name, a)] = (direction * C).to_numpy()
                for h in HORIZONS:
                    abn, c = R["nadzw"][h], C[h].dropna().to_numpy()
                    ok = np.isfinite(abn) and len(c)
                    rows.append({"round": round_id(r), "stock": name, "market": mkt, "dir": direction, "beta": beta,
                                 "anchor": a, "t0": t0, "horizon": h, "ret_stock": R["spółka"][h], "ret_market": R["rynek"][h],
                                 "abn": abn, "ctl_n": len(c), "ctl_abs": np.abs(c).mean() if len(c) else np.nan,
                                 "p": (1 + (np.abs(c) >= abs(abn)).sum()) / (len(c) + 1) if ok else np.nan})
    out = pd.DataFrame(rows)
    out[["ret_stock_pct", "ret_market_pct", "abn_pct"]] = 100 * out[["ret_stock", "ret_market", "abn"]]
    out["q"] = out.groupby("round")["p"].transform(lambda x: fdr_bh(x.to_numpy(float), floor=1 / 200))
    out["sig"] = out["q"] < 0.05
    out["zgodny"] = np.where(out["dir"] == 0, np.nan, np.sign(out["abn"]) == out["dir"])
    return out, null


def pooled_test(res: pd.DataFrame, null: dict, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Średni zwrot nadzwyczajny w OCZEKIWANYM kierunku (dir * abn) po wszystkich parach runda-spółka, osobno dla A i B.
    Rozkład zerowy: dla każdej pary losowa chwila placebo (ten sam rozkład luk i godzin), n_boot razy."""
    rng = np.random.default_rng(seed)
    d = res[res["dir"] != 0]
    rows = []
    for (a, h), g in d.groupby(["anchor", "horizon"], sort=False):
        g = g[g["abn"].notna()]
        hi = list(HORIZONS).index(h)
        draws = []
        for _, x in g.iterrows():
            c = null[(x["round"], x["stock"], a)][:, hi]
            c = c[np.isfinite(c)]
            draws.append(c[rng.integers(0, len(c), n_boot)])
        obs = float((g["dir"] * g["abn"]).mean())
        nb = np.mean(draws, axis=0)
        rows.append({"anchor": a, "horizon": h, "n_par": len(g), "średnio_w_kierunku_%": 100 * obs,
                     "trafienia": float(g["zgodny"].astype(float).mean()), "p_jednostronne": float((nb >= obs).mean())})
    return pd.DataFrame(rows)
