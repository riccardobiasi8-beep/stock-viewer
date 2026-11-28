"""
Strategia momentum e relativo backtest.

Regole: una volta al mese si mettono in classifica i titoli per rendimento degli ultimi 12 mesi
escluso l'ultimo (prezzo di 1 mese fa / prezzo di 12 mesi fa). Si comprano i primi N in parti
uguali e si tengono fino al ribilanciamento successivo.

Il confronto è con la media di tutti i titoli dell'elenco, in parti uguali e ribilanciata ogni
mese: stessi titoli, stessa valuta, stessi giorni. Così si misura solo il valore della scelta.
Nessuna dipendenza da Streamlit: si può testare da solo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import _naive_index, _state_at, ind_at, indicator_frame
from swing_model import (FX_TO_EUR_APPROX, MIN_LIQUIDITY_EUR, TAX_RATE, chart_layer,
                         guess_currency)

LOOKBACK = 252          # 12 mesi di sedute
SKIP = 21               # si esclude l'ultimo mese
REBALANCE_DAYS = 21     # una volta al mese
COST_PCT = 0.15         # costi per lato, in %, come nel backtest del modello

MOMENTUM_VARIANTS = [
    {"name": "Momentum puro", "note": "I 25 titoli più forti degli ultimi 12 mesi, senza altri controlli",
     "top": 25, "filters": False},
    {"name": "Momentum con filtri", "note": "I 25 più forti, escludendo titoli poco scambiati, in declino "
     "o in un mercato in calo", "top": 25, "filters": True},
    {"name": "Momentum concentrato", "note": "Come con filtri, ma solo i 15 più forti",
     "top": 15, "filters": True},
]


MAX_DAILY_JUMP = 3.0      # oltre ×3 o sotto ÷3 in una seduta: dato quasi certamente sbagliato


def clean_prices(ticker: str, close: pd.Series):
    """
    Corregge o scarta prezzi sbagliati, che per il momentum sono pericolosi: un salto finto
    sembra un rendimento enorme e finisce in cima alla classifica.
    - Londra: tratti quotati in sterline invece che in pence (salto di circa 100 volte) → riportati in pence.
    - Qualsiasi titolo con un salto giornaliero oltre ×3 o sotto ÷3 dopo la correzione → escluso.
    Restituisce (serie corretta o None se esclusa, descrizione del problema o None).
    """
    c = close.copy()
    note = None
    if ticker.endswith(".L") and len(c) > 1:
        ratio = (c / c.shift(1)).to_numpy()
        factor = np.ones(len(c))
        level = 1.0
        for k in range(1, len(c)):
            r = ratio[k]
            if 60 <= r <= 160:          # da sterline a pence
                level /= 100.0
                note = "prezzi in sterline e pence mescolati, corretti"
            elif 1 / 160 <= r <= 1 / 60:  # da pence a sterline
                level *= 100.0
                note = "prezzi in sterline e pence mescolati, corretti"
            factor[k] = level
        if note:
            c = c * factor
            # riporta tutto alla scala dell'ultimo prezzo (quella attuale)
            c = c / factor[-1] * 1.0 if factor[-1] != 1.0 else c
    ratio = (c / c.shift(1)).dropna()
    if ((ratio > MAX_DAILY_JUMP) | (ratio < 1 / MAX_DAILY_JUMP)).any():
        day = ratio[(ratio > MAX_DAILY_JUMP) | (ratio < 1 / MAX_DAILY_JUMP)].index[0]
        jump = ratio.loc[day]
        return None, f"salto di prezzo anomalo il {pd.Timestamp(day).strftime('%d/%m/%Y')} (×{jump:.2f}): escluso"
    return c, note


def _close_table(histories: dict):
    closes, issues = {}, {}
    for ticker, h in histories.items():
        if h is None or h.empty:
            continue
        c = h["Close"].dropna().astype(float)
        c.index = _naive_index(c.index)
        c = c[~c.index.duplicated(keep="last")]
        c, note = clean_prices(ticker, c)
        if note:
            issues[ticker] = note
        if c is not None:
            closes[ticker] = c
    return pd.DataFrame(closes).sort_index().ffill(limit=5), issues


def _passes_filters(ticker, frame, date, market_states_t) -> bool:
    """Gli stessi filtri di sicurezza del modello attuale, verificabili sul passato."""
    if frame is None:
        return False
    i = frame.index.searchsorted(date, side="right") - 1
    if i < 0:
        return False
    ind = ind_at(frame, i)
    if ind is None:
        return False
    if ind["liquidity"] * FX_TO_EUR_APPROX.get(guess_currency(ticker), 1.0) < MIN_LIQUIDITY_EUR:
        return False
    if chart_layer(ind)["exclusions"]:            # stadio 3 (distribuzione) o 4 (declino)
        return False
    market = _state_at(market_states_t, frame.index[i]) if market_states_t is not None else None
    if market and market["regime"] == "ribassista":
        return False
    return True


REFERENCE_ETFS = {
    "MTUM": "ETF momentum USA (MTUM)",
    "IWMO.L": "ETF momentum mondo (IWMO)",
    "SPY": "ETF S&P 500 (SPY)",
    "EXSA.DE": "ETF Europa STOXX 600 (EXSA)",
}
INDEX_ETF = {"us": "ETF S&P 500 (SPY)", "eu": "ETF Europa STOXX 600 (EXSA)"}
MOMENTUM_ETF = "ETF momentum USA (MTUM)"
MIN_EDGE = 3.0          # punti l'anno sopra la media, in entrambi i periodi, per un verdetto verde


def run_momentum(histories: dict, market_of: dict, market_states: dict, years: float = 3,
                 variants=MOMENTUM_VARIANTS, on_progress=None, eligible=None, references=None) -> dict:
    """
    eligible(date) -> insieme dei titoli che in quella data facevano parte dell'elenco, oppure None
    se tutti i titoli scaricati sono ammessi (serve a ricostruire l'S&P 500 mese per mese).
    references = {nome: storico} di fondi reali da mostrare come termine di paragone.
    """
    """
    Restituisce, per ogni variante e per il confronto, una serie mensile di rendimenti (lordi, al netto
    dei costi di compravendita) e l'elenco dei titoli tenuti a ogni ribilanciamento.
    """
    closes, issues = _close_table(histories)
    if closes.empty:
        return {"months": pd.DataFrame(), "holdings": {}, "issues": issues, "top": pd.DataFrame()}
    end = closes.index[-1]
    start = end - pd.DateOffset(days=int(round(years * 365)))
    positions = [i for i in range(LOOKBACK, len(closes) - 1, REBALANCE_DAYS)
                 if closes.index[i] >= start]
    if len(positions) < 3:
        return {"months": pd.DataFrame(), "holdings": {}, "issues": issues, "top": pd.DataFrame()}

    frames, rows, picked_returns = {}, [], []
    ref_closes = {}
    for name, h in (references or {}).items():
        if h is not None and not h.empty:
            c = h["Close"].dropna().astype(float)
            c.index = _naive_index(c.index)
            ref_closes[name] = c[~c.index.duplicated(keep="last")].sort_index()
    holdings = {v["name"]: [] for v in variants}
    previous = {v["name"]: set() for v in variants}
    values = closes.to_numpy()

    for k, (i, j) in enumerate(zip(positions, positions[1:] + [len(closes) - 1]), start=1):
        if on_progress:
            on_progress(k, len(positions))
        date = closes.index[i]
        past, recent, now, later = values[i - LOOKBACK], values[i - SKIP], values[i], values[j]
        valid = ~np.isnan(past) & ~np.isnan(recent) & ~np.isnan(now) & ~np.isnan(later) & (past > 0) & (now > 0)
        if eligible is not None:
            members = eligible(date)
            if members is not None:
                valid &= np.array([t in members for t in closes.columns])
        if valid.sum() < 30:
            continue
        momentum = np.where(valid, recent / np.where(past > 0, past, np.nan) - 1, np.nan)
        returns = np.where(valid, later / np.where(now > 0, now, np.nan) - 1, np.nan)
        ranked = [closes.columns[x] for x in np.argsort(-np.nan_to_num(momentum, nan=-np.inf)) if valid[x]]
        ret_of = dict(zip(closes.columns, returns))

        row = {"date": date, "end": closes.index[j],
               "Media dell'elenco": float(np.nanmean(returns[valid])) * 100}
        for name, ref in ref_closes.items():
            a, b = ref.asof(date), ref.asof(closes.index[j])
            row[name] = (b / a - 1) * 100 if a and b and a > 0 else np.nan
        for v in variants:
            picks = []
            for t in ranked:
                if v["filters"]:
                    if t not in frames:
                        frames[t] = indicator_frame(histories[t])
                    if not _passes_filters(t, frames[t], date, market_states.get(market_of.get(t))):
                        continue
                picks.append(t)
                if len(picks) >= v["top"]:
                    break
            if not picks:
                row[v["name"]] = 0.0          # nessun titolo idoneo: liquidità
                holdings[v["name"]].append((date, []))
                previous[v["name"]] = set()
                continue
            gross = float(np.mean([ret_of[t] for t in picks])) * 100
            for t in picks:
                picked_returns.append({"Titolo": t, "Strategia": v["name"], "Dal": date.date(),
                                       "Al": closes.index[j].date(), "Rendimento": ret_of[t] * 100})
            changed = len(set(picks) - previous[v["name"]]) / len(picks)       # quota di portafoglio rinnovata
            row[v["name"]] = gross - changed * 2 * COST_PCT
            holdings[v["name"]].append((date, picks))
            previous[v["name"]] = set(picks)
        rows.append(row)

    months = pd.DataFrame(rows).set_index("date")
    top = pd.DataFrame(picked_returns)
    if not top.empty:     # i mesi migliori di ogni titolo scelto, una riga per titolo e mese
        top = (top.sort_values("Rendimento", ascending=False)
                  .drop_duplicates(["Titolo", "Dal"]).head(15).reset_index(drop=True))
    return {"months": months, "holdings": holdings, "issues": issues, "top": top}


def _stats(monthly: pd.Series, benchmark: pd.Series) -> dict:
    if monthly.empty:
        return {"annuo": None, "annuo_netto": None, "vs": None, "peggior_calo": None, "mesi_meglio": None}
    growth = (1 + monthly / 100).cumprod()
    years = len(monthly) * REBALANCE_DAYS / 252
    total = growth.iloc[-1] - 1
    annual = (growth.iloc[-1] ** (1 / years) - 1) * 100 if years > 0 else None
    # imposta del 26% sul guadagno complessivo (le perdite compensano i guadagni)
    net_total = total * (1 - TAX_RATE) if total > 0 else total
    annual_net = ((1 + net_total) ** (1 / years) - 1) * 100 if years > 0 else None
    bench_growth = (1 + benchmark / 100).cumprod()
    bench_annual = (bench_growth.iloc[-1] ** (1 / years) - 1) * 100 if years > 0 else None
    drawdown = (growth / growth.cummax() - 1).min() * 100
    return {
        "annuo": annual, "annuo_netto": annual_net,
        "vs": (annual - bench_annual) if annual is not None and bench_annual is not None else None,
        "peggior_calo": drawdown,
        "mesi_meglio": (monthly > benchmark).mean() * 100,
    }


def momentum_report(result: dict, variants=MOMENTUM_VARIANTS) -> dict:
    """Statistiche sull'intero periodo e sulle due metà (prova e verifica)."""
    months = result["months"]
    if months.empty:
        return {"rows": [], "split": None, "curves": pd.DataFrame()}
    bench = months["Media dell'elenco"]
    split = months.index[len(months) // 2]
    references = [c for c in months.columns if c not in ("end", "Media dell'elenco")
                  and c not in {v["name"] for v in variants} and months[c].notna().all()]
    names = [v["name"] for v in variants] + ["Media dell'elenco"] + references
    rows = []
    for name in names:
        series = months[name]
        rows.append({
            "name": name,
            "all": _stats(series, bench),
            "a": _stats(series[series.index < split], bench[bench.index < split]),
            "b": _stats(series[series.index >= split], bench[bench.index >= split]),
        })
    curves = (1 + months[names] / 100).cumprod() * 10_000
    curves.index = months["end"]
    return {"rows": rows, "split": split, "curves": curves, "n_months": len(months),
            "references": references}
