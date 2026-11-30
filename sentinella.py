"""
Backtest della strategia «Sentinella Mercati» (regole del 30/11/2026), per confrontarla con il modello swing.

Si verifica solo la parte che si può ricostruire con i prezzi:
- Prezzo sui minimi: entro il 20% dal minimo a 5 anni e più basso di 12 mesi fa.
- Inversione avviata: chiusura sopra la media a 50 giorni, con la media in salita da 10 sedute.
- Entrata al mercato il giorno dopo il segnale (il controllo è al mattino, l'ordine si inserisce a mano).
- Uscita al target +50%, oppure quando il supporto si rompe con volumi: chiusura sotto il minimo delle
  60 sedute precedenti con volume almeno 1,5 volte la media a 3 mesi; si esce all'apertura successiva.
- Durata massima dell'operazione: 3 anni (la strategia ragiona in «mesi o anni»).

Non verificabili sul passato con dati gratuiti: fondamentali (utili, debito, P/E), notizie e il confronto
con il consenso degli analisti. Le «grandi aziende solide» sono approssimate con i titoli degli indici scelti
e con il filtro di liquidità del modello.
Nessuna dipendenza da Streamlit: si può testare da solo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import COST_PCT, _index_return, _naive_index, _state_at, snapshot_dates
from swing_model import FX_TO_EUR_APPROX, MIN_LIQUIDITY_EUR, TAX_RATE, guess_currency

LOW_WINDOW = 1260           # 5 anni di sedute per il minimo di riferimento
LOW_MIN_PERIODS = 1000      # almeno ~4 anni di storico per considerare valido il minimo
NEAR_LOW_PCT = 0.20         # entro il 20% dal minimo a 5 anni
YEAR = 252                  # «più basso di 12 mesi fa»
MA_FAST = 50
MA_SLOPE_DAYS = 10
TARGET_PCT = 0.50           # obiettivo +50%
SUPPORT_WINDOW = 60         # supporto = minimo delle 60 sedute precedenti
VOLUME_MULT = 1.5           # rottura «con volumi»: volume ≥ 1,5 × media a 3 mesi
VOLUME_WINDOW = 63
MAX_DAYS = 756              # al massimo 3 anni in portafoglio
SENTINELLA_HISTORY_YEARS = 5  # anni di storico in più da scaricare per il minimo a 5 anni


def sentinella_frame(hist: pd.DataFrame):
    """Indicatori giorno per giorno, calcolati solo con dati passati."""
    if hist is None or hist.empty:
        return None
    h = hist.dropna(subset=["Close", "High", "Low"])
    if len(h) < LOW_MIN_PERIODS:
        return None
    close, high, low = (h[c].astype(float) for c in ("Close", "High", "Low"))
    open_ = h["Open"].astype(float).fillna(close) if "Open" in h else close
    volume = h["Volume"].astype(float).fillna(0) if "Volume" in h else pd.Series(0.0, index=h.index)
    ma50 = close.rolling(MA_FAST).mean()
    frame = pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
        "low_5y": low.rolling(LOW_WINDOW, min_periods=LOW_MIN_PERIODS).min(),
        "close_1y_ago": close.shift(YEAR),
        "ma50": ma50, "ma50_prev": ma50.shift(MA_SLOPE_DAYS),
        "support": low.shift(1).rolling(SUPPORT_WINDOW).min(),
        "avg_volume": volume.shift(1).rolling(VOLUME_WINDOW).mean(),
        "liquidity": (close * volume).rolling(20).mean(),
    })
    frame.index = _naive_index(frame.index)
    return frame


def sentinella_signal(ticker: str, frame: pd.DataFrame, i: int) -> dict | None:
    """Regole di entrata della Sentinella nel giorno i. None se manca un dato; exclusions se non entra."""
    row = frame.iloc[i]
    needed = ("low_5y", "close_1y_ago", "ma50", "ma50_prev", "liquidity")
    if any(pd.isna(row[k]) for k in needed):
        return None
    price = float(row["close"])
    exclusions = []
    if row["liquidity"] * FX_TO_EUR_APPROX.get(guess_currency(ticker), 1.0) < MIN_LIQUIDITY_EUR:
        exclusions.append("liquidità")
    distance = price / float(row["low_5y"]) - 1
    if distance > NEAR_LOW_PCT:
        exclusions.append("lontano dal minimo a 5 anni")
    if price >= float(row["close_1y_ago"]):
        exclusions.append("più alto di 12 mesi fa")
    if not (price > row["ma50"] and row["ma50"] > row["ma50_prev"]):
        exclusions.append("inversione non avviata")
    return {"exclusions": exclusions, "price": price, "distance_low_pct": distance * 100,
            "drop_1y_pct": (price / float(row["close_1y_ago"]) - 1) * 100}


def simulate_sentinella(frame: pd.DataFrame, i: int, max_days: int = MAX_DAYS) -> dict:
    """
    Entrata all'apertura del giorno dopo il segnale. Il target si controlla nella seduta (ordine in app);
    la rottura del supporto si vede in chiusura e si esce all'apertura seguente.
    """
    o, h, c = (frame[k].to_numpy() for k in ("open", "high", "close"))
    support, vol, avg_vol = (frame[k].to_numpy() for k in ("support", "volume", "avg_volume"))
    n = len(frame)
    start = i + 1
    if start >= n:
        return {"filled": False, "reason": "dati futuri assenti"}
    fill_j, fill_price = start, o[start]
    target = fill_price * (1 + TARGET_PCT)
    exit_j, exit_price, outcome = n - 1, c[n - 1], "in corso"
    for j in range(fill_j, n):
        if j > fill_j and h[j] >= target:
            exit_j, exit_price, outcome = j, max(o[j], target), "target"
            break
        broken = (not np.isnan(support[j]) and c[j] < support[j]
                  and not np.isnan(avg_vol[j]) and avg_vol[j] > 0 and vol[j] >= VOLUME_MULT * avg_vol[j])
        if broken:
            if j + 1 < n:
                exit_j, exit_price, outcome = j + 1, o[j + 1], "supporto rotto"
            else:
                exit_j, exit_price, outcome = j, c[j], "supporto rotto"
            break
        if j - fill_j >= max_days:
            exit_j, exit_price, outcome = j, c[j], "scadenza"
            break
    gross = (exit_price / fill_price - 1) * 100 - 2 * COST_PCT
    return {
        "filled": True, "outcome": outcome,
        "fill_date": frame.index[fill_j], "exit_date": frame.index[exit_j], "exit_index": exit_j,
        "fill_price": float(fill_price), "exit_price": float(exit_price),
        "gross_pct": float(gross), "days": int(exit_j - fill_j),
    }


def run_sentinella(histories: dict, market_of: dict, market_states: dict, years: float = 3,
                   step_days: int = 21, on_progress=None) -> tuple[pd.DataFrame, dict]:
    """
    Stesse date di controllo del backtest del modello. Un titolo non apre una nuova operazione
    finché la precedente è aperta. Le operazioni ancora aperte restano «in corso», valutate all'ultimo prezzo.
    """
    last_dates = [_naive_index(h.index)[-1] for h in histories.values() if h is not None and not h.empty]
    counts = {"segnali": 0, "titoli": 0, "saltati": 0}
    if not last_dates:
        return pd.DataFrame(), counts
    dates = snapshot_dates(max(last_dates), years, step_days)
    trades = []
    tickers = list(histories)
    for k, ticker in enumerate(tickers, start=1):
        if on_progress:
            on_progress(k, len(tickers))
        frame = sentinella_frame(histories[ticker])
        if frame is None:
            continue
        counts["titoli"] += 1
        states = market_states.get(market_of.get(ticker))
        busy_until = -1
        for date in dates:
            i = frame.index.searchsorted(date, side="right") - 1
            if i < LOW_MIN_PERIODS - 1 or i <= busy_until or i >= len(frame) - 1:
                continue
            try:
                signal = sentinella_signal(ticker, frame, i)
                if not signal or signal["exclusions"]:
                    continue
                result = simulate_sentinella(frame, i)
            except Exception as e:      # un dato anomalo non deve fermare la simulazione
                counts["saltati"] += 1
                print(f"[Sentinella] {ticker} {frame.index[i].date()}: {type(e).__name__}: {str(e)[:80]}")
                continue
            counts["segnali"] += 1
            if not result["filled"]:
                continue
            busy_until = result["exit_index"]
            bench = _index_return(states, result["fill_date"], result["exit_date"])
            trades.append({
                "ticker": ticker, "signal_date": frame.index[i],
                **{key: v for key, v in result.items() if key not in ("filled", "exit_index")},
                "distance_low_pct": signal["distance_low_pct"], "drop_1y_pct": signal["drop_1y_pct"],
                "index_pct": bench, "excess_pct": (result["gross_pct"] - bench) if bench is not None else None,
            })
    return pd.DataFrame(trades), counts


# ══════════════════════════════════════════════════════════════════════════════
# CONFRONTO TRA STRATEGIE
# ══════════════════════════════════════════════════════════════════════════════
def strategy_stats(trades: pd.DataFrame) -> dict:
    """
    Statistiche comparabili tra strategie con durate molto diverse.
    Si usano tutte le operazioni, anche quelle ancora aperte valutate all'ultimo prezzo: escluderle
    favorirebbe la strategia con le operazioni più lunghe. L'«extra all'anno» pesa ogni operazione per
    la sua durata: punti guadagnati in più dell'indice per ogni anno di capitale investito.
    """
    if trades is None or trades.empty:
        return {"n": 0}
    t = trades
    with_bench = t[t["excess_pct"].notna()]
    years_invested = max(t["days"].clip(lower=1).sum() / YEAR, 1e-9)
    mean_gross = t["gross_pct"].mean()
    return {
        "n": len(t),
        "aperte": int((t["outcome"] == "in corso").sum()),
        "win": (t["gross_pct"] > 0).mean() * 100,
        "target": (t["outcome"] == "target").mean() * 100,
        "media_lorda": mean_gross,
        "media_netta": mean_gross * (1 - TAX_RATE) if mean_gross > 0 else mean_gross,
        "indice": with_bench["index_pct"].mean() if not with_bench.empty else None,
        "extra": with_bench["excess_pct"].mean() if not with_bench.empty else None,
        "giorni": t["days"].mean(),
        "annuo": t["gross_pct"].sum() / years_invested,
        "extra_annuo": (with_bench["excess_pct"].sum() / max(with_bench["days"].clip(lower=1).sum() / YEAR, 1e-9)
                        if not with_bench.empty else None),
        "peggiore": t["gross_pct"].min(),
    }


def compare_verdict(stats: dict) -> tuple[str, str]:
    """Testo e tono ('green', 'orange', 'red') del confronto. stats: {nome strategia: strategy_stats}."""
    valid = {k: v for k, v in stats.items() if v.get("n", 0) >= 30 and v.get("extra_annuo") is not None}
    if len(valid) < 2:
        few = [k for k, v in stats.items() if v.get("n", 0) < 30]
        return ("Troppo poche operazioni per un confronto affidabile"
                + (f" ({', '.join(few)} sotto le 30 operazioni)" if few else "")
                + ": prova con più mercati o un periodo più lungo."), "orange"
    ranked = sorted(valid.items(), key=lambda kv: kv[1]["extra_annuo"], reverse=True)
    (best, b), (other, o) = ranked[0], ranked[1]
    text = (f"«{best}» ha fatto meglio: {b['extra_annuo']:+.1f} punti l'anno rispetto all'indice, contro "
            f"{o['extra_annuo']:+.1f} di «{other}», a parità di tempo investito.")
    if b["extra_annuo"] <= 0:
        return text + " Nessuna delle due batte l'indice: conviene un ETF sull'indice.", "red"
    if o["extra_annuo"] > 0:
        return text + " Entrambe hanno battuto l'indice nel periodo.", "green"
    return text + f" Solo «{best}» ha battuto l'indice.", "green" if b["extra_annuo"] >= 2 else "orange"
