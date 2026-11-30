import concurrent.futures as cf
import html
import json
import random
import re
import time
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

from backtest import (LAB_VARIANTS, breakdown, lab_report, regime_frame, run_backtest, run_lab,
                      score_bucket, summarize)
from sentinella import (SENTINELLA_HISTORY_YEARS, compare_verdict, run_sentinella, strategy_stats)
from momentum import (INDEX_ETF, MIN_EDGE, MOMENTUM_ETF, MOMENTUM_VARIANTS, REFERENCE_ETFS,
                      momentum_report, run_momentum)
from data_sources import enrich_info, fundamentals_from_statements
from swing_model import (FUND_REASON, HORIZON_MAX_DAYS, MIN_RR, WEIGHTS, analyze, canonical_sector,
                         guess_currency, looks_like_fund,
                         index_candidates_for, peer_average, region_for, sector_benchmark,
                         sort_key, technical_precheck)
from ui import (BLUE, CHART_DOWN, CHART_UP, GREEN, LABEL, LABEL2, LABEL3, ORANGE, RED, SEPARATOR, apply_style, badge, esc, footnote,
                html_table, large_title, list_rows, score_rows, section, tiles)
from universes import (fetch_sp500_changes, fetch_sp500_date_added, sp500_members_at,
                       EUROPE_EXCHANGES, EXCHANGES, US_UNIVERSES, fetch_universe_full,
                       indices_for_ticker)

st.set_page_config(page_title="Opportunità", page_icon="🎯", layout="wide",
                   initial_sidebar_state="collapsed")

apply_style()

VERDICT_COLORS = {"valido": GREEN, "osservazione": ORANGE, "scartato": RED}



# ── Dati ──────────────────────────────────────────────────────────────────────
KEY_FIELDS = ("trailingPE", "forwardPE", "enterpriseToEbitda", "profitMargins",
              "returnOnEquity", "freeCashflow")
_INFO_CACHE = {}          # ticker -> (istante, info): evita di riscaricare entro 30 minuti
# Se Yahoo rifiuta il riepilogo (errore 401) o fallisce più volte di fila, per 15 minuti
# si passa direttamente ai bilanci invece di insistere e far sembrare ferma la scansione.
_SUMMARY = {"blocked_until": 0.0, "fails": 0}
DOWNLOAD_FAILED = ("Fondamentali non scaricati: Yahoo ha rifiutato le richieste "
                   "e i bilanci non sono disponibili")


def _has_fundamentals(info: dict) -> bool:
    return bool(info) and any(info.get(k) is not None for k in KEY_FIELDS + ("marketCap",))


def _is_auth_error(error) -> bool:
    return any(k in str(error) for k in ("401", "Unauthorized", "Invalid Crumb"))


def _summary_info(t, ticker: str, retries: int = 2) -> dict:
    """Riepilogo Yahoo (ticker.info), con uscita rapida se Yahoo lo rifiuta."""
    if time.time() < _SUMMARY["blocked_until"]:
        return {}
    for attempt in range(retries):
        try:
            info = t.info or {}
        except Exception as e:
            print(f"[Opportunità] info {ticker}: {str(e)[:80]}")
            if _is_auth_error(e):
                _SUMMARY["blocked_until"] = time.time() + 900
                return {}
            info = {}
        if _has_fundamentals(info):
            _SUMMARY["fails"] = 0
            return info
        if attempt < retries - 1:
            time.sleep(1.5 + random.random())
    _SUMMARY["fails"] += 1
    if _SUMMARY["fails"] >= 5:
        _SUMMARY["blocked_until"] = time.time() + 900
    return {}


def fetch_info(ticker: str, fmp_key: str, hist=None) -> dict | None:
    """
    Fondamentali: prima il riepilogo di Yahoo, altrimenti calcolati dai bilanci.
    Restituisce None solo se non si ottiene nulla da nessuna delle due fonti.
    Nessuna chiamata Streamlit qui: la funzione gira anche nei thread.
    """
    cached = _INFO_CACHE.get(ticker)
    if cached and time.time() - cached[0] < 1800:
        return cached[1]

    t = yf.Ticker(ticker)
    info = _summary_info(t, ticker)
    if _has_fundamentals(info):
        if sum(info.get(k) is not None for k in KEY_FIELDS) < 3:
            try:
                info = enrich_info(t, ticker, info, fmp_key)
            except Exception as e:
                print(f"[Opportunità] enrich {ticker}: {e}")
    else:
        close = hist["Close"].dropna() if hist is not None and not hist.empty else None
        if close is None or close.empty:
            return None
        try:
            info = fundamentals_from_statements(t, float(close.iloc[-1]), guess_currency(ticker))
        except Exception as e:
            print(f"[Opportunità] bilanci {ticker}: {str(e)[:80]}")
            info = {}
        if not _has_fundamentals(info):
            return None

    _INFO_CACHE[ticker] = (time.time(), info)
    return info


def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    try:
        return yf.Ticker(ticker).history(period=period, auto_adjust=True)
    except Exception:
        return pd.DataFrame()


def bulk_history(tickers, chunk=100, on_progress=None, period="2y", start=None) -> dict:
    """Scarica lo storico di molti titoli con poche richieste."""
    out = {}
    for pos in range(0, len(tickers), chunk):
        batch = tickers[pos:pos + chunk]
        try:
            span = {"start": start} if start else {"period": period}
            df = yf.download(batch, **span, auto_adjust=True, group_by="ticker",
                             threads=True, progress=False)
        except Exception as e:
            print(f"[Opportunità] download: {e}")
            df = None
        for t in batch:
            h = None
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    if t in df.columns.get_level_values(0):
                        h = df[t]
                elif len(batch) == 1:
                    h = df
            out[t] = h.dropna(how="all") if h is not None else pd.DataFrame()
        if on_progress:
            on_progress(min(pos + chunk, len(tickers)), len(tickers))
    return out


def error_result(ticker: str, reason: str) -> dict:
    return {"ticker": ticker, "name": ticker, "verdict": "scartato",
            "verdict_label": "Scartato", "composite": None, "plan": None,
            "scores": {}, "labels": {}, "details": {}, "warnings": [],
            "exclusions": [reason], "currency": "", "price": None}


_SECTOR_HISTORY = {}      # simbolo ETF -> (istante, storico): condiviso tra i thread della scansione


def get_sector_history(symbol: str) -> pd.DataFrame:
    cached = _SECTOR_HISTORY.get(symbol)
    if cached and time.time() - cached[0] < 1800:
        return cached[1]
    hist = fetch_history(symbol)
    _SECTOR_HISTORY[symbol] = (time.time(), hist)
    return hist


_YAHOO_SEARCH = {}        # ticker -> {"sector", "news"} dalla ricerca Yahoo


def yahoo_search(ticker: str) -> dict:
    """
    Una sola richiesta alla ricerca di Yahoo (funziona anche quando il riepilogo è bloccato):
    settore/industria del titolo e notizie recenti. Fondi ed ETF → 'Closed End Investments'.
    """
    if ticker in _YAHOO_SEARCH:
        return _YAHOO_SEARCH[ticker]
    out = {"sector": None, "news": []}
    try:
        search = yf.Search(ticker, max_results=5, news_count=10)
        for q in getattr(search, "quotes", []) or []:
            if str(q.get("symbol", "")).upper() != ticker.upper():
                continue
            if q.get("quoteType") in ("ETF", "MUTUALFUND", "CLOSEDENDFUND"):
                out["sector"] = "Closed End Investments"
            else:
                parts = [q.get("industry") or q.get("industryDisp"), q.get("sector") or q.get("sectorDisp")]
                out["sector"] = " · ".join(p for p in parts if p) or None
            break
        out["news"] = [{"title": n.get("title"), "publisher": n.get("publisher", ""),
                        "time": n.get("providerPublishTime")}
                       for n in getattr(search, "news", []) or [] if n.get("title")]
    except Exception as e:
        print(f"[Opportunità] ricerca {ticker}: {str(e)[:80]}")
    _YAHOO_SEARCH[ticker] = out
    return out


def yahoo_sector(ticker: str):
    return yahoo_search(ticker)["sector"]


_POLYMARKET = {}
COMPANY_SUFFIXES = r"\b(inc|corp|corporation|company|co|holdings?|group|plc|ag|se|sa|s\.a|spa|s\.p\.a|nv|n\.v|ltd|limited|class [abc])\b\.?"


def polymarket_markets(name: str, ticker: str) -> list:
    """Mercati aperti di Polymarket che citano la società (solo informativi, fuori dal punteggio)."""
    if ticker in _POLYMARKET:
        return _POLYMARKET[ticker]
    company = re.sub(COMPANY_SUFFIXES, " ", str(name or ""), flags=re.I)
    company = " ".join(re.sub(r"[^\w&' -]", " ", company).split()[:2]).strip()
    root = ticker.split(".")[0]
    found = []
    if len(company) >= 3:
        try:
            response = requests.get("https://gamma-api.polymarket.com/public-search",
                                    params={"q": company}, timeout=8)
            for event in (response.json() or {}).get("events", []) or []:
                if event.get("closed"):
                    continue
                for market in event.get("markets", []) or []:
                    if market.get("closed") or market.get("active") is False:
                        continue
                    text = f"{event.get('title', '')} {market.get('question', '')}"
                    mentions = re.search(rf"\b{re.escape(company)}\b", text, re.I) or \
                        (len(root) >= 3 and re.search(rf"\b{re.escape(root)}\b", text))
                    if not mentions:
                        continue
                    outcomes = json.loads(market.get("outcomes") or "[]")
                    prices = [float(p) for p in json.loads(market.get("outcomePrices") or "[]")]
                    if not outcomes or len(outcomes) != len(prices):
                        continue
                    found.append({"question": market.get("question") or event.get("title"),
                                  "outcomes": list(zip(outcomes, prices)),
                                  "volume": float(market.get("volume") or 0),
                                  "end": str(market.get("endDate") or "")[:10]})
        except Exception as e:
            print(f"[Opportunità] Polymarket {ticker}: {str(e)[:80]}")
    found = sorted(found, key=lambda m: -m["volume"])[:3]
    _POLYMARKET[ticker] = found
    return found


def sector_context(ticker: str, raw_sector, peers=None):
    """Settore del titolo con l'andamento di riferimento: ETF, oppure media dei concorrenti."""
    if not raw_sector:
        return None
    canonical = canonical_sector(raw_sector)
    if not canonical:
        return {"canonical": None, "raw": str(raw_sector), "hist": None, "source": None}
    sector = {"canonical": canonical, "raw": str(raw_sector), "hist": None, "source": None}
    bench = sector_benchmark(ticker, raw_sector)
    if bench:
        hist = get_sector_history(bench["etf"])
        if not hist.empty and hist["Close"].dropna().shape[0] >= 221:
            sector.update(hist=hist, source=f"{bench['etf_label']} ({bench['etf']})")
            return sector
    group = (region_for(ticker), canonical)
    if peers and group in peers:
        hist, count = peers[group]
        sector.update(hist=hist, source=f"media di {count} titoli dello stesso settore")
    return sector


def analyze_with_history(ticker: str, hist, index_hist, index_symbol: str, fmp_key: str,
                         raw_sector=None, peers=None) -> dict:
    try:
        info = fetch_info(ticker, fmp_key, hist)
        if info is None:
            return error_result(ticker, DOWNLOAD_FAILED)
        raw = raw_sector or info.get("sector") or yahoo_sector(ticker)
        if not canonical_sector(raw) and not looks_like_fund(raw):
            raw = yahoo_sector(ticker) or raw          # settore di Wikipedia non riconosciuto
        sector = sector_context(ticker, raw, peers)
        result = analyze(ticker, info, hist, index_hist, index_symbol, sector=sector,
                         news=yahoo_search(ticker)["news"])
        if result["verdict"] != "scartato":
            result["polymarket"] = polymarket_markets(result["name"], ticker)
        return result
    except Exception as e:
        return error_result(ticker, f"Dati non recuperabili: {e}")


@st.cache_data(ttl=900, show_spinner=False)
def cached_resolved_index(candidates: tuple):
    """Primo indice della lista con storico sufficiente (nazionale, poi Euro Stoxx 50)."""
    for symbol in candidates:
        hist = fetch_history(symbol)
        if not hist.empty and hist["Close"].dropna().shape[0] >= 221:
            return symbol, hist
    return candidates[0], pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def cached_analysis(ticker: str, fmp_key: str) -> dict:
    hist = fetch_history(ticker)
    if hist.empty:
        return error_result(ticker, "Ticker non trovato o senza quotazioni su Yahoo Finance")
    symbol, index_hist = cached_resolved_index(tuple(index_candidates_for(ticker)))
    return analyze_with_history(ticker, hist, index_hist, symbol, fmp_key,
                                raw_sector=lookup_sector(ticker))


def lookup_sector(ticker: str):
    """Settore del titolo dalle tabelle degli indici della sua borsa (se presente)."""
    for name in indices_for_ticker(ticker):
        _, _, _, sectors = load_universe(name)
        if ticker in sectors:
            return sectors[ticker]
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def _universe_ok(name: str):
    symbols, sectors = fetch_universe_full(name)
    if not symbols:
        raise RuntimeError("tabella dei titoli non trovata")
    return symbols, sectors


@st.cache_data(ttl=86400, show_spinner=False)
def _sp500_changes_ok():
    changes = fetch_sp500_changes()
    if changes.empty:
        raise RuntimeError("tabella delle modifiche non trovata")
    return changes


@st.cache_data(ttl=86400, show_spinner=False)
def _sp500_date_added_ok():
    return fetch_sp500_date_added()


def load_sp500_date_added():
    try:
        return _sp500_date_added_ok(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def load_sp500_changes():
    """(tabella delle modifiche, None) oppure (None, motivo dell'errore)."""
    try:
        return _sp500_changes_ok(), None
    except Exception as e:
        print(f"[Opportunità] modifiche S&P 500: {e}")
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def load_universe(name: str):
    """(ticker, fonte, errore, settori). Gli errori non vengono memorizzati: si riprova davvero."""
    try:
        symbols, sectors = _universe_ok(name)
        return symbols, "Wikipedia", None, sectors
    except Exception as e:
        return [], None, f"{type(e).__name__}: {str(e)[:150]}", {}


def load_exchange(name: str):
    """Unisce gli indici di una borsa; segnala quelli che non si sono potuti leggere."""
    symbols, sectors, loaded, errors = [], {}, [], []
    for index_name in EXCHANGES[name]:
        short = index_name.split(" (")[0]
        index_symbols, _, error, index_sectors = load_universe(index_name)
        if index_symbols:
            symbols += index_symbols
            sectors.update(index_sectors)
            loaded.append(short)
        else:
            errors.append((short, error))
    if not symbols:
        return [], None, " | ".join(f"{n}: {e}" for n, e in errors), {}
    label = " + ".join(loaded)
    if errors:
        label += "; non letto: " + ", ".join(n for n, _ in errors)
    return list(dict.fromkeys(symbols)), label, None, sectors


@st.cache_data(ttl=3600, show_spinner=False)
def search_companies(query: str):
    try:
        quotes = getattr(yf.Search(query, max_results=10), "quotes", []) or []
    except Exception:
        return []
    return [{"symbol": q["symbol"],
             "name": q.get("shortname") or q.get("longname") or q["symbol"],
             "exchange": q.get("exchDisp") or q.get("exchange") or ""}
            for q in quotes if q.get("symbol") and q.get("quoteType") == "EQUITY"]


def get_fmp_key() -> str:
    try:
        return st.secrets.get("FMP_API_KEY", "")
    except Exception:
        return ""


# ── Formattazione ─────────────────────────────────────────────────────────────
def money(value, cur):
    return "—" if value is None else f"{value:,.2f} {cur}".strip()


def pct(value):
    return "—" if value is None else f"{value:+.2f}%"


def tone_color(tone):
    return CHART_UP if tone >= 0.15 else CHART_DOWN if tone <= -0.15 else LABEL3


def sentiment_note(r: dict) -> str:
    d, lab = r.get("details") or {}, r.get("labels") or {}
    parts = []
    tone = d.get("news_tone")
    if tone is not None:
        mood = "positive" if tone >= 0.15 else "negative" if tone <= -0.15 else "neutre"
        parts.append(f"Notizie {mood} ({d.get('news_count', 0)})")
    if lab.get("analysts"):
        parts.append(f"Analisti: {lab['analysts']}")
    if d.get("short_pct") is not None:
        parts.append(f"Short {d['short_pct']:.0f}%")
    return " · ".join(parts) or "Dati di sentiment non disponibili"


def months_text(plan) -> str:
    return (f"{plan['months_low']}–{plan['months_high']} mesi"
            if plan and plan.get("months_low") is not None else "—")


STAGE_NAMES = {"2-iniziale": "Stadio 2 iniziale", "2-in-corso": "Stadio 2 in corso",
               "2-esteso": "Stadio 2 esteso", "2-pausa": "Stadio 2 in pausa",
               "2-correzione": "Stadio 2 in correzione", "1-uscita": "Stadio 1 in uscita",
               "1-base": "Stadio 1 base"}
# Titoli indicativi per borsa: servono solo a stimare la durata della ricerca
APPROX_COUNTS = {"Milano": 40, "Francoforte (Xetra)": 140, "Parigi": 40, "Londra": 350, "Amsterdam": 50,
                 "Madrid": 35, "Zurigo": 20, "Bruxelles": 20, "Lisbona": 18, "Vienna": 20, "Dublino": 20,
                 "Stoccolma": 30, "Copenaghen": 25, "Helsinki": 25, "Oslo": 25, "Varsavia": 21,
                 "S&P 500 (USA)": 503}


# ── Scheda di un titolo ───────────────────────────────────────────────────────
def render_result(r: dict):
    cur = r.get("currency") or ""
    color = VERDICT_COLORS.get(r["verdict"], LABEL2)
    price = (f"<div class='ios-hero-price'>{r['price']:,.2f} <span class='ios-hero-cur'>{esc(cur)}</span></div>"
             if r.get("price") is not None else "")
    score = (f"<span style='color:{LABEL2};font-size:15px;margin-left:10px'>Punteggio {r['composite']:.0f}</span>"
             if r.get("composite") is not None else "")
    st.markdown(f"<div class='ios-card'><div style='margin-bottom:6px'><span class='ios-chip'>{esc(r['ticker'])}</span>"
                f"<span style='color:{LABEL2};font-size:15px'>{esc(r['name'])}</span></div>{price}"
                f"<div style='margin-top:10px'>{badge(r['verdict_label'], color)}{score}</div></div>",
                unsafe_allow_html=True)

    plan = r.get("plan")
    if plan:
        operative = r["verdict"] != "scartato"
        section("Piano" if operative else "Piano indicativo",
                plan["setup"] if operative else "Il titolo non supera i filtri: livelli mostrati solo per trasparenza.")
        exit_date = (f"Uscita a tempo entro il {pd.Timestamp(plan['time_stop_date']).strftime('%d/%m/%Y')}"
                     if plan.get("time_stop_date") else "")
        tiles([
            ("Entrata", money(plan["entry"], cur), plan["order"], LABEL),
            ("Stop", money(plan["stop"], cur), f"Perdita massima {pct(plan['max_loss_pct'])}", RED),
            ("Target", money(plan["target"], cur), plan["target_basis"], GREEN),
            ("Ritorno netto", pct(plan["net_pct"]), f"Lordo {pct(plan['gross_pct'])}",
             GREEN if plan["net_pct"] > 0 else RED),
            ("Tempo stimato", months_text(plan), exit_date, LABEL),
            ("Rendimento/rischio", f"{plan['rr']:.1f}", f"Minimo richiesto {MIN_RR:.0f}",
             GREEN if plan["rr"] >= MIN_RR else RED),
        ])

    if r.get("exclusions"):
        section("Perché è scartato")
        list_rows([(x, "", RED) for x in r["exclusions"]])
    if r.get("warnings"):
        section("Da sapere")
        list_rows([(x, "", ORANGE) for x in r["warnings"]])

    s, lab = r.get("scores") or {}, r.get("labels") or {}
    if s:
        section("Punteggi", "Da 0 a 100, con il peso di ciascuno nel punteggio finale")
        sector_note = ((f"{lab.get('sector')}: {lab.get('sector_regime', '')}"
                        + (f" · {lab.get('sector_source')}" if lab.get("sector_source") else ""))
                       if lab.get("sector") else "Settore non disponibile")
        score_rows([
            ("Grafico", int(WEIGHTS["chart"] * 100), s.get("chart"), lab.get("stage", "")),
            ("Fondamentali", int(WEIGHTS["fundamentals"] * 100), s.get("fundamentals"), lab.get("valuation", "")),
            ("Trend di mercato", int(WEIGHTS["trend"] * 100), s.get("trend"),
             f"{lab.get('index', '')}: {lab.get('regime', '')}"),
            ("Trend di settore", int(WEIGHTS["sector"] * 100), s.get("sector"), sector_note),
            ("Sentiment", int(WEIGHTS["sentiment"] * 100), s.get("sentiment"), sentiment_note(r)),
        ])

    d = r.get("details") or {}
    if d.get("headlines"):
        section("Notizie recenti", "Il tono di ogni titolo è valutato automaticamente")
        list_rows([(h["title"], h.get("publisher") or "", tone_color(h["tone"])) for h in d["headlines"]])
    if r.get("polymarket"):
        section("Polymarket", "Solo informativo: non entra nel punteggio")
        list_rows([(m["question"],
                    " · ".join(f"{o} {p * 100:.0f}%" for o, p in m["outcomes"])
                    + f" · scadenza {m['end'] or 'n.d.'} · volume {m['volume']:,.0f} $", BLUE)
                   for m in r["polymarket"]])

    if d:
        with st.expander("Come è stato calcolato"):
            def num(v, dec=2, suffix=""):
                return "n.d." if v is None else f"{v:,.{dec}f}{suffix}"
            rows = [
                ("Settore", d.get("sector", "n.d."), d.get("sector_raw") or ""),
                ("P/E", num(d.get("pe"), 1), f"riferimento di settore {num(d.get('pe_ref'), 0)}"),
                ("EV/EBITDA", num(d.get("ev_ebitda"), 1), f"riferimento di settore {num(d.get('ev_ebitda_ref'), 0)}"),
                ("P/B", num(d.get("pb"), 2), f"riferimento di settore {num(d.get('pb_ref'), 1)}"),
                ("Rendimento del free cash flow", num(d.get("fcf_yield"), 1, "%"), ""),
                ("Margine netto", num(d.get("margin"), 1, "%"), ""),
                ("ROE", num(d.get("roe"), 1, "%"), ""),
                ("Crescita dei ricavi", num(d.get("growth"), 1, "%"), ""),
                ("Debito/patrimonio", num(d.get("debt_equity"), 2), ""),
                ("Target medio analisti", num(d.get("analyst_target"), 2), f"{d.get('n_analysts', 0)} analisti"),
                ("Giudizio medio analisti", num(d.get("recommendation_mean"), 2), "1 = acquisto forte, 5 = vendita"),
                ("Short interest", num(d.get("short_pct"), 1, "%"), "azioni vendute allo scoperto"),
                ("Tono delle notizie", num(d.get("news_tone"), 2), f"{d.get('news_count', 0)} titoli, da -1 a +1"),
                ("Forza relativa vs indice", num(d.get("relative_strength"), 1, " punti"), "ultimi 3 mesi"),
                ("Forza relativa vs settore", num(d.get("sector_relative_strength"), 1, " punti"), "ultimi 3 mesi"),
                ("RSI 14", num(d.get("rsi"), 0), ""),
                ("ATR 14", num(d.get("atr"), 2), "oscillazione media giornaliera"),
                ("Media a 20 giorni", num(d.get("ma20"), 2), ""),
                ("Media a 150 giorni", num(d.get("ma150"), 2), f"pendenza {num(d.get('ma150_slope'), 1, '%')} in 20 sedute"),
                ("Base recente", f"{num(d.get('base_low'))} – {num(d.get('base_high'))}", "ultime 40 sedute"),
                ("Massimo a 52 settimane", num(d.get("high_52w"), 2), ""),
            ]
            list_rows([(f"{name}: {value}", note, None) for name, value, note in rows])


# ── Testo da incollare in Claude (skill analisi-opportunita) ─────────────────
def claude_brief(selected) -> str:
    """Elenco dei Setup validi in un formato che la skill di Claude legge direttamente."""
    valid = [r for r in selected if r["verdict"] == "valido"]
    today = pd.Timestamp.today().strftime("%d/%m/%Y")
    lines = [
        f"Analizza queste opportunità di Stock Viewer (ricerca del {today}) con la skill analisi-opportunita.",
        "",
        "| Titolo | Nome | Punteggio | Entrata | Stop | Target | Netto % | Tempo | R/R | Settore | Avvisi del modello |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in valid:
        p, lab = r["plan"], r.get("labels") or {}
        cur = r.get("currency") or ""
        notes = "; ".join(w for w in (r.get("warnings") or []) if "bilanci" not in w) or "—"
        name = (r.get("name") or "").replace("|", "/")
        lines.append(
            f"| {r['ticker']} | {name} | {r['composite']:.0f} | {p['entry']:,.2f} {cur} | {p['stop']:,.2f} | "
            f"{p['target']:,.2f} | {p['net_pct']:+.2f}% | {months_text(p)} | {p['rr']:.1f} | "
            f"{lab.get('sector') or 'n.d.'} | {notes.replace('|', '/')} |")
    return "\n".join(lines)


# ── Selezione dei mercati (pillole) ──────────────────────────────────────────
def _set_state(key, value):
    st.session_state[key] = value


def market_picker(prefix: str, default_eu, default_us):
    for key, default in ((f"{prefix}_eu", default_eu), (f"{prefix}_us", default_us)):
        if key not in st.session_state:
            st.session_state[key] = list(default)
    st.pills("Europa", EUROPE_EXCHANGES, selection_mode="multi", key=f"{prefix}_eu")
    c1, c2, _ = st.columns([1.2, 1, 2.5])
    c1.button("Tutta l'Europa", key=f"{prefix}_all", on_click=_set_state,
              args=(f"{prefix}_eu", list(EUROPE_EXCHANGES)), width="stretch")
    c2.button("Nessuna", key=f"{prefix}_none", on_click=_set_state, args=(f"{prefix}_eu", []), width="stretch")
    st.pills("Stati Uniti", US_UNIVERSES, selection_mode="multi", key=f"{prefix}_us",
             format_func=lambda x: x.replace(" (USA)", ""))
    eu = st.session_state.get(f"{prefix}_eu") or []
    us = st.session_state.get(f"{prefix}_us") or []
    return eu, us, sum(APPROX_COUNTS.get(x, 0) for x in eu + us)


def segmented(label: str, options, default, key: str, **kw):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.segmented_control(label, options, key=key, required=True, **kw) or default


# ── Pagina ────────────────────────────────────────────────────────────────────
try:
    st.page_link("app.py", label="Stock Viewer", icon=":material/chevron_left:")
except Exception:
    st.markdown("[‹ Stock Viewer](/)")
large_title("Opportunità", "Titoli sottovalutati con un grafico favorevole, per operazioni da 1 a 6 mesi.")
view = segmented("Sezione", ["Cerca", "Analizza", "Backtest"], "Cerca", "view", label_visibility="collapsed")


if view == "Analizza":
    query = st.text_input("Titolo", placeholder="Cerca un'azienda o un ticker",
                          label_visibility="collapsed", key="single_q").strip()
    if query:
        looks_like_ticker = " " not in query and query == query.upper() and len(query) <= 12
        result = cached_analysis(query, get_fmp_key()) if looks_like_ticker else None
        not_found = result is not None and result.get("price") is None and \
            result["exclusions"][:1] == ["Ticker non trovato o senza quotazioni su Yahoo Finance"]
        if result is not None and not not_found:
            render_result(result)
        else:
            matches = search_companies(query)
            if matches:
                labels = [f"{m['name']} — {m['symbol']}" + (f" ({m['exchange']})" if m["exchange"] else "")
                          for m in matches]
                choice = st.selectbox("Risultati", labels)
                ticker = matches[labels.index(choice)]["symbol"]
                with st.spinner(f"Analizzo {ticker}…"):
                    render_result(cached_analysis(ticker, get_fmp_key()))
            else:
                footnote("Nessun titolo trovato. Prova con il nome dell'azienda o con il ticker completo di borsa, "
                         "per esempio AAPL o ENI.MI.")
    else:
        footnote("Scrivi il nome di un'azienda, per esempio Ferrari, oppure il ticker, per esempio RACE.MI.")


elif view == "Cerca":
    with st.container(border=True, key="scan_box"):
        eu, us, approx = market_picker("scan", [], ["S&P 500 (USA)"])
        extra = st.text_input("Altri ticker (facoltativo)", placeholder="Es. BC.MI, ASML.AS",
                              key="scan_extra")
        n_markets = len(eu) + len(us)
        footnote(f"{n_markets} {'mercato selezionato' if n_markets == 1 else 'mercati selezionati'} · circa {approx} titoli"
                 + (" · qualche minuto" if approx > 300 else "") if n_markets else "Scegli almeno un mercato.")
        run = st.button("Cerca opportunità", type="primary", key="scan_run", width="stretch",
                        disabled=not (n_markets or extra.strip()))

    if run:
        tickers, failed, sources, raw_sectors = [], {}, {}, {}
        status = st.empty()
        jobs = [(n, lambda n=n: load_exchange(n)) for n in eu]
        jobs += [(n, lambda n=n: load_universe(n)) for n in us]
        for name, load in jobs:
            status.caption(f"Leggo l'elenco di {name}…")
            symbols, source, error, sectors = load()
            raw_sectors.update(sectors)
            if symbols:
                sources[name] = f"{len(symbols)}" + (f" ({source})" if source != "Wikipedia" else "")
                tickers += symbols
            else:
                failed[name] = error or "elenco vuoto"
        status.empty()
        tickers += [t.strip().upper() for t in extra.split(",") if t.strip()]
        tickers = list(dict.fromkeys(tickers))
        if failed:
            st.warning("Elenco non disponibile per: " + ", ".join(failed) + ". Riprova tra qualche minuto.")
            with st.expander("Dettagli dell'errore"):
                list_rows([(name, error, RED) for name, error in failed.items()])

        if tickers:
            fmp_key = get_fmp_key()
            groups = {tuple(index_candidates_for(t)) for t in tickers}
            index_map = {g: cached_resolved_index(g) for g in groups}
            progress = st.progress(0.0, text=f"Scarico i prezzi di {len(tickers)} titoli…")
            hists = bulk_history(tickers, on_progress=lambda done, total: progress.progress(
                done / total * 0.5, text=f"Prezzi scaricati per {done} di {total} titoli"))

            results, survivors = [], []
            for t in tickers:
                if looks_like_fund(raw_sectors.get(t)):
                    results.append(error_result(t, FUND_REASON))
                    continue
                idx_symbol, idx_hist = index_map[tuple(index_candidates_for(t))]
                reasons = technical_precheck(t, hists.get(t), idx_hist, idx_symbol)
                if reasons:
                    results.append(error_result(t, reasons[0]) | {"exclusions": reasons})
                else:
                    survivors.append(t)

            if survivors:
                etfs = sorted({b["etf"] for t in survivors if (b := sector_benchmark(t, raw_sectors.get(t)))})
                if etfs:
                    progress.progress(0.5, text=f"Scarico l'andamento di {len(etfs)} settori…")
                    for symbol, etf_hist in bulk_history(etfs).items():
                        _SECTOR_HISTORY[symbol] = (time.time(), etf_hist)
                groups_hist = {}
                for t, h in hists.items():
                    canonical = canonical_sector(raw_sectors.get(t))
                    if canonical and region_for(t) and h is not None and not h.empty:
                        groups_hist.setdefault((region_for(t), canonical), []).append(h)
                peers = {}
                for group, members in groups_hist.items():
                    if len(members) >= 5:
                        avg = peer_average(members)
                        if not avg.empty:
                            peers[group] = (avg, len(members))

                progress.progress(0.5, text=f"Analizzo {len(survivors)} titoli promettenti…")
                with cf.ThreadPoolExecutor(max_workers=3) as pool:
                    futures = []
                    for t in survivors:
                        idx_symbol, idx_hist = index_map[tuple(index_candidates_for(t))]
                        futures.append(pool.submit(analyze_with_history, t, hists[t], idx_hist, idx_symbol,
                                                   fmp_key, raw_sectors.get(t), peers))
                    for i, fut in enumerate(cf.as_completed(futures), start=1):
                        results.append(fut.result())
                        progress.progress(0.5 + 0.5 * i / len(survivors),
                                          text=f"Analizzati {i} di {len(survivors)} titoli promettenti")
            progress.empty()
            st.session_state["scan_results"] = sorted(results, key=sort_key)
            st.session_state["scan_sources"] = sources

    results = st.session_state.get("scan_results")
    if results:
        not_loaded = [r for r in results if r.get("exclusions", [None])[:1] == [DOWNLOAD_FAILED]]
        selected = [r for r in results if r["verdict"] != "scartato"]
        rejected = [r for r in results if r["verdict"] == "scartato" and r not in not_loaded]
        section(f"{len(selected)} opportunità",
                f"Su {len(results) - len(not_loaded)} titoli analizzati, dal punteggio più alto.")
        if not_loaded:
            st.warning(f"{len(not_loaded)} titoli non analizzati perché Yahoo ha limitato le richieste: "
                       "rilancia la ricerca tra qualche minuto.")
        if selected:
            mode = segmented("Vista", ["Elenco", "Tabella"], "Elenco", "res_mode", label_visibility="collapsed")
            if mode == "Elenco":
                rows = ""
                for r in selected:
                    p = r["plan"]
                    net_color = GREEN if p["net_pct"] > 0 else RED
                    rows += (f"<div class='ios-row' style='display:flex;justify-content:space-between;gap:12px'>"
                             f"<div><span class='ios-dot' style='background:{VERDICT_COLORS[r['verdict']]}'></span>"
                             f"<b>{esc(r['ticker'])}</b> <span style='color:{LABEL2}'>{esc((r['name'] or '')[:30])}</span>"
                             f"<span class='sub'>Entrata {p['entry']:,.2f} · Target {p['target']:,.2f} · "
                             f"{months_text(p)} · punteggio {r['composite']:.0f}</span></div>"
                             f"<div style='text-align:right;white-space:nowrap'><span style='color:{net_color};"
                             f"font-weight:600'>{p['net_pct']:+.1f}%</span><span class='sub'>netto</span></div></div>")
                st.markdown(f"<div class='ios-list'>{rows}</div>", unsafe_allow_html=True)
            else:
                html_table(pd.DataFrame([{
                    "Titolo": r["ticker"], "Esito": r["verdict_label"], "Punteggio": r["composite"],
                    "Entrata": r["plan"]["entry"], "Stop": r["plan"]["stop"], "Target": r["plan"]["target"],
                    "Netto %": r["plan"]["net_pct"], "Tempo": months_text(r["plan"]), "R/R": r["plan"]["rr"],
                } for r in selected]), formats={
                    "Punteggio": lambda v: f"{v:.0f}", "Entrata": lambda v: f"{v:,.2f}",
                    "Stop": lambda v: f"{v:,.2f}", "Target": lambda v: f"{v:,.2f}",
                    "Netto %": lambda v: f"{v:+.2f}%", "R/R": lambda v: f"{v:.1f}"},
                    colors={"Netto %": lambda v: GREEN if v > 0 else RED})

            n_valid = sum(1 for r in selected if r["verdict"] == "valido")
            if n_valid:
                section("Analisi con Claude",
                        f"Copia l'elenco dei {n_valid} setup validi e incollalo in Claude: la skill "
                        "«analisi-opportunita» filtra, cerca notizie e prossimi conti e ti dà una classifica.")
                with st.expander("Mostra il testo da copiare"):
                    footnote("Tocca l'icona di copia in alto a destra del riquadro.")
                    st.code(claude_brief(selected), language=None, wrap_lines=True)
                st.link_button("Apri Claude", "https://claude.ai/new", icon=":material/open_in_new:",
                               width="stretch")

            section("Dettaglio")
            options = [f"{r['ticker']} — {r['name']}" for r in selected]
            choice = st.selectbox("Titolo", options, label_visibility="collapsed", key="detail_pick")
            render_result(selected[options.index(choice)])
        else:
            footnote("Nessun titolo supera tutti i filtri in questo momento.")

        if st.session_state.get("scan_sources"):
            footnote("Elenchi letti: " + " · ".join(f"{k} {v}" for k, v in st.session_state["scan_sources"].items()))
        if rejected:
            with st.expander(f"Titoli scartati ({len(rejected)}) e motivi"):
                reasons = Counter(re.sub(r"[-+]?\d[\d.,]*", "…", r["exclusions"][0])
                                  for r in rejected if r.get("exclusions"))
                html_table(pd.DataFrame(reasons.most_common(), columns=["Motivo", "Titoli"]))
                list_rows([(r["ticker"], r["exclusions"][0] if r.get("exclusions") else "", None)
                           for r in rejected])


# ── Backtest ──────────────────────────────────────────────────────────────────
def render_backtest(bt: dict):
    trades, counts = bt["trades"], bt["counts"]
    caption = (f"{bt['n_tickers']} titoli, {bt['years']} {'anno' if bt['years'] == 1 else 'anni'} · "
               f"{counts['segnali']} segnali, {counts['non_eseguiti']} ordini mai eseguiti · "
               f"trend di settore per {bt['sector_coverage']} titoli")
    if counts.get("saltati"):
        caption += f" · {counts['saltati']} controlli saltati per dati anomali"
    section("Risultati", caption)
    summary = summarize(trades) if not trades.empty else {"chiuse": 0}
    if summary["chiuse"] == 0:
        st.info("Nessuna operazione chiusa nel periodo: prova con più mercati o un periodo più lungo.")
        return

    extra = summary["extra_vs_indice"]
    good = summary["media_netta"] > 0 and (extra is None or extra > 0)
    verdict = (f"In media ogni operazione ha reso <b style='color:{GREEN if summary['media_netta'] > 0 else RED}'>"
               f"{summary['media_netta']:+.2f}%</b> netto"
               + (f", <b>{extra:+.2f} punti</b> rispetto all'indice negli stessi giorni" if extra is not None else "")
               + (". Risultato in linea con l'indice: nessun vantaggio chiaro." if extra is not None and abs(extra) <= 0.5
                  else ". Il modello ha aggiunto valore." if good
                  else ". Così com'è, il modello non ha aggiunto valore."))
    st.markdown(f"<div class='ios-callout'>{verdict}</div>", unsafe_allow_html=True)

    in_time, early = summary["target_nei_tempi_pct"], summary["target_prima_pct"]
    tiles([
        ("Operazioni chiuse", f"{summary['chiuse']}", f"{summary['in_corso']} ancora aperte", LABEL),
        ("In guadagno", f"{summary['win_pct']:.0f}%", f"operazione tipica {summary['mediana_lorda']:+.2f}% lordo", LABEL),
        ("Netto medio", f"{summary['media_netta']:+.2f}%",
         f"lordo {summary['media_lorda']:+.2f}%, tasse sul risultato complessivo",
         GREEN if summary["media_netta"] > 0 else RED),
        ("Rispetto all'indice", f"{extra:+.2f}" if extra is not None else "n.d.", "punti, a parità di giorni",
         GREEN if (extra or 0) > 0 else RED),
        ("Chiuse al target", f"{summary['target_pct']:.0f}%", "", GREEN),
        ("Chiuse allo stop", f"{summary['stop_pct']:.0f}%", "", RED),
        ("Uscite a tempo", f"{summary['scadenza_pct']:.0f}%", "", LABEL),
        ("Durata media", f"{summary['giorni_medi']:.0f} sedute",
         (f"target nei tempi stimati {in_time:.0f}%, prima del previsto {early:.0f}%"
          if in_time is not None else ""), LABEL),
    ], per_row=4)

    closed = trades[trades["outcome"] != "in corso"].sort_values("exit_date")
    section("Andamento cumulato", "Somma dei rendimenti delle operazioni chiuse prima delle tasse, a importo uguale")
    curve = closed.set_index("exit_date")["gross_pct"].cumsum()
    fig = go.Figure(go.Scatter(x=curve.index, y=curve.values, mode="lines",
                               line=dict(color=BLUE, width=2.5), fill="tozeroy",
                               fillcolor="rgba(0,122,255,0.10)"))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=260,
                      margin=dict(l=0, r=0, t=6, b=0), font=dict(color=LABEL2),
                      xaxis=dict(showgrid=False), yaxis=dict(gridcolor=SEPARATOR, ticksuffix="%", side="right"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    section("Cosa funziona", "Scegli come scomporre i risultati")
    closed = closed.assign(fascia=closed["score"].apply(score_bucket),
                           fase=closed["stage"].map(STAGE_NAMES).fillna("altro"))
    by = segmented("Scomposizione", ["Punteggio", "Settore", "Grafico", "Entrata"], "Punteggio", "bt_by",
                   label_visibility="collapsed")
    column = {"Punteggio": "fascia", "Settore": "sector_regime", "Grafico": "fase", "Entrata": "order"}[by]
    table = breakdown(closed, column)
    table.index.name = {"fascia": "Punteggio", "sector_regime": "Tendenza del settore",
                        "fase": "Fase del grafico", "order": "Tipo di entrata"}[column]
    percent = lambda v: f"{v:.0f}%"
    signed = lambda v: f"{v:+.2f}%"
    html_table(table, index=True,
               formats={"Operazioni": lambda v: f"{v:.0f}", "Target %": percent, "Stop %": percent,
                        "In guadagno %": percent, "Netto medio %": signed, "Extra vs indice %": signed},
               colors={"Netto medio %": lambda v: GREEN if v > 0 else RED,
                       "Extra vs indice %": lambda v: GREEN if v > 0 else RED})

    with st.expander("Tutte le operazioni"):
        view_df = trades.copy()
        for col in ("signal_date", "fill_date", "exit_date"):
            view_df[col] = pd.to_datetime(view_df[col]).dt.strftime("%d/%m/%Y")
        st.dataframe(view_df[["ticker", "signal_date", "fill_date", "exit_date", "outcome", "fill_price",
                              "exit_price", "gross_pct", "excess_pct", "days", "score",
                              "sector_regime"]].round(2), hide_index=True, width="stretch")
    footnote("Limiti: gli elenchi dei titoli sono quelli di oggi, quindi mancano le società uscite dagli indici "
             "o fallite (risultati un po' ottimistici); i settori sono quelli attuali; costi ipotizzati 0,15% per "
             "lato; imposta del 26% sul risultato complessivo, con le perdite che compensano i guadagni (verifica "
             "il regime fiscale del tuo conto). Fondamentali e sentiment non sono verificabili sul passato.")


def render_momentum(mom: dict):
    rep = mom["report"]
    if not rep["rows"]:
        st.info("Storico insufficiente per il test del momentum: servono almeno 13 mesi di prezzi prima del periodo scelto. Prova un periodo più corto.")
        return
    rows = {r["name"]: r for r in rep["rows"]}
    split = pd.Timestamp(rep["split"]).strftime("%m/%Y")
    section("Risultati del momentum",
            f"{mom['n_tickers']} titoli · {rep['n_months']} ribilanciamenti mensili · "
            f"prova: fino a {split} · verifica: da {split} in poi")

    strategies = [v["name"] for v in MOMENTUM_VARIANTS]
    candidates = [n for n in strategies if rows[n]["a"]["vs"] is not None]
    best = max(candidates, key=lambda n: rows[n]["a"]["vs"]) if candidates else None
    # Il riferimento pratico: l'ETF sull'indice che si comprerebbe comunque
    index_name = INDEX_ETF["us"] if mom.get("us", True) else INDEX_ETF["eu"]
    index_row = rows.get(index_name)
    if best is None:
        verdict, color = "Dati insufficienti per un confronto.", ORANGE
    else:
        a, b, total = rows[best]["a"]["vs"], rows[best]["b"]["vs"], rows[best]["all"]
        parts = [f"«{best}»: {total['annuo']:+.1f}% l'anno lordo ({total['annuo_netto']:+.1f}% netto), "
                 f"{a:+.1f} punti l'anno sulla media dei titoli nel periodo di prova e {b:+.1f} nella verifica."]
        beats_index = None
        if index_row and index_row["all"]["annuo"] is not None:
            idx = index_row["all"]
            beats_index = total["annuo"] - idx["annuo"]
            parts.append(f"Il semplice «{index_name}» ha fatto {idx['annuo']:+.1f}% l'anno: la strategia ha reso "
                         f"{abs(beats_index):.1f} punti l'anno {'in più' if beats_index >= 0 else 'in meno'}, "
                         f"con un calo massimo di {total['peggior_calo']:.0f}% contro {idx['peggior_calo']:.0f}% "
                         "dell'ETF.")
        if a >= MIN_EDGE and b >= MIN_EDGE and (beats_index is None or beats_index >= MIN_EDGE):
            color = GREEN
            parts.append("Vantaggio chiaro e stabile: vale la pena approfondire.")
        elif a > 0 and b > 0 and (beats_index is None or beats_index > 0):
            color = ORANGE
            parts.append(f"Vantaggio presente ma piccolo (sotto i {MIN_EDGE:.0f} punti l'anno in almeno un "
                         "confronto): con 3 anni di dati potrebbe essere in parte fortuna.")
        else:
            color = RED
            parts.append("La strategia non batte in modo stabile la media dei titoli e l'ETF sull'indice: "
                         "conviene l'ETF.")
        mom_row = rows.get(MOMENTUM_ETF)
        if mom_row and mom_row["all"]["annuo"] is not None:
            gap = total["annuo"] - mom_row["all"]["annuo"]
            parts.append(f"L'ETF che applica la stessa idea, «{MOMENTUM_ETF}», ha fatto "
                         f"{mom_row['all']['annuo']:+.1f}% l'anno: la strategia ha reso {abs(gap):.1f} punti "
                         f"{'in più' if gap >= 0 else 'in meno'}.")
            if gap > 15:
                parts.append("Uno scarto così ampio fa pensare che il test sia ancora gonfiato.")
        verdict = " ".join(parts)
    st.markdown(f"<div class='ios-callout' style='border-left-color:{color}'>{esc(verdict)}</div>",
                unsafe_allow_html=True)
    if mom.get("sp_note"):
        footnote(mom["sp_note"] + ".")
    if mom.get("europe"):
        footnote("Per le borse europee non esiste uno storico delle composizioni: si usano gli elenchi di oggi, "
                 "quindi la parte europea del risultato resta un po' gonfiata.")

    table = pd.DataFrame([{
        "Strategia": ("★ " if r["name"] == best else "") + r["name"],
        "Annuo": r["all"]["annuo"], "Annuo netto": r["all"]["annuo_netto"],
        "Prova": r["a"]["vs"] if r["name"] != "Media dell'elenco" else None,
        "Verifica": r["b"]["vs"] if r["name"] != "Media dell'elenco" else None,
        "Peggior calo": r["all"]["peggior_calo"],
        "Mesi meglio": r["all"]["mesi_meglio"] if r["name"] != "Media dell'elenco" else None,
    } for r in rep["rows"]])
    pct1 = lambda v: f"{v:+.1f}%"
    pts = lambda v: f"{v:+.1f}"
    sign_color = lambda v: GREEN if v > 0 else RED
    html_table(table, formats={"Annuo": pct1, "Annuo netto": pct1, "Prova": pts, "Verifica": pts,
                               "Peggior calo": lambda v: f"{v:.1f}%", "Mesi meglio": lambda v: f"{v:.0f}%"},
               colors={"Prova": sign_color, "Verifica": sign_color})
    footnote("Annuo = rendimento medio annuo dopo i costi di compravendita; netto = dopo l'imposta del 26% sul "
             "guadagno complessivo. Prova e Verifica = punti l'anno in più o in meno rispetto alla media dell'elenco "
             "(per gli ETF: in valuta del fondo, solo come paragone) "
             "nei due periodi. Peggior calo = la perdita più grande dal massimo precedente. Mesi meglio = mesi in cui "
             "la strategia ha battuto la media.")

    top = mom.get("top")
    if top is not None and not top.empty:
        section("Controllo dei dati", "I rendimenti mensili più alti dei titoli scelti. Se il risultato dipende da "
                "pochi valori enormi (centinaia di punti in un mese), è probabile un errore nei prezzi: controlla "
                "quei titoli nella pagina principale.")
        html_table(top[["Titolo", "Dal", "Al", "Rendimento"]],
                   formats={"Dal": lambda v: pd.Timestamp(v).strftime("%d/%m/%Y"),
                            "Al": lambda v: pd.Timestamp(v).strftime("%d/%m/%Y"),
                            "Rendimento": lambda v: f"{v:+.1f}%"},
                   colors={"Rendimento": lambda v: RED if v > 100 else LABEL})
    issues = mom.get("issues") or {}
    if issues:
        excluded = {t: n for t, n in issues.items() if "escluso" in n}
        fixed = {t: n for t, n in issues.items() if t not in excluded}
        n_ex, n_fx = len(excluded), len(fixed)
        with st.expander(f"Prezzi controllati: {n_ex} {'titolo escluso' if n_ex == 1 else 'titoli esclusi'}, "
                         f"{n_fx} {'corretto' if n_fx == 1 else 'corretti'}"):
            list_rows([(t, n, RED if t in excluded else ORANGE) for t, n in sorted(issues.items())])

    section("10.000 € investiti", "Andamento del capitale, prima delle tasse")
    curves = rep["curves"]
    palette = {strategies[0]: BLUE, strategies[1]: GREEN, strategies[2]: ORANGE}
    fig = go.Figure()
    for name in curves.columns:
        fig.add_trace(go.Scatter(x=curves.index, y=curves[name], mode="lines", name=name,
                                 line=dict(color=palette.get(name, LABEL3),
                                           width=2.5 if name in palette else 2,
                                           dash=None if name in palette else "dot")))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
                      margin=dict(l=0, r=0, t=6, b=0), font=dict(color=LABEL2),
                      legend=dict(orientation="h", y=-0.15), xaxis=dict(showgrid=False),
                      yaxis=dict(gridcolor=SEPARATOR, tickprefix="€ ", side="right"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    if best and mom["holdings"].get(best):
        date, picks = mom["holdings"][best][-1]
        section(f"I titoli di «{best}» all'ultimo ribilanciamento",
                f"{pd.Timestamp(date).strftime('%d/%m/%Y')} · solo a scopo di studio: valgono se il test sopra è verde")
        list_rows([(t, "", BLUE) for t in picks])
    footnote("Limiti: gli elenchi dei titoli sono quelli di oggi, quindi mancano le società fallite o uscite dagli "
             "indici nel frattempo: per il momentum il risultato è un po' ottimistico. Rendimenti in valuta locale.")


def render_lab(lab: dict):
    rep = lab["report"]
    rows = {r["name"]: r for r in rep["rows"]}
    if not rows or rep["split"] is None:
        st.info("Nessuna operazione simulata: prova con più mercati.")
        return
    split = pd.Timestamp(rep["split"]).strftime("%m/%Y")
    section("Risultati del laboratorio",
            f"{lab['n_tickers']} titoli · prova: fino a {split} · verifica: da {split} in poi")

    best, current = rep["best"], rows.get("Regole attuali")
    cur_b = current["b"] if current else {"extra": None, "n": 0}
    if best is None:
        verdict, color = "Troppo poche operazioni per un confronto affidabile: prova con più mercati.", ORANGE
    elif best == "Regole attuali":
        verdict, color = ("Nessuna variante ha fatto meglio delle regole attuali nel periodo di prova: "
                          "le regole di stop non sono il problema principale."), ORANGE
    elif rows[best]["a"]["extra"] <= 0:
        b = rows[best]["b"]
        verdict, color = ("Nessuna variante batte l'indice nel periodo di prova: la migliore, «" + best + "», "
                          f"perde {rows[best]['a']['extra']:+.2f} punti e nella verifica fa {b['extra']:+.2f}. "
                          "Cambiare queste regole non basta: serve un'idea diversa."), RED
    else:
        b = rows[best]["b"]
        better = b["extra"] is not None and cur_b["extra"] is not None and b["extra"] > cur_b["extra"]
        if better and b["extra"] > 0:
            verdict, color = (f"«{best}» è la migliore nel periodo di prova e si conferma nella verifica: "
                              f"{b['extra']:+.2f} punti contro l'indice, rispetto a {cur_b['extra']:+.2f} delle "
                              "regole attuali. È la candidata da adottare."), GREEN
        elif better:
            verdict, color = (f"«{best}» migliora le regole attuali anche nella verifica "
                              f"({b['extra']:+.2f} contro {cur_b['extra']:+.2f} punti), ma non batte ancora l'indice: "
                              "è un passo nella direzione giusta, non un modello pronto."), ORANGE
        else:
            verdict, color = (f"«{best}» era la migliore nel periodo di prova ma non si conferma nella verifica: "
                              "probabilmente era un caso. Meglio non adottarla."), RED
        if b["n"] < 100:
            verdict += f" Attenzione: nella verifica ci sono solo {b['n']} operazioni."
    st.markdown(f"<div class='ios-callout' style='border-left-color:{color}'>{esc(verdict)}</div>",
                unsafe_allow_html=True)

    notes = {v["name"]: v["note"] for v in LAB_VARIANTS}
    table = pd.DataFrame([{
        "Variante": ("★ " if r["name"] == best else "") + r["name"],
        "Prova": r["a"]["extra"], "Verifica": r["b"]["extra"], "Operazioni": r["b"]["n"],
        "In guadagno": r["b"].get("win"), "Stop": r["b"]["stop"], "Netto": r["b"]["netto"],
    } for r in rep["rows"]])
    signed = lambda v: f"{v:+.2f}"
    pct0 = lambda v: f"{v:.0f}%"
    sign_color = lambda v: GREEN if v > 0 else RED
    html_table(table,
               formats={"Prova": signed, "Verifica": signed, "Operazioni": lambda v: f"{v:.0f}",
                        "In guadagno": pct0, "Stop": pct0, "Netto": lambda v: f"{v:+.2f}%"},
               colors={"Prova": sign_color, "Verifica": sign_color, "Netto": sign_color})
    footnote("Prova e Verifica = punti guadagnati in più (o in meno) rispetto all'indice negli stessi giorni, in media "
             "per operazione, nei due periodi. Le altre colonne si riferiscono al periodo di verifica; «Stop» "
             "conta solo le uscite in perdita allo stop iniziale. "
             "★ = variante scelta sul periodo di prova.")
    section("Cosa prova ogni variante")
    list_rows([(v["name"], v["note"], None) for v in LAB_VARIANTS])


COMPARE_NAMES = ("Stock Viewer", "Sentinella")


def render_compare(cmp: dict):
    stats = {name: strategy_stats(cmp["trades"][name]) for name in COMPARE_NAMES}
    section("Stock Viewer contro Sentinella",
            f"{cmp['n_tickers']} titoli · {cmp['years']} anni · stesse date di controllo e stessi titoli")
    verdict, tone = compare_verdict(stats)
    color = {"green": GREEN, "orange": ORANGE, "red": RED}[tone]
    st.markdown(f"<div class='ios-callout' style='border-left-color:{color}'>{esc(verdict)}</div>",
                unsafe_allow_html=True)

    rows = []
    for name in COMPARE_NAMES:
        s = stats[name]
        if not s.get("n"):
            rows.append({"Strategia": name, "Operazioni": 0})
            continue
        rows.append({"Strategia": name, "Operazioni": s["n"], "Ancora aperte": s["aperte"],
                     "In guadagno": s["win"], "Al target": s["target"],
                     "Media per operazione": s["media_lorda"], "Indice stessi giorni": s["indice"],
                     "Extra per operazione": s["extra"], "Durata media": s["giorni"],
                     "Annuo": s["annuo"], "Extra all'anno": s["extra_annuo"], "Peggiore": s["peggiore"]})
    signed = lambda v: f"{v:+.1f}%"
    pts = lambda v: f"{v:+.1f}"
    pct0 = lambda v: f"{v:.0f}%"
    sign_color = lambda v: GREEN if v > 0 else RED
    html_table(pd.DataFrame(rows),
               formats={"Operazioni": lambda v: f"{v:.0f}", "Ancora aperte": lambda v: f"{v:.0f}",
                        "In guadagno": pct0, "Al target": pct0, "Media per operazione": signed,
                        "Indice stessi giorni": signed, "Extra per operazione": pts,
                        "Durata media": lambda v: f"{v:.0f} sedute", "Annuo": signed,
                        "Extra all'anno": pts, "Peggiore": signed},
               colors={"Media per operazione": sign_color, "Extra per operazione": sign_color,
                       "Annuo": sign_color, "Extra all'anno": sign_color})
    footnote("Rendimenti lordi dopo i costi di compravendita (0,15% per lato), prima delle tasse. Le operazioni "
             "ancora aperte sono valutate all'ultimo prezzo. «Extra per operazione» = punti in più (o in meno) "
             "dell'indice negli stessi giorni. «Annuo» ed «Extra all'anno» dividono il risultato per il tempo "
             "investito: è il confronto più giusto tra una strategia da pochi mesi e una da anni.")

    curves = go.Figure()
    palette = {"Stock Viewer": BLUE, "Sentinella": ORANGE}
    for name in COMPARE_NAMES:
        t = cmp["trades"][name]
        if t is None or t.empty:
            continue
        c = t.sort_values("exit_date").set_index("exit_date")["excess_pct"].dropna().cumsum()
        curves.add_trace(go.Scatter(x=c.index, y=c.values, mode="lines", name=name,
                                    line=dict(color=palette[name], width=2.5)))
    section("Extra cumulato rispetto all'indice", "Somma dei punti guadagnati in più dell'indice, operazione per operazione")
    curves.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280,
                         margin=dict(l=0, r=0, t=6, b=0), font=dict(color=LABEL2),
                         legend=dict(orientation="h", y=-0.15), xaxis=dict(showgrid=False),
                         yaxis=dict(gridcolor=SEPARATOR, side="right"))
    st.plotly_chart(curves, width="stretch", config={"displayModeBar": False})

    sent = cmp["trades"]["Sentinella"]
    if sent is not None and not sent.empty:
        section("Come escono le operazioni della Sentinella")
        out = sent.groupby("outcome").agg(Operazioni=("gross_pct", "size"), Media=("gross_pct", "mean"),
                                          Giorni=("days", "mean"))
        out.index.name = "Uscita"
        html_table(out, index=True, formats={"Operazioni": lambda v: f"{v:.0f}", "Media": signed,
                                             "Giorni": lambda v: f"{v:.0f}"},
                   colors={"Media": sign_color})
        with st.expander("Tutte le operazioni della Sentinella"):
            view_df = sent.copy()
            for col in ("signal_date", "fill_date", "exit_date"):
                view_df[col] = pd.to_datetime(view_df[col]).dt.strftime("%d/%m/%Y")
            st.dataframe(view_df[["ticker", "signal_date", "fill_date", "exit_date", "outcome", "fill_price",
                                  "exit_price", "gross_pct", "excess_pct", "days", "distance_low_pct",
                                  "drop_1y_pct"]].round(2), hide_index=True, width="stretch")
    footnote("Cosa si verifica della Sentinella: titoli entro il 20% dal minimo a 5 anni e più bassi di 12 mesi fa, "
             "con inversione avviata (sopra la media a 50 giorni in salita); uscita a +50% o alla rottura del "
             "minimo delle ultime 60 sedute con volume ≥ 1,5× la media a 3 mesi; al massimo 3 anni. "
             "Non verificabili sul passato: fondamentali, notizie e consenso degli analisti per la Sentinella, "
             "fondamentali e sentiment per Stock Viewer. Limite importante: gli elenchi dei titoli sono quelli di "
             "oggi, quindi mancano le società fallite o uscite dagli indici. Per una strategia che compra titoli "
             "in forte calo questo gonfia il risultato più che per Stock Viewer.")


if view == "Backtest":
    with st.container(border=True, key="bt_box"):
        footnote("Il modello rigioca le sue regole sul passato, con i soli dati disponibili in ogni data, e segue "
                 "ogni operazione fino a target, stop o uscita a tempo.")
        mode = segmented("Tipo", ["Modello attuale", "Laboratorio regole", "Momentum", "Confronto Sentinella"],
                         "Modello attuale", "bt_mode")
        if mode == "Confronto Sentinella":
            footnote("Mette a confronto il modello con la strategia «Sentinella Mercati»: titoli solidi vicino ai "
                     "minimi a 5 anni, con inversione avviata, obiettivo +50%. Stessi titoli e stesse date; "
                     "servono 5 anni di prezzi in più per il minimo di riferimento, quindi il download è più lungo.")
        if mode == "Momentum":
            footnote("Strategia diversa: ogni mese compra i titoli saliti di più negli ultimi 12 mesi (escluso "
                     "l'ultimo) e li tiene fino al mese dopo. Si confronta con la media di tutti i titoli "
                     "dell'elenco; la variante migliore si sceglie sui primi 18 mesi e si verifica sugli ultimi 18.")
        if mode == "Laboratorio regole":
            footnote("Prova " + str(len(LAB_VARIANTS)) + " versioni delle regole sugli stessi titoli e nelle stesse "
                     "date. La migliore si sceglie sui primi 18 mesi e si verifica sugli ultimi 18, che nella "
                     "scelta non vengono usati: così si distingue un miglioramento vero da un caso fortunato.")
        bt_eu, bt_us, bt_approx = market_picker("bt", ["Milano"], [])
        c1, c2 = st.columns(2)
        with c1:
            if mode in ("Laboratorio regole", "Momentum", "Confronto Sentinella"):
                period = segmented("Periodo", ["3 anni", "5 anni", "10 anni"], "3 anni", "bt_period_long")
            else:
                period = segmented("Periodo", ["1 anno", "3 anni", "5 anni", "10 anni"], "3 anni", "bt_period_all")
        with c2:
            if mode == "Momentum":
                frequency = "Ogni mese"
                st.markdown("<div class='ios-footnote' style='margin-top:26px'>Ribilanciamento: ogni mese</div>",
                            unsafe_allow_html=True)
            else:
                frequency = segmented("Controlli", ["Ogni mese", "Ogni 2 settimane"], "Ogni mese", "bt_freq")
        long_test = period in ("5 anni", "10 anni") or mode == "Confronto Sentinella"
        footnote(f"Circa {bt_approx} titoli" + (" · può richiedere diversi minuti" if bt_approx > 300 or long_test else "")
                 + (" · con 10 anni e tutti i mercati l'app potrebbe esaurire la memoria: in quel caso prova "
                    "un mercato alla volta" if period == "10 anni" and bt_approx > 600 else ""))
        run_bt = st.button({"Laboratorio regole": "Avvia laboratorio", "Momentum": "Prova il momentum",
                            "Confronto Sentinella": "Confronta le strategie"}.get(
                               mode, "Avvia backtest"),
                           type="primary", key="bt_run", width="stretch", disabled=not (bt_eu or bt_us))

    if run_bt:
        bt_years = int(period.split()[0])
        # storico da scaricare: il periodo del test più circa un anno per gli indicatori iniziali
        extra_years = SENTINELLA_HISTORY_YEARS if mode == "Confronto Sentinella" else 0
        dl_start = (pd.Timestamp.today() - pd.DateOffset(years=bt_years + 2 + extra_years)).strftime("%Y-%m-%d")
        bt_step = 21 if frequency == "Ogni mese" else 10
        tickers, raw_sectors = [], {}
        for name in bt_eu:
            symbols, _, _, sectors = load_exchange(name)
            tickers += symbols; raw_sectors.update(sectors)
        for name in bt_us:
            symbols, _, _, sectors = load_universe(name)
            tickers += symbols; raw_sectors.update(sectors)
        tickers = [t for t in dict.fromkeys(tickers) if not looks_like_fund(raw_sectors.get(t))]
        sp_changes, sp_current, sp_extra, sp_error = None, None, [], None
        if mode == "Momentum" and "S&P 500 (USA)" in bt_us:
            sp_changes, sp_error = load_sp500_changes()
            if sp_changes is not None:
                sp_current = set(load_universe("S&P 500 (USA)")[0])
                cutoff = pd.Timestamp.today() - pd.DateOffset(years=bt_years + 1)
                sp_extra = sorted({t for t in sp_changes.loc[sp_changes["date"] >= cutoff, "removed"]
                                   if isinstance(t, str)} - set(tickers))
                tickers += sp_extra
        if not tickers:
            st.warning("Nessun titolo da analizzare.")
        else:
            progress = st.progress(0.0, text=f"Scarico lo storico dei prezzi di {len(tickers)} titoli…")
            hists = bulk_history(tickers, start=dl_start, on_progress=lambda done, total: progress.progress(
                done / total * 0.4, text=f"Prezzi scaricati per {done} di {total} titoli"))
            hists = {t: h for t, h in hists.items() if h is not None and not h.empty}

            progress.progress(0.4, text="Scarico indici ed ETF di settore…")
            candidates = sorted({c for t in hists for c in index_candidates_for(t)})
            index_hists = bulk_history(candidates, start=dl_start)
            market_of = {}
            for t in hists:
                for c in index_candidates_for(t):
                    h = index_hists.get(c)
                    if h is not None and not h.empty and h["Close"].dropna().shape[0] >= 221:
                        market_of[t] = c
                        break
            market_states = {c: regime_frame(index_hists[c]) for c in set(market_of.values())}
            sector_of = {t: (b["etf"] if (b := sector_benchmark(t, raw_sectors.get(t))) else None) for t in hists}
            etfs = sorted({e for e in sector_of.values() if e})
            etf_hists = bulk_history(etfs, start=dl_start) if etfs else {}
            sector_states = {e: regime_frame(h) for e, h in etf_hists.items()
                             if h is not None and not h.empty and h["Close"].dropna().shape[0] >= 221}

            step = lambda k, n: progress.progress(0.5 + 0.5 * k / n, text=f"Simulo le operazioni: {k} di {n} titoli")
            if mode == "Momentum":
                eligible, sp_note = None, None
                if sp_changes is not None:
                    non_us = {t for t in hists if "." in t}
                    member_cache = {}
                    def eligible(date):
                        if date not in member_cache:
                            member_cache[date] = sp500_members_at(sp_current, sp_changes, date) | non_us
                        return member_cache[date]
                    found = sum(1 for t in sp_extra if t in hists)
                    sp_note = (f"S&P 500 ricostruito mese per mese: ogni mese si usano solo i titoli che erano "
                               f"nell'indice in quel momento ({found} titoli usciti nel frattempo recuperati, "
                               f"{len(sp_extra) - found} senza dati su Yahoo)")
                elif "S&P 500 (USA)" in bt_us:
                    date_added, added_error = load_sp500_date_added()
                    if date_added:
                        non_us = {t for t in hists if "." in t}
                        member_cache = {}
                        def eligible(date):
                            if date not in member_cache:
                                member_cache[date] = {t for t, d in date_added.items() if d <= date} | non_us
                            return member_cache[date]
                        sp_note = ("S&P 500 corretto con la data di ingresso di ogni titolo: ogni mese si usano solo "
                                   "i titoli che erano già nell'indice (es. SMCI solo da marzo 2024). I titoli usciti "
                                   "dall'indice nel frattempo non sono recuperabili, quindi resta un piccolo vantaggio")
                    else:
                        sp_note = ("Ricostruzione dell'S&P 500 non disponibile: si usa l'elenco di oggi, "
                                   f"il risultato è gonfiato (motivo: {sp_error}; {added_error})")
                progress.progress(0.45, text="Scarico gli ETF momentum di confronto…")
                references = {REFERENCE_ETFS[sym]: h for sym, h in bulk_history(list(REFERENCE_ETFS), start=dl_start).items()
                              if h is not None and not h.empty}
                result = run_momentum(hists, market_of, market_states, years=bt_years, eligible=eligible,
                                      references=references, on_progress=lambda k, n:
                                      progress.progress(0.5 + 0.5 * k / n, text=f"Simulo i ribilanciamenti: {k} di {n} mesi"))
                st.session_state["mom"] = {"report": momentum_report(result), "holdings": result["holdings"],
                                           "n_tickers": len(hists), "issues": result.get("issues", {}),
                                           "top": result.get("top", pd.DataFrame()), "sp_note": sp_note,
                                           "europe": bool(bt_eu), "us": bool(bt_us)}
            elif mode == "Confronto Sentinella":
                half = lambda k, n, off, label: progress.progress(0.5 + 0.25 * off + 0.25 * k / n,
                                                                  text=f"{label}: {k} di {n} titoli")
                sv_trades, _ = run_backtest(hists, market_of, sector_of, market_states, sector_states,
                                            years=bt_years, step_days=bt_step,
                                            on_progress=lambda k, n: half(k, n, 0, "Stock Viewer"))
                se_trades, _ = run_sentinella(hists, market_of, market_states, years=bt_years, step_days=bt_step,
                                              on_progress=lambda k, n: half(k, n, 1, "Sentinella"))
                st.session_state["cmp"] = {"trades": {"Stock Viewer": sv_trades, "Sentinella": se_trades},
                                           "years": bt_years, "n_tickers": len(hists)}
            elif mode == "Laboratorio regole":
                lab = run_lab(hists, market_of, sector_of, market_states, sector_states,
                              years=bt_years, step_days=bt_step, on_progress=step)
                st.session_state["lab"] = {"report": lab_report(lab), "n_tickers": len(hists)}
            else:
                trades, counts = run_backtest(
                    hists, market_of, sector_of, market_states, sector_states, years=bt_years, step_days=bt_step,
                    on_progress=step)
                st.session_state["bt"] = {"trades": trades, "counts": counts, "years": bt_years,
                                          "n_tickers": len(hists),
                                          "sector_coverage": sum(1 for t in hists if sector_of.get(t) in sector_states)}
            progress.empty()
    if mode == "Momentum":
        if st.session_state.get("mom"):
            render_momentum(st.session_state["mom"])
    elif mode == "Confronto Sentinella":
        if st.session_state.get("cmp"):
            render_compare(st.session_state["cmp"])
    elif mode == "Laboratorio regole":
        if st.session_state.get("lab"):
            render_lab(st.session_state["lab"])
    elif st.session_state.get("bt"):
        render_backtest(st.session_state["bt"])

st.markdown("<div class='ios-caption' style='margin-top:36px;text-align:center'>"
            "Stime basate sui dati storici, non garanzie.</div>", unsafe_allow_html=True)
