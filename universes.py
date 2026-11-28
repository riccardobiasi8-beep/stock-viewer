"""
Elenchi dei titoli per indice e per borsa, letti da Wikipedia.
Nessuna dipendenza da Streamlit: si può testare da solo.
(Lo screener di Yahoo rifiuta le richieste dall'app con errore 401, quindi non si usa.)
"""
import io
import re

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StockViewer/1.0)"}


def _wiki(page: str) -> str:
    return "https://en.wikipedia.org/wiki/" + page


# suffix = suffisso Yahoo della borsa; min = righe minime perché la tabella sia
# credibile come elenco dei componenti (evita di leggere la tabella sbagliata)
UNIVERSES = {
    "S&P 500 (USA)":                 {"url": _wiki("List_of_S%26P_500_companies"), "suffix": "",    "min": 400, "region": "us"},
    "FTSE MIB (Italia)":             {"url": _wiki("FTSE_MIB"),                    "suffix": ".MI", "min": 30,  "region": "eu"},
    "DAX (Germania)":                {"url": _wiki("DAX"),                         "suffix": ".DE", "min": 30,  "region": "eu"},
    "MDAX (Germania)":               {"url": _wiki("MDAX"),                        "suffix": ".DE", "min": 30,  "region": "eu"},
    "SDAX (Germania)":               {"url": _wiki("SDAX"),                        "suffix": ".DE", "min": 30,  "region": "eu"},
    "CAC 40 (Francia)":              {"url": _wiki("CAC_40"),                      "suffix": ".PA", "min": 30,  "region": "eu"},
    "FTSE 100 (Regno Unito)":        {"url": _wiki("FTSE_100_Index"),              "suffix": ".L",  "min": 80,  "region": "eu"},
    "FTSE 250 (Regno Unito)":        {"url": _wiki("FTSE_250_Index"),              "suffix": ".L",  "min": 150, "region": "eu"},
    "AEX (Paesi Bassi)":             {"url": _wiki("AEX_index"),                   "suffix": ".AS", "min": 15,  "region": "eu"},
    "AMX (Paesi Bassi)":             {"url": _wiki("AMX_index"),                   "suffix": ".AS", "min": 15,  "region": "eu"},
    "IBEX 35 (Spagna)":              {"url": _wiki("IBEX_35"),                     "suffix": ".MC", "min": 25,  "region": "eu"},
    "SMI (Svizzera)":                {"url": _wiki("Swiss_Market_Index"),          "suffix": ".SW", "min": 15,  "region": "eu"},
    "BEL 20 (Belgio)":               {"url": _wiki("BEL_20"),                      "suffix": ".BR", "min": 15,  "region": "eu"},
    "PSI (Portogallo)":              {"url": _wiki("PSI-20"),                      "suffix": ".LS", "min": 10,  "region": "eu"},
    # Wikipedia elenca solo i nomi delle società: ticker trascritti dalla composizione di aprile 2026
    "ATX (Austria)":                 {"region": "eu", "as_of": "aprile 2026", "tickers": [
        "EBS.VI", "VER.VI", "OMV.VI", "BG.VI", "ANDR.VI", "WIE.VI", "VOE.VI", "RBI.VI", "POS.VI",
        "CAI.VI", "EVN.VI", "ATS.VI", "POST.VI", "VIG.VI", "LNZ.VI", "UQA.VI", "SBO.VI", "IIA.VI",
        "STR.VI", "DOC.VI"],
        "sectors": {
            "EBS.VI": "Banks", "VER.VI": "Electric Utilities", "OMV.VI": "Oil & Gas", "BG.VI": "Banks",
            "ANDR.VI": "Industrial Machinery", "WIE.VI": "Construction Materials", "VOE.VI": "Steel",
            "RBI.VI": "Banks", "POS.VI": "Construction", "CAI.VI": "Real Estate", "EVN.VI": "Electric Utilities",
            "ATS.VI": "Electronic Components", "POST.VI": "Transportation", "VIG.VI": "Insurance",
            "LNZ.VI": "Chemicals", "UQA.VI": "Insurance", "SBO.VI": "Oil & Gas Equipment",
            "IIA.VI": "Real Estate", "STR.VI": "Construction", "DOC.VI": "Travel & Leisure"}},
    "ISEQ 20 (Irlanda)":             {"url": _wiki("ISEQ_20"),                     "suffix": ".IR", "min": 15,  "region": "eu"},
    "OMX Stockholm 30 (Svezia)":     {"url": _wiki("OMX_Stockholm_30"),            "suffix": ".ST", "min": 25,  "region": "eu"},
    "OMX Copenhagen 25 (Danimarca)": {"url": _wiki("OMX_Copenhagen_25"),           "suffix": ".CO", "min": 20,  "region": "eu"},
    "OMX Helsinki 25 (Finlandia)":   {"url": _wiki("OMX_Helsinki_25"),             "suffix": ".HE", "min": 20,  "region": "eu"},
    "OBX (Norvegia)":                {"url": _wiki("OBX_Index"),                   "suffix": ".OL", "min": 20,  "region": "eu"},
    # Wikipedia non ha una tabella dei componenti: principali titoli di Varsavia, elenco curato
    "Varsavia, principali titoli (Polonia)": {"region": "eu", "as_of": "elenco curato", "tickers": [
        "PKO.WA", "PKN.WA", "PEO.WA", "PZU.WA", "KGH.WA", "LPP.WA", "ALE.WA", "CDR.WA", "DNP.WA",
        "MBK.WA", "SPL.WA", "ALR.WA", "BDX.WA", "KRU.WA", "PGE.WA", "OPL.WA", "KTY.WA", "PCO.WA",
        "CCC.WA", "ZAB.WA", "JSW.WA"],
        "sectors": {
            "PKO.WA": "Banks", "PKN.WA": "Oil & Gas", "PEO.WA": "Banks", "PZU.WA": "Insurance",
            "KGH.WA": "Mining", "LPP.WA": "Apparel Retail", "ALE.WA": "Internet Retail",
            "CDR.WA": "Interactive Entertainment", "DNP.WA": "Food Retail", "MBK.WA": "Banks",
            "SPL.WA": "Banks", "ALR.WA": "Banks", "BDX.WA": "Construction", "KRU.WA": "Financial Services",
            "PGE.WA": "Electric Utilities", "OPL.WA": "Telecommunications", "KTY.WA": "Metals",
            "PCO.WA": "Discount Retail", "CCC.WA": "Footwear Retail", "ZAB.WA": "Food Retail",
            "JSW.WA": "Coal Mining"}},
}

# Per ogni borsa, gli indici che ne coprono i titoli principali
EXCHANGES = {
    "Milano":              ["FTSE MIB (Italia)"],
    "Francoforte (Xetra)": ["DAX (Germania)", "MDAX (Germania)", "SDAX (Germania)"],
    "Parigi":              ["CAC 40 (Francia)"],
    "Londra":              ["FTSE 100 (Regno Unito)", "FTSE 250 (Regno Unito)"],
    "Amsterdam":           ["AEX (Paesi Bassi)", "AMX (Paesi Bassi)"],
    "Madrid":              ["IBEX 35 (Spagna)"],
    "Zurigo":              ["SMI (Svizzera)"],
    "Bruxelles":           ["BEL 20 (Belgio)"],
    "Lisbona":             ["PSI (Portogallo)"],
    "Vienna":              ["ATX (Austria)"],
    "Dublino":             ["ISEQ 20 (Irlanda)"],
    "Stoccolma":           ["OMX Stockholm 30 (Svezia)"],
    "Copenaghen":          ["OMX Copenhagen 25 (Danimarca)"],
    "Helsinki":            ["OMX Helsinki 25 (Finlandia)"],
    "Oslo":                ["OBX (Norvegia)"],
    "Varsavia":            ["Varsavia, principali titoli (Polonia)"],
}
EUROPE_EXCHANGES = list(EXCHANGES)
US_UNIVERSES = [k for k, v in UNIVERSES.items() if v["region"] == "us"]

TICKER_COLUMNS = ["Ticker", "Symbol", "Ticker symbol", "EPIC", "TIDM", "MNEM code", "Mnemonic",
                  "Code", "Stock symbol", "Trading symbol"]
TICKER_WORDS = ("ticker", "symbol", "mnem", "epic", "tidm")   # per nomi di colonna non previsti
EXCHANGE_CODES = {"MI", "DE", "F", "PA", "L", "AS", "MC", "BR", "SW", "LS", "VI",
                  "HE", "IR", "ST", "CO", "OL", "WA"}
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9&\-]{0,11}(\.[A-Z]{1,3})?$")


def clean_symbol(raw, suffix: str):
    """Trasforma il ticker di Wikipedia nel formato di Yahoo Finance; None se non valido."""
    s = re.sub(r"\[.*?\]", "", str(raw)).strip()           # note a piè di pagina
    if not s or s.lower() in ("nan", "-", "—"):
        return None
    if ":" in s:                                            # "BIT:ENI", "BME: SAN"
        s = s.split(":")[-1].strip()
    tokens = s.upper().split()
    if not tokens:
        return None
    if len(tokens) >= 2 and re.fullmatch(r"[A-Z]{1,2}", tokens[1]):
        s = f"{tokens[0]}-{tokens[1]}"                      # "VOLV B" → "VOLV-B"
    else:
        s = tokens[0]
    s = s.rstrip(".")                                       # "RR." → "RR"
    if not s:
        return None
    if not suffix:
        s = s.replace(".", "-")                             # BRK.B → BRK-B
    elif "." in s and s.rsplit(".", 1)[1] in EXCHANGE_CODES:
        pass                                                # già nel formato Yahoo
    else:
        s = s.replace(".", "-") + suffix                    # BT.A → BT-A.L
    return s if TICKER_RE.match(s) and re.search(r"[A-Z]", s) else None


def _clean_column(series, suffix):
    symbols = [clean_symbol(v, suffix) for v in series.tolist()]
    return [s for s in dict.fromkeys(symbols) if s]


def _sector_column(labels: dict):
    """Colonna del settore nella stessa tabella dei ticker (settore prima di industria)."""
    lowered = {l.lower(): l for l in labels}
    for word in ("sector", "industry"):
        for low, original in lowered.items():
            if word in low and "sub" not in low:
                return original
    return None


def _extract(table, ticker_col, suffix, sector_col=None):
    symbols, sectors = [], {}
    for _, row in table.iterrows():
        symbol = clean_symbol(row[ticker_col], suffix)
        if not symbol or symbol in sectors or symbol in symbols:
            continue
        symbols.append(symbol)
        if sector_col is not None:
            raw = str(row[sector_col]).strip()
            if raw and raw.lower() != "nan":
                sectors[symbol] = re.sub(r"\[.*?\]", "", raw).strip()
    return symbols, sectors


def _read_tables(html: str):
    """Legge le tabelle una per una: una tabella malformata non blocca le altre."""
    try:
        import lxml.html
        fragments = [lxml.html.tostring(t, encoding="unicode")
                     for t in lxml.html.fromstring(html).xpath("//table")]
    except Exception:
        fragments = [html]
    tables = []
    for fragment in fragments:
        try:
            tables += pd.read_html(io.StringIO(fragment))
        except Exception:
            continue
    return tables


def parse_constituents_full(html: str, suffix: str, min_size: int = 10, columns=None):
    """Cerca la tabella dei componenti: restituisce (ticker, {ticker: settore})."""
    tables = [t for t in _read_tables(html) if len(t) >= min_size]
    names = columns or TICKER_COLUMNS
    # 1) colonne con un nome da ticker
    for table in tables:
        labels = {}
        for col in table.columns:
            label = col[-1] if isinstance(col, tuple) else col
            labels.setdefault(str(label).strip(), col)
        candidates = [n for n in names if n in labels]
        candidates += [l for l in labels if l not in candidates and "isin" not in l.lower()
                       and any(w in l.lower() for w in TICKER_WORDS)]
        sector_label = _sector_column(labels)
        for name in candidates:
            symbols, sectors = _extract(table, labels[name], suffix,
                                        labels[sector_label] if sector_label else None)
            if len(symbols) >= min_size:
                return symbols, sectors
    # 2) riconoscimento automatico: colonna di valori brevi in maiuscolo
    isin = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
    for table in tables:
        labels = {str(c[-1] if isinstance(c, tuple) else c).strip(): c for c in table.columns}
        sector_label = _sector_column(labels)
        for col in table.columns:
            label = str(col[-1] if isinstance(col, tuple) else col).lower()
            raw = [str(v).strip() for v in table[col].dropna().tolist()]
            if not raw or "isin" in label or sum(bool(isin.match(v)) for v in raw) > len(raw) / 2:
                continue
            uppercase = sum(v == v.upper() and re.search(r"[A-Z]", v) is not None for v in raw)
            symbols, sectors = _extract(table, col, suffix,
                                        labels[sector_label] if sector_label else None)
            if uppercase >= 0.8 * len(raw) and len(symbols) >= max(min_size, 0.8 * len(raw)):
                return symbols, sectors
    return [], {}


def parse_constituents(html: str, suffix: str, min_size: int = 10, columns=None):
    return parse_constituents_full(html, suffix, min_size, columns)[0]


def fetch_universe_full(name: str):
    """(ticker, {ticker: settore}) di un indice."""
    cfg = UNIVERSES[name]
    if "tickers" in cfg:
        return list(cfg["tickers"]), dict(cfg.get("sectors", {}))
    response = requests.get(cfg["url"], headers=HEADERS, timeout=20)
    response.raise_for_status()
    return parse_constituents_full(response.text, cfg["suffix"], cfg["min"])


def indices_for_ticker(ticker: str):
    """Indici in cui cercare un titolo, in base al suffisso di borsa."""
    suffix = "" if "." not in ticker else "." + ticker.rsplit(".", 1)[1].upper()
    found = []
    for name, cfg in UNIVERSES.items():
        index_suffix = cfg.get("suffix")
        if index_suffix is None and cfg.get("tickers"):
            index_suffix = "." + cfg["tickers"][0].rsplit(".", 1)[1]
        if index_suffix == suffix:
            found.append(name)
    return found


def fetch_universe(name: str):
    return fetch_universe_full(name)[0]


# ══════════════════════════════════════════════════════════════════════════════
# S&P 500 MESE PER MESE — per non far "conoscere il futuro" al backtest
# ══════════════════════════════════════════════════════════════════════════════
def _table_grid(table):
    """Righe di una tabella HTML con le celle unite (rowspan/colspan) già espanse: [(testi, solo_intestazioni)]."""
    grid, pending = [], {}          # pending: colonna -> (righe rimanenti, testo, è_th)
    for tr in table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr"):
        cells = tr.xpath("./th|./td")
        row, kinds, col, k = [], [], 0, 0
        while k < len(cells) or col in pending:
            if col in pending:
                left, text, is_th = pending[col]
                row.append(text); kinds.append(is_th)
                if left <= 1:
                    del pending[col]
                else:
                    pending[col] = (left - 1, text, is_th)
                col += 1
                continue
            cell = cells[k]; k += 1
            for sup in cell.xpath(".//sup"):
                sup.drop_tree()
            text = " ".join(cell.text_content().split())
            is_th = cell.tag == "th"
            try:
                span = max(1, int(cell.get("colspan", 1)))
                rows = max(1, int(cell.get("rowspan", 1)))
            except ValueError:
                span, rows = 1, 1
            for _ in range(span):
                row.append(text); kinds.append(is_th)
                if rows > 1:
                    pending[col] = (rows - 1, text, is_th)
                col += 1
        if row:
            grid.append((row, all(kinds)))
    return grid


def parse_sp500_changes(html: str) -> pd.DataFrame:
    """
    Tabella delle entrate e uscite dall'S&P 500: colonne date, added, removed (ticker formato Yahoo).
    Letta cella per cella dall'HTML (le celle unite sono gestite qui), e riconosciuta dal contenuto:
    intestazioni che contengono «Added» e «Removed».
    """
    import lxml.html
    tables = lxml.html.fromstring(html).xpath("//table")
    seen = []
    for table in tables:
        grid = _table_grid(table)
        header = [r for r, only_th in grid[:3] if only_th]
        if not header:
            continue
        width = max(len(r) for r in header)
        labels = [" ".join(dict.fromkeys(r[i] for r in header if i < len(r))).lower() for i in range(width)]
        if not any("removed" in l for l in labels):
            continue
        seen.append(labels[:8])
        added = [i for i, l in enumerate(labels) if "added" in l]
        removed = [i for i, l in enumerate(labels) if "removed" in l]
        dates = [i for i, l in enumerate(labels) if "date" in l and "added" not in l and "removed" not in l]
        if not added or not removed:
            continue
        pick = lambda group: ([i for i in group if "ticker" in labels[i] or "symbol" in labels[i]] or group)[0]
        a_i, r_i, d_i = pick(added), pick(removed), (dates[0] if dates else 0)
        records = []
        for row, only_th in grid:
            if only_th or len(row) <= max(a_i, r_i, d_i):
                continue
            records.append({"date": row[d_i], "added": clean_symbol(row[a_i], ""),
                            "removed": clean_symbol(row[r_i], "")})
        out = pd.DataFrame(records, columns=["date", "added", "removed"])
        raw_dates = out["date"].head(3).tolist()
        out["date"] = pd.to_datetime(out["date"], format="mixed", errors="coerce")
        out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        if len(out) >= 20:
            return out
        seen[-1] = labels[:8] + [f"date lette: {len(out)}", f"esempi: {raw_dates}"]
    if seen:
        raise ValueError(f"tabella delle modifiche non interpretata; intestazioni: {seen[0]}")
    heads = [[" ".join(c.text_content().split())[:20] for c in t.xpath(".//tr[1]/th")][:5] for t in tables[:6]]
    raise ValueError(f"nessuna tabella con colonne Added/Removed; {len(tables)} tabelle, prime intestazioni: {heads}")


def fetch_sp500_changes() -> pd.DataFrame:
    response = requests.get(UNIVERSES["S&P 500 (USA)"]["url"], headers=HEADERS, timeout=20)
    response.raise_for_status()
    return parse_sp500_changes(response.text)


def sp500_members_at(current, changes: pd.DataFrame, date) -> set:
    """Composizione dell'indice in una data passata: si annullano a ritroso le modifiche successive."""
    members = set(current)
    later = changes[changes["date"] > pd.Timestamp(date)]
    for row in later.iloc[::-1].itertuples():
        if isinstance(row.added, str) and row.added:
            members.discard(row.added)
        if isinstance(row.removed, str) and row.removed:
            members.add(row.removed)
    return members


def parse_sp500_date_added(html: str) -> dict:
    """{ticker: data di ingresso nell'S&P 500} dalla tabella dei titoli attuali (colonna «Date added»)."""
    for table in _read_tables(html):
        names = [" ".join(str(x) for x in c).strip() if isinstance(c, tuple) else str(c) for c in table.columns]
        low = [n.lower() for n in names]
        sym = next((i for i, n in enumerate(low) if "symbol" in n or "ticker" in n), None)
        added = next((i for i, n in enumerate(low) if "date added" in n or n == "added"), None)
        if sym is None or added is None:
            continue
        raw = table.iloc[:, added].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2}, \d{4})")[0]
        dates = pd.to_datetime(raw, format="mixed", errors="coerce")
        out = {}
        for t, d in zip(table.iloc[:, sym], dates):
            t = clean_symbol(t, "")
            if t and pd.notna(d):
                out[t] = d
        if len(out) >= 400:
            return out
    raise ValueError("colonna «Date added» non trovata")


def fetch_sp500_date_added() -> dict:
    response = requests.get(UNIVERSES["S&P 500 (USA)"]["url"], headers=HEADERS, timeout=20)
    response.raise_for_status()
    return parse_sp500_date_added(response.text)
