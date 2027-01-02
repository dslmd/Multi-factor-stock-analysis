"""Round-3 data: tradable ETFs, leveraged ETFs (index, sector, single-stock), liquid single stocks, crypto,
volatility ETPs, cross-asset ETFs, futures; daily (max history), hourly (last 730 days), 5-minute (last 60 days).

The price panels were downloaded in round 3 with the unofficial Yahoo Finance client. Section 2(d) of the Yahoo
Terms of Service forbids automated collection, so the download is disabled (src/data_terms.py, DATA_LICENSES.md):
    python3 src/build_round3.py                  refuses
The y3_*.parquet price files already on disk stay frozen; results built on them are provisional. The two options
at the end of this docstring only read the saved price files and still work.

Wrote data/clean/:
  y3_daily_{open,high,low,close,adjclose,volume}.parquet   date x ticker (OHLC split-adjusted, raw dividends)
  y3_daily_ret.parquet      close-to-close total return (from adjusted close)
  y3_daily_ret_on.parquet   overnight return  adj_open_t / adjclose_{t-1} - 1, adj_open = open * adjclose/close
  y3_daily_ret_id.parquet   intraday return   close_t / open_t - 1
                            (ret and ret_on are differenced on each ticker's own trading days; see own_calendar_returns)
  y3_hourly_{open,high,low,close,volume}.parquet   (tz America/New_York; bar start times; regular hours for equities,
                                                    24h for crypto and futures)
  y3_5m_{open,high,low,close,volume}.parquet
  y3_meta.csv               ticker, category, leverage (CURRENT), underlying proxy, notes, first_date, last_date, n_days
  y3_leverage_history.csv   ticker, start, end, leverage, underlying: one row per leverage regime (see LEV_CHANGES;
                            several single-stock LETFs were 1.5x before 2024, the 2020 energy/miners funds 3x)

The shared index of every file is the union of all calendars (crypto has weekend rows; equity hourly bars
start at :30, crypto and futures bars on the hour). Before differencing any price column yourself, drop
that column's NaN rows first, e.g. close["SPY"].dropna().pct_change().

Open prices are not always real opening trades. For indexes (^GSPC, ^DJI until 2013, ^VIX until 2009,
^RUT/^SOX until 2006), futures before ~2012, single stocks before the late 1990s and thinly traded leveraged
ETFs in their first years (e.g. DPST/NAIL 2016, UTSL 2017, WANT 2018), many daily opens equal the close or the
previous close. Overnight / intraday splits (ret_on, ret_id) are only meaningful where opens are real; for
crypto, open = previous close by construction (24h market).

Found by the round-3 audits (results/OPENA_audit.json, SCANA_audit.json, N9A_audit.json):
  * Stale opens (open == previous close) are common in early ETF and stock data: SPY 14% of 1993 days and 4%
    in 1994-99, SPDRs 2-8% in 1999-2006, NYSE-listed stocks 8-23% in 2000-07, and a SPY cluster in 2016-17
    (4.6% of days). ^NDX has open == previous close on about a quarter of all days.
  * Filled opens (open == same-day close) occur on some big days, e.g. 2008-12-16 (FOMC rate cut) for SPY, DIA,
    TLT and all nine SPDRs; the "overnight" return then holds the whole day. On 27% of post-2008 days at least
    one SPDR open equals the previous or same-day close.
  * Yahoo clamps daily high/low to include the open, so "open outside [low, high]" filters catch almost nothing.
  * Daily data cannot separate open-print noise from a genuine same-day night-to-day reversal:
    var(oo) - var(cc) = 2[cov(id_{t-1}, on_t) - cov(on_t, id_t)].
  * Hourly volume is in raw shares while hourly prices are split-adjusted (matters for reverse-split LETFs).
    Hourly BTC-USD starts only on 2024-12-31.

    python3 src/build_round3.py --returns-only   # rebuild the daily return files from the saved prices
    python3 src/build_round3.py --meta-only      # rebuild y3_meta.csv and y3_leverage_history.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
sys.path.insert(0, str(ROOT / "src"))
from data_terms import yahoo_blocked  # noqa: E402

# ticker: (category, leverage, underlying proxy, notes)
LEV = {
    # Nasdaq-100
    "TQQQ": ("letf_index", 3, "QQQ", ""), "SQQQ": ("letf_index", -3, "QQQ", ""), "QLD": ("letf_index", 2, "QQQ", ""),
    "QID": ("letf_index", -2, "QQQ", ""), "PSQ": ("letf_index", -1, "QQQ", ""),
    # S&P 500
    "UPRO": ("letf_index", 3, "SPY", ""), "SPXU": ("letf_index", -3, "SPY", ""), "SSO": ("letf_index", 2, "SPY", ""),
    "SDS": ("letf_index", -2, "SPY", ""), "SPXL": ("letf_index", 3, "SPY", ""), "SPXS": ("letf_index", -3, "SPY", ""),
    "SH": ("letf_index", -1, "SPY", ""),
    # Dow, Russell, mid cap
    "UDOW": ("letf_index", 3, "DIA", ""), "SDOW": ("letf_index", -3, "DIA", ""), "DDM": ("letf_index", 2, "DIA", ""),
    "DXD": ("letf_index", -2, "DIA", ""), "TNA": ("letf_index", 3, "IWM", ""), "TZA": ("letf_index", -3, "IWM", ""),
    "UWM": ("letf_index", 2, "IWM", ""), "TWM": ("letf_index", -2, "IWM", ""), "RWM": ("letf_index", -1, "IWM", ""),
    "MIDU": ("letf_index", 3, "MDY", ""), "MVV": ("letf_index", 2, "MDY", ""),
    # sectors / industries
    "SOXL": ("letf_sector", 3, "SOXX", "index changed from PHLX SOX to ICE semis 2021"), "SOXS": ("letf_sector", -3, "SOXX", ""),
    "USD": ("letf_sector", 2, "SOXX", "ProShares Ultra Semiconductors (DJ US Semis)"), "SSG": ("letf_sector", -2, "SOXX", ""),
    "TECL": ("letf_sector", 3, "XLK", ""), "TECS": ("letf_sector", -3, "XLK", ""), "ROM": ("letf_sector", 2, "XLK", "DJ US Tech"),
    "FAS": ("letf_sector", 3, "XLF", ""), "FAZ": ("letf_sector", -3, "XLF", ""), "UYG": ("letf_sector", 2, "XLF", ""),
    "SKF": ("letf_sector", -2, "XLF", ""),
    "ERX": ("letf_sector", 2, "XLE", ""), "ERY": ("letf_sector", -2, "XLE", ""),
    "GUSH": ("letf_sector", 2, "XOP", ""), "DRIP": ("letf_sector", -2, "XOP", ""),
    "LABU": ("letf_sector", 3, "XBI", ""), "LABD": ("letf_sector", -3, "XBI", ""), "CURE": ("letf_sector", 3, "XLV", ""),
    "DRN": ("letf_sector", 3, "XLRE", "tracked MSCI US REIT before 2016"), "DRV": ("letf_sector", -3, "XLRE", ""),
    "NAIL": ("letf_sector", 3, "ITB", ""), "DFEN": ("letf_sector", 3, "ITA", ""), "DPST": ("letf_sector", 3, "KRE", ""),
    "RETL": ("letf_sector", 3, "XRT", ""), "UTSL": ("letf_sector", 3, "XLU", ""), "WANT": ("letf_sector", 3, "XLY", ""),
    "NUGT": ("letf_sector", 2, "GDX", ""), "DUST": ("letf_sector", -2, "GDX", ""),
    "JNUG": ("letf_sector", 2, "GDXJ", ""), "JDST": ("letf_sector", -2, "GDXJ", ""),
    "YINN": ("letf_sector", 3, "FXI", ""), "YANG": ("letf_sector", -3, "FXI", ""),
    "TMF": ("letf_rates", 3, "TLT", ""), "TMV": ("letf_rates", -3, "TLT", ""), "UBT": ("letf_rates", 2, "TLT", ""),
    "TBT": ("letf_rates", -2, "TLT", ""),
    "UGL": ("letf_commod", 2, "GLD", ""), "GLL": ("letf_commod", -2, "GLD", ""), "AGQ": ("letf_commod", 2, "SLV", ""),
    "ZSL": ("letf_commod", -2, "SLV", ""), "UCO": ("letf_commod", 2, "USO", "futures based"), "SCO": ("letf_commod", -2, "USO", ""),
    "BOIL": ("letf_commod", 2, "UNG", "futures based"), "KOLD": ("letf_commod", -2, "UNG", ""),
    # volatility ETPs (leverage relative to short-term VIX futures; VIXY ~ 1x)
    "VXX": ("vol_etp", 1, "VIXY", "ETN; series relaunched 2019"), "VIXY": ("vol_etp", 1, "VIXY", ""),
    "VIXM": ("vol_etp", 1, "VIXM", "mid-term VIX futures"),
    "UVXY": ("vol_etp", 1.5, "VIXY", ""), "SVXY": ("vol_etp", -0.5, "VIXY", ""),
    "UVIX": ("vol_etp", 2, "VIXY", ""), "SVIX": ("vol_etp", -1, "VIXY", ""),
    # single-stock leveraged ETFs
    "TSLL": ("letf_stock", 2, "TSLA", "Direxion"), "TSLQ": ("letf_stock", -2, "TSLA", "AXS/Tradr"), "TSLT": ("letf_stock", 2, "TSLA", "T-Rex"),
    "TSLR": ("letf_stock", 2, "TSLA", "GraniteShares"), "TSLZ": ("letf_stock", -2, "TSLA", "T-Rex"), "TSLS": ("letf_stock", -1, "TSLA", "Direxion"),
    "NVDL": ("letf_stock", 2, "NVDA", "GraniteShares"), "NVDU": ("letf_stock", 2, "NVDA", "Direxion"), "NVDX": ("letf_stock", 2, "NVDA", "T-Rex"),
    "NVDQ": ("letf_stock", -2, "NVDA", "T-Rex"), "NVDD": ("letf_stock", -1, "NVDA", "Direxion"), "NVD": ("letf_stock", -2, "NVDA", "GraniteShares"),
    "AAPU": ("letf_stock", 2, "AAPL", ""), "AAPD": ("letf_stock", -1, "AAPL", ""), "AMZU": ("letf_stock", 2, "AMZN", ""),
    "AMZD": ("letf_stock", -1, "AMZN", ""), "MSFU": ("letf_stock", 2, "MSFT", ""), "MSFD": ("letf_stock", -1, "MSFT", ""),
    "GGLL": ("letf_stock", 2, "GOOGL", ""), "GGLS": ("letf_stock", -1, "GOOGL", ""), "METU": ("letf_stock", 2, "META", ""),
    "METD": ("letf_stock", -1, "META", ""), "CONL": ("letf_stock", 2, "COIN", ""), "MSTU": ("letf_stock", 2, "MSTR", ""),
    "MSTX": ("letf_stock", 2, "MSTR", ""), "MSTZ": ("letf_stock", -2, "MSTR", ""), "PLTU": ("letf_stock", 2, "PLTR", ""),
    "AMDL": ("letf_stock", 2, "AMD", ""), "NFXL": ("letf_stock", 2, "NFLX", ""), "AVL": ("letf_stock", 2, "AVGO", ""),
    "3TSL.L": ("letf_stock", 3, "TSLA", "Leverage Shares 3x, London listed"), "3NVD.L": ("letf_stock", 3, "NVDA", "Leverage Shares 3x, London listed"),
}
STOCKS = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO",
          "SMCI", "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY",
          "UNH", "WMT", "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
ETFS = ["SPY", "QQQ", "IWM", "DIA", "MDY", "IJR", "RSP", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU",
        "XLRE", "XLC", "SMH", "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "ITA", "GDX",
        "GDXJ", "TLT", "IEF", "SHY", "TIP", "HYG", "LQD", "JNK", "EMB", "GLD", "SLV", "USO", "UNG", "DBC", "UUP", "FXE",
        "FXY", "FXB", "EEM", "EFA", "FXI", "EWJ", "EWZ", "EWG", "INDA", "KWEB", "VNQ", "ARKK", "MTUM", "QUAL", "USMV",
        "VLUE", "SPLV", "SPHB", "IBIT", "FBTC", "GBTC", "ETHA", "BITO"]
CRYPTO = ["BTC-USD", "ETH-USD", "SOL-USD"]
INDEX = ["^NDX", "^GSPC", "^RUT", "^DJI", "^SOX", "^VIX", "^VXN", "^VIX9D", "^VIX3M", "^VVIX", "^TNX", "^IRX",
         "ES=F", "NQ=F", "RTY=F", "GC=F", "CL=F", "ZN=F", "DX-Y.NYB"]

HOURLY = ["SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "TNA", "TZA", "TECL", "FAS",
          "LABU", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "SMH", "SOXX", "KRE",
          "XBI", "GDX", "TLT", "GLD", "USO", "HYG", "UVXY", "SVXY", "VXX", "TSLA", "NVDA", "AAPL", "MSFT", "AMZN",
          "GOOGL", "META", "AMD", "AVGO", "COIN", "MSTR", "PLTR", "NFLX", "MARA", "TSLL", "TSLQ", "NVDL", "MSTU", "CONL",
          "AAPU", "BTC-USD", "ETH-USD", "IBIT", "ES=F", "NQ=F", "^VIX"]
FIVEMIN = ["SPY", "QQQ", "IWM", "TQQQ", "SQQQ", "SOXL", "SOXS", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB",
           "XLU", "XLRE", "XLC", "SMH", "TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AMD", "COIN", "MSTR",
           "TSLL", "NVDL", "MSTU", "BTC-USD", "ES=F", "NQ=F", "UVXY", "TLT"]


# Leverage changes: ticker -> (first trading day at the new leverage, old leverage, new leverage). LEV above holds the
# CURRENT leverage. Dates were located in the data (two-regime least squares of the fund's daily return on the
# underlying's, then the daily ratio around the break); the 2020-03 dates are +-1-2 days because of the March 2020 noise.
LEV_CHANGES = {
    "UVXY": ("2018-02-28", 2.0, 1.5), "SVXY": ("2018-02-28", -1.0, -0.5),
    # Direxion moved these from 3x to 2x after the 2020-03-31 close (release of 2020-03-27; first planned for
    # 2020-05-19). Change-point fits on daily betas put the switch at 03-09..03-18 because crash-day betas were
    # about 2; see EXPOSURE_FLAGS for the days whose realised exposure really differed.
    "GUSH": ("2020-04-01", 3.0, 2.0), "DRIP": ("2020-04-01", -3.0, -2.0),
    "JNUG": ("2020-04-01", 3.0, 2.0), "JDST": ("2020-04-01", -3.0, -2.0),
    "NUGT": [("2011-12-02", 2.0, 3.0), ("2020-04-01", 3.0, 2.0)],
    "DUST": [("2011-12-02", -2.0, -3.0), ("2020-04-01", -3.0, -2.0)],
    "ERX": ("2020-04-01", 3.0, 2.0), "ERY": ("2020-04-01", -3.0, -2.0),
    "NVDL": ("2024-01-22", 1.5, 2.0), "CONL": ("2024-01-22", 1.5, 2.0), "NVD": ("2024-01-22", -1.5, -2.0),
    "TSLR": ("2024-01-22", 1.75, 2.0),
    "TSLL": ("2024-04-02", 1.5, 2.0), "AAPU": ("2024-04-02", 1.5, 2.0), "AMZU": ("2024-04-02", 1.5, 2.0),
    "MSFU": ("2024-04-02", 1.5, 2.0), "GGLL": ("2024-04-02", 1.5, 2.0), "NVDU": ("2024-04-02", 1.5, 2.0),
    "TSLQ": ("2024-07-16", -1.0, -2.0), "MSTX": ("2024-10-30", 1.75, 2.0),
}

# Days on which realised exposure differed from the nominal leverage. GUSH/DRIP: XOP fell 36.9% on 2020-03-09,
# so 3x was impossible, and their exposure stayed erratic to the switch. The others tracked 3x within about 2 pp
# over March 2020, but on 2020-03-31 they were already near 2x at the open (Direxion "Ten Funds Underexposed at
# Market Open": NUGT ~2.1x, JNUG ~2.2x, the rest ~2.3x). Do not trust L(L-1) flows or drag fits on these days.
EXPOSURE_FLAGS = {"GUSH": ("2020-03-09", "2020-03-31"), "DRIP": ("2020-03-09", "2020-03-31")}
EXPOSURE_FLAGS.update({t: ("2020-03-31", "2020-03-31") for t in ["NUGT", "DUST", "JNUG", "JDST", "ERX", "ERY"]})


def lev_changes(t):
    """List of (first day at new leverage, old, new) for ticker t, oldest first."""
    c = LEV_CHANGES.get(t, [])
    return [c] if isinstance(c, tuple) else list(c)


# Funds whose index is not the listed underlying proxy: the beta on the proxy is not the leverage. For flow
# calculations use the fund's own return divided by its leverage as the index return.
PROXY_CAVEATS = {
    "FAS": "index was Russell 1000 Financial Services until 2020 (beta ~2.65 on XLF before)",
    "FAZ": "index was Russell 1000 Financial Services until 2020 (beta ~-2.65 on XLF before)",
    "UYG": "tracks DJ US Financials, not XLF (beta ~1.6-1.8 on XLF)", "SKF": "tracks DJ US Financials (beta ~-1.6 to -1.8 on XLF)",
    "USD": "tracks DJ US Semiconductors (beta ~1.7 on SOXX)", "SSG": "tracks DJ US Semiconductors (beta ~-1.7 on SOXX)",
    "BOIL": "Bloomberg natural gas subindex; UNG rolls differently (beta ~1.8 on UNG)", "KOLD": "Bloomberg natural gas subindex (beta ~-1.8 on UNG)",
    "UCO": "Bloomberg WTI subindex; USO holds a maturity mix since 2020 and futures settle 14:30 ET (beta 0.6-1.8 on USO)",
    "SCO": "Bloomberg WTI subindex; see UCO", "RETL": "different retail index before 2016-11 (beta ~1.6 on XRT before)",
    "YINN": "FTSE China 50, FXI was FTSE China 25 before 2013 (beta ~2.5 on FXI then)", "YANG": "see YINN",
    "CURE": "first two months after the 2011-06 launch have stale prices; beta 2.5-2.6 on XLV in 2011-10..2013-01",
    "DRN": "index differs from XLRE (beta 2.1-3.4 on XLRE in 2015-10..2020-06)", "DRV": "see DRN (beta -2.1 to -3.4)",
    "ROM": "tracks a different technology index (beta 1.6-2.3 on XLK in a few quarters)",
    "TECL": "beta ~3.3 on XLK in 2012-03..06 (different index then)", "TECS": "see TECL",
    "TMF": "beta 3.3-3.4 on TLT in 2009 (longer-duration index)", "TMV": "see TMF",
    "MIDU": "beta 2.6-2.7 on MDY in 2011-03..2012-05 (stale early prices)",
    "DPST": "beta 2.3-2.7 on KRE in 2016 (thin trading)", "NAIL": "beta 2.4-2.7 on ITB in some quarters 2016-2020 (thin trading)",
    "AGQ": "silver futures vs SLV: beta ~2.3 in a few quarters after 2020-04", "ZSL": "see AGQ",
    "VXX": "issuer suspended creations in 2022-03; price traded away from VIXY (beta ~0.6 in 2022-02..07)",
    "DDM": "beta ~1.65 on DIA in 2008-09..12", "DXD": "beta ~-1.7 on DIA in 2008-09..11",
    "SPXL": "beta ~2.7 on SPY in the first months after the 2008-11 launch",
    "TBT": "beta ~-1.5 on TLT in 2020-01..05 (Treasury market dislocation)",
    "ERX": "beta ~2.7 on XLE in the 2020-Q1 crash, before the 2x change", "ERY": "see ERX",
    "3TSL.L": "LSE listing, closes 11:30 ET: not synchronous with TSLA", "3NVD.L": "LSE listing, closes 11:30 ET",
}


def lev_note(t, base):
    parts = [base] if base else []
    for d, a, b in lev_changes(t):
        parts.append(f"{a:g}x until the day before {d}, {b:g}x from {d}")
    if t in EXPOSURE_FLAGS:
        a, b = EXPOSURE_FLAGS[t]
        parts.append(f"realised exposure below nominal on {a}" + (f"..{b}" if b != a else ""))
    if t in PROXY_CAVEATS:
        parts.append(PROXY_CAVEATS[t])
    return "; ".join(parts)


def leverage_history(meta):
    """One row per (ticker, leverage regime) for every leveraged or inverse product."""
    rows = []
    for t, m in meta.iterrows():
        if not (str(m.category).startswith("letf") or m.category == "vol_etp") or not m.first_date:
            continue
        start = m.first_date
        for d, a, b in lev_changes(t):
            prev = (pd.Timestamp(d) - pd.Timedelta(days=1)).date()
            rows.append({"ticker": t, "start": start, "end": prev, "leverage": a, "underlying": m.underlying})
            start = pd.Timestamp(d).date()
        last = lev_changes(t)[-1][2] if lev_changes(t) else m.leverage
        assert last == m.leverage, f"{t}: current leverage {m.leverage} != last change {last}"
        rows.append({"ticker": t, "start": start, "end": m.last_date, "leverage": last, "underlying": m.underlying})
    h = pd.DataFrame(rows)
    # days on which the nominal leverage is not the realised exposure (see EXPOSURE_FLAGS)
    h["unreliable_start"], h["unreliable_end"] = None, None
    for t, (a, b) in EXPOSURE_FLAGS.items():
        k = (h.ticker == t) & (pd.to_datetime(h.start) <= a) & (pd.to_datetime(h.end) >= b)
        h.loc[k, ["unreliable_start", "unreliable_end"]] = [a, b]
    return h


def category(t):
    if t in LEV:
        cat, lev, und, note = LEV[t]
        return (cat, lev, und, lev_note(t, note))
    if t in STOCKS:
        return ("stock", 1, t, "")
    if t in CRYPTO:
        return ("crypto", 1, t, "trades 24/7; daily bar = UTC day")
    if t in INDEX:
        return ("index_or_future", 1, t, "not directly tradable" if t.startswith("^") else "futures continuous contract")
    return ("etf", 1, t, "")


def dl(tickers, **kw):
    """Round 3 downloaded the price panels here from Yahoo Finance. Disabled: Yahoo Terms of Service 2(d)."""
    yahoo_blocked(f"price download of {len(tickers)} tickers {kw} in src/build_round3.py")


def save_fields(df, prefix, fields):
    out = {}
    for f in fields:
        if f in df.columns.get_level_values(0):
            x = df[f].astype("float64")
            x = x.loc[:, x.notna().any()]
            x.columns = [str(c) for c in x.columns]
            out[f] = x
            x.to_parquet(CLEAN / f"{prefix}_{f.lower().replace(' ', '')}.parquet")
    return out


def own_calendar_returns(close, adj, opn):
    """Close-to-close and overnight returns, each ticker differenced on its OWN trading days.

    The shared date index is the union of all calendars: crypto trades on weekends, and some
    indexes and foreign listings trade on US holidays. A plain pct_change / shift(1) on that index
    makes the first US trading day after every weekend or holiday NaN (it divides by the NaN row
    of the day before). So each column is differenced on the dates where its own adjusted close
    is valid and then put back on the shared index.
    """
    ret = pd.DataFrame(np.nan, index=adj.index, columns=adj.columns)
    ret_on = ret.copy()
    for t in adj.columns:
        a = adj[t].where(adj[t] > 0).dropna()  # Yahoo sometimes returns stale zeros
        if len(a) < 2:
            continue
        c = close[t].reindex(a.index)
        o = opn[t].reindex(a.index)
        prev = a.shift(1)
        ret.loc[a.index, t] = (a / prev - 1).to_numpy()
        fac = (a / c).where(c > 0)
        ret_on.loc[a.index, t] = (o * fac / prev - 1).to_numpy()  # adj_open_t / adjclose_{previous own day}
    return ret, ret_on


def write_daily_returns(close, adj, opn):
    ret, ret_on = own_calendar_returns(close, adj, opn)
    ret_id = close / opn - 1
    # mask absurd values (bad ticks); leveraged ETFs can legitimately move 50%+, so only mask > 300% / < -95%
    for name, x in [("ret", ret), ("ret_on", ret_on), ("ret_id", ret_id)]:
        x = x.where((x > -0.95) & (x < 3.0))
        tmp = CLEAN / f".y3_daily_{name}.parquet.tmp"
        x.to_parquet(tmp)
        tmp.replace(CLEAN / f"y3_daily_{name}.parquet")  # atomic, so a reader never sees a half-written file


def write_meta(adj, daily_list):
    rows = []
    for t in daily_list:
        cat, lev, und, note = category(t)
        x = adj[t].where(adj[t] > 0).dropna() if t in adj.columns else pd.Series(dtype=float)
        rows.append({"ticker": t, "category": cat, "leverage": lev, "underlying": und, "notes": note,
                     "first_date": x.index.min().date() if len(x) else None,
                     "last_date": x.index.max().date() if len(x) else None, "n_days": len(x)})
    meta = pd.DataFrame(rows).set_index("ticker")
    for name, df, idx in [("y3_meta.csv", meta, True), ("y3_leverage_history.csv", leverage_history(meta), False)]:
        tmp = CLEAN / f".{name}.tmp"
        df.to_csv(tmp, index=idx)
        tmp.replace(CLEAN / name)
    print(meta.groupby("category").n_days.agg(["count", lambda v: (v > 0).sum()]))
    print("missing:", meta.index[meta.n_days == 0].tolist())


def main():
    daily_list = sorted(set(LEV) | set(STOCKS) | set(ETFS) | set(CRYPTO) | set(INDEX))
    rd = lambda f: pd.read_parquet(CLEAN / f"y3_daily_{f}.parquet")  # noqa: E731
    if "--returns-only" in sys.argv:  # recompute the return files from the saved price files, no download
        write_daily_returns(rd("close"), rd("adjclose"), rd("open"))
        return
    if "--meta-only" in sys.argv:  # rewrite y3_meta.csv and y3_leverage_history.csv from the saved prices
        write_meta(rd("adjclose"), daily_list)
        return
    # Round 3 built the price files with three downloads, now disabled (provenance of the frozen files):
    #   daily   all of daily_list, period "max",  interval 1d, unadjusted OHLC + Adj Close -> y3_daily_*,
    #           then write_daily_returns() and write_meta()
    #   hourly  HOURLY,  period "730d", interval 1h, split-adjusted, regular hours, tz America/New_York -> y3_hourly_*
    #   5-min   FIVEMIN, period "60d",  interval 5m, split-adjusted, regular hours, tz America/New_York -> y3_5m_*
    #   (save_fields() wrote one parquet per field)
    yahoo_blocked("round-3 daily / hourly / 5-minute price downloads in src/build_round3.py; the frozen "
                  "data/clean/y3_*.parquet files are unchanged; --returns-only and --meta-only still work")


if __name__ == "__main__":
    main()
