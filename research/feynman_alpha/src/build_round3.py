"""Round-3 data: tradable ETFs, leveraged ETFs (index, sector, single-stock), liquid single stocks, crypto,
volatility ETPs, cross-asset ETFs, futures; daily (max history), hourly (last 730 days), 5-minute (last 60 days).

    python3 src/build_round3.py

Writes data/clean/:
  y3_daily_{open,high,low,close,adjclose,volume}.parquet   date x ticker (OHLC split-adjusted, raw dividends)
  y3_daily_ret.parquet      close-to-close total return (from adjusted close)
  y3_daily_ret_on.parquet   overnight return  adj_open_t / adjclose_{t-1} - 1, adj_open = open * adjclose/close
  y3_daily_ret_id.parquet   intraday return   close_t / open_t - 1
                            (ret and ret_on are differenced on each ticker's own trading days; see own_calendar_returns)
  y3_hourly_{open,high,low,close,volume}.parquet   (tz America/New_York; bar start times; regular hours for equities,
                                                    24h for crypto and futures)
  y3_5m_{open,high,low,close,volume}.parquet
  y3_meta.csv               ticker, category, leverage, underlying, notes, first_date, last_date, n_days

The shared index of every file is the union of all calendars (crypto has weekend rows; equity hourly bars
start at :30, crypto and futures bars on the hour). Before differencing any price column yourself, drop
that column's NaN rows first, e.g. close["SPY"].dropna().pct_change().

Open prices are not always real opening trades. For indexes (^GSPC, ^DJI until 2013, ^VIX until 2009,
^RUT/^SOX until 2006), futures before ~2012, single stocks before the late 1990s and thinly traded leveraged
ETFs in their first years (e.g. DPST/NAIL 2016, UTSL 2017, WANT 2018), many daily opens equal the close or the
previous close. Overnight / intraday splits (ret_on, ret_id) are only meaningful where opens are real; for
crypto, open = previous close by construction (24h market).

    python3 src/build_round3.py --returns-only   # rebuild the daily return files from the saved prices
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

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
    "ERX": ("letf_sector", 2, "XLE", "3x until 2020-04, then 2x"), "ERY": ("letf_sector", -2, "XLE", "-3x until 2020-04"),
    "GUSH": ("letf_sector", 2, "XOP", "3x until 2020-04"), "DRIP": ("letf_sector", -2, "XOP", "-3x until 2020-04"),
    "LABU": ("letf_sector", 3, "XBI", ""), "LABD": ("letf_sector", -3, "XBI", ""), "CURE": ("letf_sector", 3, "XLV", ""),
    "DRN": ("letf_sector", 3, "XLRE", "tracked MSCI US REIT before 2016"), "DRV": ("letf_sector", -3, "XLRE", ""),
    "NAIL": ("letf_sector", 3, "ITB", ""), "DFEN": ("letf_sector", 3, "ITA", ""), "DPST": ("letf_sector", 3, "KRE", ""),
    "RETL": ("letf_sector", 3, "XRT", ""), "UTSL": ("letf_sector", 3, "XLU", ""), "WANT": ("letf_sector", 3, "XLY", ""),
    "NUGT": ("letf_sector", 2, "GDX", "3x until 2020-04"), "DUST": ("letf_sector", -2, "GDX", "-3x until 2020-04"),
    "JNUG": ("letf_sector", 2, "GDXJ", "3x until 2020-04"), "JDST": ("letf_sector", -2, "GDXJ", ""),
    "YINN": ("letf_sector", 3, "FXI", ""), "YANG": ("letf_sector", -3, "FXI", ""),
    "TMF": ("letf_rates", 3, "TLT", ""), "TMV": ("letf_rates", -3, "TLT", ""), "UBT": ("letf_rates", 2, "TLT", ""),
    "TBT": ("letf_rates", -2, "TLT", ""),
    "UGL": ("letf_commod", 2, "GLD", ""), "GLL": ("letf_commod", -2, "GLD", ""), "AGQ": ("letf_commod", 2, "SLV", ""),
    "ZSL": ("letf_commod", -2, "SLV", ""), "UCO": ("letf_commod", 2, "USO", "futures based"), "SCO": ("letf_commod", -2, "USO", ""),
    "BOIL": ("letf_commod", 2, "UNG", "futures based"), "KOLD": ("letf_commod", -2, "UNG", ""),
    # volatility ETPs (leverage relative to short-term VIX futures; VIXY ~ 1x)
    "VXX": ("vol_etp", 1, "VIXY", "ETN; series relaunched 2019"), "VIXY": ("vol_etp", 1, "VIXY", ""),
    "VIXM": ("vol_etp", 1, "VIXM", "mid-term VIX futures"),
    "UVXY": ("vol_etp", 1.5, "VIXY", "2x until 2018-02-27, then 1.5x"), "SVXY": ("vol_etp", -0.5, "VIXY", "-1x until 2018-02-27, then -0.5x"),
    "UVIX": ("vol_etp", 2, "VIXY", ""), "SVIX": ("vol_etp", -1, "VIXY", ""),
    # single-stock leveraged ETFs
    "TSLL": ("letf_stock", 2, "TSLA", "Direxion"), "TSLQ": ("letf_stock", -1, "TSLA", "AXS/Tradr"), "TSLT": ("letf_stock", 2, "TSLA", "T-Rex"),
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


def category(t):
    if t in LEV:
        return LEV[t]
    if t in STOCKS:
        return ("stock", 1, t, "")
    if t in CRYPTO:
        return ("crypto", 1, t, "trades 24/7; daily bar = UTC day")
    if t in INDEX:
        return ("index_or_future", 1, t, "not directly tradable" if t.startswith("^") else "futures continuous contract")
    return ("etf", 1, t, "")


def dl(tickers, **kw):
    for attempt in range(4):
        try:
            return yf.download(tickers, progress=False, threads=True, group_by="column", **kw)
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("download failed")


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


def main():
    import sys
    if "--returns-only" in sys.argv:  # recompute the return files from the saved price files, no download
        rd = lambda f: pd.read_parquet(CLEAN / f"y3_daily_{f}.parquet")  # noqa: E731
        write_daily_returns(rd("close"), rd("adjclose"), rd("open"))
        return
    daily_list = sorted(set(LEV) | set(STOCKS) | set(ETFS) | set(CRYPTO) | set(INDEX))
    print("daily tickers:", len(daily_list))
    d = dl(daily_list, period="max", interval="1d", auto_adjust=False, actions=False)
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    F = save_fields(d, "y3_daily", ["Open", "High", "Low", "Close", "Adj Close", "Volume"])
    close, adj, opn = F["Close"], F["Adj Close"], F["Open"]
    adj = adj.where(adj > 0)
    write_daily_returns(close, adj, opn)
    rows = []
    for t in daily_list:
        cat, lev, und, note = category(t)
        s = adj[t].dropna() if t in adj.columns else pd.Series(dtype=float)
        rows.append({"ticker": t, "category": cat, "leverage": lev, "underlying": und, "notes": note,
                     "first_date": s.index.min().date() if len(s) else None,
                     "last_date": s.index.max().date() if len(s) else None, "n_days": len(s)})
    meta = pd.DataFrame(rows).set_index("ticker")
    meta.to_csv(CLEAN / "y3_meta.csv")
    print(meta.groupby("category").n_days.agg(["count", lambda s: (s > 0).sum()]))
    missing = meta.index[meta.n_days == 0].tolist()
    print("missing:", missing)

    h = dl(HOURLY, period="730d", interval="1h", auto_adjust=True, prepost=False)
    h.index = pd.DatetimeIndex(h.index).tz_convert("America/New_York")
    save_fields(h, "y3_hourly", ["Open", "High", "Low", "Close", "Volume"])
    print("hourly", h.shape, h.index.min(), h.index.max())

    m = dl(FIVEMIN, period="60d", interval="5m", auto_adjust=True, prepost=False)
    m.index = pd.DatetimeIndex(m.index).tz_convert("America/New_York")
    save_fields(m, "y3_5m", ["Open", "High", "Low", "Close", "Volume"])
    print("5m", m.shape, m.index.min(), m.index.max())


if __name__ == "__main__":
    main()
