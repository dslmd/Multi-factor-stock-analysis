"""Provenance and quality report for the D2 data -> data/private_results/D2_data.json (full) and results/D2_data.json
(public copy).

    python3 src/report_d2_data.py [--private-dir DIR] [--public-dir DIR]

D2 = dealer-positioning proxies and Cboe data, built by
    src/fetch_squeezemetrics.py  -> data/clean/gex_dix_d.parquet
    src/fetch_cboe_indices.py    -> data/clean/cboe_indices_d.parquet (+ cboe_indices_ohlc_d.parquet, _meta.csv, _flags.csv)
    src/fetch_cboe_putcall.py    -> data/clean/cboe_putcall_d.parquet
This script only reads those outputs (and the raw state/manifest files), recomputes coverage, missing-data statistics
and cross-checks, and writes the JSON. No network access. It reads no Yahoo Finance file (data-terms audit
2027-01-02, see DATA_LICENSES.md): the checks of the DIX price column against Yahoo ^GSPC and of the Cboe closes
against Yahoo VIX closes were dropped; Cboe's own VIX history is the reference. The text states no result derived
from Yahoo data either: the findings of the Yahoo checks of 2027-01-01 were taken out of it on 2027-01-02.

Reports: the full report goes to data/private_results/D2_data.json (--private-dir; git-ignored). results/D2_data.json
(--public-dir) is the copy made by public_report(): single GEX / DIX / index values are dropped (spike days keep
their dates only, no daily minimum or maximum), counts, date ranges, summary statistics, check results and the
yearly GEX / DIX medians are kept. Both copies carry the attribution texts of DATA_LICENSES.md (key attribution).
For a test run, point both options at a scratch folder.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from fetch_cboe_indices import SYMBOLS, nyse_sessions  # noqa: E402
from data_terms import private_path, rel  # noqa: E402

ROOT = SRC.parent
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
ET = ZoneInfo("America/New_York")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o.date()) if isinstance(o, pd.Timestamp) and o == o.normalize() else str(o)
    return o


def coverage(s: pd.Series) -> dict:
    x = s.dropna()
    if x.empty:
        return {"n_obs": 0}
    cal = nyse_sessions(x.index.min(), x.index.max())
    present = cal.isin(x.index)
    miss = int((~present).sum())
    # longest run of consecutive missing sessions
    run = longest = 0
    for p in present:
        run = 0 if p else run + 1
        longest = max(longest, run)
    off_cal = int((~x.index.isin(cal)).sum())
    return {"first": x.index.min(), "last": x.index.max(), "n_obs": int(len(x)), "expected_sessions": int(len(cal)),
            "missing_sessions": miss, "missing_pct": round(100 * miss / max(len(cal), 1), 3),
            "longest_gap_sessions": int(longest), "rows_not_nyse_sessions": off_cal}


# ============================================================================ sources and terms
# Attribution texts of DATA_LICENSES.md (sections Cboe and SqueezeMetrics), copied exactly. They go with every result
# in this report. The SqueezeMetrics terms also ask for a link to the source file.
ATTRIBUTION = [
    {"source": "Cboe", "applies_to": "Cboe index histories (cboe_indices_d, cboe_indices_ohlc_d) and put/call data "
                                      "(cboe_putcall_d)",
     "text": "Source: Cboe. VIX\u00ae is a registered trademark of Cboe Exchange, Inc."},
    {"source": "SqueezeMetrics", "applies_to": "DIX and GEX (gex_dix_d)",
     "text": "DIX and GEX: SqueezeMetrics public DIX.csv (squeezemetrics.com), used for research and not "
             "redistributed.",
     "link": "https://squeezemetrics.com/monitor/static/DIX.csv"},
]

SOURCES = [
    {"name": "SqueezeMetrics public DIX/GEX CSV", "status": "downloaded",
     "urls": ["https://squeezemetrics.com/monitor/static/DIX.csv"],
     "documentation": ["https://squeezemetrics.com/monitor/docs#public-dix-gex-csv",
                       "https://squeezemetrics.com/monitor/dix",
                       "https://squeezemetrics.com/monitor/download/pdf/white_paper.pdf (Gamma Exposure, 2016, rev. 2017)",
                       "https://squeezemetrics.com/monitor/download/pdf/short_is_long.pdf (Short is Long, 2018)"],
     "terms_url": "https://squeezemetrics.com/monitor/terms",
     "terms_quotes": [
         "We give you written permission, without any need to contact us, to download and retain the public DIX.csv, "
         "including through automated requests, and to use its data in your own research, analysis, software, and "
         "business activities.",
         "You may not republish, mirror, sell, or offer the complete or substantially complete file as a download, "
         "API, or substitute data feed.",
         "Automated clients should retain and reuse the file, check for updates at reasonable intervals, and use "
         "conditional requests where possible."],
     "refresh_guidance_quotes (docs)": [
         "On a U.S. stock-market session, choose a first check between 6:10 and 6:40 p.m. Eastern Time.",
         "If the newest date is still from an earlier session, wait at least 15 minutes before checking again. After "
         "7:00 p.m. Eastern, check no more than once an hour until the new row arrives.",
         "historical rows can be corrected."],
     "robots": "https://squeezemetrics.com/robots.txt returns 404 (no robots file)",
     "compliance": "one conditional GET per run (If-None-Match / If-Modified-Since), refuses to re-check within 15 "
                   "minutes, honours Retry-After; generic User-Agent research-script/1.0; data kept private "
                   "(data/ not committed); white papers read only (their PDF disclaimer restricts redistribution, so "
                   "only the formula is paraphrased here)."},
    {"name": "Cboe index daily history CSVs", "status": "downloaded",
     "urls": ["https://cdn-api.cboe.com/api/global/us_indices/daily_prices/<SYMBOL>_History.csv"],
     "documentation": ["https://www.cboe.com/tradable_products/vix/vix_historical_data/",
                       "https://cdn.cboe.com/resources/indices/documents/Implied_Correlation-WhitePaper-v1.0.5.pdf",
                       "https://ir.cboe.com/news/news-details/2022/Cboe-Expands-Implied-Correlation-Index-Suite-Adds-"
                       "Eight-Additional-Volatility-Related-Indices-07-18-2022/default.aspx",
                       "https://cdn.cboe.com/resources/indices/documents/methodology-the-dispersion-index.pdf",
                       "https://spglobal.com/spdji/en/documents/education/faq-cboe-sp-500-dispersion-index.pdf"],
     "terms_url": "https://www.cboe.com/terms/ (Terms and Conditions for Use of Cboe Websites, last updated 2022-11-16)",
     "terms_quotes": [
         "You may view, print and download one copy of the Materials for your personal non-commercial use in "
         "connection with products and services offered by Cboe, provided that you maintain all copyright, trademark "
         "and other notices contained on the Materials.",
         "You may not otherwise copy, reproduce, alter, store either in hard copy or in an electronic retrieval "
         "system, license, transmit, display, broadcast, create a derivative work (for example, a financial product, "
         "service or index) from, use to verify or correct other data or information, publish, rent, sublicense, "
         "distribute, or otherwise use in whole or in part in any other manner the Materials without Cboe's prior "
         "written consent except to the extent that such use constitutes \"fair use\"",
         "the Materials are provided for general informational and educational purposes only and are not intended "
         "for trading purposes",
         "[you agree] not to damage, disable, overburden, interfere with or disrupt the Website"],
     "robots": "https://www.cboe.com/robots.txt: 'User-Agent: * / Disallow: /book/ / Disallow: "
               "/*market_statistics/volume_reports/' (neither path is used). cdn.cboe.com and cdn-api.cboe.com have "
               "no robots.txt (403 AccessDenied).",
     "compliance": "one private copy per file, refreshed with conditional GET (304 when unchanged), <= 2 requests/s; "
                   "personal non-commercial research use only; no redistribution (data/ is not committed). The terms "
                   "do not forbid automated download; they limit use to one personal non-commercial copy."},
    {"name": "Cboe put/call ratio archive CSVs", "status": "downloaded",
     "urls": ["https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/<name>.csv for name in pcratioarchive, "
              "totalpcarchive, equitypcarchive, indexpcarchive, totalpc, equitypc, indexpc, etppc, spxpc, vixpc"],
     "documentation": ["https://www.cboe.com/us/options/market_statistics/historical_data/"],
     "terms_url": "https://www.cboe.com/terms/",
     "terms_quotes": ["Volume and Put/Call Ratio data is compiled for the convenience of site visitors and is furnished "
                      "without responsibility for accuracy and is accepted by the site visitor on the condition that "
                      "transmission or omissions shall not be made the basis for any claim, demand or cause for "
                      "action. (header of totalpc.csv)",
                      "Cboe Volume and Put/Call Ratio data is provided for informational purposes only. The volume "
                      "data reflected below may be based upon preliminary reporte[d ...] (header of the 2003-2012 "
                      "archive files; truncated in the file)"],
     "robots": "as above", "compliance": "as above (10 requests; files unchanged since 2020-10-30)"},
    {"name": "Cboe daily options market statistics (JSON)", "status": "downloaded",
     "urls": ["https://cdn.cboe.com/data/us/options/market_statistics/daily/<YYYY-MM-DD>_daily_options"],
     "documentation": ["https://www.cboe.com/markets/us/options/market-statistics/daily/ (embeds the same data; "
                       "selectedDate / minDate 2019-10-07 in the page payload)"],
     "terms_url": "https://www.cboe.com/terms/", "terms_quotes": ["see Cboe index entry"],
     "robots": "path /markets/us/options/market-statistics/daily/ and the cdn JSON are not disallowed",
     "compliance": "one request per weekday 2019-10-07..last final session, resume (files on disk skipped), absent "
                   "dates (holidays, 403) recorded and not re-requested after 10 days, newest 5 files re-validated "
                   "with If-None-Match; ~1-2 requests/s."},
    {"name": "OCC (Options Clearing Corporation) volume and open interest reports", "status": "skipped",
     "urls": ["https://www.theocc.com/market-data/market-data-reports/volume-and-open-interest/",
              "https://marketdata.theocc.com/ (batch-processing host)"],
     "terms_url": "https://www.theocc.com/specialpages/legal/terms-and-conditions",
     "terms_quotes": [],
     "robots": "https://www.theocc.com/robots.txt, the terms page and the report pages answer automated clients with "
               "a Cloudflare 'Just a moment...' managed challenge (HTTP 403); marketdata.theocc.com/robots.txt is 404.",
     "decision": "not downloaded. The site's own bot check refuses automated clients and its terms could not be read, "
                 "so automated download could not be confirmed as allowed. OCC advertises batch-processing scripts "
                 "on marketdata.theocc.com for most reports (volume by account type = customer / firm / market-maker "
                 "split, open interest); a person should read the terms in a browser and decide whether a fetcher may "
                 "be enabled."},
]

SKIPPED = [
    {"source": "OCC volume / open-interest / volume-by-account-type reports",
     "reason": "www.theocc.com refuses automated clients (Cloudflare managed challenge); terms unreadable -> not "
               "downloaded. Needs a human decision (see sources)."},
    {"source": "Cboe per-symbol options volume (cdn-api.cboe.com/api/us/options/market-statistics/symbol-data/cone/"
               "cone-options-symbol-data.csv)",
     "reason": "current day only, no history, Cboe Options Exchange (C1) only; could be collected daily going forward "
               "for SPY/QQQ/IWM/TQQQ put/call, but gives no backtest history now."},
    {"source": "Cboe www.cboe.com/.../market_statistics/volume_reports/ pages",
     "reason": "disallowed by robots.txt; not used."},
    {"source": "FINRA Reg SHO daily short-sale volume (the input of DIX)",
     "reason": "covered by the parallel D3 fetcher (task list: D3 checks FINRA); not duplicated here."},
    {"source": "CFE VIX futures settlement history",
     "reason": "futures, not options positioning; outside this task. VIX-index term structure is covered; VX futures "
               "would add roll-yield signals (possible extension)."},
    {"source": "Cboe indices not served by cdn-api (HTTP 403): VXO, VXXLE, SRVIX, TYVIX/VXTYN, KCJ/ICJ/JCJ (old "
               "implied-correlation method)",
     "reason": "not available from the API; the new COR* family replaces the old implied-correlation indices."},
    {"source": "SqueezeMetrics subscriber API (ticker-level G/D, options flow)",
     "reason": "requires a paid API key; only the public DIX.csv is covered by the written permission."},
]


# ============================================================================ checks
def check_gex_dix(g: pd.DataFrame) -> dict:
    out = {}
    out["price_column"] = {
        "checked_against_another_source": False,
        "note": "The price column is the S&P 500 close of the same date. SqueezeMetrics describes DIX.csv as the "
                "date, price, dix and gex columns of its S&P 500 chart. The check of this column against another "
                "source was dropped with the Yahoo data on 2027-01-02, so it is not checked here."}
    cal = nyse_sessions(g.index.min(), g.index.max())
    out["calendar"] = {"missing_nyse_sessions": int(len(cal.difference(g.index))),
                       "rows_not_nyse_sessions": int(len(g.index.difference(cal)))}
    x = g["gex"]
    d1, d2 = x.diff(), x.diff(-1)
    mad = x.diff().abs().rolling(63, min_periods=20).median()
    spk = (np.sign(d1) == np.sign(d2)) & (d1.abs() > 6 * mad) & (d2.abs() > 6 * mad)
    idx = g.index
    third_fri = idx[(idx.weekday == 4) & (idx.day >= 15) & (idx.day <= 21)]
    out["gex_spike_and_revert_days"] = {
        "rule": "GEX jumps by > 6x its 63-day median |daily change| and reverts by > 6x the next day",
        "n": int(spk.sum()), "on_monthly_expiration_fridays": int(spk[spk].index.isin(third_fri).sum()),
        "dates_bn": {str(d.date()): [round(float(x.shift(1)[d]) / 1e9, 2), round(float(x[d]) / 1e9, 2),  # private
                                     round(float(x.shift(-1)[d]) / 1e9, 2)] for d in x.index[spk]},       # copy only
        "note": "most are monthly-expiration Fridays in 2011-2014 (GEX spikes on the OPEX Friday and falls back the "
                "next session); treat OPEX-Friday GEX with care. Not modified in the clean panel."}
    dg = x.diff()
    nxt = [idx[idx.get_loc(f) + 1] for f in third_fri if idx.get_loc(f) + 1 < len(idx)]
    out["gex_change_around_monthly_expiration_bn"] = {
        "mean_change_all_days": float(dg.mean() / 1e9), "mean_change_on_opex_friday": float(dg.loc[third_fri].mean() / 1e9),
        "mean_change_next_session": float(dg.loc[nxt].mean() / 1e9)}
    ret = g["price"].pct_change()
    out["sanity_relations"] = {
        "corr_gex_t_abs_spx_return_t+1": float(x.corr(ret.shift(-1).abs())),
        "corr_gex_t_abs_spx_return_t": float(x.corr(ret.abs())),
        "autocorr_lag1": {"dix": float(g["dix"].autocorr(1)), "gex": float(x.autocorr(1))},
        "note": "negative GEX-volatility relation as documented by SqueezeMetrics (descriptive only, not a test)"}
    out["ranges"] = {"dix_min": float(g["dix"].min()), "dix_max": float(g["dix"].max()),   # private copy only
                     "gex_min_bn": float(x.min() / 1e9), "gex_max_bn": float(x.max() / 1e9),
                     "nan_cells": int(g.isna().sum().sum())}
    rv = RAW / "squeezemetrics" / "revisions.csv"
    out["revisions_logged"] = int(len(pd.read_csv(rv))) if rv.exists() else 0
    st = RAW / "squeezemetrics" / "state.json"
    if st.exists():
        s = json.loads(st.read_text())
        out["served_file"] = {k: s.get(k) for k in ("last_modified", "etag", "newest_date", "rows", "last_200_utc")}
    return out


def gex_regime_by_year(g: pd.DataFrame) -> dict:
    yr = g.groupby(g.index.year)
    return {"note": "Context for the round-3 last-half-hour tests on SPY and QQQ. Their results rest on Yahoo data, "
                    "so they are not repeated here. Dealer gamma as estimated by SqueezeMetrics was negative on far "
                    "fewer days in 2024-2026 (0.4-6% a year) than in 2022 (41%). Descriptive only; round 4 must test "
                    "any link with gex(t-1) as the conditioning variable.",
            "share_days_gex_negative": {int(k): round(float(v), 3) for k, v in yr["gex"].apply(lambda s: (s < 0).mean()).items()},
            "median_gex_bn": {int(k): round(float(v) / 1e9, 2) for k, v in yr["gex"].median().items()},
            "median_dix": {int(k): round(float(v), 4) for k, v in yr["dix"].median().items()}}


def check_cboe_indices(clean: pd.DataFrame, ohlc: pd.DataFrame) -> dict:
    out = {}
    fl = pd.read_csv(CLEAN / "cboe_indices_flags.csv")
    out["flags_by_reason"] = fl.groupby("reason").size().to_dict()
    out["flags_by_symbol"] = fl.groupby("symbol").size().to_dict()
    spikes = fl[fl["reason"].str.startswith("spike")]
    out["spike_prints_removed"] = {s: list(map(str, v)) for s, v in spikes.groupby("symbol")["date"]}
    hol = fl[fl["reason"].str.startswith("not an NYSE")]
    out["non_session_rows_dropped"] = {s: list(map(str, v)) for s, v in hol.groupby("symbol")["date"]}
    # reference = Cboe's own history files; the comparison with Yahoo VIX closes was dropped on 2027-01-02
    out["reference"] = ("Cboe's own index history files are the reference for VIX and the other Cboe indices. The "
                        "comparison of the as-published closes with Yahoo closes (as_published_close_vs_yahoo_y3) "
                        "was dropped on 2027-01-02 (Yahoo Finance terms; Yahoo files are no longer read).")
    # revisions vs the round-1 raw copies (downloaded 2026-12-30)
    rev = {}
    for s, f, col in [("VIX", "VIX_History.csv", "CLOSE"), ("VIX3M", "VIX3M_History.csv", "CLOSE"),
                      ("VIX9D", "VIX9D_History.csv", "CLOSE"), ("VVIX", "VVIX_History.csv", "VVIX"),
                      ("SKEW", "SKEW_History.csv", "SKEW")]:
        po, pn = RAW / "other" / f, RAW / "cboe_indices" / f"{s}_History.csv"
        if po.exists() and pn.exists():
            old = pd.read_csv(po)
            old.index = pd.to_datetime(old["DATE"], format="%m/%d/%Y")
            new = pd.read_csv(pn)
            new.index = pd.to_datetime(new["DATE"], format="%m/%d/%Y")
            ncol = "CLOSE" if "CLOSE" in new.columns else s
            com = old.index.intersection(new.index)
            rev[s] = {"common_dates": int(len(com)),
                      "changed_values": int(((old.loc[com, col] - new.loc[com, ncol]).abs() > 1e-9).sum()),
                      "new_dates": int(len(new.index.difference(old.index)))}
    out["revisions_vs_copy_of_2026-12-30 (data/raw/other)"] = rev
    rv = RAW / "cboe_indices" / "revisions.csv"
    out["revisions_logged_by_fetcher"] = int(len(pd.read_csv(rv))) if rv.exists() else 0
    st = RAW / "cboe_indices" / "state.json"
    if st.exists():
        s = json.loads(st.read_text())
        lm = {}
        for k, v in s.items():
            if v.get("last_modified"):
                t = pd.to_datetime(v["last_modified"], utc=True).tz_convert(ET)
                lm[k] = t.strftime("%Y-%m-%d %H:%M ET")
        out["last_modified_of_served_files"] = {
            "note": "HTTP Last-Modified of each history file when fetched on 2027-01-01 (newest row 2026-12-31): a "
                    "lower bound on when the 2026-12-31 close became downloadable from this source",
            "values": lm}
    # DSPX ~ sqrt(VIXEQ^2 - VIX^2) identity (approximate, Cboe methodology)
    d = clean[["DSPX", "VIXEQ", "VIX"]].dropna()
    approx = np.sqrt((d["VIXEQ"] ** 2 - d["VIX"] ** 2).clip(lower=0))
    out["dspx_vs_sqrt(vixeq2-vix2)"] = {"corr": float(d["DSPX"].corr(approx)),
                                         "median_abs_diff_pts": float((d["DSPX"] - approx).abs().median()),
                                         "note": "approximate relation only; DSPX uses its own dispersion basket"}
    # close-only (O=H=L=C) periods
    meta = pd.read_csv(CLEAN / "cboe_indices_meta.csv")
    out["close_only_rows_until"] = dict(zip(meta["symbol"], meta["close_only_rows_until"].where(
        meta["close_only_rows_until"].notna(), None)))
    return out


def expiration_fridays(sessions: pd.DatetimeIndex) -> list:
    exp = []
    for m in pd.period_range(sessions.min(), sessions.max(), freq="M"):
        days = pd.date_range(m.start_time, m.end_time, freq="D")
        fr = days[days.weekday == 4]
        if len(fr) < 3:
            continue
        f3 = fr[2]
        if f3 not in sessions:  # e.g. Good Friday -> expiration moves to Thursday
            prev = sessions[sessions < f3]
            if len(prev) == 0:
                continue
            f3 = prev.max()
        if f3 in sessions:
            exp.append(f3)
    return exp


def _ols2(y: pd.Series, x0: pd.Series, x1: pd.Series) -> dict:
    """Standardised OLS y = a + b0 x0 + b1 x1; classical t-stats (indicative only)."""
    X = pd.concat([x0, x1], axis=1)
    m = X.notna().all(axis=1) & y.notna()
    if m.sum() < 30:
        return {"n": int(m.sum())}
    Xs = (X[m] - X[m].mean()) / X[m].std()
    ys = (y[m] - y[m].mean()) / y[m].std()
    A = np.column_stack([np.ones(m.sum()), Xs.values])
    beta, *_ = np.linalg.lstsq(A, ys.values, rcond=None)
    resid = ys.values - A @ beta
    cov = np.linalg.inv(A.T @ A) * (resid @ resid) / (len(ys) - 3)
    t = beta / np.sqrt(np.diag(cov))
    return {"n": int(m.sum()), "corr_with_vol_t": float(y[m].corr(x0[m])), "corr_with_vol_t-1": float(y[m].corr(x1[m])),
            "std_beta_vol_t": float(beta[1]), "std_beta_vol_t-1": float(beta[2]),
            "t_vol_t": float(t[1]), "t_vol_t-1": float(t[2])}


def oi_timing_test(pc: pd.DataFrame) -> dict:
    """Is the open interest in the daily JSON for date t as of the close of t-1 (start of day t) or of t?

    (1) monthly expiration: expired contracts leave open interest after the expiration Friday; the drop shows on the
        Friday row if OI(t) is as of the close of t, on the next session's row if OI(t) is as of the close of t-1;
    (2) weekly expirations (Fridays; VIX options expire on Wednesdays): same logic by weekday;
    (3) clean lead-lag: on Tue-Thu rows that follow a session without a holiday gap (no equity expiration on t-1 or t),
        regress dOI(t) on C1 volume of t and t-1. Net opening on a day scales with that day's volume.
    A naive lead-lag over all days is confounded by the weekly expiration cycle (Monday rows carry Friday's
    expiration drop while Friday volume is high), so it is not used for the verdict.
    """
    df = pc.loc["2019-10-07":]
    df = df[df["total_total_oi"].notna()]
    if len(df) < 100:
        return {"status": "not enough daily files"}
    sess = df.index
    exp = [e for e in expiration_fridays(sess) if sess.get_loc(e) + 1 < len(sess) and sess.get_loc(e) > 0]
    res = {"method": " ".join(oi_timing_test.__doc__.split()),
           "monthly_expirations_used": len(exp)}
    regen = None
    man_p = RAW / "cboe_putcall" / "daily_manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        lm = {pd.Timestamp(k): pd.to_datetime(v["last_modified"], utc=True) for k, v in man.items()
              if v.get("status") == "ok" and v.get("last_modified")}
        lm = pd.Series(lm)
        regen = lm[(lm.dt.year == 2024) & (lm.dt.month == 8)].index   # files regenerated by Cboe in Aug 2024
    gap = pd.Series(sess, index=sess).diff().dt.days
    wd = pd.Series(sess.weekday, index=sess)
    clean_rows = wd.between(1, 3) & (gap == 1)
    for prod in ["equity", "etp", "total", "index", "spx", "vix"]:
        oi = df[f"{prod}_total_oi"]
        vol = df[f"{prod}_total_vol"]
        dl = np.log(oi.where(oi > 0)).diff()
        d_oi = oi.diff()
        r = {"median_dlogOI_expiration_friday_row": float(dl.reindex(exp).median()),
             "median_dlogOI_next_session_row": float(dl.reindex([sess[sess.get_loc(e) + 1] for e in exp]).median()),
             "median_dlogOI_by_weekday_mon_to_fri": [round(float(dl[wd == k].median()), 4) for k in range(5)],
             "tue_thu_leadlag": _ols2(d_oi[clean_rows], vol[clean_rows], vol.shift(1)[clean_rows])}
        if regen is not None and len(regen) > 50:
            for name, msk in (("tue_thu_leadlag_regenerated_aug2024_files", sess.isin(regen)),
                              ("tue_thu_leadlag_live_files", ~sess.isin(regen))):
                k = clean_rows & msk
                r[name] = _ols2(d_oi[k], vol[k], vol.shift(1)[k])
        res[prod] = r
    votes = []
    for prod in ("equity", "etp", "total"):
        r = res[prod]
        wk = r["median_dlogOI_by_weekday_mon_to_fri"]
        ll = r["tue_thu_leadlag"]
        votes.append({"product": prod,
                      "monthly_drop_on_next_session": r["median_dlogOI_next_session_row"] < r["median_dlogOI_expiration_friday_row"],
                      "weekly_drop_on_monday_rows": wk[0] < min(wk[1:]),
                      "tue_thu_dOI_follows_vol_t-1": ll.get("t_vol_t-1", 0) > 3 and ll.get("t_vol_t-1", 0) > ll.get("t_vol_t", 0)})
    res["votes"] = votes
    if all(all(v for k, v in x.items() if k != "product") for x in votes):
        res["verdict"] = ("open interest in the Cboe daily file dated t is the open interest as of the close of t-1 "
                          "(OCC figure known before the open of t): Friday expirations leave OI in the Monday/next-"
                          "session row, and on clean Tue-Thu rows dOI(t) follows the volume of t-1, not of t. For an "
                          "OI series dated by the close it describes, shift by one session (oi.shift(-1)); in the "
                          "panel as stored, OI(t) is usable from the evening of t at the latest (this source), or from "
                          "the morning of t via OCC.")
    elif not any(any(v for k, v in x.items() if k != "product") for x in votes):
        res["verdict"] = "open interest in the file dated t is as of the close of t"
    else:
        res["verdict"] = "mixed evidence; see votes"
    return res


def check_putcall(pc: pd.DataFrame) -> dict:
    sys.path.insert(0, str(SRC))
    from fetch_cboe_putcall import parse_archives, parse_daily
    out = {}
    arch = parse_archives()
    ov = {}
    for prod in ("total", "equity", "index"):
        a, b = arch[f"_{prod}_overlap"]
        com = a.index.intersection(b.index)
        rt = a.loc[com, "total_vol"] / b.loc[com, "total_vol"]
        dpc = a.loc[com, "put_vol"] / a.loc[com, "call_vol"] - b.loc[com, "put_vol"] / b.loc[com, "call_vol"]
        ov[prod] = {"common_dates": int(len(com)),
                    "share_total_vol_identical": float((a.loc[com, "total_vol"] == b.loc[com, "total_vol"]).mean()),
                    "median_total_vol_ratio_new_over_archive_by_year": rt.groupby(rt.index.year).median().round(4).to_dict(),
                    "pc_new_minus_archive_median_p5_p95": [float(dpc.median()), float(dpc.quantile(.05)),
                                                           float(dpc.quantile(.95))],
                    "pc_corr": float((a.loc[com, "put_vol"] / a.loc[com, "call_vol"]).corr(
                        b.loc[com, "put_vol"] / b.loc[com, "call_vol"]))}
    i, e, bi = arch["index"], arch["etp"], arch["_index_overlap"][1]
    com = i.index.intersection(e.index).intersection(bi.index)
    s = (i.loc[com, "total_vol"] + e.loc[com, "total_vol"]) / bi.loc[com, "total_vol"]
    ov["index_plus_etp_new_vs_index_archive"] = {
        "median_ratio_by_year": s.groupby(s.index.year).median().round(4).to_dict(),
        "pc_corr": float(((i.loc[com, "put_vol"] + e.loc[com, "put_vol"]) / (i.loc[com, "call_vol"] + e.loc[com, "call_vol"])
                          ).corr(bi.loc[com, "put_vol"] / bi.loc[com, "call_vol"]))}
    t_new, t_old, q_new, q_old = arch["_total_overlap"][0], arch["_total_overlap"][1], arch["_equity_overlap"][0], \
        arch["_equity_overlap"][1]
    c1 = t_new.index.intersection(i.index).intersection(e.index).intersection(q_new.index)
    c2 = t_old.index.intersection(bi.index).intersection(q_old.index)
    ov["identities"] = {
        "2006_2019_files: share of days total == index + etp + equity": float(
            (t_new.loc[c1, "total_vol"] == i.loc[c1, "total_vol"] + e.loc[c1, "total_vol"] + q_new.loc[c1, "total_vol"]).mean()),
        "2003_2012_archive: share of days |total / (index + equity) - 1| < 0.1%": float(
            ((t_old.loc[c2, "total_vol"] / (bi.loc[c2, "total_vol"] + q_old.loc[c2, "total_vol"]) - 1).abs() < 1e-3).mean())}
    ov["conclusion"] = ("The 2003-2012 archive counts options on exchange-traded products inside 'index' (index + etp "
                        "of the newer files matches it; index alone is ~45-60% of it), so the clean panel starts "
                        "'index' and 'etp' on 2006-11-01 and provides 'index_etp' as the long consistent series. "
                        "Where scopes match, the newer files are ~0.5% lower (2006-2009) and ~4-6% higher (2010-2012) "
                        "in volume than the archive for the same dates (cause not documented: preliminary vs final "
                        "counts or a product-scope change in 2010); put/call ratios agree closely (corr > 0.99). The "
                        "panel uses the newer files from 2006-11-01, so the splice is at 2006-10-31/11-01.")
    out["archive_overlap_2006_2012"] = ov
    rat = arch["_ratio_archive"]
    for prod, vol_prod in (("total", "total"), ("equity", "equity"), ("index_etp", "index")):
        r = rat[prod]["pc_reported"]
        b = arch[f"_{vol_prod}_overlap"][1]
        com = r.index.intersection(b.index)
        if len(com):
            out[f"{prod}_ratio_archive_1995_2003_vs_volume_archive_overlap"] = {
                "common_dates": int(len(com)),
                "max_abs_diff": float((r[com] - b.loc[com, "put_vol"] / b.loc[com, "call_vol"]).abs().max())}
    csv_ratio = {}
    for prod in ("total", "equity", "etp", "spx", "vix"):
        g = arch[prod]
        dd = (g["put_vol"] / g["call_vol"] - g["pc_reported"]).abs()
        csv_ratio[prod] = {"n": int(dd.notna().sum()), "share_within_0.0051": float((dd[dd.notna()] <= 0.0051).mean()),
                           "max_abs_diff": float(dd.max())}
    out["csv_reported_vs_computed_ratio"] = csv_ratio
    daily, _ = parse_daily()
    if {"total_total_vol", "index_total_vol", "etp_total_vol", "equity_total_vol"} <= set(daily.columns):
        idn = daily["total_total_vol"] - daily["index_total_vol"] - daily["etp_total_vol"] - daily["equity_total_vol"]
        bad = idn[idn.notna() & (idn != 0)]
        kpi = [c for c in daily.columns if c.startswith("kpi_binary") and c.endswith("_total_vol")]
        kv = daily[kpi].sum(axis=1, min_count=1) if kpi else pd.Series(np.nan, index=daily.index)
        out["daily_json_identity_total_eq_index_etp_equity"] = {
            "n": int(idn.notna().sum()), "share_exact": float((idn[idn.notna()] == 0).mean()),
            "failing_days_first_last": [str(bad.index.min().date()), str(bad.index.max().date())] if len(bad) else None,
            "failing_days_explained_by_kpi_binary_options_volume": float((bad == kv.reindex(bad.index)).mean())
            if len(bad) else None,
            "note": "from 2026-11-11 Cboe's SUM OF ALL PRODUCTS also counts KPI binary options; the clean panel's "
                    "total is index + etp + equity throughout"}
    rr = {}
    for prod in ("total", "index", "equity", "etp", "vix", "spx"):
        if f"{prod}_pc_reported" in daily and f"{prod}_put_vol" in daily:
            comp = daily[f"{prod}_put_vol"] / daily[f"{prod}_call_vol"]
            dd = (comp - daily[f"{prod}_pc_reported"]).abs()
            rr[prod] = {"n": int(dd.notna().sum()), "max_abs_diff": float(dd.max()),
                        "share_within_0.0051": float((dd <= 0.0051).mean())}
    out["daily_json_reported_vs_computed_ratio"] = rr
    def splice(prods, last_old, first_new):
        spl = {}
        for prod in prods:
            col = f"{prod}_total_vol"
            before = pc.loc[:last_old, col].dropna().tail(60)
            after = pc.loc[first_new:, col].dropna().head(60)
            pcb = pc.loc[:last_old, f"{prod}_pc"].dropna().tail(60)
            pca = pc.loc[first_new:, f"{prod}_pc"].dropna().head(60)
            spl[prod] = {"mean_vol_60d_before": float(before.mean()), "mean_vol_60d_after": float(after.mean()),
                         "ratio_after_before": float(after.mean() / before.mean()),
                         "mean_pc_before": float(pcb.mean()), "mean_pc_after": float(pca.mean())}
        return spl
    out["splice_2019-10-04_to_2019-10-07 (csv -> json)"] = splice(
        ("total", "index", "index_etp", "equity", "etp", "vix", "spx"), "2019-10-04", "2019-10-07")
    out["splice_2006-10-31_to_2006-11-01 (2003-2012 archive -> 2006-2019 csv)"] = splice(
        ("total", "index_etp", "equity"), "2006-10-31", "2006-11-01")
    out["splice_2003-10-16_to_2003-10-17 (ratio archive -> volume archive), pc only"] = {
        p: {"mean_pc_60d_before": float(pc.loc[:"2003-10-16", f"{p}_pc"].dropna().tail(60).mean()),
            "mean_pc_60d_after": float(pc.loc["2003-10-17":, f"{p}_pc"].dropna().head(60).mean())}
        for p in ("total", "index_etp", "equity")}
    if "spx_label" in daily:
        lab = daily["spx_label"].dropna()
        out["spx_line_composition_in_json"] = {v: [str(lab[lab == v].index.min().date()),
                                                   str(lab[lab == v].index.max().date()), int((lab == v).sum())]
                                               for v in lab.unique()}
    # which JSON sections exist over time
    secs = {}
    for p in sorted((RAW / "cboe_putcall" / "daily").glob("[0-9][0-9][0-9][0-9]/*.json")):
        for k in json.loads(p.read_text()).keys():
            secs.setdefault(k, [p.stem, p.stem])
            secs[k][1] = p.stem
    out["json_sections_first_last_date"] = secs
    man_p = RAW / "cboe_putcall" / "daily_manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        absent = sorted(k for k, v in man.items() if v.get("status") == "absent")
        sess = set(nyse_sessions("2019-10-07", max(man)).strftime("%Y-%m-%d"))
        out["daily_files_absent"] = {"n": len(absent), "absent_on_nyse_sessions": [d for d in absent if d in sess],
                                     "absent_on_holidays_n": len([d for d in absent if d not in sess])}
        lm = []
        for k, v in man.items():
            if v.get("status") == "ok" and v.get("last_modified"):
                t = pd.to_datetime(v["last_modified"], utc=True).tz_convert(ET)
                lag_days = (t.normalize().tz_localize(None) - pd.Timestamp(k)).days
                if 0 <= lag_days <= 3:
                    lm.append((k, lag_days, t.hour + t.minute / 60))
        if lm:
            lmd = pd.DataFrame(lm, columns=["date", "lag_days", "hour_et"])
            out["publication_time_daily_json"] = {
                "files_with_last_modified_within_3_days_of_session": int(len(lmd)),
                "first_such_date": lmd["date"].min(), "share_same_evening": float((lmd["lag_days"] == 0).mean()),
                "hour_et_quantiles_same_day": lmd.loc[lmd["lag_days"] == 0, "hour_et"].quantile([0.05, 0.5, 0.95]).round(2).to_dict(),
                "note": "older files were regenerated in Aug 2024 (their Last-Modified is not the publication time)"}
    out["oi_timing_test"] = oi_timing_test(pc)
    return out


# ============================================================================ report
def series_block(df: pd.DataFrame, cols=None) -> dict:
    cols = cols or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return {c: coverage(df[c]) for c in cols}


def inventory() -> dict:
    inv = {}
    for p in ["gex_dix_d.parquet", "cboe_indices_d.parquet", "cboe_indices_ohlc_d.parquet", "cboe_putcall_d.parquet",
              "cboe_indices_meta.csv", "cboe_indices_flags.csv"]:
        f = CLEAN / p
        if f.exists():
            df = pd.read_parquet(f) if p.endswith(".parquet") else pd.read_csv(f)
            inv[f"data/clean/{p}"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1]),
                                      "bytes": f.stat().st_size}
    for d in ["squeezemetrics", "cboe_indices", "cboe_putcall"]:
        files = [f for f in (RAW / d).rglob("*") if f.is_file()]
        inv[f"data/raw/{d}/"] = {"files": len(files), "bytes": int(sum(f.stat().st_size for f in files))}
    return inv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--private-dir", default=None, help="folder for the full D2_data.json (default data/private_results)")
    ap.add_argument("--public-dir", default=None, help="folder for the public D2_data.json (default results)")
    args = ap.parse_args(argv)
    g = pd.read_parquet(CLEAN / "gex_dix_d.parquet")
    ci = pd.read_parquet(CLEAN / "cboe_indices_d.parquet")
    co = pd.read_parquet(CLEAN / "cboe_indices_ohlc_d.parquet")
    pc = pd.read_parquet(CLEAN / "cboe_putcall_d.parquet")
    meta = pd.read_csv(CLEAN / "cboe_indices_meta.csv").set_index("symbol")
    rep = {"prefix": "D2", "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "title": "Dealer-positioning proxies (SqueezeMetrics DIX / GEX) and Cboe volatility, correlation, "
                    "dispersion, put/call, option volume and open-interest data"}
    rep["attribution"] = ATTRIBUTION
    rep["how_to_update"] = {
        "src/fetch_squeezemetrics.py": "python3 src/fetch_squeezemetrics.py (conditional GET; best run after 18:40 ET "
                                       "on a session day; refuses re-checks within 15 minutes; --build-only, --force)",
        "src/fetch_cboe_indices.py": "python3 src/fetch_cboe_indices.py [--symbols ...] [--start --end] [--build-only] "
                                     "(conditional GET of full-history files; best after 21:45 ET)",
        "src/fetch_cboe_putcall.py": "python3 src/fetch_cboe_putcall.py [--start --end] [--build-only] "
                                     "[--recheck-missing] (resume; requests only missing sessions; default end = last "
                                     "session whose file is final: today after 23:00 ET, else yesterday)",
        "src/report_d2_data.py": "python3 src/report_d2_data.py (rebuilds this JSON, no network; full copy in "
                                 "data/private_results/D2_data.json, public copy in results/D2_data.json)"}
    rep["outputs"] = {
        "data/clean/gex_dix_d.parquet": "date x [price, dix, gex]",
        "data/clean/cboe_indices_d.parquet": "date x 38 Cboe index closes (research-cleaned)",
        "data/clean/cboe_indices_ohlc_d.parquet": "date x (OPEN/HIGH/LOW/CLOSE, symbol), as published",
        "data/clean/cboe_indices_meta.csv": "per-symbol description, option class, close time, history notes",
        "data/clean/cboe_indices_flags.csv": "every value removed / changed, with reason",
        "data/clean/cboe_putcall_d.parquet": "date x put/call ratios, volumes, open interest by product",
        "data/raw/squeezemetrics/": "DIX.csv, versions/, state.json, download_log.jsonl, first_seen.csv, revisions.csv",
        "data/raw/cboe_indices/": "<SYMBOL>_History.csv, state.json, download_log.jsonl, versions/, revisions.csv",
        "data/raw/cboe_putcall/": "archive/*.csv, daily/<year>/<date>.json, daily_manifest.json, download_log.jsonl"}
    rep["file_inventory"] = inventory()
    rep["sources"] = SOURCES
    rep["publication_timing"] = {
        "rule_of_thumb": "All three panels are dated by the U.S. session t they describe (tz-naive dates, "
                         "America/New_York). None of their values for t is available at the 16:00 ET close of t. For "
                         "decisions during session t or at its close (e.g. the last-half-hour / MOC trades of round 3) "
                         "use values dated t-1; values dated t can be used from the open of t+1.",
        "gex_dix_d": {"price": "S&P 500 close 16:00 ET of t",
                      "dix": "computed from FINRA TRF short-volume files for t (published after the close); in "
                             "DIX.csv from ~18:10-19:00 ET on t",
                      "gex": "SPX option gamma x open interest; in DIX.csv from ~18:10-19:00 ET on t (observed "
                             "Last-Modified 18:24:39 ET for the 2026-12-31 row); inferred OI snapshot = close of t-1",
                      "revisions": "historical rows may be revised; every served version is archived"},
        "cboe_indices_d": {"close": "last index value of the regular session of t; calculation ends 16:15 ET for "
                                    "SPX/NDX/RUT/DJX/VIX-option indices (VIX family, VVIX, SKEW, COR*, DSPX, VIXEQ, "
                                    "VXN, RVX, VXD) and 16:00-16:15 ET for ETF/single-stock option indices",
                           "file_update": "history CSVs posted ~17:31 ET, VIX/SKEW/DSPX/VIXEQ re-posted ~21:11-21:31 "
                                          "ET on t (Last-Modified observed 2026-12-31)",
                           "caveat": "the 16:15 ET close contains 15 minutes of information after the 16:00 ET equity "
                                     "close: using CLOSE(t) to trade at the 16:00 close of t is look-ahead",
                           "back_fill": "values before each index's launch are Cboe back-calculations (see "
                                        "cboe_indices_meta.csv); many back-filled years are close-only"},
        "cboe_putcall_d": {"volume_and_ratios": "session t totals, final after the 16:15 ET option close; the daily JSON "
                                                "for t is written in the evening of t (live files since 2024-07-23: "
                                                "97.5% same evening, 5/50/95% of Last-Modified at 21:09/21:27/22:56 "
                                                "ET); 1995-2019 CSV values were posted after the close (exact time "
                                                "unknown). Use from the open of t+1.",
                           "open_interest": "the OI stored with date t is the open interest as of the close of t-1 "
                                            "(start of day t; OCC publishes it before the open of t). It is in "
                                            "this source from ~21:30 ET on t. See checks.cboe_putcall."
                                            "oi_timing_test."}}
    # series coverage
    rep["series"] = {
        "gex_dix_d": {"path": "data/clean/gex_dix_d.parquet", "index": "session date t, tz-naive (America/New_York)",
                      "columns": {"price": "S&P 500 close of t (index points)",
                                  "dix": "SqueezeMetrics DIX of t (decimal fraction)",
                                  "gex": "SqueezeMetrics GEX of t (US dollars; dollar GEX, move size not stated by "
                                         "SqueezeMetrics)"},
                      "coverage": series_block(g)},
        "cboe_indices_d": {"path": "data/clean/cboe_indices_d.parquet", "index": "session date t, tz-naive "
                           "(America/New_York); rows = NYSE sessions 1990-01-02..last",
                           "columns": {s: {"group": SYMBOLS[s][0], "description": SYMBOLS[s][1],
                                           "option_class": SYMBOLS[s][2], "close_time_et": SYMBOLS[s][3],
                                           "history_note": SYMBOLS[s][4],
                                           "close_only_rows_until": (None if pd.isna(meta.loc[s, "close_only_rows_until"])
                                                                     else meta.loc[s, "close_only_rows_until"])}
                                       for s in ci.columns if s in SYMBOLS},
                           "coverage_clean": series_block(ci),
                           "coverage_as_published_close": series_block(co["CLOSE"])},
        "cboe_putcall_d": {"path": "data/clean/cboe_putcall_d.parquet", "index": "session date t, tz-naive "
                           "(America/New_York)",
                           "scope": "Cboe Options Exchange (C1) volumes; open interest looks market-wide (OCC) for "
                                    "the product groups (open interest is not exchange-specific)",
                           "columns": {"{p}_pc": "put/call volume ratio", "{p}_call_vol/_put_vol/_total_vol":
                                       "contracts traded on C1 in session t", "{p}_call_oi/_put_oi/_total_oi":
                                       "open interest reported with date t (2019-10-07 onward)",
                                       "p": "total (= index + etp + equity), index (2006-11 on), index_etp "
                                            "(index incl. ETP options, consistent from 2003-10), equity, etp "
                                            "(exchange-traded products, 2006-11 on), vix, spx (SPX+SPXW[+SPXO]); "
                                            "xsp_pc = mini-SPX ratio only, from 2026-10-26",
                                       "source_*": "file each row comes from", "spx_label": "composition of the SPX "
                                       "line"},
                           "coverage": series_block(pc, [c for c in pc.columns if c.endswith(("_pc", "_total_vol",
                                                                                              "_total_oi"))])}}
    miss = {}
    for name, blk in (("gex_dix_d", rep["series"]["gex_dix_d"]["coverage"]),
                      ("cboe_indices_d", rep["series"]["cboe_indices_d"]["coverage_clean"]),
                      ("cboe_putcall_d", rep["series"]["cboe_putcall_d"]["coverage"])):
        mp = {k: v.get("missing_pct") for k, v in blk.items() if v.get("n_obs")}
        miss[name] = {"median_missing_pct": float(np.median(list(mp.values()))) if mp else None,
                      "max_missing_pct": max(mp.values()) if mp else None,
                      "worst_series": sorted(mp, key=lambda k: -mp[k])[:5]}
    rep["missing_data_summary"] = miss
    rep["checks"] = {"gex_dix": check_gex_dix(g), "cboe_indices": check_cboe_indices(ci, co),
                     "cboe_putcall": check_putcall(pc),
                     "nyse_calendar": "Rules-based calendar (fetch_cboe_indices.nyse_sessions: holiday rules plus the "
                                      "listed special closures). Its check against another source was dropped with "
                                      "the Yahoo data on 2027-01-02, so it is not checked here.",
                     "dropped_checks": {
                         "nyse_calendar_vs_yahoo_session_dates": "Rules-based calendar vs Yahoo ^GSPC and SPY "
                                                                 "session dates: dropped 2027-01-02; the calendar is "
                                                                 "not checked against another source.",
                         "gex_dix.price_vs_yahoo_GSPC_same_date": "DIX price column vs Yahoo ^GSPC closes: dropped "
                                                                  "2027-01-02 (Yahoo Finance terms); the price column "
                                                                  "is not checked against another source.",
                         "cboe_indices.as_published_close_vs_yahoo_y3": "Cboe closes vs Yahoo VIX, VIX3M, VIX9D, "
                                                                        "VVIX, VXN closes: dropped 2027-01-02; "
                                                                        "Cboe's own VIX is the reference."}}
    rep["context_for_round3"] = gex_regime_by_year(g)
    rep["known_issues"] = KNOWN_ISSUES
    rep["skipped"] = SKIPPED
    rep["signals_enabled_round4"] = SIGNALS
    rep["survivorship"] = ("No stock universe is selected here. DIX/GEX cover the S&P 500 as it was each day "
                           "(SqueezeMetrics). Cboe indices are fixed index definitions; the back-filled years of "
                           "indices launched later (VIX1D, VVIX, SKEW, COR*, DSPX, VIXEQ) exist because the index was "
                           "later judged useful: a mild selection effect on which series exist, not on their values. "
                           "Single-stock VIXes (AAPL, AMZN, GOOG, GS, IBM) are the names Cboe chose in 2011.")
    full = jsonable(rep)
    priv = Path(args.private_dir) / "D2_data.json" if args.private_dir else private_path("D2_data.json")
    _write_json(full, priv)
    pub = (Path(args.public_dir) if args.public_dir else RESULTS) / "D2_data.json"
    _write_json(public_report(full, priv), pub)
    print(f"wrote {_disp(priv)} (full) and {_disp(pub)} (public)")


# ============================================================================ public copy
def _disp(p: Path) -> str:
    """Path for messages and reports: relative to the project root, or '<outside project>/<name>'."""
    r = rel(p)
    return r if not Path(r).is_absolute() else "<outside project>/" + Path(p).name


# keys that hold single values of the data (S&P 500 close, DIX, GEX, index levels): a number, a list of numbers or a
# dict of numbers (e.g. date -> value) under one of these keys is dropped from the public copy wherever it appears;
# descriptions and coverage blocks under the same keys stay (strings, or dicts that also hold dates and counts), and
# so do the statistics under the parent keys in STAT_PARENTS, e.g. "autocorr_lag1" -> {"dix": ..., "gex": ...}
RAW_VALUE_KEYS = {"price", "dix", "gex", "gex_bn", "close", "open", "high", "low", "level", "worst", "dix_min",
                  "dix_max", "gex_min_bn", "gex_max_bn"}
_ABS_PATH = re.compile(r"(?<![\w.])/(?:home|tmp|root|Users|mnt|var|private)/[^\s\"',;)]*")


def _is_numeric(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    if isinstance(v, dict):
        return len(v) > 0 and all(_is_numeric(x) or x is None for x in v.values())
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(_is_numeric(x) or x is None for x in v)


# Exact names of the parent keys whose children are statistics, not single values (a raw-value key under them stays).
# An explicit list: a new statistic block must be added here by hand, otherwise its dix / gex entries are dropped.
STAT_PARENTS = {"autocorr_lag1"}


def _scrub(x, parent: str = ""):
    if isinstance(x, dict):
        stat = parent in STAT_PARENTS
        return {k: _scrub(v, str(k)) for k, v in x.items()
                if stat or not (k in RAW_VALUE_KEYS and _is_numeric(v))}
    if isinstance(x, list):
        return [_scrub(v, parent) for v in x]
    if isinstance(x, str):
        x = x.replace(str(ROOT) + "/", "")
        return _ABS_PATH.sub(lambda m: "<outside project>/" + m.group(0).rstrip("/").rsplit("/", 1)[-1], x)
    return x


def public_report(full: dict, private_copy: Path) -> dict:
    """The copy for results/ (public repository): the hand redaction of 2027-01-02, done in code on every run."""
    pub = json.loads(json.dumps(full))
    gd = pub.get("checks", {}).get("gex_dix", {})
    sp = gd.get("gex_spike_and_revert_days", {})
    if "dates_bn" in sp:        # GEX of t-1, t, t+1 per spike day -> dates only
        sp = {("dates" if k == "dates_bn" else k): (sorted(v) if k == "dates_bn" else v) for k, v in sp.items()}
        gd["gex_spike_and_revert_days"] = sp
    if "ranges" in gd:          # daily minimum / maximum of DIX and GEX are single observations
        gd["ranges"] = {k: v for k, v in gd["ranges"].items() if k == "nan_cells"}
    ctx = pub.get("context_for_round3", {})
    if isinstance(ctx.get("median_dix"), dict):     # a yearly median can equal one session's DIX: 2 decimals only
        ctx["median_dix"] = {k: (round(v, 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                             for k, v in ctx["median_dix"].items()}
    pub = _scrub(pub)
    pub["data_terms_redaction"] = {
        "date": "2027-01-02",
        "applied": "in code on every run: public_report() in src/report_d2_data.py",
        "reason": "Single observations of third-party market data (S&P 500 closes, GEX / DIX values, Cboe index "
                  "levels, volumes and ratios) may not be republished under the sources' terms (SqueezeMetrics, "
                  "Cboe), so the public copy carries none.",
        "removed": ["checks.gex_dix.gex_spike_and_revert_days.dates_bn: GEX of the day before, the day and the day "
                    "after each spike (dates kept as 'dates')",
                    "checks.gex_dix.ranges: dix_min, dix_max, gex_min_bn, gex_max_bn",
                    "any number under the keys " + ", ".join(sorted(RAW_VALUE_KEYS)),
                    "absolute paths"],
        "kept": "counts, date ranges, file names, URLs, pass/fail flags, percent / bp / relative differences, "
                "correlations, regression statistics, aggregates over many observations, terms quotes, attribution "
                "texts",
        "full_copy": _disp(private_copy) + " (git-ignored; private use only)",
        "note": "context_for_round3 yearly medians of GEX (bn, 2 decimals) and DIX are aggregates over about 250 "
                "sessions each and are kept. A median can equal one session's value, so the DIX medians are rounded "
                "to 2 decimals in this copy."}
    return pub


def _json_safe(x):
    """NaN and inf -> null, so that the files are valid JSON (json.dumps would write NaN)."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    return x


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), indent=1, allow_nan=False))
    tmp.replace(path)


KNOWN_ISSUES = [
    "Publication timing: none of the D2 values dated t is known at the 16:00 ET close of t (Cboe index closes are "
    "16:15 ET values posted ~17:30-21:30 ET; DIX/GEX ~18:10-19:00 ET; daily put/call JSON ~21:25 ET). Lag by one "
    "session for intraday / MOC decisions.",
    "GEX is a SqueezeMetrics model (dealers assumed long calls / short puts, hedging exactly to delta); it is not an "
    "observed dealer position. Its OI snapshot is not documented (inferred close of t-1). Historical rows can be "
    "revised; keep the versions in data/raw/squeezemetrics/versions.",
    "GEX shows one-day spikes on monthly-expiration Fridays in 2011-2014 (most of the spike-and-revert days); treat "
    "OPEX-Friday GEX values with care.",
    "DIX/GEX exist only from 2011-05-02 and only for the S&P 500 aggregate (no Nasdaq-100 / QQQ gamma).",
    "Cboe spike filter (cboe_indices_d) uses day t+1 to judge day t: not real-time. The as-published closes are in "
    "cboe_indices_ohlc_d['CLOSE'] (only structural fixes there).",
    "Thin Cboe series: VXD (8 spike prints 2017-2025, 9 stale values), VXEFA (13 spike prints), VXEEM, VXGDX, VXIBM "
    "(23-day stale run in 2018), VXSLV (59 stale values 2018-2019). Prefer VIX, VIX9D, VIX3M, VIX6M, VIX1Y, VVIX, "
    "SKEW, VXN, RVX, COR*, DSPX, VIXEQ.",
    "Cboe VIX history contains values on U.S. market holidays since 2022 (global-trading-hours sessions) and on "
    "2004-06-11; VXN/VXD/OVX/GVZ on 2021-04-02 and 2021-12-24. These 43 rows are dropped from both Cboe panels "
    "(listed in cboe_indices_flags.csv).",
    "Early VIX OHLC (1992-2006) has 47 rows with open/close outside [low, high]; O/H/L set to NaN there. Back-filled "
    "periods are close-only (O=H=L=C), e.g. COR* until 2022-03, VIX1Y until 2018-03, VIX6M until 2013-11.",
    "Values before launch dates are back-calculated (DSPX 2014-06-19..2023-09-26 is back-tested hypothetical data per "
    "Cboe/S&P DJI; VIX1D before 2023-04-24; VVIX before 2012; SKEW before 2011; COR* before 2021-07/2022-07).",
    "DSPX equals 0.00 on 2018-02-08 (set to NaN; possibly a floor of the back-test when implied correlation spiked).",
    "Negative intraday LOW values in COR3M, COR9M, COR30D and COR90D were set to NaN: 6 values on 5 days (COR3M and "
    "COR90D both on 2025-11-28). Closes are unaffected.",
    "Put/call data are Cboe Options Exchange (C1) volumes only, not all 17 U.S. options exchanges; ETP and equity "
    "option volume on C1 is a minority share of the market. Open interest appears to be market-wide (OCC).",
    "Put/call eras: 1995-09..2003-10 ratios only; 2003-10..2006-10 from the 2003-2012 archive; 2006-11..2019-10-04 "
    "from the 2006-2019 CSVs; 2019-10-07 onward from the daily JSON (adds open interest). The SPX line is 'SPX' in the "
    "2010-2019 CSV and 'SPX + SPXW' / 'SPX + SPXW + SPXO' in the JSON; levels are consistent at the splice but "
    "product composition changed (weeklies, later daily expiries).",
    "Daily JSON files before ~2024-08 were regenerated by Cboe in Aug 2024 (Last-Modified), so they are not a "
    "point-in-time record of what was published on the day; live files are re-validated on each run.",
    "Cboe terms: one copy for personal non-commercial use; no redistribution. SqueezeMetrics: no republication of "
    "the complete file. Keep data/ private.",
    "Series gaps. PUT (put-write index) has only 7 sparse values 1991-2006 and is daily from 2007-01-03. VXFXI and "
    "VXGDX have no values 2022-02-14..2025-09-15, and VXSLV none 2022-02-14..2025-05-14 (calculation suspended, "
    "then resumed). VVIX has 66 missing sessions: 61 in 2006 (gaps up to 14 sessions), 1 in 2010, 1 in 2013 and 3 "
    "in 2014 (a stale run removed by the cleaning). SKEW misses 2000-09-20..29.",
    "Cboe put/call archives disagree where they overlap (2006-11..2012-06): the 2003-2012 archive counts ETP "
    "options inside index (fixed: index and etp start 2006-11-01, index_etp is the long series); with scopes "
    "matched, volumes differ by -0.5% (2006-2009) to +4-6% (2010-2012), ratios agree (corr > 0.99). The 1995-2003 "
    "ratio archive has only the total ratio (index/equity only Oct-Dec 2003), so only total_pc reaches 1995.",
    "From 2026-11-11 Cboe's daily SUM OF ALL PRODUCTS also counts KPI binary options (event contracts, a small "
    "share of the total); the panel's total is index + etp + equity for consistency (effect on total_pc <= "
    "0.01). New small index classes (bitcoin CBTX/MBTX, SPEQX, DJX, XSPB*, MRTB*) and the ratio-only XSP line "
    "(from 2026-10-26) stay in the raw JSON; only xsp_pc is added to the panel.",
    "Open interest in cboe_putcall_d dated t is as of the close of t-1 (tested). It is the only option OI "
    "history here: product-group totals, not per-strike, so it cannot rebuild GEX; ticker-level OI (SPY, QQQ) "
    "would need OCC (skipped) or a paid source.",
    "No Yahoo file is read since 2027-01-02. The DIX price column and the NYSE calendar are not checked against "
    "another source, and Cboe's own VIX history is the reference for the Cboe indices. The Yahoo comparisons of the "
    "2027-01-01 report and their findings were dropped.",
]

SIGNALS = [
    {"signal": "Gamma-conditioned intraday momentum / reversal",
     "data": "gex_dix_d.gex (use gex(t-1) for session t), intraday bars from a licensed source (the round-3 Yahoo "
             "bars are frozen)",
     "instruments": "SPY, QQQ, TQQQ, UPRO, SPXL, SSO, QLD (and inverse LETFs)",
     "idea": "test on licensed intraday bars whether last-half-hour momentum turns into reversal when dealer gamma "
             "is positive (negative-GEX days -> momentum, positive -> reversal; the hedging-demand mechanism of "
             "'Hedging Demand and Market Intraday Momentum', Journal of Financial Economics, 2021). GEX was negative "
             "on 41% of 2022 days but 0.4% of 2024 days."},
    {"signal": "Gamma-conditioned overnight / next-day volatility and leverage sizing",
     "data": "gex(t), VIX(t), VIX1D(t), VIX9D(t) known before the open of t+1",
     "instruments": "TQQQ, UPRO, SOXL, TSLL (vol targeting), SPY/QQQ overnight vs intraday legs",
     "idea": "low / negative GEX -> higher next-day variance; scale leveraged-ETF exposure or the overnight leg."},
    {"signal": "DIX as a 1-60-day S&P 500 predictor",
     "data": "gex_dix_d.dix (dix(t) from the open of t+1)",
     "instruments": "SPY, QQQ, sector SPDRs, LETFs",
     "idea": "SqueezeMetrics reports higher 60-day returns after DIX >= 45%; test out of sample with the one-day lag."},
    {"signal": "VIX term-structure timing",
     "data": "cboe_indices_d: VIX9D/VIX, VIX/VIX3M, VIX3M/VIX6M, VIX1D/VIX, VVIX/VIX",
     "instruments": "SPY, QQQ, TQQQ, vol ETPs (VIXY, SVXY, UVXY, SVIX, UVIX)",
     "idea": "backwardation / inversion as stress or mean-reversion signal; contango carry for short-vol ETPs."},
    {"signal": "SKEW and tail pricing",
     "data": "SKEW, COR90D - COR10D (downside vs upside correlation skew), VXTH",
     "instruments": "SPY, QQQ, put-protected LETF exposure", "idea": "tail-risk premium timing."},
    {"signal": "Implied correlation and dispersion",
     "data": "COR1M, COR3M (and tenors), DSPX, VIXEQ, VIX",
     "instruments": "sector SPDRs vs SPY, large single stocks vs QQQ/SPY",
     "idea": "high implied correlation -> macro regime (sector spreads compress); high dispersion -> stock picking / "
             "sector rotation pays; implied vs realised correlation spread (correlation risk premium)."},
    {"signal": "Put/call contrarian and hedging-demand signals",
     "data": "cboe_putcall_d: equity_pc (retail sentiment), index_pc and spx_pc (hedging demand), vix_pc, etp_pc; "
             "rolling z-scores; volumes",
     "instruments": "SPY, QQQ, IWM, sector SPDRs, LETFs",
     "idea": "extreme equity put/call (fear) -> subsequent rebounds; dated t, usable from the open of t+1."},
    {"signal": "Open-interest positioning",
     "data": "cboe_putcall_d *_call_oi, *_put_oi (2019-10-07 onward; OI dated t = open interest at the close of t-1)",
     "instruments": "SPY, QQQ, VIX ETPs",
     "idea": "put/call open-interest ratio and OI growth in SPX / VIX / ETP options as slow positioning measures; "
             "SPX volume vs OI as a 0DTE-intensity proxy."},
    {"signal": "Implied-vs-realised volatility (variance risk premium) per instrument",
     "data": "OVX (USO/UCO/SCO), GVZ (GLD/UGL, GDX via VXGDX), VXTLT (TLT/TMF/TMV), VXEEM/VXFXI/VXEWZ (EEM/FXI/YINN/EWZ), "
             "VXSLV (SLV/AGQ), VXAPL/VXAZN/VXGOG (AAPL/AMZN/GOOGL and their LETFs), VXN/RVX (QQQ/IWM, TQQQ/TNA)",
     "instruments": "commodity, rates, EM and single-stock ETFs / LETFs",
     "idea": "implied minus trailing realised vol as a timing signal for leveraged exposure and vol-drag harvest."},
    {"signal": "Option-selling benchmark returns",
     "data": "PUT, BXM index returns", "instruments": "SPY / covered-call and put-write ETFs",
     "idea": "variance-risk-premium harvest benchmark; regime indicator for short-vol strategies."},
]


if __name__ == "__main__":
    main()
