"""D2V: independent, adversarial verification of the D2 data set (SqueezeMetrics DIX/GEX, Cboe index histories,
Cboe put/call volumes and open interest) -> data/private_results/D2V_data_check.json (change with --out). The public
results/ copy is a hand-redacted snapshot: the script refuses to write anywhere under results/ or report/.

    python3 -B -I experiments/D2V_data_check.py             # offline checks (+ network results cached earlier)
    python3 -B -I experiments/D2V_data_check.py --use-frozen-yahoo   # also the Yahoo cross-checks (provisional)
    python3 -B -I experiments/D2V_data_check.py --network   # also: re-run the three D2 fetchers in update mode into
                                                            # temporary folders, fresh re-downloads for byte
                                                            # comparison, re-open terms / robots pages (~35 polite
                                                            # requests)
    python3 -B -I experiments/D2V_data_check.py --check-public results/D2V_data_check.json
                                                            # only list private-only fields found in a public copy

Public copy. The private output holds single Cboe values and per-date one-day changes (single volumes and open
interest, the rows around the 2025-01-09 closure, the values next to the single-day stale prints). They stay out of
the public copy (DATA_LICENSES rule 6). The script writes public-safe fields next to them (size classes, bounds and
findings in words; names ending in _class or _findings). PRIVATE_ONLY_FIELDS and PRIVATE_ONLY_ROW_VALUES list the
fields that must not be copied (all single values this script writes). --check-public FILE reads FILE and lists any
of them found in it (exit code 1 if there is one); text fields are not checked. Both copies carry the attribution
texts of the D2 report (key attribution).

With --network, every request is sent by data_terms.get_checked() (src/data_terms.py). It follows redirects by hand:
the first URL and each redirect target pass data_terms.check_fetch_allowed() before they are requested, and the
checked URL is the one sent. A do-not-fetch URL raises DataTermsBlocked and is not requested. network_terms() calls
get_checked() itself. It calls check_fetch_allowed() first, so a do-not-fetch host such as theocc.com is skipped
without a request. network_update_tests() re-runs src/fetch_squeezemetrics.py, src/fetch_cboe_indices.py and
src/fetch_cboe_putcall.py. Each of them sends every request through its PoliteSession.get(), which calls
get_checked().

It never writes to data/clean, data/raw or any D2 file. Network artefacts are cached in data/cache_D2V/, temporary
fetcher runs go to a tempfile.mkdtemp() folder that is deleted afterwards. Single process, 1 thread, < 1 GB RAM.

Independent sources used:
  * only with --use-frozen-yahoo: Yahoo Finance daily closes already on disk from earlier rounds
    (data/clean/y3_daily_close / y3_daily_adjclose, stk_ret_d), i.e. a different vendor pipeline than SqueezeMetrics /
    Cboe (the 2026-12-30 y3 row is an intraday snapshot and is excluded). Yahoo data are frozen and not used for new
    analysis, so these cross-checks are skipped by default and marked provisional when run;
  * dated third-party documents found by web search (AP market wrap, Investing.com history quoted in a dated listing,
    a dated 2020 blog post about GEX); quotes and URLs are in the private file data/private_results/D2V_web_evidence.json (collected by hand,
    not by this script; index levels stay out of the repository);
  * an older Cboe download (data/raw/other, 2026-12-30) as a vintage check.
  FRED (fred.stlouisfed.org) and the Wayback Machine (web.archive.org) could not be reached through the session proxy
  (connection reset / HTTP/2 INTERNAL_ERROR), and Cboe's delayed-quotes chart API (cdn-api.cboe.com/api/global/
  delayed_quotes/...) answers automated clients with a Cloudflare 403, so they were not used.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))  # the D2 fetchers (trusted project code) are imported for the update-mode test
from data_terms import DataTermsBlocked, check_fetch_allowed, get_checked, private_path  # noqa: E402

CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache_D2V"
RESULTS = ROOT / "results"
OUT_NAME = "D2V_data_check.json"
PUBLIC_DIRS = (ROOT / "results", ROOT / "report")      # hand-redacted public snapshots: never written by this script
YAHOO_NOTE = "Yahoo data are frozen and not used for new analysis"
USE_FROZEN_YAHOO = False      # set by --use-frozen-yahoo in main(): run the Yahoo cross-checks (provisional)
ET = ZoneInfo("America/New_York")
UA = "research-script/1.0"
SEED = 20270101
N_SPOT = 25

# News quotes of index levels (S&P 500 and VIX closes, collected by hand on 2027-01-01) are kept in a private
# file: DATA_LICENSES rule 6 keeps index levels out of the repository. Without that file the checks that use them
# are skipped.
WEB_EVIDENCE_FILE = ROOT / "data" / "private_results" / "D2V_web_evidence.json"
WEB_EVIDENCE = {
    "sp500_close": [],
    "vix_close": [],
    "gex_record": {
        "quote": "Today (Oct 13th), the GEX had its highest reading EVER.",
        "post_time": "14 Oct 2020 6:11:58 AM (time zone not stated)",
        "source": "Slope of Hope blog post 'GEX ATH GTFO'",
        "url": "https://slopeofhope.com/?p=188145",
        "use": "independent, dated statement: the 2020-10-13 row must be a running maximum of GEX, and it was public before the 2020-10-14 open"
    },
}
if WEB_EVIDENCE_FILE.exists():
    WEB_EVIDENCE.update({k: v for k, v in json.loads(WEB_EVIDENCE_FILE.read_text()).items()
                         if k in ("sp500_close", "vix_close")})

# Fields of the private output that must not be copied to the public results/ copy (see the module docstring):
# object path ('[]' = every item of a list, '*' = every value of a dict) -> keys. --check-public lists any of them
# found in a file. They are the fields of data_terms_redaction.removed in the public copy that this script writes.
PRIVATE_ONLY_FIELDS = {
    "independent_sources.web_evidence.sp500_close[]": ("value",),
    "independent_sources.web_evidence.vix_close[]": ("close", "low", "high"),
    "spot_checks.gex_dix_price_vs_yahoo_GSPC.random_spot_checks[]": ("squeezemetrics", "yahoo_GSPC"),
    "spot_checks.gex_dix_price_vs_yahoo_GSPC.published_closes_in_third_party_documents[]": (
        "published_close", "squeezemetrics", "yahoo_y3"),
    "spot_checks.cboe_closes_vs_yahoo.*": ("worst",),
    "spot_checks.cboe_closes_vs_yahoo.*.random_spot_checks[]": ("cboe", "yahoo"),
    "spot_checks.cboe_closes_vs_yahoo.VIX_published_values_in_third_party_documents[]": (
        "published_close", "cboe_close", "yahoo_y3", "published_low_high", "cboe_low_high"),
    "spot_checks.gex_record_2020-10-13": ("gex_2020-10-13_bn", "previous_max_bn"),
    "timing.y3_2026-12-30_row": ("y3_GSPC", "official_close_AP", "squeezemetrics"),
    "timing.oi_lag_tests": ("rows_around_2025-01-09_closure",),
    "quality.putcall_row_2025-01-09": ("total_total_vol", "total_pc", "spx_total_vol", "median_total_vol_2024_2025",
                                       "total_vol_vs_median_2024_2025"),
    "quality.cboe_indices_d_single_day_flat_repeats.rows[]": ("value", "previous_close", "next_open", "next_close",
                                                              "yahoo_close", "next_open_vs_value_pct",
                                                              "next_close_vs_value_pct", "yahoo_vs_value_pct"),
    "quality.ranges": ("dix_min_max", "putcall_pc_max"),
    "quality.gex_one_day_spike_and_revert": ("examples_bn",),
}
# Lists of [date, run length, repeated value]: the public copy keeps [date, run length] only.
PRIVATE_ONLY_ROW_VALUES = ("quality.gex_dix_d_repeated_values.*",
                           "quality.cboe_indices_d_runs_of_3plus_identical_closes_after_cleaning.*",
                           "quality.cboe_putcall_d_runs_of_3plus_identical_values.*")


# ============================================================================ helpers
def _yahoo_skip() -> dict:
    return {"skipped": f"{YAHOO_NOTE}; pass --use-frozen-yahoo for the provisional cross-check on the frozen "
                       "round-3 Yahoo files"}


def _web_evidence_skip() -> dict | None:
    """Skip note for a check that needs the private web-evidence file; None when the file is there."""
    if WEB_EVIDENCE_FILE.exists():
        return None
    return {"skipped": "private web-evidence file missing (" + _rel(WEB_EVIDENCE_FILE) + ")"}


def _change_class(x) -> str | None:
    """Size class of a relative change x (0.05 = 5%), absolute value: 'equal', '< 5%', '5-20%' or '>= 20%'. A single
    value of this kind is a one-day change of the source, which the public copy may not hold."""
    if x is None or not np.isfinite(x):
        return None
    a = abs(float(x))
    if a == 0:
        return "equal"
    return "< 5%" if a < 0.05 else ("5-20%" if a < 0.20 else ">= 20%")


def _pct_bound(x: float) -> str:
    """'below X%' with X = x in percent rounded up to one significant digit (0.0035 -> 'below 0.4%'); 'at most X%'
    when x equals X. A bound, not the value."""
    p = abs(float(x)) * 100
    if p == 0:
        return "0%"
    e = int(np.floor(np.log10(p)))
    m = int(np.ceil(round(p / 10 ** e, 9)))
    if m == 10:
        m, e = 1, e + 1
    b = m * 10.0 ** e
    txt = f"{b:.{max(0, -e)}f}%"
    return ("below " if p < b else "at most ") + txt


def _closure_findings(rows: pd.DataFrame) -> dict:
    """Public-safe reading of the put/call rows around the 2025-01-09 closure, in words (no value, no ratio)."""
    try:
        v07, v09 = (float(rows.at[pd.Timestamp(d), "total_total_vol"]) for d in ("2025-01-07", "2025-01-09"))
        o09, o10 = (float(rows.at[pd.Timestamp(d), "total_total_oi"]) for d in ("2025-01-09", "2025-01-10"))
    except (KeyError, TypeError, ValueError):
        return {"skipped": "the rows 2025-01-07, 2025-01-09 and 2025-01-10 are not all in cboe_putcall_d"}
    tiny = v09 < 0.01 * v07
    flat = abs(o10 / o09 - 1) < 0.001
    return {"total_vol_2025-01-09_vs_2025-01-07": "below 1%" if tiny else "1% or more",
            "total_oi_row_2025-01-10_vs_row_2025-01-09": "within 0.1%" if flat else "more than 0.1% apart",
            "reading": ("total volume on the closure day (global-trading-hours index trading only) is tiny, and total "
                        "OI barely moves from the 2025-01-09 row to the 2025-01-10 row, as expected if OI dated t is "
                        "the close of t-1" if tiny and flat else
                        "the closure day does not show the expected pattern (tiny volume, flat OI on the next row)")}


def _walk(rep: dict, path: str) -> list:
    """The objects at `path` in `rep` ('[]' = every item of a list, '*' = every value of a dict)."""
    objs = [rep]
    for part in path.split("."):
        nxt = []
        for o in objs:
            if part == "*":
                nxt += list(o.values()) if isinstance(o, dict) else []
                continue
            many = part.endswith("[]")
            v = o.get(part[:-2] if many else part) if isinstance(o, dict) else None
            if many:
                nxt += v if isinstance(v, list) else []
            elif v is not None:
                nxt.append(v)
        objs = nxt
    return objs


def public_copy_problems(rep: dict) -> list[str]:
    """Fields of PRIVATE_ONLY_FIELDS, and repeated values of PRIVATE_ONLY_ROW_VALUES, found in `rep` (a report meant
    for results/); an empty list if there are none. Text fields are not checked."""
    probs = []
    for path, keys in PRIVATE_ONLY_FIELDS.items():
        probs += [f"{path}.{k}" for o in _walk(rep, path) if isinstance(o, dict) for k in keys if k in o]
    for path in PRIVATE_ONLY_ROW_VALUES:
        rows = [r for o in _walk(rep, path) if isinstance(o, list) for r in o]
        probs += [f"{path} (repeated value in a row)" for r in rows
                  if isinstance(r, list) and len(r) > 2]
    return sorted(set(probs))


def public_target(path: Path) -> bool:
    """True if path lies under results/ or report/ (hand-redacted public snapshots this script must not overwrite)."""
    rp = Path(path).resolve()
    return any(rp == d.resolve() or d.resolve() in rp.parents for d in PUBLIC_DIRS)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date()) if o == o.normalize() else str(o)
    if isinstance(o, datetime):
        return o.isoformat()
    return o


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main_file_hashes() -> dict:
    files = [CLEAN / f for f in ("gex_dix_d.parquet", "cboe_indices_d.parquet", "cboe_indices_ohlc_d.parquet",
                                 "cboe_indices_meta.csv", "cboe_indices_flags.csv", "cboe_putcall_d.parquet")]
    files += [RAW / "squeezemetrics" / f for f in ("DIX.csv", "state.json", "first_seen.csv", "download_log.jsonl")]
    files += [RAW / "cboe_indices" / f for f in ("state.json", "download_log.jsonl", "VIX_History.csv")]
    files += [RAW / "cboe_putcall" / f for f in ("daily_manifest.json", "archive_state.json", "download_log.jsonl")]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files if p.exists()}


def sessions(start, end):
    from fetch_cboe_indices import nyse_sessions
    return nyse_sessions(start, end)


def load_yahoo():
    """Yahoo closes on disk (y3, built 2026-12-30 ~14:00 ET: the 2026-12-30 row is an intraday snapshot -> dropped)."""
    yc = pd.read_parquet(CLEAN / "y3_daily_close.parquet")
    ya = pd.read_parquet(CLEAN / "y3_daily_adjclose.parquet")
    yc = yc[yc.index < "2026-12-30"]
    ya = ya[ya.index < "2026-12-30"]
    return yc, ya


# ============================================================================ 1. spot checks against independent data
def spot_price_vs_yahoo(g: pd.DataFrame, yc: pd.DataFrame, rng) -> dict:
    y = yc["^GSPC"].dropna()
    s = g["price"]
    com = s.index.intersection(y.index)
    bp = (s.loc[com] / y.loc[com] - 1).abs() * 1e4
    pick = np.sort(rng.choice(len(com), N_SPOT, replace=False))
    spots = [{"date": com[i], "squeezemetrics": float(s.loc[com[i]]), "yahoo_GSPC": round(float(y.loc[com[i]]), 4),
              "abs_diff_bp": round(float(bp.iloc[i]), 4)} for i in pick]
    shift = {}
    for k in (-1, 1):
        ys = y.shift(k).reindex(com)
        shift[str(k)] = float(((s.loc[com] / ys - 1).abs() * 1e4).median())
    web = []
    for e in WEB_EVIDENCE["sp500_close"]:
        d = pd.Timestamp(e["date"])
        v = float(s.get(d, np.nan))
        web.append({"date": e["date"], "published_close": e["value"], "squeezemetrics": v,
                    "yahoo_y3": None if d not in yc.index else float(yc.loc[d, "^GSPC"]),
                    "match": bool(abs(v - e["value"]) < 0.006), "source": e["source"], "urls": e["urls"]})
    big = bp[bp > 5].round(2)
    return {"n_common": int(len(com)), "share_within_1bp": float((bp <= 1).mean()),
            "median_abs_bp": float(bp.median()), "n_over_5bp": int(len(big)),
            "dates_over_5bp": {str(k.date()): v for k, v in big.items()},
            "median_abs_bp_if_yahoo_shifted": shift, "random_spot_checks": spots,
            "n_spot_within_1bp": int(sum(x["abs_diff_bp"] <= 1 for x in spots)),
            "published_closes_in_third_party_documents": _web_evidence_skip() or web}


def spot_cboe_vs_yahoo(ohlc: pd.DataFrame, yc: pd.DataFrame, rng) -> dict:
    out = {}
    pairs = {"VIX": "^VIX", "VIX3M": "^VIX3M", "VIX9D": "^VIX9D", "VVIX": "^VVIX", "VXN": "^VXN"}
    close = ohlc["CLOSE"]
    for sym, yt in pairs.items():
        c = close[sym].dropna()
        y = yc[yt].dropna()
        com = c.index.intersection(y.index)
        rel = (c.loc[com] / y.loc[com] - 1).abs()
        pick = np.sort(rng.choice(len(com), N_SPOT, replace=False))
        spots = [{"date": com[i], "cboe": float(c.loc[com[i]]), "yahoo": round(float(y.loc[com[i]]), 4),
                  "abs_rel_diff_pct": round(100 * float(rel.iloc[i]), 4)} for i in pick]
        worst = rel.sort_values(ascending=False).head(6)
        out[sym] = {"n_common": int(len(com)), "share_within_0.05pct": float((rel <= 5e-4).mean()),
                    "n_diff_over_1pct": int((rel > 0.01).sum()),
                    "worst": {str(d.date()): [float(c.loc[d]), round(float(y.loc[d]), 2)] for d in worst.index},
                    "yahoo_dates_not_in_cboe": [str(d.date()) for d in y.index.difference(c.index)
                                                if d >= c.index.min()][:12],
                    "random_spot_checks": spots,
                    "n_spot_within_0.05pct": int(sum(x["abs_rel_diff_pct"] <= 0.05 for x in spots))}
    web = []
    v = ohlc.xs("VIX", axis=1, level="symbol")
    for e in WEB_EVIDENCE["vix_close"]:
        d = pd.Timestamp(e["date"])
        row = v.loc[d] if d in v.index else None
        rec = {"date": e["date"], "published_close": e["close"], "cboe_close": None if row is None else float(row["CLOSE"]),
               "yahoo_y3": None if d not in yc.index else round(float(yc.loc[d, "^VIX"]), 2), "source": e["source"]}
        if "low" in e and row is not None:
            rec.update({"published_low_high": [e["low"], e["high"]], "cboe_low_high": [float(row["LOW"]), float(row["HIGH"])]})
        rec["match_cboe"] = bool(row is not None and abs(float(row["CLOSE"]) - e["close"]) < 0.006)
        web.append(rec)
    out["VIX_published_values_in_third_party_documents"] = _web_evidence_skip() or web
    return out


def vintage_check(ohlc: pd.DataFrame) -> dict:
    """Older Cboe copies (data/raw/other, downloaded 2026-12-30) vs the current D2 raw files."""
    from fetch_cboe_indices import parse_history
    out = {}
    for sym in ("VIX", "VIX3M", "VIX9D", "VVIX", "SKEW"):
        p_old, p_new = RAW / "other" / f"{sym}_History.csv", RAW / "cboe_indices" / f"{sym}_History.csv"
        if not (p_old.exists() and p_new.exists()):
            continue
        a, b = parse_history(p_old.read_bytes(), sym), parse_history(p_new.read_bytes(), sym)
        com = a.index.intersection(b.index)
        ch = int((~np.isclose(a.loc[com, "CLOSE"], b.loc[com, "CLOSE"], atol=1e-9, equal_nan=True)).sum())
        out[sym] = {"common_dates": int(len(com)), "changed_closes": ch,
                    "dates_only_in_new": [str(d.date()) for d in b.index.difference(a.index)]}
    return out


def raw_to_clean_identity(g, ohlc, clean, flags, pc, rng) -> dict:
    """Re-parse the raw files with independent code and compare N_SPOT random values per series with the clean panels."""
    out = {}
    # --- DIX.csv
    raw = pd.read_csv(RAW / "squeezemetrics" / "DIX.csv")
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date")
    res = {}
    for c in ("price", "dix", "gex"):
        pick = rng.choice(len(raw), N_SPOT, replace=False)
        d = raw.index[pick]
        res[c] = {"n": N_SPOT, "n_equal": int(np.isclose(raw.loc[d, c].values, g.loc[d, c].values, rtol=1e-12).sum()),
                  "full_column_equal": bool(np.allclose(raw[c].values, g[c].reindex(raw.index).values, rtol=1e-12))}
    out["gex_dix_d"] = res
    # --- Cboe index CSVs (as-published CLOSE, and the research-cleaned value or a flag explaining the change)
    fl = flags.copy()
    fl["date"] = pd.to_datetime(fl["date"])
    flagged = set(zip(fl["symbol"], fl["date"]))
    res = {}
    for sym in clean.columns:
        txt = (RAW / "cboe_indices" / f"{sym}_History.csv").read_text()
        df = pd.read_csv(io.StringIO(txt), dtype=str)
        df.columns = [c.strip().upper() for c in df.columns]
        df["DATE"] = pd.to_datetime(df["DATE"].str.strip(), format="%m/%d/%Y")
        vcol = "CLOSE" if "CLOSE" in df.columns else [c for c in df.columns if c != "DATE"][0]
        df = df.drop_duplicates("DATE", keep="last").set_index("DATE")
        x = pd.to_numeric(df[vcol].str.strip(), errors="coerce")
        x = x[x.index.isin(clean.index)]
        pick = rng.choice(len(x), min(N_SPOT, len(x)), replace=False)
        d = x.index[pick]
        pub = ohlc[("CLOSE", sym)].reindex(d)
        cl = clean[sym].reindex(d)
        eq_pub = np.isclose(x.loc[d].values, pub.values, equal_nan=True) | ((x.loc[d].values <= 0) & pub.isna().values)
        eq_cl = np.isclose(x.loc[d].values, cl.values, equal_nan=True) | np.array([(sym, t) in flagged for t in d])
        full_pub = x.reindex(ohlc.index).dropna()
        diff_pub = ~np.isclose(full_pub.values, ohlc[("CLOSE", sym)].reindex(full_pub.index).values, equal_nan=False)
        diff_pub &= ~(full_pub.values <= 0)
        res[sym] = {"n": int(len(d)), "n_equal_as_published": int(eq_pub.sum()), "n_equal_or_flagged_clean": int(eq_cl.sum()),
                    "full_history_mismatches_as_published": int(diff_pub.sum())}
    out["cboe_indices"] = {"per_symbol": res,
                           "all_symbols_all_spots_ok": bool(all(v["n_equal_as_published"] == v["n"] and
                                                                v["n_equal_or_flagged_clean"] == v["n"] for v in res.values())),
                           "total_full_history_mismatches": int(sum(v["full_history_mismatches_as_published"] for v in res.values()))}
    # --- put/call: JSON era (independent parser) + CSV era
    res = {}
    js_dates = sorted(p for p in (RAW / "cboe_putcall" / "daily").glob("20??/*.json"))
    pick = rng.choice(len(js_dates), N_SPOT, replace=False)
    n_ok = n_tot = 0
    bad = []
    for i in pick:
        p = js_dates[i]
        d = pd.Timestamp(p.stem)
        js = json.loads(p.read_text())
        sec = {k.upper(): {r["name"].upper(): r for r in v} for k, v in js.items() if k != "ratios"}
        def get(s, kind, side):
            return float(sec[s][kind][side])
        parts = ["INDEX OPTIONS", "EXCHANGE TRADED PRODUCTS", "EQUITY OPTIONS"]
        spx = [k for k in sec if k.startswith("SPX + SPXW")][0]
        checks = {
            "total_total_vol": sum(get(s, "VOLUME", "total") for s in parts),
            "total_put_oi": sum(get(s, "OPEN INTEREST", "put") for s in parts),
            "equity_pc": get("EQUITY OPTIONS", "VOLUME", "put") / get("EQUITY OPTIONS", "VOLUME", "call"),
            "index_call_vol": get("INDEX OPTIONS", "VOLUME", "call"),
            "etp_total_oi": get("EXCHANGE TRADED PRODUCTS", "OPEN INTEREST", "total"),
            "vix_put_vol": get("CBOE VOLATILITY INDEX (VIX)", "VOLUME", "put"),
            "spx_pc": get(spx, "VOLUME", "put") / get(spx, "VOLUME", "call"),
            "index_etp_total_vol": get("INDEX OPTIONS", "VOLUME", "total") + get("EXCHANGE TRADED PRODUCTS", "VOLUME", "total"),
        }
        for k, v in checks.items():
            n_tot += 1
            if np.isclose(v, pc.loc[d, k], rtol=1e-12):
                n_ok += 1
            else:
                bad.append((str(d.date()), k, v, float(pc.loc[d, k])))
    res["json_era"] = {"files": N_SPOT, "values_checked": n_tot, "values_equal": n_ok, "mismatches": bad[:10]}
    # CSV era: equity / total / spx / vix volumes from the newer CSVs (2006-11..2019-10), index_etp from the archive
    def read_csv_vol(name):
        lines = (RAW / "cboe_putcall" / "archive" / f"{name}.csv").read_bytes().decode("latin-1").splitlines()
        h = next(i for i, l in enumerate(lines) if re.match(r"\s*(DATE|Date|Trade_date)\s*,", l))
        df = pd.read_csv(io.StringIO("\n".join(lines[h:])), dtype=str)
        df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
        df.columns = [c.strip() for c in df.columns]
        df.index = pd.to_datetime(df.iloc[:, 0].str.strip(), format="%m/%d/%Y", errors="coerce")
        df = df[df.index.notna()]
        return df.iloc[:, 1:].apply(lambda s: pd.to_numeric(s.str.replace(",", "").str.strip(), errors="coerce"))
    n_ok = n_tot = 0
    bad = []
    for name, prod, colmap in (("equitypc", "equity", {"CALL": "call_vol", "PUT": "put_vol"}),
                               ("totalpc", "total", {"CALLS": "call_vol", "PUTS": "put_vol"}),
                               ("spxpc", "spx", {"SPX Call Volume": "call_vol", "SPX Put Volume": "put_vol"}),
                               ("vixpc", "vix", {"VIX Call Volume": "call_vol", "VIX Put Volume": "put_vol"}),
                               ("equitypcarchive", "equity", {"Equity Call Volume": "call_vol", "Equity Put Volume": "put_vol"})):
        df = read_csv_vol(name)
        df = df[~df.index.duplicated(keep="last")]
        src_prefix = f"csv_{name}_"
        rows = pc.index[pc[f"source_{prod}"].astype(str).str.startswith(src_prefix)]
        rows = rows.intersection(df.index)
        if len(rows) == 0:
            continue
        pick = rng.choice(len(rows), min(N_SPOT, len(rows)), replace=False)
        for d in rows[pick]:
            for col, k in colmap.items():
                n_tot += 1
                v = float(df.loc[d, col])
                if np.isclose(v, pc.loc[d, f"{prod}_{k}"]):
                    n_ok += 1
                else:
                    bad.append((str(d.date()), f"{prod}_{k}", v, float(pc.loc[d, f"{prod}_{k}"])))
            n_tot += 1
            pcv = float(df.loc[d, list(colmap)[1]]) / float(df.loc[d, list(colmap)[0]])
            if np.isclose(pcv, pc.loc[d, f"{prod}_pc"]):
                n_ok += 1
            else:
                bad.append((str(d.date()), f"{prod}_pc", pcv, float(pc.loc[d, f"{prod}_pc"])))
    res["csv_era"] = {"values_checked": n_tot, "values_equal": n_ok, "mismatches": bad[:10]}
    # 1995-2003 ratio-only archive
    r = read_csv_vol("pcratioarchive")
    rows = pc.index[pc["source_total"].astype(str).str.startswith("csv_pcratioarchive")].intersection(r.index)
    pick = rng.choice(len(rows), min(N_SPOT, len(rows)), replace=False)
    eq = [np.isclose(float(r.loc[d].iloc[0]), pc.loc[d, "total_pc"]) for d in rows[pick]]
    res["ratio_archive_1995_2003"] = {"values_checked": len(eq), "values_equal": int(sum(eq))}
    out["cboe_putcall_d"] = res
    return out


def dix_event_signatures(g: pd.DataFrame) -> dict:
    """Mean DIX deviation on rows around expiry days, relative to the average of rows t-5..t-2 and t+3..t+6 and net
    of the weekday mean (Monday rows are 0.4 pp low, Friday rows 0.4 pp high). Shows on which ROW an event's
    footprint appears."""
    d = g["dix"].dropna()
    idx = d.index
    pos = {t: i for i, t in enumerate(idx)}
    wk = (d - d.rolling(21, center=True).mean()).groupby(idx.weekday).mean()

    def third_fridays(months):
        out = []
        for y in range(idx[0].year, idx[-1].year + 1):
            for m in months:
                f = pd.Timestamp(y, m, 1)
                f += pd.Timedelta(days=(4 - f.weekday()) % 7 + 14)
                while f not in pos and f > idx[0]:
                    f -= pd.Timedelta(days=1)
                if f in pos:
                    out.append(f)
        return out

    def stat(events):
        rows = {-1: [], 0: [], 1: []}
        for t in events:
            i = pos[t]
            if i < 6 or i + 7 >= len(idx):
                continue
            base = np.r_[d.values[i - 5:i - 1], d.values[i + 3:i + 7]].mean()
            for k in rows:
                rows[k].append(d.values[i + k] - base - wk[idx[i + k].weekday()])
        return {"n": len(rows[0]), **{f"row_{'t' if k == 0 else f't{k:+d}'}": {
            "mean_pp": round(float(np.mean(v)) * 100, 3),
            "t": round(float(np.mean(v) / np.std(v, ddof=1) * np.sqrt(len(v))), 1)} for k, v in rows.items()}}

    return {"weekday_mean_deviation_pp": {["Mon", "Tue", "Wed", "Thu", "Fri"][k]: round(float(v) * 100, 3)
                                          for k, v in wk.items()},
            "quad_witching_friday": stat(third_fridays([3, 6, 9, 12])),
            "monthly_opex_friday": stat(third_fridays([1, 2, 4, 5, 7, 8, 10, 11]))}


def alignment_tests(g, clean, pc, ya) -> dict:
    """Date-label check against independent Yahoo prices: the daily change of each series must co-move with the
    underlying's return of the SAME session (k=0) more than with the previous (k=-1) or next (k=+1) session.
    corr(dX_t, r_{t+k}) on each series' own observation dates; dX = change of log level (level change for GEX, DIX,
    COR*, SKEW); r = Yahoo close-to-close log return of the underlying (adjusted closes). For implied-vol indices a
    second test uses |r| (vol rises with large moves of either sign), which is the relevant link for bonds / gold.
    A strong k=+1 correlation would mean the series dated t already contains session t+1 information (look-ahead)."""
    stk = np.log1p(pd.read_parquet(CLEAN / "stk_ret_d.parquet", columns=["GS", "IBM", "GOOG"]))
    def ret(u):
        if u.startswith("stk_"):
            x = stk[u[4:]].dropna()
            return x
        s = ya[u].dropna()
        s = s[s > 0]
        return np.log(s).diff().dropna()
    under = {"VIX": "^GSPC", "VIX9D": "^GSPC", "VIX3M": "^GSPC", "VIX6M": "^GSPC", "VIX1Y": "^GSPC", "VIX1D": "^GSPC",
             "VVIX": "^GSPC", "SKEW": "^GSPC", "VXN": "^NDX", "RVX": "^RUT", "VXD": "^DJI", "OVX": "USO", "GVZ": "GLD",
             "COR1M": "^GSPC", "COR3M": "^GSPC", "COR6M": "^GSPC", "COR9M": "^GSPC", "COR1Y": "^GSPC", "COR10D": "^GSPC",
             "COR30D": "^GSPC", "COR90D": "^GSPC", "DSPX": "^GSPC", "VIXEQ": "^GSPC", "VXTLT": "TLT", "VXEEM": "EEM",
             "VXEFA": "EFA", "VXEWZ": "EWZ", "VXFXI": "FXI", "VXGDX": "GDX", "VXSLV": "SLV", "VXAPL": "AAPL",
             "VXAZN": "AMZN", "VXGOG": "stk_GOOG", "VXGS": "stk_GS", "VXIBM": "stk_IBM", "PUT": "^GSPC", "BXM": "^GSPC",
             "VXTH": "^GSPC"}
    level_change = {"COR1M", "COR3M", "COR6M", "COR9M", "COR1Y", "COR10D", "COR30D", "COR90D", "SKEW"}
    vol_like = set(under) - {"PUT", "BXM", "VXTH", "SKEW"} - level_change
    series = {}
    for sym, u in under.items():
        x = clean[sym].dropna()
        dx = x.diff() if sym in level_change else np.log(x[x > 0]).diff()
        series[f"cboe_indices_d.{sym}"] = (dx, u, "ret")
        if sym in vol_like:
            series[f"cboe_indices_d.{sym} (vs |r|)"] = (dx, u, "absret")
    series["gex_dix_d.price"] = (np.log(g["price"]).diff(), "^GSPC", "ret")
    series["gex_dix_d.gex"] = (g["gex"].diff(), "^GSPC", "ret")
    series["gex_dix_d.dix"] = (g["dix"].diff(), "^GSPC", "ret")
    q = pc.drop(index=pd.Timestamp("2025-01-09"), errors="ignore")
    for p in ("total", "equity", "index_etp", "index", "etp", "vix", "spx"):
        x = q[f"{p}_pc"].dropna()
        series[f"cboe_putcall_d.{p}_pc"] = (np.log(x[x > 0]).diff(), "^GSPC", "ret")
        v = q[f"{p}_total_vol"].dropna()
        lv = np.log(v[v > 0])
        series[f"cboe_putcall_d.{p}_total_vol (detrended log volume vs |r|)"] = (lv - lv.rolling(21, min_periods=10).mean(), "^GSPC", "absret")
    out = {}
    for name, (dx, u, kind) in series.items():
        r = ret(u)
        if kind == "absret":
            r = r.abs()
        rr = pd.DataFrame({"r": r, "r_prev": r.shift(1), "r_next": r.shift(-1)})
        df = pd.concat([dx.rename("x"), rr], axis=1, join="inner").replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) < 100:
            out[name] = {"n": int(len(df))}
            continue
        c0, cm, cp = df.x.corr(df.r), df.x.corr(df.r_prev), df.x.corr(df.r_next)
        peak = abs(c0) >= max(abs(cm), abs(cp)) and abs(c0) > 0.1
        clear = peak and abs(c0) > 2 * max(abs(cm), abs(cp))
        if kind == "absret":   # |returns| are autocorrelated: require the same-session peak to stand out
            peak = c0 > max(cm, cp) and c0 > 0.05
            clear = c0 > max(cm, cp) + 0.05
        out[name] = {"underlying": u, "test": "dX vs |r|" if kind == "absret" else "dX vs r", "n": int(len(df)),
                     "corr_same_session": round(c0, 3), "corr_previous_session": round(cm, 3),
                     "corr_next_session": round(cp, 3), "same_session_peak": bool(peak), "clear": bool(clear),
                     "next_session_abs_corr_over_0.15": bool(abs(cp) > 0.15)}
    tested = {k: v for k, v in out.items() if "clear" in v}
    return {"per_series": out, "n_tests": len(tested),
            "n_same_session_peak": sum(v["same_session_peak"] for v in tested.values()),
            "n_clear": sum(v["clear"] for v in tested.values()),
            "no_same_session_peak": [k for k, v in tested.items() if not v["same_session_peak"]],
            "any_next_session_abs_corr_over_0.15": [k for k, v in tested.items() if v["next_session_abs_corr_over_0.15"]],
            "dix_detail": dix_detail_checks(g)}


def dix_detail_checks(g) -> dict:
    """DIX level cross-correlogram against the S&P 500 return from the same SqueezeMetrics file (no Yahoo data)."""
    # DIX level cross-correlogram (S&P 500 return from the same file, verified against AP / Yahoo)
    rr = np.log(g["price"]).diff()
    dev = g["dix"] - g["dix"].rolling(21).mean()
    dd = g["dix"].diff()
    dix_detail = {"corr_dix_deviation_t_with_r_t+k": {k: round(float(dev.corr(rr.shift(-k))), 3) for k in range(-3, 4)},
                  "corr_dDIX_t_with_r_t+k_by_period": {f"{a}-{b}": {k: round(float(dd[a:b].corr(rr.shift(-k)[a:b])), 3)
                                                                    for k in (-2, -1, 0, 1, 2)}
                                                       for a, b in (("2011", "2015"), ("2016", "2020"), ("2021", "2026"))}}
    dix_detail["event_signatures_weekday_adjusted"] = dix_event_signatures(g)
    dix_detail["reading"] = ("dDIX_t moves most with the PREVIOUS session's return (+0.29) and against the same "
                             "session's (-0.16), in every sub-period; nothing at t+1 (no look-ahead sign). Either "
                             "DIX(t) is session t's FINRA print with a lagged reaction to r(t-1), or it is session "
                             "t-1's print (one session older than labelled). FINRA files were not accessed (terms), "
                             "so the two cannot be told apart here; the 18:10-18:40 ET publication window and the "
                             "quad-witching spike on the expiry-Friday row favour the first. Either way using "
                             "DIX(t) from the next session is look-ahead free; the same-day -0.16 is not a forecast.")
    return dix_detail


def gex_record_check(g) -> dict:
    d = pd.Timestamp("2020-10-13")
    prev_max = g["gex"][:d - pd.Timedelta(days=1)].max()
    return {"claim": WEB_EVIDENCE["gex_record"]["quote"], "source": WEB_EVIDENCE["gex_record"]["url"],
            "post_time": WEB_EVIDENCE["gex_record"]["post_time"],
            "gex_2020-10-13_bn": float(g.loc[d, "gex"] / 1e9), "previous_max_bn": float(prev_max / 1e9),
            "previous_max_date": str(g["gex"][:d - pd.Timedelta(days=1)].idxmax().date()),
            "row_2020-10-13_is_new_record": bool(g.loc[d, "gex"] > prev_max),
            "neighbour_rows_are_records": {str(x.date()): bool(g.loc[x, "gex"] > g["gex"][:x - pd.Timedelta(days=1)].max())
                                           for x in g.loc["2020-10-09":"2020-10-15"].index if x != d}}


# ============================================================================ 2. publication timing
def timing_checks(g, pc) -> dict:
    out = {}
    # SqueezeMetrics: Last-Modified of the served file
    st = json.loads((RAW / "squeezemetrics" / "state.json").read_text())
    lm = parsedate_to_datetime(st["last_modified"]).astimezone(ET)
    out["squeezemetrics_last_modified"] = {"http": st["last_modified"], "et": lm.isoformat(), "newest_row": st["newest_date"],
                                           "note": "Last-Modified is the time of the LATEST change of the file: the "
                                                   "2026-12-31 row was online by 18:24 ET at the latest (an upper bound "
                                                   "on its first availability for that day, not a lower bound)"}
    docs_txt = CACHE / "terms" / "squeezemetrics_docs.txt"
    if docs_txt.exists():
        t = docs_txt.read_text()
        out["squeezemetrics_docs_quotes_relevant_to_timing"] = [q for q in (
            "DATE names the market session, not a guarantee that every field was available at that session's close.",
            "Publication can be delayed; an unchanged response is not the end of that day's attempts.",
            "If no new row appears that evening, retain the last good file and try again the next market day.",
            "A completed historical file is not automatically a record of what was knowable at every earlier decision time.",
            "choose a first check between 6:10 and 6:40 p.m. Eastern Time")
            if re.sub(r"\s+", " ", q) in re.sub(r"\s+", " ", t)]
    out["gex_record_blog_timing"] = ("a blog post time-stamped 2020-10-14 06:11 AM discussed the 2020-10-13 GEX row, "
                                     "so that row was public before the 2020-10-14 open (consistent with evening-of-t "
                                     "publication)")
    # Cboe index files: Last-Modified -> ET, hours after the session date
    st = json.loads((RAW / "cboe_indices" / "state.json").read_text())
    lm = {}
    for sym, s in st.items():
        t = parsedate_to_datetime(s["last_modified"]).astimezone(ET)
        lm[sym] = t.strftime("%Y-%m-%d %H:%M ET")
    out["cboe_index_last_modified_et"] = {"values": lm, "distinct": sorted(set(lm.values())),
                                          "note": "all for the 2026-12-31 row (EST, UTC-5). Upper bounds on first "
                                                  "availability; the official close is also disseminated live at "
                                                  "16:15 ET by market-data feeds"}
    # put/call JSON Last-Modified, DST-aware
    man = json.loads((RAW / "cboe_putcall" / "daily_manifest.json").read_text())
    rows = []
    for k, v in man.items():
        if v.get("status") == "ok" and v.get("last_modified"):
            t = parsedate_to_datetime(v["last_modified"]).astimezone(ET).replace(tzinfo=None)
            rows.append((pd.Timestamp(k), t, (pd.Timestamp(t) - pd.Timestamp(k)).total_seconds() / 3600))
    df = pd.DataFrame(rows, columns=["date", "lm_et", "h"]).set_index("date").sort_index()
    live = df[df.h < 72]
    same = live[live.h < 24]
    after_open = live[live.h >= 24 + 9.5]
    out["putcall_json_last_modified"] = {
        "files": int(len(df)), "regenerated_in_aug_2024": int(((df.lm_et >= "2024-08-01") & (df.lm_et < "2024-09-01") &
                                                               (df.index < "2024-07-01")).sum()),
        "live_files": int(len(live)), "first_live": str(live.index.min().date()),
        "share_last_modified_same_evening": round(float((live.h < 24).mean()), 4),
        "hour_et_quantiles_same_evening": {str(k): round(v, 3) for k, v in same.h.quantile([0, .05, .5, .95, 1]).items()},
        "median_hour_by_month (DST check)": {int(k): round(v, 2) for k, v in same.groupby(same.index.month).h.median().items()},
        "files_last_written_after_0930_et_next_day": {str(d.date()): str(t) for d, t in after_open.lm_et.items()},
        "earliest_hour_et": round(float(live.h.min()), 3)}
    # open-interest lag: VIX monthly expirations (Wednesday AM settlement; last trade Tuesday)
    q = pc.drop(index=pd.Timestamp("2025-01-09"), errors="ignore")
    sess = sessions("2019-01-01", "2027-03-31")

    def third_friday(y, m):
        d = pd.Timestamp(y, m, 15)
        return d + pd.Timedelta(days=(4 - d.weekday()) % 7)

    def prev_session(d):
        while d not in sess:
            d -= pd.Timedelta(days=1)
        return d

    vix_exp, spx_exp = [], []
    for y in range(2019, 2027):
        for m in range(1, 13):
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            tf_next = prev_session(third_friday(ny, nm))  # SPX monthly expiry of next month (holiday -> Thursday)
            vix_exp.append(prev_session(tf_next - pd.Timedelta(days=30)))
            spx_exp.append(prev_session(third_friday(y, m)))

    def drop_test(col, exps):
        o = q[col].dropna()
        dl = np.log(o).diff()
        a, b = [], []
        for e in exps:
            if e in o.index and o.index.get_loc(e) + 1 < len(o):
                i = o.index.get_loc(e)
                a.append(dl.iloc[i])
                b.append(dl.iloc[i + 1])
        a, b = np.array(a), np.array(b)
        return {"n_expirations": int(len(a)), "median_dlogOI_on_expiration_row": round(float(np.nanmedian(a)), 4),
                "median_dlogOI_on_next_session_row": round(float(np.nanmedian(b)), 4),
                "share_drop_larger_on_next_row": round(float(np.mean(b < a)), 3)}

    out["oi_lag_tests"] = {
        "logic": "expiring contracts leave open interest after expiry. If OI stored at t is as of the close of t-1, "
                 "the drop appears in the row AFTER the expiration session; if as of the close of t, in the "
                 "expiration row itself",
        "vix_monthly_wednesday_expirations": drop_test("vix_total_oi", [e for e in vix_exp if e >= pd.Timestamp("2019-10-10")]),
        "spx_monthly_third_friday": drop_test("spx_total_oi", [e for e in spx_exp if e >= pd.Timestamp("2019-10-10")]),
        "equity_monthly_third_friday": drop_test("equity_total_oi", [e for e in spx_exp if e >= pd.Timestamp("2019-10-10")])}
    rows = pc.loc["2025-01-07":"2025-01-13", ["total_total_vol", "total_total_oi", "spx_total_oi"]]
    out["oi_lag_tests"]["rows_around_2025-01-09_closure"] = rows.to_dict(orient="index")   # private copy only
    out["oi_lag_tests"]["closure_2025-01-09_findings"] = _closure_findings(rows)          # public-safe reading
    # GEX open-interest snapshot: regression of daily GEX change on SPX call / put OI changes (Cboe JSON)
    import statsmodels.api as sm
    df = pd.DataFrame({"gex": g["gex"] / 1e9, "px": g["price"]}).join(q[["spx_call_oi", "spx_put_oi"]], how="inner").dropna()
    df["dgex"] = df.gex.diff()
    df["ret"] = np.log(df.px).diff()
    df["dC_stored_t"] = df.spx_call_oi.diff() / 1e6   # OI change close t-2 -> close t-1
    df["dP_stored_t"] = df.spx_put_oi.diff() / 1e6
    df["dC_stored_t+1"] = df["dC_stored_t"].shift(-1)  # OI change close t-1 -> close t (trading on day t)
    df["dP_stored_t+1"] = df["dP_stored_t"].shift(-1)
    df = df.dropna()
    X = sm.add_constant(pd.concat([df[["dC_stored_t", "dP_stored_t", "dC_stored_t+1", "dP_stored_t+1", "ret"]],
                                   df.ret.abs().rename("absret")], axis=1))
    m = sm.OLS(df.dgex, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    out["gex_oi_snapshot_regression"] = {
        "n": int(len(df)), "coef": {k: round(float(v), 3) for k, v in m.params.items()},
        "t": {k: round(float(v), 2) for k, v in m.tvalues.items()},
        "reading": "model sign pattern (calls +, puts -) appears on the OI change that ends at the close of t-1 "
                   "(stored t); the change over day t (stored t+1) has the opposite signs. Weakly consistent with "
                   "D2's inference that GEX(t) uses OI through the close of t-1; confounded by the expiration cycle "
                   "(inconclusive on Tue-Thu rows)."}
    # y3 intraday snapshot claim (frozen round-3 Yahoo file; only with --use-frozen-yahoo)
    if USE_FROZEN_YAHOO:
        y = pd.read_parquet(CLEAN / "y3_daily_close.parquet", columns=["^GSPC"])
        off = next((e["value"] for e in WEB_EVIDENCE["sp500_close"] if e["date"] == "2026-12-30"), None)  # AP wrap
    if USE_FROZEN_YAHOO and off is None:
        out["y3_2026-12-30_row"] = _web_evidence_skip() or {
            "skipped": "no 2026-12-30 close in the private web-evidence file (" + WEB_EVIDENCE_FILE.name + ")"}
    elif USE_FROZEN_YAHOO:
        # bp differences only: no index level in the output
        out["y3_2026-12-30_row"] = {
            "y3_GSPC_minus_official_bp": round((float(y.loc["2026-12-30", "^GSPC"]) / off - 1) * 1e4, 1),
            "squeezemetrics_minus_official_bp": round((float(g.loc["2026-12-30", "price"]) / off - 1) * 1e4, 1),
            "official_close_source": "AP"}
    else:
        out["y3_2026-12-30_row"] = _yahoo_skip()
    return out


# ============================================================================ 4. data quality
def stale_runs(s: pd.Series, min_len: int = 3) -> list:
    x = s.dropna()
    same = x.diff() == 0
    rid = (~same).cumsum()
    ln = same.groupby(rid).transform("sum") + 1
    starts = x.index[(ln >= min_len) & ~same]
    return [(str(d.date()), int(ln.loc[d]), float(x.loc[d])) for d in starts]


def robust_outliers(dx: pd.Series, k: float = 10.0) -> list:
    x = dx.replace([np.inf, -np.inf], np.nan).dropna()
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0:
        return []
    z = (x - med) / (1.4826 * mad)
    big = z[z.abs() > k].sort_values(key=np.abs, ascending=False)
    return [(str(d.date()), round(float(v), 1)) for d, v in big.head(8).items()] + ([("n_total", int(len(big)))] if len(big) else [])


def single_day_flat_repeats(ohlc: pd.DataFrame, clean: pd.DataFrame, yc: pd.DataFrame) -> dict:
    """Carry-forward rows that D2's stale-run filter (runs of >= 4) cannot see: a flat bar (raw OPEN = HIGH = LOW =
    CLOSE, stored with blank O/H/L in cboe_indices_ohlc_d) whose close equals the previous close, with genuine bars (HIGH > LOW) on both neighbouring sessions,
    and the value still present in the cleaned panel."""
    hits = []
    for sym in clean.columns:
        try:
            o, h, l, c = (ohlc[(f, sym)] for f in ("OPEN", "HIGH", "LOW", "CLOSE"))
        except KeyError:
            continue
        df = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna(subset=["c"])
        if len(df) < 3:
            continue
        # D2's OHLC panel blanks O/H/L when the raw bar is flat (raw CSV: O = H = L = C)
        flat = (df.o.isna() & df.h.isna() & df.l.isna()) | ((df.o == df.c) & (df.h == df.c) & (df.l == df.c))
        real = df.h > df.l
        rep = df.c == df.c.shift(1)
        m = flat & rep & real.shift(1, fill_value=False) & real.shift(-1, fill_value=False)
        for t in df.index[m]:
            if pd.isna(clean.at[t, sym]) if t in clean.index else True:
                continue
            i = df.index.get_loc(t)
            # value, previous_close, next_open, next_close and yahoo_close stay in the private copy; the public copy
            # keeps the flag and the size classes (the value equals the previous close, so the changes against it
            # are one-day changes of the panel)
            row = {"symbol": sym, "date": str(t.date()), "value": float(df.c.iloc[i]),
                   "previous_close": float(df.c.iloc[i - 1]), "next_open": float(df.o.iloc[i + 1]),
                   "next_close": float(df.c.iloc[i + 1])}
            ysym = "^" + sym
            if yc is not None and ysym in yc.columns and t in yc.index and pd.notna(yc.at[t, ysym]):
                row["yahoo_close"] = float(yc.at[t, ysym])
            row["equals_previous_close"] = bool(row["value"] == row["previous_close"])
            for k, name in (("next_open", "next_open_vs_value_class"), ("next_close", "next_close_vs_value_class"),
                            ("yahoo_close", "yahoo_vs_value_class")):
                if k in row:
                    row[name] = _change_class(row[k] / row["value"] - 1 if row["value"] else np.nan)
            hits.append(row)
    by_sym = {}
    for r in hits:
        by_sym[r["symbol"]] = by_sym.get(r["symbol"], 0) + 1
    # classes only: no index level and no one-day change in the note
    ex = next((r for r in hits if r["symbol"] == "VXN" and r["date"] == "2010-04-27"), None)
    if ex and "yahoo_close" in ex:
        eg = (f"; e.g. VXN 2010-04-27 equals the previous close while Yahoo's value is "
              f"{ex['yahoo_vs_value_class']} {'higher' if ex['yahoo_close'] > ex['value'] else 'lower'}"
              + (" and close to the next open" if abs(ex["yahoo_close"] / ex["next_open"] - 1) < 0.01 else ""))
    elif ex:
        eg = (f"; e.g. VXN 2010-04-27 equals the previous close while the next open is {ex['next_open_vs_value_class']} "
              f"{'higher' if ex['next_open'] > ex['value'] else 'lower'}")
    else:
        eg = " (a value equal to the previous close between two real sessions)"
    note = "single stale prints left in cboe_indices_d" + eg + ". D2's filter only removes runs of >= 4."
    if yc is None:
        note += " Yahoo closes not compared: " + YAHOO_NOTE + "."
    return {"n_rows": len(hits), "by_symbol": by_sym, "rows": hits, "note": note}


def quality_checks(g, clean, ohlc, flags, pc, yc) -> dict:
    out = {}
    for name, df in (("gex_dix_d", g), ("cboe_indices_d", clean), ("cboe_indices_ohlc_d", ohlc), ("cboe_putcall_d", pc)):
        cal = sessions(df.index.min(), df.index.max())
        out[f"{name}_calendar"] = {"rows": int(len(df)), "duplicate_dates": int(df.index.duplicated().sum()),
                                   "weekend_rows": int((df.index.weekday >= 5).sum()),
                                   "rows_not_nyse_sessions": [str(d.date()) for d in df.index.difference(cal)],
                                   "sessions_missing_as_rows": len(cal.difference(df.index))}
    # stale values
    st = {c: stale_runs(g[c], 2) for c in g.columns}
    out["gex_dix_d_repeated_values"] = st
    st = {}
    for c in clean.columns:
        runs = stale_runs(clean[c], 3)
        if runs:
            st[c] = runs[:6] + ([("n_runs", len(runs))] if len(runs) > 6 else [])
    out["cboe_indices_d_runs_of_3plus_identical_closes_after_cleaning"] = st
    out["cboe_indices_d_single_day_flat_repeats"] = single_day_flat_repeats(ohlc, clean, yc)
    st = {}
    for c in [c for c in pc.columns if c.endswith(("_vol", "_oi", "_pc")) and not c.startswith("source")]:
        runs = stale_runs(pc[c], 3)
        if runs:
            st[c] = runs[:4] + ([("n_runs", len(runs))] if len(runs) > 4 else [])
    out["cboe_putcall_d_runs_of_3plus_identical_values"] = st
    # outliers in daily changes (robust z > 10), reported not removed
    ol = {}
    ol["gex_dix_d.dix (level change)"] = robust_outliers(g["dix"].diff())
    ol["gex_dix_d.gex (level change)"] = robust_outliers(g["gex"].diff())
    for c in ("VIX", "VIX9D", "VIX1D", "VVIX", "SKEW", "COR1M", "DSPX", "VXD", "VXEFA", "VXSLV", "OVX"):
        ol[f"cboe_indices_d.{c} (dlog)"] = robust_outliers(np.log(clean[c]).diff())
    for c in ("total_pc", "equity_pc", "spx_pc", "vix_pc", "total_total_vol", "total_total_oi", "spx_total_oi"):
        ol[f"cboe_putcall_d.{c} (dlog)"] = robust_outliers(np.log(pc[c].where(pc[c] > 0)).diff())
    out["outliers_robust_z_gt_10"] = ol
    # value ranges / impossible values
    out["ranges"] = {
        "dix_min_max": [float(g.dix.min()), float(g.dix.max())],
        "cboe_nonpositive_after_cleaning": int((clean <= 0).sum().sum()),
        "putcall_negative_values": int((pc.select_dtypes("number") < 0).sum().sum()),
        "putcall_zero_call_volume_rows": {p: int((pc[f"{p}_call_vol"] == 0).sum()) for p in ("total", "equity", "index", "etp", "vix", "spx")},
        "putcall_pc_max": {p: [float(pc[f"{p}_pc"].max()), str(pc[f"{p}_pc"].idxmax().date())] for p in ("total", "equity", "index", "etp", "vix", "spx")},
    }
    # research-filter look-ahead: which cleaning actions need data after t
    fl = flags.copy()
    out["research_filter_lookahead"] = {
        "spike_filter_uses_t_plus_1": int(fl.reason.str.startswith("spike-and-revert").sum()),
        "stale_run_filter_uses_future_run_length": int(fl.reason.str.startswith("stale run").sum()),
        "note": "both filters decide whether value t is bad using later values (t+1 for spikes, the length of the run "
                "that continues after t for stale runs); D2 discloses this only for the spike filter. Real-time "
                "backtests should use cboe_indices_ohlc_d['CLOSE'] (or apply the filters causally)."}
    # non-session row kept in the put/call panel
    if pd.Timestamp("2025-01-09") in pc.index:
        r = pc.loc["2025-01-09"]
        # the single values and the median stay in the private copy: the median of an odd number of sessions is
        # itself one session's volume, and with the ratio it gives the 2025-01-09 volume. The public copy keeps
        # the bound in total_vol_vs_median_2024_2025_class.
        med = float(pc.loc["2024-07-01":"2025-06-30", "total_total_vol"].median())
        out["putcall_row_2025-01-09"] = {"total_total_vol": float(r.total_total_vol), "total_pc": float(r.total_pc),
                                         "spx_total_vol": float(r.spx_total_vol),
                                         "median_total_vol_2024_2025": med,
                                         "total_vol_vs_median_2024_2025_class": (
                                             _pct_bound(float(r.total_total_vol) / med) + " of the 2024-2025 median"
                                             if med > 0 else None),
                                         "note": "NYSE closed (national day of mourning); only GTH index trading. Kept "
                                                 "in cboe_putcall_d (dropped in the Cboe index panels)."}
    # additivity of the put/call product groups: total = index + etp + equity
    res = (pc["total_total_vol"] - (pc["index_total_vol"] + pc["etp_total_vol"] + pc["equity_total_vol"])).dropna()
    by = pd.DataFrame({"nz": res != 0, "a": res.abs()}).groupby(res.index.year)
    out["putcall_identity_total_eq_index_plus_etp_plus_equity"] = {
        str(y): {"share_days_nonzero": round(float(gr.nz.mean()), 3),
                 "median_abs_residual_when_nonzero": float(gr.a[gr.a > 0].median()) if (gr.a > 0).any() else 0.0}
        for y, gr in by if y <= 2013}
    out["putcall_identity_total_eq_index_plus_etp_plus_equity"]["share_days_nonzero_2013_onward"] = float(
        (res.loc["2013":] != 0).mean())
    out["putcall_identity_total_eq_index_plus_etp_plus_equity"]["note"] = (
        "residuals are a few contracts and vanish after 2012")
    # GEX one-day spike-and-revert events (in and out moves > 4x the rolling 63-session median absolute change,
    # opposite signs) -- D2 notes such spikes only for monthly-expiration Fridays in 2011-2014
    x = g["gex"]
    dx = x.diff()
    scale = dx.abs().rolling(63, min_periods=20).median().shift(1)
    sp = (dx.abs() > 4 * scale) & (dx.shift(-1).abs() > 4 * scale) & (np.sign(dx) == -np.sign(dx.shift(-1)))
    ev = x.index[sp.fillna(False)]
    def _tf(t):
        f = pd.Timestamp(t.year, t.month, 1)
        return f + pd.Timedelta(days=(4 - f.weekday()) % 7 + 14)
    out["gex_one_day_spike_and_revert"] = {
        "n_events": int(len(ev)),
        "by_year": {str(k): int(v) for k, v in pd.Series(ev.year).value_counts().sort_index().items()},
        "on_monthly_expiration_friday": int(sum(t == _tf(t) for t in ev)),
        "examples_bn": {str(t.date()): [round(float(x.shift(1).loc[t]) / 1e9, 2), round(float(x.loc[t]) / 1e9, 2),
                                        round(float(x.shift(-1).loc[t]) / 1e9, 2)] for t in ev[-6:]},
        "note": "previous / spike / next session, in $bn; GEX is a model output, so these may be genuine (expiring "
                "open interest) or vendor artefacts; either way they are one-session noise for threshold signals"}
    # splice at 2012-06-01 (newer CSVs switch from OCC cleared volume to preliminary reported volume)
    tot = pc["total_total_vol"]
    a = tot.loc["2012-03-01":"2012-05-31"]
    b = tot.loc["2012-06-01":"2012-08-31"]
    out["splice_2012-05-31_cleared_to_preliminary"] = {
        "mean_total_vol_3m_before": float(a.mean()), "mean_total_vol_3m_after": float(b.mean()),
        "mean_total_pc_before": float(pc.total_pc.loc["2012-03-01":"2012-05-31"].mean()),
        "mean_total_pc_after": float(pc.total_pc.loc["2012-06-01":"2012-08-31"].mean()),
        "note": "not tested in D2; no visible level break in the P/C ratio, volume change is within normal "
                "seasonal variation"}
    return out


def archive_overlap_by_month() -> dict:
    """Monthly median of (newer 2006-2019 CSV total volume) / (2003-2012 archive total volume)."""
    import fetch_cboe_putcall as fp
    T = fp._read_archive("totalpc")["total"]
    To = fp._read_archive("totalpcarchive")["total"]
    com = T.index.intersection(To.index)
    r = (T.loc[com] / To.loc[com])
    m = r.groupby(r.index.to_period("M")).median()
    return {"2009-10..2010-04": {str(k): round(float(v), 4) for k, v in m.loc["2009-10":"2010-04"].items()},
            "median_before_2010-03": round(float(r[:"2010-02-28"].median()), 4),
            "median_from_2010-03": round(float(r["2010-03-01":].median()), 4),
            "reading": "the ~+5% gap between the two Cboe files starts abruptly in March 2010 (not at the C2 launch "
                       "in Oct 2010, and it continues through the 2012-06 overlap where both files are preliminary "
                       "volume), so it is a scope difference, not only cleared-vs-preliminary counting"}


# ============================================================================ 5./6. network: update-mode reruns and terms
def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=0, check_freq=False)
        return {"equal": True}
    except AssertionError as e:
        return {"equal": False, "detail": str(e)[:400], "shape_a": list(a.shape), "shape_b": list(b.shape)}


def network_update_tests(log) -> dict:
    import requests
    out = {"started_utc": datetime.now(timezone.utc).isoformat()}
    before = main_file_hashes()
    tmp = Path(tempfile.mkdtemp(prefix="d2v_update_", dir=os.environ.get("D2V_TMP", None)))
    try:
        # ---------------- SqueezeMetrics: update mode on a COPY of the main raw folder (ETag / Last-Modified state)
        # -> one conditional GET (304 expected: no session on 2027-01-01), then the 15-minute guard, then rebuild.
        import fetch_squeezemetrics as fs
        shutil.copytree(RAW / "squeezemetrics", tmp / "sqz" / "raw")
        fs.RAW, fs.CLEAN = tmp / "sqz" / "raw", tmp / "sqz" / "clean"
        r1 = fs.fetch(force=False)
        r2 = fs.fetch(force=False)  # must refuse (< 15 minutes since r1)
        df = fs.build()
        reqs = [json.loads(l) for l in open(fs.RAW / "download_log.jsonl").read().splitlines()[1:]]
        out["squeezemetrics"] = {
            "update_run": r1, "immediate_second_run": r2, "requests_logged": reqs,
            "raw_file_unchanged_after_update": (fs.RAW / "DIX.csv").read_bytes() == (RAW / "squeezemetrics" / "DIX.csv").read_bytes(),
            "rebuilt_panel_vs_main": _frames_equal(df, pd.read_parquet(CLEAN / "gex_dix_d.parquet")),
            "note": "a 304 to If-None-Match with the stored nginx ETag (hex mtime-size) means the served file is the "
                    "same version as data/raw/squeezemetrics/DIX.csv"}
        log("sqz done")
        # ---------------- Cboe indices: copy raw + state, conditional GET for 5 symbols (expect 304), rebuild
        import fetch_cboe_indices as fi
        shutil.copytree(RAW / "cboe_indices", tmp / "idx" / "raw")
        fi.RAW, fi.CLEAN = tmp / "idx" / "raw", tmp / "idx" / "clean"
        syms = ["VIX", "VIX9D", "SKEW", "DSPX", "COR1M"]
        summ = fi.fetch(syms)
        clean_new, ohlc_new, fl_new = fi.build()
        out["cboe_indices_update"] = {
            "symbols": syms, "fetch_summary": summ,
            "clean_vs_main": _frames_equal(clean_new, pd.read_parquet(CLEAN / "cboe_indices_d.parquet")),
            "ohlc_vs_main": _frames_equal(ohlc_new, pd.read_parquet(CLEAN / "cboe_indices_ohlc_d.parquet")),
            "flags_rows_new_vs_main": [int(len(fl_new)), int(len(pd.read_csv(CLEAN / "cboe_indices_flags.csv")))]}
        # --start/--end semantics: the panel written is truncated to the window
        fi.main(["--build-only", "--start", "2026-12-01", "--end", "2026-12-31"])
        tr = pd.read_parquet(fi.CLEAN / "cboe_indices_d.parquet")
        out["cboe_indices_update"]["start_end_build_writes_truncated_panel"] = {
            "rows": int(len(tr)), "first": str(tr.index.min().date()), "last": str(tr.index.max().date()),
            "note": "--start/--end restrict the PANEL that is written (to data/clean in a normal run), they are not a "
                    "download window: a 'short recent window' run overwrites the full-history panel until the next "
                    "full rebuild (raw files stay complete, so --build-only restores it)"}
        # fresh download of 2 files into an empty folder: byte comparison with the main raw copies
        fi.RAW, fi.CLEAN = tmp / "idx2" / "raw", tmp / "idx2" / "clean"
        summ2 = fi.fetch(["VIX", "VVIX"])
        out["cboe_indices_fresh"] = {"fetch_summary": summ2, "bytes_identical_to_main_raw": {
            s: (fi.RAW / f"{s}_History.csv").read_bytes() == (RAW / "cboe_indices" / f"{s}_History.csv").read_bytes()
            for s in ("VIX", "VVIX")}}
        log("cboe idx done")
        # ---------------- Cboe put/call: copy raw, update run for a short recent window, rebuild
        import fetch_cboe_putcall as fp
        shutil.copytree(RAW / "cboe_putcall", tmp / "pc" / "raw", ignore=shutil.ignore_patterns("versions"))
        fp.RAW, fp.CLEAN = tmp / "pc" / "raw", tmp / "pc" / "clean"
        n_log0 = sum(1 for _ in open(fp.RAW / "download_log.jsonl"))
        fp.main(["--start", "2026-12-14", "--end", "2026-12-31", "--min-interval", "1.0"])
        lines = open(fp.RAW / "download_log.jsonl").read().splitlines()[n_log0:]
        reqs = [json.loads(l) for l in lines]
        pc_new = pd.read_parquet(fp.CLEAN / "cboe_putcall_d.parquet")
        out["cboe_putcall_update"] = {
            "window": ["2026-12-14", "2026-12-31"], "requests": len(reqs),
            "status_counts": pd.Series([r["status"] for r in reqs]).value_counts().to_dict(),
            "requested_urls": [r["url"].rsplit("/", 1)[-1] for r in reqs],
            "panel_vs_main": _frames_equal(pc_new, pd.read_parquet(CLEAN / "cboe_putcall_d.parquet"))}
        # fresh download of 6 daily files (3 live, 3 regenerated-era) into an empty folder
        fp.RAW, fp.CLEAN = tmp / "pc2" / "raw", tmp / "pc2" / "clean"
        sess = fp.PoliteSession(fp.RAW / "download_log.jsonl", min_interval=1.0)
        from datetime import date
        ident = {}
        for a, b in ((date(2026, 12, 29), date(2026, 12, 31)), (date(2021, 3, 15), date(2021, 3, 17))):
            fp.fetch_daily(sess, a, b)
        for p in sorted((fp.RAW / "daily").glob("20??/*.json")):
            ident[p.stem] = p.read_bytes() == (RAW / "cboe_putcall" / "daily" / p.parent.name / p.name).read_bytes()
        out["cboe_putcall_fresh_daily_files_bytes_identical"] = ident
        log("putcall done")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for mod in ("fetch_squeezemetrics", "fetch_cboe_indices", "fetch_cboe_putcall"):
            m = sys.modules.get(mod)
            if m is not None:
                sub = {"fetch_squeezemetrics": "squeezemetrics", "fetch_cboe_indices": "cboe_indices",
                       "fetch_cboe_putcall": "cboe_putcall"}[mod]
                m.RAW, m.CLEAN = RAW / sub, CLEAN
    after = main_file_hashes()
    out["main_files_unchanged"] = before == after
    out["main_files_changed"] = [k for k in before if before.get(k) != after.get(k)]
    out["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return out


def network_terms(log) -> dict:
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    d = CACHE / "terms"
    d.mkdir(parents=True, exist_ok=True)
    out = {}

    def get(url, name):
        try:
            check_fetch_allowed(url)
        except DataTermsBlocked as e:     # do-not-fetch host (DATA_LICENSES.md): never requested
            return {"url": url, "not_checked": "do-not-fetch host; not requested: " + str(e)[:160]}
        time.sleep(1.5)
        try:
            r = get_checked(s, url, timeout=60)      # every hop, redirects included, passes check_fetch_allowed()
            (d / name).write_bytes(r.content)
            return {"status": r.status_code, "bytes": len(r.content), "server": r.headers.get("Server"),
                    "cf_challenge": ("Just a moment" in r.text[:5000]) or ("cf-chl" in r.text[:20000])}
        except DataTermsBlocked as e:
            return {"url": url, "not_checked": "redirect to a do-not-fetch URL; not followed: " + str(e)[:160]}
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)[:200]}

    def text_of(name):
        import html as _h
        t = (d / name).read_text(errors="replace")
        t = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", t)
        t = _h.unescape(re.sub(r"(?s)<[^>]+>", " ", t))
        return re.sub(r"\s+", " ", t)

    out["squeezemetrics_terms"] = get("https://squeezemetrics.com/monitor/terms", "squeezemetrics_terms.html")
    out["squeezemetrics_docs"] = get("https://squeezemetrics.com/monitor/docs", "squeezemetrics_docs.html")
    out["squeezemetrics_robots"] = get("https://squeezemetrics.com/robots.txt", "squeezemetrics_robots.txt")
    out["cboe_terms"] = get("https://www.cboe.com/terms/", "cboe_terms.html")
    out["cboe_robots"] = get("https://www.cboe.com/robots.txt", "cboe_robots.txt")
    # theocc.com is on the do-not-fetch list (bot check): get() returns not_checked without a request
    out["occ_robots"] = get("https://www.theocc.com/robots.txt", "occ_robots.txt")
    out["occ_terms"] = get("https://www.theocc.com/specialpages/legal/terms-and-conditions", "occ_terms.html")
    log("terms fetched")
    if (d / "squeezemetrics_docs.html").exists():         # absent if the page was not fetched
        (d / "squeezemetrics_docs.txt").write_text(text_of("squeezemetrics_docs.html"))
    return out


# terms pages cached by network_terms() in data/cache_D2V/terms/, with the URL each one was fetched from
TERMS_PAGES = {"squeezemetrics_terms.html": "https://squeezemetrics.com/monitor/terms",
               "squeezemetrics_docs.html": "https://squeezemetrics.com/monitor/docs",
               "cboe_terms.html": "https://www.cboe.com/terms/"}


def terms_verification(net_terms: dict | None) -> dict:
    """Re-check D2's quotes against the cached pages. Each quote is searched in its own page: the terms quotes of a
    source in the page of its terms_url, the refresh quotes in the SqueezeMetrics docs page, and the put/call CSV
    header quotes in the raw CSV files. A quote whose page is missing from the cache comes out not_checked, and so do
    the other results that need that page."""
    d = CACHE / "terms"
    out = {"fetch": net_terms}
    missing = [n for n in TERMS_PAGES if not (d / n).exists()]
    if missing:
        out["pages_missing_from_cache"] = missing      # quotes from these pages come out not_checked

    def not_checked(page):
        return f"not_checked ({page} is missing from the cache)"

    def norm(name):
        import html as _h
        if not (d / name).exists():
            return ""
        t = (d / name).read_text(errors="replace")
        t = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", t)
        t = _h.unescape(re.sub(r"(?s)<[^>]+>", " ", t))
        return re.sub(r"\s+", " ", t).replace("’", "'").replace("“", '"').replace("”", '"')

    text = {n: norm(n) for n in TERMS_PAGES}
    sq, cb = text["squeezemetrics_terms.html"], text["cboe_terms.html"]
    csv_hdr = " ".join((RAW / "cboe_putcall" / "archive" / f).read_bytes().decode("latin-1").splitlines()[0]
                       for f in ("totalpc.csv", "totalpcarchive.csv", "pcratioarchive.csv"))
    squash = lambda t: re.sub(r"[^a-z0-9]+", "", t.lower())  # noqa: E731  (punctuation / spacing insensitive)
    d2 = json.loads((RESULTS / "D2_data.json").read_text())
    res = []
    for src in d2["sources"]:
        terms_page = next((n for n, u in TERMS_PAGES.items() if (src.get("terms_url") or "").startswith(u)), None)
        for field, page in (("terms_quotes", terms_page),
                            ("refresh_guidance_quotes (docs)", "squeezemetrics_docs.html")):
            for q in src.get(field, []):
                if q.startswith("see "):
                    continue
                header = "(header of" in q
                rec = {"source": src["name"], "quote": q[:170]}
                if not header and (page is None or page in missing):
                    rec.update({"found_verbatim": None, "found_ignoring_punctuation": None,
                                "status": not_checked(page) if page else "not_checked (no cached page for this quote)"})
                    res.append(rec)
                    continue
                body = q.split(" (header of")[0].replace("[you agree] ", "")
                body = body.replace("reporte[d ...]", "reported")
                hay = csv_hdr if header else text[page]
                rec["found_verbatim"] = bool(re.sub(r"\s+", " ", body).strip().replace("’", "'") in hay)
                rec["found_ignoring_punctuation"] = bool(squash(body) in squash(hay))
                res.append(rec)
    out["d2_quotes_rechecked"] = res
    if "cboe_terms.html" in missing:
        out["cboe_terms_last_updated"] = out["cboe_terms_mentions_robots_or_automated"] = not_checked("cboe_terms.html")
    else:
        out["cboe_terms_last_updated"] = (re.search(r"Last Updated: ([A-Za-z]+ \d+, \d{4})", cb) or [None, None])[1]
        out["cboe_terms_mentions_robots_or_automated"] = bool(re.search(r"\b(robot|spider|scrap|crawl|automated)", cb,
                                                                        re.I))
    out["cboe_terms_key_restriction"] = ("You may not otherwise copy, reproduce, alter, store either in hard copy or in an "
                                         "electronic retrieval system, ... create a derivative work ... use to verify or "
                                         "correct other data or information, publish ... without Cboe's prior written consent")
    out["cboe_robots_txt"] = (d / "cboe_robots.txt").read_text(errors="replace").strip() if (d / "cboe_robots.txt").exists() else None
    if "squeezemetrics_terms.html" in missing:
        out["squeezemetrics_extra_terms_not_quoted_by_D2"] = not_checked("squeezemetrics_terms.html")
    else:
        out["squeezemetrics_extra_terms_not_quoted_by_D2"] = [
            q for q in ("You may publish charts, commentary, and limited excerpts based on it if you credit "
                        "SqueezeMetrics and link to the source file.",
                        "This permission covers only that public CSV, not subscriber data, other Platform content, our "
                        "software, or our trademarks.",
                        "We may limit traffic that burdens the Platform.") if q in sq]
    return out


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--network", action="store_true", help="run the update-mode reruns and re-open terms pages")
    ap.add_argument("--out", default=None, help=f"output JSON (default data/private_results/{OUT_NAME}); "
                    "results/ and report/ are refused")
    ap.add_argument("--use-frozen-yahoo", action="store_true",
                    help="also run the Yahoo cross-checks on the frozen round-3 Yahoo files (results are provisional)")
    ap.add_argument("--check-public", metavar="FILE", default=None,
                    help="only list the private-only fields (PRIVATE_ONLY_FIELDS) found in FILE; exit 1 if any")
    a = ap.parse_args(argv)
    if a.check_public is not None:
        p = Path(a.check_public)
        found = public_copy_problems(json.loads(p.read_text()))
        for f in found:
            print(f"private-only field in {_rel(p)}: {f}")
        print(f"{_rel(p)}: {len(found)} private-only field(s) found")
        return 1 if found else 0
    if a.out is not None and public_target(Path(a.out)):
        print(f"REFUSED: {_rel(Path(a.out))} is under results/ or report/. The public copy is a hand-redacted snapshot "
              f"and is never overwritten by this script. Nothing was written. Default output: "
              f"data/private_results/{OUT_NAME} (or pass --out outside results/ and report/).", file=sys.stderr)
        return 2
    global USE_FROZEN_YAHOO
    USE_FROZEN_YAHOO = bool(a.use_frozen_yahoo)
    if USE_FROZEN_YAHOO:
        print("WARNING: --use-frozen-yahoo: the Yahoo cross-checks use the frozen round-3 Yahoo files. Yahoo data are "
              "frozen and not used for new analysis; these results are provisional.", flush=True)
    t0 = time.time()
    log = lambda m: print(f"[D2V {time.time() - t0:6.1f}s] {m}", flush=True)  # noqa: E731
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    g = pd.read_parquet(CLEAN / "gex_dix_d.parquet")
    clean = pd.read_parquet(CLEAN / "cboe_indices_d.parquet")
    ohlc = pd.read_parquet(CLEAN / "cboe_indices_ohlc_d.parquet")
    flags = pd.read_csv(CLEAN / "cboe_indices_flags.csv")
    pc = pd.read_parquet(CLEAN / "cboe_putcall_d.parquet")
    yc, ya = load_yahoo() if USE_FROZEN_YAHOO else (None, None)
    hashes_start = main_file_hashes()

    net_upd_p, net_terms_p = CACHE / "network_update_tests.json", CACHE / "network_terms.json"
    if a.network:
        nt = network_terms(log)
        net_terms_p.write_text(json.dumps(jsonable(nt), indent=1))
        nu = network_update_tests(log)
        net_upd_p.write_text(json.dumps(jsonable(nu), indent=1))
    nt = json.loads(net_terms_p.read_text()) if net_terms_p.exists() else None
    nu = json.loads(net_upd_p.read_text()) if net_upd_p.exists() else None

    R = {"prefix": "D2V", "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "verifies": "results/D2_data.json (D2: SqueezeMetrics DIX/GEX, Cboe index histories, Cboe put/call)",
         "script": "experiments/D2V_data_check.py", "seed": SEED}
    # the D2 attribution texts (trusted project code); both copies carry them
    from report_d2_data import ATTRIBUTION
    R["attribution"] = ATTRIBUTION
    R["independent_sources"] = {
        "used": [("Yahoo Finance closes on disk (frozen files y3_daily_close / y3_daily_adjclose, stk_ret_d; 2026-12-30 "
                  "intraday row dropped); --use-frozen-yahoo, provisional") if USE_FROZEN_YAHOO else
                 ("Yahoo Finance closes on disk: not used (" + YAHOO_NOTE + "; --use-frozen-yahoo runs the provisional "
                  "cross-checks)"), "dated third-party documents (AP market wraps, Investing.com history quoted in a dated "
                 "listing, a dated 2020 blog post)", "older Cboe copies in data/raw/other (vintage)",
                 "fresh re-downloads from the original sources (byte comparison)"],
        "unreachable_or_refused": {
            "fred.stlouisfed.org": "connection reset / HTTP/2 INTERNAL_ERROR / timeout through the session proxy",
            "web.archive.org": "connection reset through the session proxy (Wayback captures would have given "
                               "point-in-time copies of DIX.csv and the Cboe files)",
            "cdn-api.cboe.com/api/global/delayed_quotes/charts/historical/_SPX.json": "HTTP 403 (Cloudflare) to the "
                                                                                       "generic client; not retried",
            "www.bloombergquint.com": "not resolvable in this session"},
        "web_evidence": WEB_EVIDENCE}
    log("spot checks")
    R["spot_checks"] = {
        # without the Yahoo checks the random draws of raw_to_clean_identity differ from the round-4 run
        "gex_dix_price_vs_yahoo_GSPC": spot_price_vs_yahoo(g, yc, rng) if USE_FROZEN_YAHOO else _yahoo_skip(),
        "cboe_closes_vs_yahoo": spot_cboe_vs_yahoo(ohlc, yc, rng) if USE_FROZEN_YAHOO else _yahoo_skip(),
        "cboe_vintage_2026-12-30_vs_current": vintage_check(ohlc),
        "raw_to_clean_identity": raw_to_clean_identity(g, ohlc, clean, flags, pc, rng),
        "gex_record_2020-10-13": gex_record_check(g)}
    log("alignment tests")
    R["date_alignment_vs_independent_prices"] = (alignment_tests(g, clean, pc, ya) if USE_FROZEN_YAHOO else
                                                 {**_yahoo_skip(), "dix_detail": dix_detail_checks(g)})
    log("timing")
    R["timing"] = timing_checks(g, pc)
    log("quality")
    R["quality"] = quality_checks(g, clean, ohlc, flags, pc, yc)
    R["quality"]["putcall_archive_overlap_by_month"] = archive_overlap_by_month()
    R["update_mode_tests"] = nu
    R["terms"] = terms_verification(nt)
    hashes_end = main_file_hashes()
    R["main_files_unchanged_during_this_run"] = hashes_start == hashes_end
    R["yahoo_cross_checks"] = ("run on the frozen round-3 Yahoo files (--use-frozen-yahoo): provisional"
                               if USE_FROZEN_YAHOO else f"skipped: {YAHOO_NOTE}")
    out = Path(a.out) if a.out is not None else private_path(OUT_NAME)
    if public_target(out):                       # second guard, right before the write
        print(f"REFUSED: {_rel(out)} is under results/ or report/; nothing written.", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    # verdicts are written by hand after reading the numbers; keep them across re-runs (from the earlier output,
    # else from the public snapshot, which is only read)
    src = out if out.exists() else RESULTS / OUT_NAME
    prev = json.loads(src.read_text()) if src.exists() else {}
    for k in ("checks", "timing_verdict", "fixes_needed", "summary"):
        if k in prev:
            R[k] = prev[k]
    if any(k in prev for k in ("checks", "timing_verdict", "fixes_needed", "summary")):
        R["verdicts_copied_from"] = _rel(src) + (
            "" if USE_FROZEN_YAHOO else "; written for the round-4 run, whose Yahoo cross-checks (frozen round-3 "
            "Yahoo files, provisional) were skipped in this run")
    tmp.write_text(json.dumps(jsonable(R), indent=1))
    os.replace(tmp, out)
    log(f"wrote {_rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
