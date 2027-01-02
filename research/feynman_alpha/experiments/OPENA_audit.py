"""OPENA: cross-cutting audit of OPEN prices for round-3 results that use overnight (close->open) or intraday
(open->close) returns.

Pipeline (all new code is in experiments/OPENA_audit*.py; original scripts and data are only read):
  1. OPENA_audit_mask.py   suspect-open mask for every ticker in data/clean/y3_daily_open.parquet
                           -> data/cache_OPENA/suspect_open.parquet, mask_counts.json
  2. per-experiment reruns with suspect opens removed (each imports the original module's functions, never edits it,
     never calls the original main()):
       OPENA_audit_n6.py  (N6 parts 1-4 on N6's cached returns)     OPENA_audit_n8.py  (N8 FOMC-night section)
       OPENA_audit_n15.py (N15 open-based tests)                    OPENA_audit_n11.py (N11 dose-response / TWFE)
       OPENA_audit_n7.py  (N7 basket S1, S4 window check)           OPENA_audit_n13.py (N13 transition strategies)
       OPENA_audit_n2.py  (N2 P3 next-overnight reversal)           OPENA_audit_n12.py (N12 EM overnight reversal)
  3. this script: exposure table (flagged opens inside each experiment's universe and period), N5 switch-day check,
     open-print-noise diagnostic (what exact-equality masks cannot catch), era-use review, aggregation of the helper
     outputs into original-vs-corrected rows, verdict recommendations -> results/OPENA_audit.json

Run (from research/feynman_alpha):  python3 experiments/OPENA_audit.py [--rerun]
  --rerun re-executes the mask and every helper first (about 6 minutes in total, one process at a time).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import rel  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = ROOT / "data" / "cache_OPENA"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "results" / "OPENA_audit.json"
T0 = time.time()
HELPERS = [("OPENA_audit_mask.py", []), ("OPENA_audit_n6.py", ["none", "primary", "broad"]),
           ("OPENA_audit_n8.py", ["none", "primary", "broad", "a_or_broad_eqc"]),
           ("OPENA_audit_n15.py", ["none", "primary", "broad"]), ("OPENA_audit_n11.py", ["none", "primary", "broad"]),
           ("OPENA_audit_n7.py", ["none", "primary", "broad"]), ("OPENA_audit_n13.py", []),
           ("OPENA_audit_n2.py", ["none", "primary", "broad"]), ("OPENA_audit_n12.py", ["none", "primary", "broad"])]

SPDR = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
SPDR9 = SPDR[:9]
IND = ["SMH", "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "ITA", "GDX", "GDXJ"]
STK38 = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO", "SMCI",
         "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY", "UNH", "WMT",
         "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
MEGA8 = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "AVGO"]
CORE21 = ["SPY", "QQQ", "IWM"] + SPDR + ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]
EXPOSURE_CASES = {
    "N6_idx4_design_1993_2007": (["SPY", "QQQ", "IWM", "DIA"], None, "2007-12-31"),
    "N6_idx4_validation_2008_2026": (["SPY", "QQQ", "IWM", "DIA"], "2008-01-01", "2026-12-31"),
    "N6_spdr_design_1998_2007": (SPDR, None, "2007-12-31"),
    "N6_spdr_validation_2008_2026": (SPDR, "2008-01-01", "2026-12-31"),
    "N6_industry_design": (IND, None, "2007-12-31"),
    "N6_industry_validation": (IND, "2008-01-01", "2026-12-31"),
    "N6_letf_TQQQ_UPRO_SQQQ_2010_2026": (["TQQQ", "UPRO", "SQQQ"], "2010-01-01", "2026-12-31"),
    "N6_mega8_2001_2026": (MEGA8, "2001-06-01", "2026-12-31"),
    "N6_stk38_2008_2026": (STK38, "2008-01-01", "2026-12-31"),
    "N8_QQQ_1999_2026": (["QQQ"], "1999-03-10", "2026-12-31"),
    "N8_SPY_1994_2007": (["SPY"], "1994-01-01", "2007-12-31"),
    "N8_breadth_2008_2026": (["SPY", "IWM", "DIA", "TLT"] + SPDR9 + ["TQQQ", "UPRO", "SOXL", "TMF"], "2008-01-01", "2026-12-31"),
    "N15_stocks_2000_2017": (STK38, "2000-01-01", "2017-12-31"),
    "N15_stocks_2018_2026": (STK38, "2018-01-01", "2026-12-31"),
    "N11_stocks_2016_2026": (STK38, "2016-03-01", "2026-12-31"),
    "N7_basket_2018_2021": (["COIN", "MSTR", "MARA", "RIOT"], "2018-01-01", "2021-12-31"),
    "N7_basket_2022_2026": (["COIN", "MSTR", "MARA", "RIOT"], "2022-01-01", "2026-12-31"),
    "N7_S4_SPY_QQQ_2025_2026": (["SPY", "QQQ"], "2025-02-01", "2026-12-31"),
    "N7_SPY_1993_2007": (["SPY"], "1993-01-01", "2007-12-31"),
    "N13_core21_2018_2026": (CORE21, "2018-06-20", "2026-12-31"),
    "N13_QQQ_TQQQ_2020_2026": (["QQQ", "TQQQ"], "2020-06-01", "2026-12-31"),
    "N2_all_2024_2026": (["SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "SOXL", "SOXS"] + SPDR +
                         ["SMH", "TSLA", "NVDA", "MSTR", "COIN", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO"],
                         "2024-02-01", "2026-12-31"),
    "N12_EM_ETFs_2008_2026": (["EEM", "FXI", "EWZ", "EWJ", "EWG", "EFA", "INDA", "KWEB"], "2008-01-01", "2026-12-31"),
    "N5_VIX_ETPs_2011_2026": (["VIXY", "VXX", "SVXY", "UVXY"], "2011-01-01", "2026-12-31"),
    "N16_IWM_SPY_2000_2026": (["IWM", "SPY"], "2000-01-01", "2026-12-31"),
}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def rerun_helpers():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for script, args in HELPERS:
        log("running", script, *args)
        subprocess.run([sys.executable, str(HERE / script), *args], cwd=str(ROOT), env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1500)


def load(name):
    p = CACHE / name
    return json.loads(p.read_text()) if p.exists() else None


# ============================================================================ 1. mask counts
def mask_overview():
    mc = load("mask_counts.json")
    byt = mc["by_ticker"]
    rows = []
    ren = {"n_days_with_open": "n_obs", "primary_any": "primary_any", "primary_excl_era": "primary_excl_era",
           "a_open_eq_close_bigmove": "a", "b_open_outside_range": "b", "c_open_eq_prevclose_bigrange": "c",
           "d_unreliable_era": "d", "broad_any": "broad_any"}
    for t, v in byt.items():
        rows.append({"ticker": t, "category": v.get("category"), **{nk: v.get(k, 0) for k, nk in ren.items()}})
    df = pd.DataFrame(rows).set_index("ticker")
    top_ex_era = df.sort_values("primary_excl_era", ascending=False).head(25)
    py = mc["by_ticker_year_primary"]
    # year profile by category of the non-era flags is not in mask_counts; recompute compactly from the mask
    M = pd.read_parquet(CACHE / "suspect_open.parquet")
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    nonera = ((M & 7) > 0)
    op = pd.read_parquet(CLEAN / "y3_daily_open.parquet").reindex(index=M.index, columns=M.columns)
    valid = op.notna()
    cat = meta["category"].reindex(M.columns).fillna("unknown")
    by_cat_year = {}
    for c in sorted(cat.unique()):
        cols = cat.index[cat == c]
        f = (nonera[cols] & valid[cols]).groupby(M.index.year).sum().sum(axis=1)
        n = valid[cols].groupby(M.index.year).sum().sum(axis=1)
        sh = (f / n.replace(0, np.nan) * 100).round(2)
        by_cat_year[c] = {int(y): [int(f[y]), float(sh[y])] for y in sh.index if n[y] > 0 and y >= 1993}
    return {"definition": {"a": "open == same-day close (rel. tol 1e-6) and |close-to-close adj return| > 1%",
                           "b": "open outside [low, high] by > 0.2%",
                           "c": "open == previous close (non-crypto) and (high-low)/prev close > 1%",
                           "d": "era: ^GSPC/^DJI < 2013, ^VIX < 2009, ^RUT/^SOX < 2006, futures and DX-Y.NYB < 2012, single stocks < 1998, "
                                "leveraged/inverse products' first 60 own trading days",
                           "primary": "a|b|c|d (task definition)",
                           "broad": "primary | every exact open==close | every exact open==previous close (non-crypto)"},
            "file": rel(CACHE / "suspect_open.parquet"), "bit_codes": "1=a 2=b 4=c 8=d 16=broad open==close 32=broad open==prev close 64=era extension (info)",
            "by_category": mc["by_category"],
            "top25_tickers_by_non_era_flags": top_ex_era.reset_index().to_dict(orient="records"),
            "non_era_flags_by_category_and_year_[count,pct_of_obs]": by_cat_year,
            "by_ticker_year_primary_file": rel(CACHE / "mask_counts.json"),
            "flag_b_note": "Yahoo daily high/low are clamped to include the open, so flag (b) almost never fires "
                           f"({int(df['b'].sum())} of {int(df['n_obs'].sum())} ticker-days, mostly futures). Any bad-open filter of the "
                           "form 'open outside [low, high]' (N15, N5_lib, N14) is therefore close to inactive."}


# ============================================================================ 2. exposure table
def exposure():
    P, B = load_mask("primary"), load_mask("broad")
    PX = load_mask("primary_excl_era")
    op = pd.read_parquet(CLEAN / "y3_daily_open.parquet")
    out = {}
    for k, (tks, a, b) in EXPOSURE_CASES.items():
        tks = [t for t in tks if t in P.columns]
        v = op.loc[a:b, tks].notna()
        n = int(v.values.sum())
        row = {"n_obs": n}
        for nm, M in (("primary", P), ("primary_excl_era", PX), ("broad", B)):
            m = M.reindex(index=v.index, columns=tks).fillna(False) & v
            c = int(m.values.sum())
            row[nm] = c
            row[nm + "_pct"] = round(100 * c / max(n, 1), 2)
            if nm == "primary":
                bt = m.sum()
                row["top_tickers_primary"] = {t: int(x) for t, x in bt.sort_values(ascending=False).head(6).items() if x > 0}
        out[k] = row
    return out


# ============================================================================ 3. N5 switch-day check
def n5_check():
    # N5's daily series (incl. VIX/VIX3M) are kept privately (data/private_results/, not published; DATA_LICENSES.md)
    df = pd.read_csv(ROOT / "data" / "private_results" / "N5_vix_term_structure_propagator_returns_d.csv",
                     index_col=0, parse_dates=True)
    prim = df["SYN_MKT|ts_vix_vix3m_lt1|open1"]
    ratio = df["VIX_VIX3M"]
    cal = prim.dropna().index
    I = (ratio < 1).astype(float).where(ratio.notna()).reindex(cal).ffill()
    sw = I != I.shift(1)
    fill = pd.Series(sw.values, index=cal).shift(1, fill_value=False)       # filled at the next open
    out = {}
    for kind in ("primary", "broad"):
        M = load_mask(kind)["VIXY"].reindex(cal).fillna(False).astype(bool)
        ov = (fill & M).loc["2011":]
        out[kind] = {"VIXY_flagged_days_2011_2026": int(M.loc["2011":].sum()), "fill_days_2011_2026": int(fill.loc["2011":].sum()),
                     "flagged_fill_days": [str(d.date()) for d in ov[ov].index]}
    out["note"] = ("N5's primary (short VIXY when VIX/VIX3M<1, next-open fills) depends on the VIXY open only on fill days; "
                   "3 of 197 fill days carry a flagged VIXY open, so the open audit cannot move N5's numbers materially. "
                   "N5 itself books the whole day as overnight when an open is missing or >90% off.")
    return out


# ============================================================================ 4. open-print-noise diagnostic
def open_noise():
    """Size of the open-print noise that WOULD be needed to produce the measured night->day asymmetry.
    If the recorded open = true open x exp(eps) (iid eps, not detectable by exact-equality flags), then
    var(oo) - var(cc) = 2 var(eps) and autocov_1(cc) - autocov_1(oo) = var(eps) (closes clean, no true effect).
    CAVEAT (identity, not a test): without noise, var(oo) - var(cc) = 2[cov(id_t-1, on_t) - cov(on_t, id_t)], i.e. exactly
    N6's DN - ND asymmetry, and the autocovariance difference reduces to the same quantity.  So daily O/C data cannot
    tell open-print noise from a genuine same-day reversal of the open; the numbers below only translate the asymmetry
    into an equivalent noise sd (to compare with plausible opening spreads).  Log returns, own calendars,
    PRIMARY-flagged days removed (and the following day for open-to-open)."""
    A = core.load("y3_daily_adjclose")
    C = core.load("y3_daily_close")
    O = core.load("y3_daily_open")
    P = load_mask("primary")
    groups = {"index4": ["SPY", "QQQ", "IWM", "DIA"], "spdr9": SPDR9, "stocks38": STK38,
              "letf": ["TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "TNA", "TZA"]}
    periods = {"1999_2007": ("1999-01-01", "2007-12-31"), "2008_2017": ("2008-01-01", "2017-12-31"),
               "2018_2026": ("2018-01-01", "2026-12-31")}
    res = {}
    for g, tks in groups.items():
        res[g] = {}
        for pn, (a, b) in periods.items():
            rows = []
            for t in tks:
                if t not in O.columns:
                    continue
                ok = A[t].notna() & C[t].notna() & O[t].notna() & (O[t] > 0) & (C[t] > 0)
                a_, c_, o_ = A[t][ok], C[t][ok], O[t][ok]
                ao = o_ * a_ / c_
                m = P[t].reindex(a_.index).fillna(False).astype(bool)
                cc = np.log(a_ / a_.shift(1))
                on = np.log(ao / a_.shift(1)).where(~m)
                idr = np.log(a_ / ao).where(~m)
                oo = np.log(ao / ao.shift(1)).where(~m & ~m.shift(1, fill_value=False))
                d = pd.DataFrame({"cc": cc, "on": on, "id": idr, "oo": oo}).loc[a:b]
                d = d[(d.abs() < 0.5).all(axis=1)].dropna()
                if len(d) < 250:
                    continue
                vcc, voo = d.cc.var(), d.oo.var()
                acc = d.cc.cov(d.cc.shift(1))
                aoo = d.oo.cov(d.oo.shift(1))
                sd_on, sd_id = d.on.std(), d.id.std()
                ve_var = (voo - vcc) / 2
                ve_ac = acc - aoo
                rows.append({"ticker": t, "n": len(d), "corr_on_id": d.on.corr(d.id),
                             "eps_sd_bp_from_var": np.sqrt(max(ve_var, 0)) * 1e4, "eps_sd_bp_from_autocov": np.sqrt(max(ve_ac, 0)) * 1e4,
                             "noise_implied_corr_var": -ve_var / (sd_on * sd_id), "noise_implied_corr_autocov": -ve_ac / (sd_on * sd_id),
                             "sd_on_bp": sd_on * 1e4, "sd_id_bp": sd_id * 1e4})
            if not rows:
                continue
            df = pd.DataFrame(rows)
            res[g][pn] = {"n_tickers": int(len(df)),
                          "median_corr_on_id": r3(df.corr_on_id.median()),
                          "median_noise_implied_corr_from_var": r3(df.noise_implied_corr_var.median()),
                          "median_noise_implied_corr_from_autocov": r3(df.noise_implied_corr_autocov.median()),
                          "median_eps_sd_bp_from_var": r3(df.eps_sd_bp_from_var.median()),
                          "median_eps_sd_bp_from_autocov": r3(df.eps_sd_bp_from_autocov.median()),
                          "median_sd_on_bp": r3(df.sd_on_bp.median())}
            if g in ("index4", "letf"):
                res[g][pn]["per_ticker"] = {r["ticker"]: {"corr_on_id": r3(r["corr_on_id"]), "implied_var": r3(r["noise_implied_corr_var"]),
                                                          "implied_autocov": r3(r["noise_implied_corr_autocov"]),
                                                          "eps_sd_bp_var": r3(r["eps_sd_bp_from_var"])} for r in rows}
    return res


# ============================================================================ 5. aggregation of the helper outputs
def g(d, *ks):
    for k in ks:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def aggregate():
    A = {}
    n6 = load("n6_summary.json")
    S = {k: n6[k]["summary"] for k in n6}
    A["N6"] = {
        "removed_overnight_obs": {k: n6[k]["removed"].get("on_removed", 0) for k in n6},
        "part1_ON_vs_BH_sharpe": {t: {p: {k: [g(S[k], "part1", t, p, "ON_sr"), g(S[k], "part1", t, p, "BH_sr"), g(S[k], "part1", t, p, "ON_net_sr"),
                                               g(S[k], "part1", t, p, "inc_vs_BH_t")] for k in S}
                                      for p in ("design", "validation", "recent", "letf_design", "letf_validation") if g(S["none"], "part1", t, p)}
                                  for t in ("SPY", "QQQ", "IWM", "DIA", "EW_IDX4", "EW_SPDR", "EW_MEGA8", "TQQQ", "XLU", "XLK", "XLF")},
        "part1_legend": "[ON gross Sharpe, buy-and-hold Sharpe (same sample), ON net Sharpe, incremental t of net ON vs BH]",
        "part2b_TOP_ON": {u: {p: {k: [g(S[k], "part2b", u, p, "TOP_ON_gross_sr"), g(S[k], "part2b", u, p, "TOP_ON_net_sr"),
                                      g(S[k], "part2b", u, p, "TOP_minus_EW_pct"), g(S[k], "part2b", u, p, "TOP_minus_EW_t")] for k in S}
                              for p in ("design", "validation", "recent", "post2020") if g(S["none"], "part2b", u, p, "TOP_ON_gross_sr") is not None}
                          for u in ("ETF_ALL", "SPDR", "SPDR_IND", "STK38", "MEGA8")},
        "part2b_legend": "[TOP_ON gross Sharpe, net Sharpe, TOP-minus-EW overnight %/yr, its NW t]",
        "part3_pooled_G": {grp: {p: {k: S[k]["part3_pooled"][grp][p] for k in S} for p in ("design", "validation")}
                           for grp in ("index", "spdr", "industry")},
        "part3_legend": "per key: [mean standardized product, NW t]; ND = night->same day, DN = day->next night, DD = day->next day",
        "part3c_DD_rev_EW4": {p: {k: S[k]["part3c"][f"EW4_{p}"] for k in S} for p in ("design", "validation", "recent")},
        "part3c_per_ETF_validation_inc_t": {t: {k: S[k]["part3c"][f"{t}_validation_inc_vs_CCrev_t"] for k in S} for t in ("SPY", "QQQ", "IWM", "DIA")},
        "part4_LETF_residuals_full": {t: {k: S[k]["part4"][t].get("full") for k in S} for t in ("TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "TNA", "TZA", "FAZ")},
        "part2_tug_of_war_legs_ON21": {u: {k: S[k]["part2"][f"{u}|ON21_persist_M"] for k in S} for u in ("SPDR", "SPDR_IND", "STK38")},
        "part2_legend": "per period: overnight-leg Sharpe, intraday-leg Sharpe, close-to-close gross Sharpe of the monthly ON21 sort",
    }
    n8 = load("n8_summary.json")
    A["N8"] = {"flagged_FOMC_nights": {k: n8[k]["flagged_fomc_nights"] for k in n8},
               "strategy_cost1x": {an: {p: {k: g(n8[k], "strategy", an, p) for k in n8} for p in ("2008_2026_cost1x", "2015_2026_cost1x", "1994_2007_cost1x")}
                                   for an in ("QQQ", "TQQQ_x", "SPY")},
               "breadth_2008_2026_FOMC_night_minus_other_nights_bp_t": {t: {k: [g(n8[k], "breadth_2008_2026", t, "diff_bp"), g(n8[k], "breadth_2008_2026", t, "t")] for k in n8}
                                                                        for t in n8["none"]["breadth_2008_2026"]},
               "robustness_incremental_t": {an: {k: n8[k]["robustness"][an] for k in n8} for an in ("QQQ", "TQQQ_x", "SPY")},
               "placebo_p": {k: n8[k]["placebo_p"] for k in n8},
               "dec_FOMC_day_SPY_QQQ_overnight_intraday": {k: n8[k]["dec_FOMC_d0"] for k in n8}}
    n15 = load("n15_summary.json")
    A["N15"] = {"strategies": {s: {p: {k: g(n15[k], "strategies", s, p) for k in n15} for p in ("design", "validation", "recent", "p2015_2026")}
                               for s in n15["none"]["strategies"]},
                "fm": {k: n15[k]["fm"] for k in n15}, "attention": {k: n15[k]["attention"] for k in n15},
                "open_obs_kept": {k: [n15[k]["n_on_obs_2000_2017"], n15[k]["n_on_obs_2018_2026"]] for k in n15}}
    A["N11"] = load("n11_summary.json")
    A["N7"] = load("n7_summary.json")
    A["N13"] = load("n13_summary.json")
    A["N2"] = load("n2_summary.json")
    A["N12"] = load("n12_summary.json")
    return A


# ============================================================================ 6. era use, verdicts, variant count
def early_open_shares():
    """Exact-print shares (% of the ticker's own trading days) quoted in the era-use review: open == previous close
    (mask bits 4|32, non-crypto) and open == same-day close (mask bits 1|16)."""
    M = pd.read_parquet(CACHE / "suspect_open.parquet")
    O = pd.read_parquet(CLEAN / "y3_daily_open.parquet")

    def share(t, y0, y1):
        o = O[t].dropna()
        o = o[(o.index.year >= y0) & (o.index.year <= y1)]
        if o.empty:
            return None
        m = M[t].reindex(o.index).fillna(0).astype(int)
        return {"n": int(len(o)), "open_eq_prevclose_pct": r3(100 * ((m & 36) > 0).mean()),
                "open_eq_close_pct": r3(100 * ((m & 17) > 0).mean())}

    out = {"SPY": {f"{a}-{b}": share("SPY", a, b)
                   for a, b in [(1993, 1993), (1994, 1999), (2000, 2006), (2007, 2015), (2016, 2017), (2018, 2026)]},
           "SPDR9": {t: {f"{a}-{b}": share(t, a, b)
                         for a, b in [(1998, 1998), (1999, 1999), (2000, 2006), (2007, 2017), (2018, 2026)]} for t in SPDR9},
           "STK38_with_2000_data": {t: {f"{a}-{b}": share(t, a, b) for a, b in [(2000, 2007), (2008, 2017), (2018, 2026)]}
                                    for t in STK38 if O[t].loc["2000"].notna().any()}}
    return out


def era_use(sh, A):
    def rng(group, per, key="open_eq_prevclose_pct"):
        v = [d[per][key] for d in sh[group].values() if d.get(per)]
        return min(v), float(np.median(v)), max(v)

    spy = sh["SPY"]
    s99, s0006 = rng("SPDR9", "1999-1999"), rng("SPDR9", "2000-2006")
    s98 = sh["SPDR9"]["XLF"]["1998-1998"]
    st = rng("STK38_with_2000_data", "2000-2007")
    st_max = max(sh["STK38_with_2000_data"].items(), key=lambda kv: kv[1]["2000-2007"]["open_eq_prevclose_pct"])
    n15 = A["N15"]["open_obs_kept"]
    n15_cut = (100 * (1 - n15["broad"][0] / n15["none"][0]), 100 * (1 - n15["primary"][0] / n15["none"][0]))
    return [
        "No round-3 headline uses daily opens of an index (^GSPC, ^DJI, ^NDX, ^RUT, ^SOX, ^VIX) or of a future. Checked in code: "
        "N6 excludes '^', '=F', '.L', crypto; N8 uses ^NDX/^RUT only close-to-close before QQQ/IWM existed and takes overnight "
        "legs only from SPY/QQQ/IWM/DIA/SPDRs/TLT/LETFs; N16 uses ^RUT/^GSPC close-to-close and IWM/SPY opens; N2 uses ^GSPC only "
        "for volatility; N5 uses CBOE closes; N7 S4 and N13 use ES=F/NQ=F intraday bars (2024+), not daily opens.",
        f"Early ETF opens do enter design-period numbers. SPY: exact open==previous close on "
        f"{spy['1993-1993']['open_eq_prevclose_pct']:.1f}% of 1993 days, {spy['1994-1999']['open_eq_prevclose_pct']:.1f}% in "
        f"1994-99, {spy['2000-2006']['open_eq_prevclose_pct']:.1f}% in 2000-06, {spy['2016-2017']['open_eq_prevclose_pct']:.1f}% "
        f"in 2016-17. SPDR9 (from 1998-12-22): {s98['open_eq_prevclose_pct']:.0f}% of XLF's first {s98['n']} days, "
        f"{s99[0]:.1f}-{s99[2]:.1f}% of 1999 days (median {s99[1]:.1f}%), {s0006[0]:.1f}-{s0006[2]:.1f}% in 2000-06 "
        f"(median {s0006[1]:.1f}%). Removing the identifiable bad prints leaves N6's design overnight premia intact "
        "(SPY ON Sharpe 1.08 -> 1.12, EW_SPDR 1.42 -> 1.39) but cuts the design-period TOP_ON persistence (ETF_ALL TOP-EW "
        "t 6.6 -> 4.9 primary / 4.0 broad) and roughly halves the SPDR design tug-of-war legs (overnight-leg Sharpe "
        "2.35 -> 1.37 / 1.41, intraday leg -1.72 -> -0.68 / -0.59).",
        f"Early stock opens: N15's open-based design sample starts in 2000 (inside the task's 'reliable' window), but the "
        f"STK38 names with 2000 data print open==previous close on {st[0]:.1f}-{st[2]:.1f}% of 2000-07 days (median "
        f"{st[1]:.1f}%, {st_max[0]} highest); the broad mask removes {n15_cut[0]:.1f}% of N15's 2000-2017 overnight "
        f"observations (primary {n15_cut[1]:.1f}%). Its results do not move (XS_GAPF design 1.76 -> 1.84 / 1.85; "
        "XS_ATT_id_U10 design 0.45 -> 0.34).",
        "LETF first 60 days: TQQQ 2010-02-11..2010-05-07 (incl. the flash crash) sits in N6's LETF design window and in N8's "
        "TQQQ series (FOMC nights 2010-03-16 and 2010-04-28). Removing them is immaterial (N6 TQQQ 2010-16 ON 1.13 -> 1.16; "
        "N8 TQQQ_x 77.0 -> 77.4 bp, t 4.67 -> 4.57).",
    ]


def verdicts():
    return [
        {"exp_id": "N8", "finding_name": "FOMC_night_QQQ (POST HOC)", "verdict": "weak",
         "reason": "Open audit: no QQQ FOMC night carries a primary flag; broad mask drops 2013-03-20 (open==close): 25.8 -> 25.5 bp, t 4.66 -> 4.58, "
                   "net SR 0.94 -> 0.93, FF t 4.12 -> 4.04, placebo p <= 0.001. No change from the opens. Verdict follows N8V's downgrade "
                   "(published Knox-Vissing-Jorgensen effect, post hoc, 2015-26 t 1.92 with the cancelled 2020-03-18 night), not the data."},
        {"exp_id": "N8", "finding_name": "FOMC_night_TQQQ (POST HOC)", "verdict": "weak",
         "reason": "Same signal x3. Opens: 4 TQQQ FOMC nights flagged (2 in its first 60 days); 77.0 -> 77.4 bp, t 4.67 -> 4.57, net 0.96 -> 0.95."},
        {"exp_id": "N8", "finding_name": "FOMC-night breadth (SPY, DIA, SPDRs, TLT)", "verdict": "descriptive",
         "reason": "Breadth shrinks once 2008-12-16 and other filled/stale opens are removed: SPY 17.1 -> 14.3 bp (t 2.98 -> 2.89), DIA 12.1 -> 9.4 "
                   "(t 2.35 -> 2.13), XLF 23.3 -> 16.8 (t 1.93 -> 1.68), XLU 10.6 -> 8.8, TLT 7.9 -> 6.3 (t 1.59 -> 1.31); SPDRs with t > 2 fall from 5 to 4 of 9. "
                   "SPY strategy 19.2 -> 16.3 bp (t 3.42 -> 3.39), net 0.70 -> 0.69. Quote the corrected numbers."},
        {"exp_id": "N15", "finding_name": "XS_ATT_id_U10", "verdict": "weak",
         "reason": "Robust to opens: validation gross 1.29 -> 1.32 (primary) / 1.31 (broad), net 0.38 -> 0.41 / 0.40, incremental t 3.82 -> 3.88 / 3.89. "
                   "Design 0.45 -> 0.34 (t 1.94 -> 1.43). The open audit does not change N15V's 'weakened' (net ~0.3 after its wider baseline set)."},
        {"exp_id": "N15", "finding_name": "XS_GAPF (night->day gap fade, 2000-2017)", "verdict": "dead",
         "reason": "Not an exact stale/filled-open artifact: design gross 1.76 -> 1.84 / 1.85, FM slope t -7.5 -> -7.6 / -7.5. Still dead in 2018-26 (0.07). "
                   "Non-exact open-print noise would look exactly like a same-day gap fade in daily data, so the 2000-2017 effect stays unexplained, not confirmed."},
        {"exp_id": "N15", "finding_name": "XS_NIGHT_LPS", "verdict": "weak",
         "reason": "Validation gross 1.46 -> 1.45 / 1.44, net 0.06 -> 0.05. Unchanged by the open audit (cost-protected, as N15V found)."},
        {"exp_id": "N6", "finding_name": "ON_only_IWM", "verdict": "weak",
         "reason": "Validation ON 0.74 -> 0.75 / 0.74 vs BH 0.39 -> 0.37 / 0.36; net 0.39 -> 0.39 / 0.38; incremental t 0.99 -> 1.07 / 1.04. Unchanged."},
        {"exp_id": "N6", "finding_name": "TOP_ON_overnight_rotation_ETFs", "verdict": "weak",
         "reason": "Validation TOP-EW +5.8%/yr (t 5.2) -> +5.5% (t 5.0) / +5.4% (t 4.9), net -0.13 -> -0.16. Design-period evidence was inflated by "
                   "bad opens: +10.4% (t 6.6) -> +7.9% (t 4.9) / +7.2% (t 4.0); the SPDR-only design t 5.7 -> 5.3 / 2.8 and SPDR validation "
                   "t 2.3 -> 2.5 / 1.4 (broad)."},
        {"exp_id": "N6", "finding_name": "TOP_ON_overnight_rotation_38_stocks", "verdict": "weak",
         "reason": "Robust: TOP-EW +8.3% (t 4.45) -> +8.3% (t 4.34) / +9.2% (t 4.74); net 0.73 -> 0.72 / 0.79. Opens are not the issue "
                   "(hindsight-selected names and costs are, per N6V)."},
        {"exp_id": "N6", "finding_name": "DD_rev_day_session_reversal_EW_index4", "verdict": "weak",
         "reason": "Validation gross 0.756 (t 3.45) -> 0.757 (t 3.45) / 0.749 (t 3.41); net 0.53 -> 0.53 / 0.52. Unchanged by opens."},
        {"exp_id": "N6", "finding_name": "Halfstep_propagators_and_entropy_production (pre-2008 SPDR G_ND)", "verdict": "descriptive",
         "reason": "Pre-2008 SPDR G_ND -0.160 (t -9.6) -> -0.163 (t -9.6) / -0.164 (t -9.8): not produced by exact stale/filled opens. It is equivalent "
                   "to the SPDR open being a noisier price than the close (excess open-to-open variance ~ a 35-43 bp noise sd in 1999-2007, ~26-31 bp in "
                   "2008-17, 0 in 2018-26); daily data cannot separate that from a true reversal. Keep descriptive, flag as possible data/microstructure."},
        {"exp_id": "N6", "finding_name": "Tug_of_war_overnight_vs_intraday_legs_of_ON21_sort", "verdict": "descriptive",
         "reason": "SPDR design legs roughly halve after masking (overnight 2.35 -> 1.37 / 1.41, intraday -1.72 -> -0.68 / -0.59); full-sample 1.22 -> 0.85 / 0.82. "
                   "SPDR_IND validation legs are robust (1.04 -> 1.01 / 0.99). N6's design-period SPDR tug-of-war numbers should be cut."},
        {"exp_id": "N6", "finding_name": "LETF_overnight_intraday_split_vs_L_x_underlying", "verdict": "descriptive",
         "reason": "Residual means mostly robust: SQQQ +7.6%/-5.9% -> +7.4%/-5.6% (t 8.6/-7.3); SOXS +24.6%/-25.7% -> +23.3%/-23.8%. TQQQ overnight residual "
                   "-0.4% -> 0.0%, intraday -2.6% -> -3.2% (t -4.6). UPRO's on/id residual correlation -0.45 -> -0.18 (flagged days drove most of it)."},
        {"exp_id": "N11", "finding_name": "dose-response c (y_on on I_dv x z_cc, date FE)", "verdict": "descriptive",
         "reason": "Robust: c -0.579 (t_date -4.16) -> -0.591 (-4.25) / -0.593 (-4.27); I_gam -0.192 -> -0.196 / -0.197; DiD high -0.056 (t -3.22) -> -0.057 (-3.27). "
                   "Quarter TWFE weakens slightly: log Var(cc)/Var(oo) +1.13 (t 3.39) -> +1.03 (3.12); VR5 -0.91 (t -3.58) -> -0.83 (-3.19)."},
        {"exp_id": "N7", "finding_name": "S1_basket_btc_gap_continuation_PRIMARY", "verdict": "weak",
         "reason": "Opens (beyond N7's own exact-zero filter): 55 extra basket name-days removed in 2018-21 (MARA 33, RIOT 21). Gross 0.78 (t 2.25) -> 0.82 (t 2.36), "
                   "net -0.02 -> 0.05; 2022-26 0.46 -> 0.47. Unchanged verdict."},
        {"exp_id": "N7", "finding_name": "S4_futures_gap_continuation_SPY_QQQ", "verdict": "dead",
         "reason": "0 primary-flagged SPY/QQQ opens in the S4 window (1 broad), so the open audit cannot rescue or sink it; N7V's refutation "
                   "(a mislabelled gap fade, net -0.8) stands. Exact-equality flags do not capture the 12% of SPY days where Yahoo's open is not the first trade."},
        {"exp_id": "N13", "finding_name": "QQQ/TQQQ closing-print mode (MOC, 15:30 signal)", "verdict": "dead",
         "reason": "Uses no daily open (close-to-close panel + 15:30 hourly price), so unaffected. N13V's net -0.8 at the shared costs stands."},
        {"exp_id": "N13", "finding_name": "QQQ/TQQQ close transition (MOC->MOO, theoretical)", "verdict": "dead",
         "reason": "Sensitive to 10 flagged QQQ/TQQQ opens: gross SR 1.71 (t 4.14) -> 1.49 (sessions dropped) / 1.27 (flagged legs zeroed); "
                   "break-even 0.44 -> 0.48-0.52 bp, still far below costs."},
        {"exp_id": "N2", "finding_name": "P3 next-day overnight reversal (2024-26)", "verdict": "dead",
         "reason": "Unchanged: pooled ALL slope -0.234 (t_boot -2.25) -> -0.235 (-2.28) / -0.236 (-2.28)."},
        {"exp_id": "N12", "finding_name": "EM_ETF_overnight_reversal_to_US_session", "verdict": "weak",
         "reason": "Opens do not matter: validation gross 1.015 (t 4.61) -> 1.021 / 1.013, net 0.643 -> 0.648 / 0.639; 2015-26 0.74 -> 0.75 "
                   "(net 0.39 -> 0.40). The verdict follows N12V, not the opens: known effect (Levy-Lieberman 2013), much of the edge "
                   "is in the last hour, implementable net Sharpe about 0.25."},
    ]


def count_variants(A):
    """Specifications re-evaluated (strategy or regression x mask variant; periods of one specification not counted
    separately).  'none' reruns are counted because they are the reproduction checks."""
    b = {"N6 (94 specs: part1 15 instruments, TOP_ON 6, pooled products 20, part3 rules 25, DD_rev 5, LETF residuals 14, "
         "tug-of-war 9) x 3 masks": 94 * 3,
         "N8 (strategies 12, breadth 54, placebo 6, robustness 3, overnight/intraday decomposition 4) x 4 masks": 79 * 4,
         "N15 (strategies 14, FM/propagator/SPY regressions 9, gap placebo 1, attention robustness 2 x 13) x 3 masks": 50 * 3,
         "N11 (daily regressions 8, quarter TWFE 12) x 3 masks": 20 * 3,
         "N7 (basket regressions 8, S1/S1b/S1e 3, long-history 10) x 3 masks": 21 * 3,
         "N13 (transition strategies 8) x 4 variants": 8 * 4,
         "N2 (pooled next-overnight 4, long-history 18) x 3 masks": 22 * 3,
         "N12 (EM book + own-reversal baseline) x 3 masks": 2 * 3,
         "N5 switch-day overlap x 2 masks": 2,
         "open-print noise translation (4 groups x 3 periods x 2 estimators)": 24,
         "mask definitions (primary, broad, a_or_broad_eqc, primary_excl_era)": 4}
    return int(sum(b.values())), b


def main():
    if "--rerun" in sys.argv:
        rerun_helpers()
    res = {"experiment": "OPENA_audit", "scripts": sorted(rel(p) for p in HERE.glob("OPENA_audit*.py")),
           "mask": mask_overview()}
    log("mask overview done")
    res["exposure_flagged_opens_in_experiment_samples"] = exposure()
    log("exposure done")
    res["N5_switch_day_check"] = n5_check()
    res["open_print_noise_diagnostic"] = open_noise()
    log("open-noise diagnostic done")
    res["original_vs_corrected"] = aggregate()
    res["original_vs_corrected_note"] = ("Each helper first reruns the original code unmasked ('none'); every 'none' row reproduces the "
                                         "original JSON to the printed precision (exceptions: N8/N2 placebo and bootstrap draws differ "
                                         "slightly because the RNG stream differs). 'primary' = task mask, 'broad' = primary plus every exact "
                                         "open==close / open==previous close. N13 variants: drop = whole session dropped (N13's own missing-data "
                                         "rule), zero = flagged legs set to 0.")
    res["early_open_exact_print_shares"] = early_open_shares()
    res["unreliable_era_use"] = era_use(res["early_open_exact_print_shares"], res["original_vs_corrected"])
    res["recommended_verdicts"] = verdicts()
    res["n_variants_tried"], res["n_variants_breakdown"] = count_variants(res["original_vs_corrected"])
    res["runtime_s"] = round(time.time() - T0, 1)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: None))
    log("saved", OUT, "variants", res["n_variants_tried"])


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
