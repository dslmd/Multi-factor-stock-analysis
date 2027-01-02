#!/usr/bin/env python3
"""R5_fomc_retarded_propagator -- FOMC-identified retarded network propagator + fluctuation-dissipation test.

Hypothesis H06 (novel, low prior)
---------------------------------
A scheduled FOMC announcement is an exogenous kick that arrives at a known time. Its day-0 industry
shock r0 is the beta-residual return on announcement day d. That shock may propagate along the BEA
input-output network. The test uses two network signals:
    g1 = A r0                          (1 hop; A = customer / supplier / both, zero diagonal, row-normalised)
    g2 = A2o r0                        (open 2-walks: A@A with its diagonal, i.e. the closed walks
                                        i->j->i, removed, then re-row-normalised)
g1 is cross-sectionally residualised on [1, r0] and g2 on [1, r0, g1] (same day). Slow processing of the
network implications of monetary news would make g1 and g2 predict industry returns over d+1..d+5
(enter at close d) or d+2..d+6 (one-day skip, the stale-price-robust version).

Fluctuation-dissipation (FDT) test: the response to an identified external kick should equal what the
spontaneous lagged correlation predicts for the same input. Two versions:
  (a) scalar network kernel: the pooled day-fixed-effect slope b of the 5-day beta-residual response on
      g1 (in return units, so a per-unit-input response), FOMC days vs clean non-event days;
  (b) multivariate: a ridge propagator G5 (r0 -> 5-day response), estimated past-only on clean
      non-event days. Its prediction for each FOMC input is compared with the realised response, and
      its out-of-sample calibration slope on non-event days is the benchmark.
FDT violation = event response >> spontaneous prediction.

Placebos: (1) the identical construction on all non-FOMC days (and on clean days, excluding +-6 trading
days around FOMC); (2) 1000 random pseudo-event sets matched on the VIX tercile of day d-1 (full-sample
terciles; a second scheme matches calendar year plus within-year tercile); (3) a node-label permutation
of the IO network (same topology, scrambled identities), primary signal only.

Universes: FF49 VW daily industries (48, 'Other' dropped: no IO crosswalk) 1994-2026, and the nine
original SPDR sector ETFs 1999-2026 (IO flows aggregated FF49 -> sector by a hand crosswalk).

All hyper-parameters are fixed a priori (H=5, 252-day betas, IO table year min(max(Y-2,1997),2023),
G5 window 1260 days, ridge 1.0, as in E1/E2). There is no design period, because FOMC announcements
start in 1994, so 1994-2026 is all validation; 2015-2026 is reported separately.
Primary pre-specified test: FF49, customer network, g1, skip=1 (d+2..d+6).

Run: cd research/feynman_alpha && timeout 1800 python3 experiments/R5_fomc_retarded_propagator.py

Output: results/R5_fomc_retarded_propagator.json (summary statistics), figures, and
results/R5_fomc_retarded_propagator_events.csv, which holds the FOMC meeting calendar only (Federal Reserve Board,
public domain). The per-event signal returns (derived from Ken French industry and Yahoo ETF returns) go to
data/private_results/R5_fomc_retarded_propagator_events.csv and are not published (DATA_LICENSES.md).
"""
from __future__ import annotations

import html as htmlmod
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import DEFAULT_UA, private_path, rel  # noqa: E402
import diagrams  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
NAME = "R5_fomc_retarded_propagator"
RAW_FOMC = ROOT / "data" / "raw" / "fomc"
FOMC_CSV = core.CLEAN / "fomc_dates.csv"
T0 = time.time()

# ----------------------------------------------------------------------------- fixed a priori
H = 5                      # holding days
SKIPS = (0, 1)             # 0: d+1..d+5 (enter at close d); 1: d+2..d+6
BETA_WIN, BETA_MIN = 252, 126
EXCL = 6                   # clean non-event days: no FOMC day within +-6 trading days
NPSEUDO = 1000
NPERM = 500
SEED = 20261230
G5_WIN, G5_LAM = 1260, 1.0
EV_PER_YEAR = 8.0
COST_BP = 5.0              # realistic one-way cost for sector ETFs (bp)
NW_LAG_DAILY = 10          # overlapping 5-day windows on consecutive formation days
KINDS = ("cust", "supp", "both")
SIGS = ("g1", "g2")
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PRIMARY = ("cust", "g1", 1)
Z_MDE = 1.959964 + 0.841621  # 5% two-sided, 80% power
PERIODS = {"all": ("1994-01-01", "2026-12-31"), "1994-2007": ("1994-01-01", "2007-12-31"),
           "2008-2014": ("2008-01-01", "2014-12-31"), "2015-2026": ("2015-01-01", "2026-12-31")}
ETF9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
# FF49 -> original nine SPDR sectors (pre-2018 GICS: telecom in XLK, media in XLY, REITs in XLF)
SECTOR_OF = {
    "Agric": "XLP", "Food": "XLP", "Soda": "XLP", "Beer": "XLP", "Smoke": "XLP", "Hshld": "XLP",
    "Toys": "XLY", "Fun": "XLY", "Books": "XLY", "Clths": "XLY", "Txtls": "XLY", "Autos": "XLY",
    "PerSv": "XLY", "Rtail": "XLY", "Meals": "XLY",
    "Hlth": "XLV", "MedEq": "XLV", "Drugs": "XLV",
    "Chems": "XLB", "Rubbr": "XLB", "BldMt": "XLB", "Steel": "XLB", "Gold": "XLB", "Mines": "XLB",
    "Paper": "XLB", "Boxes": "XLB",
    "Cnstr": "XLI", "FabPr": "XLI", "Mach": "XLI", "ElcEq": "XLI", "Aero": "XLI", "Ships": "XLI",
    "Guns": "XLI", "BusSv": "XLI", "Trans": "XLI", "Whlsl": "XLI",
    "Coal": "XLE", "Oil": "XLE", "Util": "XLU",
    "Telcm": "XLK", "Hardw": "XLK", "Softw": "XLK", "Chips": "XLK", "LabEq": "XLK",
    "Banks": "XLF", "Insur": "XLF", "RlEst": "XLF", "Fin": "XLF",
}
NVAR = {"strategies": 0, "hedged_strategies": 0, "fdt_kernel_tests": 0, "g5_tests": 0, "perm_tests": 0,
        "kernel_profiles": 0}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ 1. FOMC calendar scrape
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                          "nov", "dec"])}
EXCLUDE_WORDS = ("unscheduled", "cancel", "notation", "conference call")
URL_CAL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
URL_HIST = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"
STMT_RE = re.compile(r"(?:pressreleases/monetary|press/monetary/(?:\d{4}/)?|press/general/\d{4}/|/fomc/)(\d{8})", re.I)


def _fetch(url: str, path: Path, refresh: bool = False) -> str | None:
    """Download once into data/raw/fomc (plain text, parsed with regexes only). The request goes through
    data_terms.get_checked(): the URL and every redirect hop pass check_fetch_allowed()."""
    if path.exists() and path.stat().st_size > 10000 and not refresh:
        return path.read_text(encoding="utf-8", errors="replace")
    import requests
    from data_terms import get_checked
    with requests.Session() as s:
        r = get_checked(s, url, headers={"User-Agent": DEFAULT_UA}, timeout=60)
    if r.status_code != 200:
        return None
    path.write_text(r.text, encoding="utf-8")
    time.sleep(0.3)
    return r.text


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _mon(s: str) -> int:
    return MONTHS[s.strip().lower()[:3]]


def parse_span(txt: str, year: int):
    """'February 3-4' | 'January 31-February 1' | 'Apr/May 30-1' | 'January 31' -> (first day, last day)."""
    t = re.sub(r"\(.*?\)", " ", txt).replace("*", " ")
    t = re.sub(r"\b(Meeting|Conference Call)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    m = re.match(r"^([A-Za-z]+)/([A-Za-z]+)\s+(\d{1,2})\s*-\s*(\d{1,2})$", t)
    if m:
        return pd.Timestamp(year, _mon(m[1]), int(m[3])), pd.Timestamp(year, _mon(m[2]), int(m[4]))
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2})\s*-\s*([A-Za-z]+)\s+(\d{1,2})$", t)
    if m:
        return pd.Timestamp(year, _mon(m[1]), int(m[2])), pd.Timestamp(year, _mon(m[3]), int(m[4]))
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2})\s*-\s*(\d{1,2})$", t)
    if m:
        return pd.Timestamp(year, _mon(m[1]), int(m[2])), pd.Timestamp(year, _mon(m[1]), int(m[3]))
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2})$", t)
    if m:
        d = pd.Timestamp(year, _mon(m[1]), int(m[2]))
        return d, d
    raise ValueError(f"cannot parse FOMC date text {txt!r}")


def _stmt_date(block: str):
    for href, text in re.findall(r'<a href="([^"]+)"[^>]*>(.*?)</a>', block, re.S):
        if _clean(text).lower().startswith("statement"):
            m = re.search(r"((?:19|20)\d{6})", href)
            if m:
                return pd.Timestamp(m[1])
    for m in STMT_RE.finditer(block):
        try:
            return pd.Timestamp(m[1])
        except ValueError:
            continue
    return pd.NaT


def parse_historical(txt: str, year: int) -> list[dict]:
    out = []
    # 1994-2010 pages use class="panel panel-default", 2011+ use class="panel panel-default panel-padded"
    for blk in re.split(r'<div class="panel panel-default[^"]*">', txt)[1:]:
        m = re.search(r"<h5[^>]*>(.*?)</h5>", blk, re.S)
        if not m:
            continue
        head = _clean(m.group(1))
        label = re.sub(r"\s*-\s*\d{4}\s*$", "", head)
        low = label.lower()
        excl = [w for w in EXCLUDE_WORDS if w in low]
        start, end = parse_span(label, year)
        out.append(dict(year=year, label=head, start=start, end=end, scheduled=("meeting" in low) and not excl,
                        excluded_reason=",".join(excl) if excl else ("" if "meeting" in low else "not a meeting"),
                        statement_date=_stmt_date(blk), sep=False, source=f"fomchistorical{year}.htm"))
    return out


def parse_calendar(txt: str) -> list[dict]:
    out = []
    for p in re.split(r'<div class="panel-heading"><h4><a id="\d+">', txt)[1:]:
        year = int(p[:4])
        for blk in re.split(r'<div class="[^"]*row fomc-meeting"', p)[1:]:
            mo = re.search(r"fomc-meeting__month[^>]*>(.*?)</div>", blk, re.S)
            dt = re.search(r"fomc-meeting__date[^>]*>(.*?)</div>", blk, re.S)
            if not (mo and dt):
                continue
            label = f"{_clean(mo.group(1))} {_clean(dt.group(1))}"
            low = label.lower()
            excl = [w for w in EXCLUDE_WORDS if w in low]
            start, end = parse_span(label, year)
            sm_ = re.search(r"pressreleases/monetary(\d{8})a\.htm", blk)
            out.append(dict(year=year, label=label, start=start, end=end, scheduled=not excl,
                            excluded_reason=",".join(excl), statement_date=pd.Timestamp(sm_[1]) if sm_ else pd.NaT,
                            sep="*" in label, source="fomccalendars.htm"))
    return out


def build_fomc_dates(cal: pd.DatetimeIndex, refresh: bool = False):
    RAW_FOMC.mkdir(parents=True, exist_ok=True)
    rows = []
    ctxt = _fetch(URL_CAL, RAW_FOMC / "fomccalendars.htm", refresh)
    crow = parse_calendar(ctxt) if ctxt else []
    cyears = {r["year"] for r in crow}
    rows += [r for r in crow if 1994 <= r["year"] <= 2026]
    for y in range(1994, 2027):
        if y in cyears:
            continue
        t = _fetch(URL_HIST.format(y=y), RAW_FOMC / f"fomchistorical{y}.htm", refresh)
        if t is None:
            raise RuntimeError(f"FOMC page for {y} unavailable")
        rows += parse_historical(t, y)
    df = pd.DataFrame(rows).sort_values(["end", "start"]).reset_index(drop=True)
    excluded = df[~df.scheduled][["label", "end", "excluded_reason"]]
    s = df[df.scheduled].copy().reset_index(drop=True)
    # merge 'meetings' on consecutive calendar days (2003-09-15 special session + 2003-09-16 policy meeting)
    gap = s["end"].diff().dt.days
    drop_prev = np.where(gap.values[1:] <= 1)[0]
    merged = [f"{s.loc[i, 'label']} -> merged into {s.loc[i + 1, 'label']}" for i in drop_prev]
    s = s.drop(index=drop_prev).reset_index(drop=True)
    s = s[s["end"] <= pd.Timestamp("2026-12-30")]
    # announcement day must be a trading day
    pos = cal.searchsorted(s["end"].values)
    s["date"] = [cal[p] if p < len(cal) else pd.NaT for p in pos]
    moved = s.loc[s["date"] != s["end"], ["label", "end", "date"]]
    s["statement_matches"] = (s["statement_date"].isna()) | (s["statement_date"] == s["end"])
    mism = s.loc[~s["statement_matches"], ["label", "end", "statement_date"]]
    out = s[["date", "start", "end", "label", "sep", "statement_date", "statement_matches", "source"]]
    cnt = out["date"].dt.year.value_counts()
    bad = {y: int(cnt.get(y, 0)) for y in range(1994, 2027) if cnt.get(y, 0) < 7}
    if bad:  # 8 scheduled meetings a year (2020: 7, March meeting cancelled) -> a parsing failure otherwise
        raise RuntimeError(f"FOMC parse incomplete, scheduled meetings per year: {bad}")
    out.to_csv(FOMC_CSV, index=False, date_format="%Y-%m-%d")
    info = {"n_scheduled": int(len(out)), "first": str(out["date"].min().date()), "last": str(out["date"].max().date()),
            "per_year": {int(k): int(v) for k, v in out["date"].dt.year.value_counts().sort_index().items()},
            "excluded": [f"{r.label} [{r.excluded_reason}]" for r in excluded.itertuples()],
            "merged_consecutive_day": merged,
            "moved_to_next_trading_day": [f"{r.label}: {r.end.date()} -> {r.date.date()}" for r in moved.itertuples()],
            "statement_link_mismatch": [f"{r.label}: end {r.end.date()} vs statement {r.statement_date.date()}"
                                        for r in mism.itertuples()],
            "n_with_statement_link": int(out["statement_date"].notna().sum()),
            "csv": rel(FOMC_CSV), "raw_html": rel(RAW_FOMC),
            "rule": "announcement = last day of each scheduled meeting (heading contains 'Meeting', no "
                    "'(unscheduled)'/'(cancelled)'/'(notation vote)'/'Conference Call'); 2021-2026 from fomccalendars.htm, "
                    "1994-2020 from fomchistorical{YEAR}.htm"}
    return pd.DatetimeIndex(out["date"].values), info


# ============================================================================ 2. data + building blocks
def to_ns(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(idx, dtype="datetime64[ns]"))


def load_ff49():
    R = core.industries(49, "vw", "d")  # excess returns
    R.index = to_ns(R.index)
    R = R.drop(columns=["Other"]).loc["1992-01-01":]
    F = core.factors("d")
    F.index = to_ns(F.index)
    return R, F["MKT"].reindex(R.index), F


def load_etf(F: pd.DataFrame):
    E = core.load("etf_ret_d")
    E.index = to_ns(E.index)
    E = E.loc["1998-12-22":, ["SPY"] + ETF9]
    rf = F["RF"].reindex(E.index).ffill()
    X = E.sub(rf, axis=0)
    return X[ETF9], X["SPY"]


def load_ff_sectors(R48: pd.DataFrame) -> pd.DataFrame:
    """Synthetic SPDR-style sectors from FF48 industries (replication universe for the ETF test): cap-weighted
    excess returns, weights = n_firms x average firm size at the last month-end strictly before each day."""
    cap = core.load("ind49_nfirms_m") * core.load("ind49_size_m")
    cap.index = to_ns(cap.index)
    capd = cap.reindex(R48.index - pd.Timedelta(days=1), method="ffill")
    capd.index = R48.index
    out = {}
    for sct in ETF9:
        cols = [c for c in R48.columns if SECTOR_OF.get(c) == sct]
        w = capd[cols].where(R48[cols].notna())
        out[sct] = (R48[cols] * w).sum(1, min_count=1) / w.sum(1)
    return pd.DataFrame(out)[ETF9]


def rolling_beta(R: pd.DataFrame, m: pd.Series) -> pd.DataFrame:
    """beta_t from days t-252..t-1 (strictly before t), pairwise complete."""
    M = pd.DataFrame(np.repeat(m.values[:, None], R.shape[1], axis=1), index=R.index, columns=R.columns)
    ok = R.notna() & M.notna()
    Rm, Mm = R.where(ok), M.where(ok)

    def roll(X):
        return X.shift(1).rolling(BETA_WIN, min_periods=BETA_MIN).mean()

    cov = roll(Rm * Mm) - roll(Rm) * roll(Mm)
    var = roll(Mm * Mm) - roll(Mm) ** 2
    return cov / var


def io_matrices(kind: str, cols_idx=None, agg: np.ndarray | None = None) -> dict:
    """year -> (A, A2o): A row-normalised with zero diagonal; A2o = A@A minus its diagonal, row-normalised."""
    z = np.load(core.CLEAN / "io_ff49_flows.npz")
    out = {}
    for y in range(1997, 2024):
        F = z[f"y{y}"].astype(float)
        F = agg.T @ F @ agg if agg is not None else F[np.ix_(cols_idx, cols_idx)]
        F = F.copy()
        np.fill_diagonal(F, 0.0)
        M = {"cust": F, "supp": F.T, "both": F + F.T}[kind].copy()
        A = diagrams.row_normalize(M)
        np.fill_diagonal(A, 0.0)
        A2 = A @ A
        np.fill_diagonal(A2, 0.0)  # closed walks i->j->i
        A2 = diagrams.row_normalize(A2)
        out[y] = (A, A2)
    return out


def cs_resid(y: np.ndarray, Xs: list) -> np.ndarray:
    """Per-row OLS residual of y (T x N) on [1, X1..Xk]; rows with any NaN -> NaN. Raw units."""
    X = np.stack(Xs, axis=2)
    valid = np.isfinite(y).all(1) & np.isfinite(X).all(axis=(1, 2))
    y0 = np.where(valid[:, None], y, 0.0)
    X0 = np.where(valid[:, None, None], X, 0.0)
    yc = y0 - y0.mean(1, keepdims=True)
    Xc = X0 - X0.mean(1, keepdims=True)
    k = X.shape[2]
    G = np.einsum("tnk,tnl->tkl", Xc, Xc) + 1e-20 * np.eye(k)[None]
    b = np.linalg.solve(G, np.einsum("tnk,tn->tk", Xc, yc)[..., None])[..., 0]
    r = yc - np.einsum("tnk,tk->tn", Xc, b)
    r[~valid] = np.nan
    return r


def network_signals(E0: np.ndarray, years: np.ndarray, mats: dict, rows: np.ndarray | None = None):
    """g1 = A r0 resid on [1, r0]; g2 = A2o r0 resid on [1, r0, g1]. Table year = clip(Y-2, 1997, 2023)."""
    T, N = E0.shape
    rows = np.arange(T) if rows is None else rows
    G1 = np.full((len(rows), N), np.nan)
    G2 = np.full((len(rows), N), np.nan)
    ty = np.clip(years[rows] - 2, 1997, 2023)
    for y in np.unique(ty):
        r = np.where(ty == y)[0]
        A, A2 = mats[int(y)]
        G1[r] = E0[rows[r]] @ A.T
        G2[r] = E0[rows[r]] @ A2.T
    X0 = E0[rows]
    return cs_resid(G1, [X0]), cs_resid(G2, [X0, G1]), G1


def fwd_sum(X: np.ndarray, a: int, b: int) -> np.ndarray:
    """out[t] = sum_{s=t+a}^{t+b} X[s]; NaN if the window leaves the sample or holds a NaN."""
    T = X.shape[0]
    fin = np.isfinite(X)
    cs = np.concatenate([np.zeros((1,) + X.shape[1:]), np.cumsum(np.where(fin, X, 0.0), 0)])
    cn = np.concatenate([np.zeros((1,) + X.shape[1:]), np.cumsum(~fin, 0)])
    out = np.full(X.shape, np.nan)
    t = np.arange(T)
    lo, hi = t + a, t + b + 1
    ok = (hi <= T) & (lo >= 0)
    out[ok] = cs[hi[ok]] - cs[lo[ok]]
    bad = np.zeros(X.shape, bool)
    bad[ok] = (cn[hi[ok]] - cn[lo[ok]]) > 0
    out[bad] = np.nan
    return out


def rank_w(S: np.ndarray, index) -> np.ndarray:
    return core.cs_rank_weights(pd.DataFrame(S, index=index)).values


def pnl(W: np.ndarray, Y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(W).any(1) & np.isfinite(Y).all(1)
    p = np.nansum(np.where(np.isfinite(W), W, 0.0) * np.where(np.isfinite(Y), Y, 0.0), 1)
    p[~ok] = np.nan
    return p


# ============================================================================ 3. statistics
def nw_se(x, lag: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    u = x - x.mean()
    lrv = u @ u / n
    for lg in range(1, lag + 1):
        lrv += 2 * (1 - lg / (lag + 1)) * (u[lg:] @ u[:-lg]) / n
    return float(np.sqrt(max(lrv, 0.0) / n))


def event_stats(x) -> dict:
    """Non-overlapping event returns (one 5-day window per FOMC meeting)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8:
        return {"n": n}
    m, s = x.mean(), x.std(ddof=1)
    se = s / np.sqrt(n)
    return {"n": n, "mean_bp": m * 1e4, "sd_bp": s * 1e4, "t": m / se, "t_nw": core.nw_tstat(pd.Series(x)),
            "sr_event": m / s, "sr_ann": m / s * np.sqrt(EV_PER_YEAR), "hit": float((x > 0).mean()),
            "turnover_per_event": 4.0, "breakeven_bps": m / 4.0 * 1e4,
            "net_sr_ann": (m - 4 * COST_BP / 1e4) / s * np.sqrt(EV_PER_YEAR),
            "mde_bp": Z_MDE * se * 1e4, "mde_sr_ann": Z_MDE / np.sqrt(n) * np.sqrt(EV_PER_YEAR)}


def form_stats(x) -> dict:
    """Overlapping 5-day windows formed on consecutive (non-event) days: NW se with lag 10."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return {"n": n}
    m, s = x.mean(), x.std(ddof=1)
    se = nw_se(x, NW_LAG_DAILY)
    return {"n": n, "mean_bp": m * 1e4, "sd_bp": s * 1e4, "se_bp": se * 1e4, "t_nw": m / se, "sr_window": m / s,
            "sr_ann_nonoverlap": m / s * np.sqrt(252 / H)}


def ratio_est(sxy, sxx, lag: int) -> dict:
    ok = np.isfinite(sxy) & np.isfinite(sxx)
    a, b = sxy[ok], sxx[ok]
    if len(a) < 10:
        return {"n": int(len(a))}
    beta = a.sum() / b.sum()
    psi = (a - beta * b) / b.mean()
    se = nw_se(psi, lag)
    return {"b": float(beta), "se": se, "t": float(beta / se), "n": int(len(a))}


def diff_est(e: dict, n: dict) -> dict:
    if "b" not in e or "b" not in n:
        return {}
    d = e["b"] - n["b"]
    se = np.sqrt(e["se"] ** 2 + n["se"] ** 2)
    return {"diff": d, "se": se, "t": d / se, "ratio": e["b"] / n["b"] if abs(n["b"]) > 1e-12 else np.nan,
            "mde_diff": Z_MDE * se}


def pval(actual: float, dist: np.ndarray) -> dict:
    dist = dist[np.isfinite(dist)]
    mu, sd = dist.mean(), dist.std()
    return {"actual": float(actual), "pseudo_mean": float(mu), "pseudo_sd": float(sd),
            "z": float((actual - mu) / sd) if sd > 0 else np.nan,
            "p_one_sided": float((1 + np.sum(dist >= actual)) / (1 + len(dist))),
            "p_two_sided": float((1 + np.sum(np.abs(dist - mu) >= abs(actual - mu))) / (1 + len(dist))),
            "n_sets": int(len(dist))}


def event_alpha(y, Fw, bases: dict | None = None) -> dict:
    cols = list(bases or {}) + FCOLS
    df = pd.DataFrame(Fw, columns=FCOLS)
    df.insert(0, "y", y)
    for k, v in (bases or {}).items():
        df[k] = v
    df = df.dropna()
    if len(df) < 30:
        return {"n": int(len(df))}
    m = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HC1")
    return {"alpha_bp_event": float(m.params["const"] * 1e4), "alpha_ann_pct": float(m.params["const"] * EV_PER_YEAR * 100),
            "alpha_t": float(m.tvalues["const"]), "r2": float(m.rsquared), "n": int(len(df)),
            "betas": {c: [round(float(m.params[c]), 3), round(float(m.tvalues[c]), 2)] for c in cols}}


def compact_ev(d: dict) -> dict:
    keys = ["n", "mean_bp", "sd_bp", "t", "sr_ann", "net_sr_ann", "breakeven_bps", "mde_bp", "hit"]
    return {k: (round(d[k], 4) if isinstance(d.get(k), float) else d.get(k)) for k in keys if k in d}


# ============================================================================ 4. analysis of one universe
def pseudo_sets(pos_F, pool, vix_prev, years, sample_mask, rng, mode):
    T = len(vix_prev)
    lab = np.full(T, -1)
    if mode == "vix":
        q = np.nanquantile(vix_prev[sample_mask], [1 / 3, 2 / 3])
        lab[sample_mask] = np.digitize(vix_prev[sample_mask], q)
        key = lab
    else:  # same calendar year and same within-year VIX tercile
        for y in np.unique(years[sample_mask]):
            r = np.where(sample_mask & (years == y))[0]
            q = np.nanquantile(vix_prev[r], [1 / 3, 2 / 3])
            lab[r] = np.digitize(vix_prev[r], q)
        key = years * 10 + lab
    kF, kP = key[pos_F], key[pool]
    PS = np.empty((NPSEUDO, len(pos_F)), dtype=int)
    for k in np.unique(kF):
        ev = np.where(kF == k)[0]
        cand = pool[kP == k]
        if len(cand) < 5:  # fall back to the same tercile in any year
            cand = pool[lab[pool] == lab[pos_F[ev[0]]]]
        PS[:, ev] = rng.choice(cand, size=(NPSEUDO, len(ev)), replace=True)
    return PS


def g5_fdt(Ev, CRs, pos_F, train_mask, oos_mask, skip):
    """Past-only ridge propagator r0 -> 5-day residual response, trained on clean non-event days.
    Refit at each FOMC event on the trailing G5_WIN days whose response window ends before d.
    Returns the predictions for the event inputs and OOS predictions on clean days up to the next event."""
    T, N = Ev.shape
    predE = np.full((len(pos_F), N), np.nan)
    predN = np.full((T, N), np.nan)
    nxt = list(pos_F[1:]) + [T]
    for k, p in enumerate(pos_F):
        tr = np.arange(max(0, p - G5_WIN), p - (H + skip))
        tr = tr[train_mask[tr]]
        if len(tr) < 250:
            continue
        X, Y = Ev[tr], CRs[tr]
        mx, sx, my, sy = X.mean(0), X.std(0), Y.mean(0), Y.std(0)
        G = diagrams.ridge_propagator((X - mx) / sx, (Y - my) / sy, G5_LAM)
        predE[k] = (((Ev[p] - mx) / sx) @ G.T) * sy
        q = np.arange(p + 1, nxt[k])
        q = q[oos_mask[q]]
        if len(q):
            predN[q] = (((Ev[q] - mx) / sx) @ G.T) * sy
    return predE, predN


def demean_rows(X):
    return X - np.nanmean(X, 1, keepdims=True)


def analyse(tag: str, R: pd.DataFrame, mkt: pd.Series, mats: dict, fomc: pd.DatetimeIndex, vix: pd.Series,
            F: pd.DataFrame, start: str, rng) -> tuple[dict, dict]:
    log(f"--- {tag}: {R.shape[1]} assets, calendar {R.index[0].date()}..{R.index[-1].date()}")
    cal = R.index
    T, N = R.shape
    beta = rolling_beta(R, mkt)
    E = R - beta.mul(mkt, axis=0)
    Ev, Rv = E.values.astype(float), R.values.astype(float)
    years = cal.year.values
    RR = {s: fwd_sum(Rv, 1 + s, H + s) for s in SKIPS}   # raw (excess) returns, tradable P&L
    CR = {s: fwd_sum(Ev, 1 + s, H + s) for s in SKIPS}   # beta-residual response
    Fv = F[FCOLS].reindex(cal).values.astype(float)
    Fw = {s: fwd_sum(Fv, 1 + s, H + s) for s in SKIPS}
    # validity: in sample, day-0 shock defined, both holding windows complete
    insample = (cal >= pd.Timestamp(start))
    valid = insample & np.isfinite(Ev).all(1) & np.isfinite(RR[1]).all(1) & np.isfinite(CR[1]).all(1)
    fpos_all = cal.get_indexer(fomc)
    missing = [str(d.date()) for d, p in zip(fomc, fpos_all) if p < 0 and d >= cal[0] and d <= cal[-1]]
    pos_F = np.array(sorted(p for p in fpos_all if p >= 0 and valid[p]))
    is_F = np.zeros(T, bool)
    is_F[pos_F] = True
    near = np.zeros(T, bool)
    for p in fpos_all[fpos_all >= 0]:
        near[max(0, p - EXCL):min(T, p + EXCL + 1)] = True
    pos_all = np.where(valid & ~is_F)[0]
    clean = valid & ~near
    pos_clean = np.where(clean)[0]
    dF = cal[pos_F]
    log(f"{tag}: {len(pos_F)} FOMC events {dF[0].date()}..{dF[-1].date()}, non-FOMC days {len(pos_all)}, "
        f"clean days {len(pos_clean)}; FOMC dates not in calendar: {missing}")
    vix_prev = vix.reindex(cal).ffill().shift(1).values
    PS = {m: pseudo_sets(pos_F, pos_clean, vix_prev, years, valid, rng, m) for m in ("vix", "vix_year")}
    per_mask = {k: (dF >= pd.Timestamp(a)) & (dF <= pd.Timestamp(b)) for k, (a, b) in PERIODS.items()}

    out = {"n_events": int(len(pos_F)), "first_event": str(dF[0].date()), "last_event": str(dF[-1].date()),
           "n_nonfomc_days": int(len(pos_all)), "n_clean_days": int(len(pos_clean)), "fomc_dates_not_in_calendar": missing}
    ev_rows = {"date": dF}

    # ---- shocks and their dispersion
    own_W = rank_w(Ev, cal)                       # own day-0 shock (self-propagator) baseline
    sig = {}
    for kind in KINDS:
        g1r, g2r, G1 = network_signals(Ev, years, mats[kind])
        sig[kind] = {"g1": g1r, "g2": g2r}
    csd = lambda X, pos: float(np.nanmean(np.nanstd(X[pos], axis=1)))  # noqa: E731
    out["dispersion"] = {
        "cs_sd_r0_bp": {"fomc": csd(Ev, pos_F) * 1e4, "clean": csd(Ev, pos_clean) * 1e4},
        "cs_sd_g1r_cust_bp": {"fomc": csd(sig["cust"]["g1"], pos_F) * 1e4, "clean": csd(sig["cust"]["g1"], pos_clean) * 1e4},
        "abs_mkt_bp": {"fomc": float(np.nanmean(np.abs(mkt.values[pos_F]))) * 1e4,
                       "clean": float(np.nanmean(np.abs(mkt.values[pos_clean]))) * 1e4}}

    # ---- FDT moments (per-day sums) for every kind / signal / skip
    mom = {}
    for kind in KINDS:
        for sg in SIGS:
            x = sig[kind][sg]
            for s in SKIPS:
                yc = demean_rows(CR[s])
                ok = np.isfinite(x).all(1) & np.isfinite(yc).all(1)
                mom[(kind, sg, s)] = (np.where(ok, np.nansum(x * yc, 1), np.nan), np.where(ok, np.nansum(x * x, 1), np.nan))

    # ---- strategies
    strat = {}
    P_store = {}
    own_P = {s: pnl(own_W, RR[s]) for s in SKIPS}
    for kind in KINDS:
        for sg in SIGS:
            W = rank_w(sig[kind][sg], cal)
            for s in SKIPS:
                key = f"{kind}_{sg}_s{s}"
                P = pnl(W, RR[s])
                Ph = pnl(W, CR[s])
                P_store[key] = P
                NVAR["strategies"] += 1
                NVAR["hedged_strategies"] += 1
                pe = P[pos_F]
                ev_rows[key] = pe
                d = {"fomc": {k: event_stats(pe[m]) for k, m in per_mask.items()},
                     "fomc_beta_hedged": {k: compact_ev(event_stats(Ph[pos_F][m])) for k, m in per_mask.items()},
                     "nonfomc_all": form_stats(P[pos_all]), "nonfomc_clean": form_stats(P[pos_clean]),
                     "nonfomc_clean_2015_2026": form_stats(P[pos_clean[cal[pos_clean] >= pd.Timestamp("2015-01-01")]])}
                fa, nc = d["fomc"]["all"], d["nonfomc_clean"]
                dd = fa["mean_bp"] - nc["mean_bp"]
                se = np.sqrt((fa["sd_bp"] / np.sqrt(fa["n"])) ** 2 + nc["se_bp"] ** 2)
                d["fomc_minus_clean"] = {"diff_bp": dd, "se_bp": se, "t": dd / se,
                                         "sr_window_fomc": fa["sr_event"], "sr_window_clean": nc["sr_window"]}
                d["placebo_vix_matched"] = {m: pval(np.nanmean(pe), np.nanmean(P[PSm], axis=1)) for m, PSm in PS.items()}
                d["alpha"] = {k: event_alpha(pe[per_mask[k]], Fw[s][pos_F][per_mask[k]]) for k in ("all", "2015-2026")}
                bases = {"own_r0": own_P[s][pos_F]}
                if sg == "g2":
                    bases[f"{kind}_g1"] = P_store[f"{kind}_g1_s{s}"][pos_F]
                d["incremental_alpha"] = event_alpha(pe, Fw[s][pos_F], bases)
                # FDT-implied event return: the spontaneous per-unit response applied to the FOMC inputs
                sxy, sxx = mom[(kind, sg, s)]
                bN = ratio_est(sxy[pos_clean], sxx[pos_clean], NW_LAG_DAILY)["b"]
                imp = bN * np.nansum(np.where(np.isfinite(W), W, 0) * np.nan_to_num(sig[kind][sg]), 1)
                d["fdt_implied_event_mean_bp"] = float(np.nanmean(imp[pos_F]) * 1e4)
                d["fdt_implied_clean_mean_bp"] = float(np.nanmean(imp[pos_clean]) * 1e4)
                d["realised_minus_fdt_implied_t"] = float((np.nanmean(pe) - np.nanmean(imp[pos_F]))
                                                          / (np.nanstd(pe, ddof=1) / np.sqrt(np.isfinite(pe).sum())))
                strat[key] = d
    out["strategies"] = strat
    out["own_r0_strategy"] = {f"s{s}": compact_ev(event_stats(own_P[s][pos_F])) for s in SKIPS}

    # ---- FDT (a): scalar network response kernel, FOMC vs clean / all non-FOMC days, + VIX-matched placebo
    fdt = {}
    for (kind, sg, s), (sxy, sxx) in mom.items():
        NVAR["fdt_kernel_tests"] += 1
        e_ = ratio_est(sxy[pos_F], sxx[pos_F], 0)
        n_ = ratio_est(sxy[pos_clean], sxx[pos_clean], NW_LAG_DAILY)
        a_ = ratio_est(sxy[pos_all], sxx[pos_all], NW_LAG_DAILY)
        e15 = ratio_est(sxy[pos_F[per_mask["2015-2026"]]], sxx[pos_F[per_mask["2015-2026"]]], 0)
        fdt[f"{kind}_{sg}_s{s}"] = {
            "b_fomc": e_, "b_fomc_2015_2026": e15, "b_clean": n_, "b_nonfomc_all": a_,
            "fomc_minus_clean": diff_est(e_, n_),
            "placebo_vix_matched": {m: pval(e_["b"], np.nansum(sxy[PSm], 1) / np.nansum(sxx[PSm], 1)) for m, PSm in PS.items()}}
    out["fdt_kernel"] = fdt

    # ---- kernel profile (cumulative response per unit network shock, customer & both, g1)
    prof = {}
    for kind in ("cust", "supp", "both"):
        NVAR["kernel_profiles"] += 1
        x = sig[kind]["g1"]
        rows = {}
        # cumulative beta-residual price path normalised at the close of d (P(0)=0):
        #   P(k) = sum_{s=1..k} e(d+s) for k>0;  P(-(j+1)) = -sum_{s=-j..-1} e(d+s) for j>=1
        #   (day-0 return r0 is orthogonal to g1 by construction, so P(-1) has slope exactly 0)
        for k in list(range(-6, -1)) + list(range(1, 11)):
            if k < 0:
                j = -k - 1
                y = -fwd_sum(Ev, -j, -1)
            else:
                y = fwd_sum(Ev, 1, k)
            yc = demean_rows(y)
            ok = np.isfinite(x).all(1) & np.isfinite(yc).all(1)
            sxy = np.where(ok, np.nansum(x * yc, 1), np.nan)
            sxx = np.where(ok, np.nansum(x * x, 1), np.nan)
            rows[k] = {"fomc": ratio_est(sxy[pos_F], sxx[pos_F], 0),
                       "clean": ratio_est(sxy[pos_clean], sxx[pos_clean], NW_LAG_DAILY)}
        prof[kind] = rows
    out["kernel_profile_g1"] = {kind: {str(k): {"b_fomc": v["fomc"].get("b"), "se_fomc": v["fomc"].get("se"),
                                                "b_clean": v["clean"].get("b"), "se_clean": v["clean"].get("se")}
                                       for k, v in rows.items()} for kind, rows in prof.items()}
    out["kernel_profile_note"] = ("cumulative residual price path P(k) normalised at the close of day d; k<0 entries "
                                  "are pre-event (a look-ahead / pre-trend sanity check), k=1..5 is the skip-0 holding window")

    # ---- FDT (b): multivariate spontaneous propagator G5 (past-only, clean days) vs FOMC responses
    g5 = {}
    validE = np.isfinite(Ev).all(1)
    for s in SKIPS:
        NVAR["g5_tests"] += 1
        validR = validE & np.isfinite(CR[s]).all(1)
        # training may use pre-sample days (e.g. 1992-93 for FF48); OOS evaluation only on in-sample clean days
        predE, predN = g5_fdt(Ev, CR[s], pos_F, validR & ~near, clean & validR, s)
        PE, YE = demean_rows(predE), demean_rows(CR[s][pos_F])
        okE = np.isfinite(PE).all(1)
        sxyE, sxxE = np.nansum(PE * YE, 1), np.nansum(PE * PE, 1)
        PN, YN = demean_rows(predN), demean_rows(CR[s])
        okN = np.isfinite(PN).all(1) & np.isfinite(YN).all(1)
        sxyN = np.where(okN, np.nansum(PN * YN, 1), np.nan)
        sxxN = np.where(okN, np.nansum(PN * PN, 1), np.nan)
        sE = ratio_est(np.where(okE, sxyE, np.nan), np.where(okE, sxxE, np.nan), 0)
        sN = ratio_est(sxyN, sxxN, NW_LAG_DAILY)
        # network projection of the prediction: what the spontaneous propagator implies for g1 (customer)
        x = sig["cust"]["g1"]
        bpE = ratio_est(np.where(okE, np.nansum(x[pos_F] * PE, 1), np.nan), np.where(okE, np.nansum(x[pos_F] ** 2, 1), np.nan), 0)
        bpN = ratio_est(np.where(okN, np.nansum(x * np.nan_to_num(PN), 1), np.nan), np.where(okN, np.nansum(x * x, 1), np.nan), NW_LAG_DAILY)
        bE = ratio_est(np.where(okE, np.nansum(x[pos_F] * YE, 1), np.nan), np.where(okE, np.nansum(x[pos_F] ** 2, 1), np.nan), 0)
        bN = ratio_est(np.where(okN, np.nansum(x * np.nan_to_num(YN), 1), np.nan), np.where(okN, np.nansum(x * x, 1), np.nan), NW_LAG_DAILY)
        g5[f"s{s}"] = {"calib_slope_fomc": sE, "calib_slope_clean_oos": sN, "fomc_minus_clean": diff_est(sE, sN),
                       "corr_pred_real_fomc": float(np.corrcoef(PE[okE].ravel(), YE[okE].ravel())[0, 1]),
                       "corr_pred_real_clean_oos": float(np.corrcoef(PN[okN].ravel(), YN[okN].ravel())[0, 1]),
                       "n_events_pred": int(okE.sum()), "n_clean_oos_days": int(okN.sum()),
                       "cust_g1_kernel": {"realised_fomc": bE, "g5_predicted_fomc": bpE,
                                          "realised_clean_oos_days": bN, "g5_predicted_clean_oos_days": bpN}}
    out["fdt_g5"] = g5

    # ---- per-industry kernels chi_i (customer g1, both skips): FOMC vs clean days
    pind = {}
    for s in SKIPS:
        x = sig["cust"]["g1"]
        yc = demean_rows(CR[s])

        def chi(pos, lag):
            X, Y = x[pos], yc[pos]
            ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
            X, Y = X[ok], Y[ok]
            c = (X * Y).sum(0) / (X * X).sum(0)
            se = np.array([nw_se((X[:, i] * Y[:, i] - c[i] * X[:, i] ** 2) / (X[:, i] ** 2).mean(), lag) for i in range(X.shape[1])])
            return c, se
        cE, seE = chi(pos_F, 0)
        cN, seN = chi(pos_clean, NW_LAG_DAILY)
        z = (cE - cN) / np.sqrt(seE ** 2 + seN ** 2)
        okc = np.isfinite(cE) & np.isfinite(cN)
        slope = float(np.polyfit(cN[okc], cE[okc], 1)[0]) if okc.sum() > 3 else np.nan
        pind[f"s{s}"] = {"assets": list(R.columns), "chi_fomc": np.round(cE, 4).tolist(), "se_fomc": np.round(seE, 4).tolist(),
                         "chi_clean": np.round(cN, 4).tolist(), "se_clean": np.round(seN, 4).tolist(),
                         "z_diff": np.round(z, 2).tolist(), "frac_abs_z_gt_1.96": float(np.mean(np.abs(z[okc]) > 1.96)),
                         "cross_asset_corr": float(np.corrcoef(cE[okc], cN[okc])[0, 1]), "cross_asset_slope_E_on_N": slope}
    out["per_asset_kernel_cust_g1"] = pind

    # ---- network-label permutation placebo (g1, every kind): same topology, scrambled identities
    perm = {}
    rows = pos_F
    for ki, kind in enumerate(KINDS):
        dist = {s: np.empty(NPERM) for s in SKIPS}
        distb = {s: np.empty(NPERM) for s in SKIPS}
        prng = np.random.default_rng(SEED + 7 + ki)
        for b in range(NPERM):
            pm = prng.permutation(N)
            mp = {y: (A[np.ix_(pm, pm)], A2[np.ix_(pm, pm)]) for y, (A, A2) in mats[kind].items()}
            g1p, _, _ = network_signals(Ev, years, mp, rows=rows)
            Wp = rank_w(g1p, cal[rows])
            for s in SKIPS:
                dist[s][b] = np.nanmean(pnl(Wp, RR[s][rows]))
                yc = demean_rows(CR[s][rows])
                distb[s][b] = np.nansum(g1p * yc) / np.nansum(g1p * g1p)
        for s in SKIPS:
            NVAR["perm_tests"] += 1
            perm[f"{kind}_g1_s{s}"] = {"mean_pnl": pval(np.nanmean(P_store[f"{kind}_g1_s{s}"][pos_F]), dist[s]),
                                       "kernel_b": pval(fdt[f"{kind}_g1_s{s}"]["b_fomc"]["b"], distb[s])}
    out["placebo_network_permutation_g1"] = perm

    # ---- family-wise (max-T) placebo p-values across the 12 strategy variants of this universe
    keys = list(P_store)
    act_sr = np.array([np.nanmean(P_store[k][pos_F]) / np.nanstd(P_store[k][pos_F], ddof=1) for k in keys])
    fw = {}
    for m, PSm in PS.items():
        pseudo = np.stack([np.nanmean(P_store[k][PSm], 1) / np.nanstd(P_store[k][PSm], 1, ddof=1) for k in keys], 1)
        mx = pseudo.max(1)
        fw[m] = {"best_variant": keys[int(np.argmax(act_sr))], "best_sr_event": float(act_sr.max()),
                 "p_family_maxT": float((1 + (mx >= act_sr.max()).sum()) / (1 + len(mx))),
                 "p_adj_single_step_maxT": {k: float((1 + (mx >= a).sum()) / (1 + len(mx))) for k, a in zip(keys, act_sr)}}
    out["family_wise_placebo"] = fw

    # ---- post-hoc diagnostics of the best variant of this universe (selected on the FOMC t-stat)
    from scipy import stats as sst
    best = max(keys, key=lambda k: strat[k]["fomc"]["all"]["t"])
    kind_b, sg_b, s_b = best.split("_")[0], best.split("_")[1], int(best[-1])
    x = P_store[best][pos_F]
    okx = np.isfinite(x)
    xs_ = np.sort(x[okx])
    Wb = rank_w(sig[kind_b][sg_b], cal)
    legs = np.nanmean(Wb[pos_F] * RR[s_b][pos_F], axis=0) * 1e4
    yrs = pd.Series(x, index=dF).groupby(dF.year).sum()
    diag = {"variant": best, "selected_post_hoc_on_t": True,
            "mean_bp": float(xs_.mean() * 1e4), "median_bp": float(np.median(xs_) * 1e4),
            "trimmed10_mean_bp": float(sst.trim_mean(xs_, 0.1) * 1e4),
            "mean_drop_top5_bp": float(xs_[:-5].mean() * 1e4), "mean_drop_top5_bottom5_bp": float(xs_[5:-5].mean() * 1e4),
            "wilcoxon_p_two_sided": float(sst.wilcoxon(xs_).pvalue),
            "share_of_total_from_top10_events": float(xs_[-10:].sum() / xs_.sum()),
            "years_positive_frac": float((yrs > 0).mean()), "n_years": int(len(yrs)),
            "leg_contribution_bp_per_event": {c: round(float(v), 2) for c, v in zip(R.columns, legs)}}
    if sg_b == "g1":  # leave-one-source-out: drop source column j from A, renormalise, rebuild g1
        loso = {}
        for j, c in enumerate(R.columns):
            mp = {}
            for y, (A, A2) in mats[kind_b].items():
                Aj = A.copy()
                Aj[:, j] = 0.0
                mp[y] = (diagrams.row_normalize(Aj), A2)
            g1j, _, _ = network_signals(Ev, years, mp, rows=pos_F)
            loso[c] = round(float(np.nanmean(pnl(rank_w(g1j, cal[pos_F]), RR[s_b][pos_F])) * 1e4), 2)
        diag["leave_one_source_out_mean_bp"] = loso
    out["best_variant_diagnostics"] = diag
    NVAR["posthoc_diagnostics"] = NVAR.get("posthoc_diagnostics", 0) + 1
    return out, ev_rows, {"prof": prof, "P": P_store, "pos_F": pos_F, "PS": PS, "cal": cal, "pind": pind}


# ============================================================================ 5. figures
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_kernel(aux: dict, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for r_, kind in enumerate(("cust", "supp")):
        for c_, (tag, title) in enumerate([("ff49", "FF48 industries, 1994-2026"), ("etf", "9 SPDR sector ETFs, 1999-2026")]):
            ax = axes[r_, c_]
            rows = aux[tag]["prof"][kind]
            ks = sorted(rows)
            xs = np.array([-1, 0] + ks)
            o = np.argsort(xs)
            for lab, col, key in [("FOMC days", C1, "fomc"), ("clean non-event days", C2, "clean")]:
                b = np.array([0.0, 0.0] + [rows[k][key].get("b", np.nan) for k in ks])[o]
                se = np.array([0.0, 0.0] + [rows[k][key].get("se", np.nan) for k in ks])[o]
                ax.fill_between(xs[o], b - 1.96 * se, b + 1.96 * se, color=col, alpha=0.15, lw=0)
                ax.plot(xs[o], b, color=col, lw=2, marker="o", ms=4, label=lab)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.axvline(0, color=INK2, lw=0.8, ls=":")
            ax.axvspan(0.5, 5.5, color="#999999", alpha=0.07, lw=0)
            _style(ax)
            ax.set_title(f"{title}: {'customer' if kind == 'cust' else 'supplier'} network g1", fontsize=9.5, color=INK)
            ax.set_xlim(-6.5, 10.5)
            if r_ == 1:
                ax.set_xlabel("trading days relative to formation day d (path normalised at close of d)", fontsize=8, color=INK2)
            if c_ == 0:
                ax.set_ylabel("cumulative beta-residual response\nper unit network shock g1", fontsize=8, color=INK2)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Retarded network propagator: cumulative response to the day-d network shock (95% bands; grey = d+1..d+5)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_placebo(aux: dict, path: Path):
    panels = [("cust_g1_s0", "customer g1, d+1..d+5"), ("cust_g1_s1", "customer g1, d+2..d+6 (primary)"),
              ("supp_g1_s1", "supplier g1, d+2..d+6")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4))
    for i, tag in enumerate(("ff49", "etf")):
        for j, (key, lab) in enumerate(panels):
            ax = axes[i, j]
            P = aux[tag]["P"][key]
            act = np.nanmean(P[aux[tag]["pos_F"]]) * 1e4
            dist = np.nanmean(P[aux[tag]["PS"]["vix"]], axis=1) * 1e4
            ax.hist(dist, bins=40, color=C2, alpha=0.75, edgecolor="white", linewidth=0.5, label="VIX-matched pseudo-event sets")
            ax.axvline(act, color=C1, lw=2, label="actual FOMC events")
            p = (1 + np.sum(dist >= act)) / (1 + len(dist))
            ax.text(0.98, 0.95, f"FOMC {act:.1f} bp\none-sided p={p:.3f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
            _style(ax)
            ax.set_title(f"{'FF48' if tag == 'ff49' else 'Sector ETFs'}: {lab}", fontsize=9, color=INK)
            ax.set_xlabel("mean long-short return per event (bp)", fontsize=8, color=INK2)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.suptitle("Placebo: 1000 pseudo-event sets matched on the VIX tercile of day d-1 (supplier panel = post-hoc best ETF variant)",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_fdt(res: dict, aux: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    for ax, tag in zip(axes[:2], ("ff49", "etf")):
        labs, y = [], 0
        for kind in KINDS:
            for s in SKIPS:
                d = res[tag]["fdt_kernel"][f"{kind}_g1_s{s}"]
                for off, key, col in [(-0.15, "b_fomc", C1), (0.15, "b_clean", C2)]:
                    b, se = d[key]["b"], d[key]["se"]
                    ax.errorbar(b, y + off, xerr=1.96 * se, fmt="o", color=col, ms=5, lw=1.6, capsize=0)
                labs.append(f"{kind} {'d+1..5' if s == 0 else 'd+2..6'}")
                y += 1
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs, fontsize=8)
        ax.axvline(0, color=INK2, lw=0.8)
        _style(ax)
        ax.invert_yaxis()
        ax.set_title(f"{'FF48' if tag == 'ff49' else 'Sector ETFs'}: g1 kernel b (95% CI)", fontsize=9, color=INK)
        ax.set_xlabel("5-day response per unit network shock", fontsize=8, color=INK2)
    axes[0].plot([], [], "o", color=C1, label="FOMC days")
    axes[0].plot([], [], "o", color=C2, label="clean non-event days")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=8, loc="lower center", ncol=2)
    ax = axes[2]
    pi = aux["ff49"]["pind"]["s0"]
    cE, cN = np.array(pi["chi_fomc"]), np.array(pi["chi_clean"])
    ax.scatter(cN, cE, s=22, color=C1, edgecolor="white", linewidth=0.8, zorder=3)
    lo, hi = np.nanmin(np.r_[cE, cN]), np.nanmax(np.r_[cE, cN])
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
    ax.text(0.97, 0.03, f"dashed: FDT line (45 deg)\ncross-industry corr {pi['cross_asset_corr']:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=INK2)
    _style(ax)
    ax.set_xlabel("spontaneous kernel chi_i (clean days)", fontsize=8, color=INK2)
    ax.set_ylabel("FOMC kernel chi_i", fontsize=8, color=INK2)
    ax.set_title("FF48 per-industry kernels, customer g1, d+1..d+5", fontsize=9, color=INK)
    fig.suptitle("Fluctuation-dissipation test: response to the FOMC kick vs spontaneous lagged response", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_cum(ev: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, tag in zip(axes, ("ff49", "etf")):
        df = ev[tag]
        for key, col, lab in [("cust_g1_s0", C1, "customer g1, d+1..d+5"), ("cust_g1_s1", C2, "customer g1, d+2..d+6 (primary)"),
                              ("supp_g1_s1", C3, "supplier g1, d+2..d+6")]:
            c = np.nancumsum(df[key].values) * 100
            ax.plot(df["date"], c, color=col, lw=2, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        _style(ax)
        ax.set_title(f"{'FF48 industries' if tag == 'ff49' else 'Sector ETFs'}: cumulative FOMC-event P&L", fontsize=9, color=INK)
        ax.set_ylabel("sum of per-event long-short returns (%)", fontsize=8, color=INK2)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def public_event_calendar(index) -> pd.DataFrame:
    """The published per-event file: the FOMC meeting of each event date, from the Federal Reserve Board's FOMC
    calendars (public domain). The event returns themselves stay in data/private_results/."""
    cal = pd.read_csv(FOMC_CSV, dtype=str)
    cal = cal.set_index(pd.DatetimeIndex(pd.to_datetime(cal.pop("date")))).reindex(pd.DatetimeIndex(index))
    src = "Board of Governors of the Federal Reserve System, FOMC meeting calendars, federalreserve.gov/monetarypolicy/"
    return pd.DataFrame({"meeting": cal["label"].values, "meeting_start": cal["start"].values,
                         "meeting_end": cal["end"].values, "source": (src + cal["source"]).values},
                        index=pd.DatetimeIndex(index, name="date"))


# ============================================================================ 6. main
def main():
    refresh = "--refresh-fomc" in sys.argv
    rng = np.random.default_rng(SEED)
    R49, mkt49, F = load_ff49()
    Retf, spy = load_etf(F)
    cal_union = R49.index.union(Retf.index)
    fomc, finfo = build_fomc_dates(cal_union, refresh)
    log(f"FOMC: {finfo['n_scheduled']} scheduled announcements {finfo['first']}..{finfo['last']}; per year {finfo['per_year']}")
    log(f"FOMC merged: {finfo['merged_consecutive_day']}; moved: {finfo['moved_to_next_trading_day']}; "
        f"statement mismatches: {finfo['statement_link_mismatch']}")
    vix = core.vix()
    vix.index = to_ns(vix.index)

    res = {"experiment": NAME,
           "config": {"H": H, "skips": list(SKIPS), "beta_window": BETA_WIN, "beta_min_obs": BETA_MIN, "excl_window": EXCL,
                      "n_pseudo": NPSEUDO, "n_perm": NPERM, "g5_window": G5_WIN, "g5_ridge": G5_LAM, "seed": SEED,
                      "events_per_year": EV_PER_YEAR, "cost_bp_one_way": COST_BP, "nw_lag_daily": NW_LAG_DAILY,
                      "primary": "FF48 customer g1, skip=1 (d+2..d+6)", "factors": FCOLS,
                      "io_table_rule": "signals in year Y use table min(max(Y-2,1997),2023); 1994-1998 use 1997 (mild look-ahead on fundamentals)",
                      "sector_crosswalk": SECTOR_OF,
                      "universes": {"ff49": "FF49 VW daily industries minus 'Other' (48), market = French MKT, 1994-2026",
                                    "etf": "9 original SPDR sector ETFs, market = SPY, 1999-2026 (tradable twin)",
                                    "ffsec": "replication: 9 synthetic sectors built from FF48 (cap-weighted, past-only weights), "
                                             "same sector IO network as the ETFs, market = French MKT, 1994-2026"},
                      "units": "event returns: sum of daily long-short returns over the 5-day holding window, $1 long/$1 short; "
                               "sr_ann = per-event SR x sqrt(8); turnover 4 per event (enter 2 + exit 2); "
                               "kernel b = 5-day beta-residual response per unit (return units) of the residualised network shock"},
           "fomc": finfo}
    ev = {}
    aux = {}
    names = list(R49.columns)
    inds = list(np.load(core.CLEAN / "io_ff49_flows.npz")["industries"])
    mats49 = {k: io_matrices(k, cols_idx=[inds.index(n) for n in names]) for k in KINDS}
    res["ff49"], evr, aux["ff49"] = analyse("ff49", R49, mkt49, mats49, fomc, vix, F, "1994-01-01", rng)
    ev["ff49"] = pd.DataFrame(evr)
    agg = np.zeros((len(inds), len(ETF9)))
    for a, ind in enumerate(inds):
        if ind in SECTOR_OF:
            agg[a, ETF9.index(SECTOR_OF[ind])] = 1.0
    matsE = {k: io_matrices(k, agg=agg) for k in KINDS}
    res["sector_network_2017"] = {k: {"rows_targets_cols_sources": ETF9, "A": np.round(matsE[k][2017][0], 3).tolist()}
                                  for k in KINDS}
    res["etf"], evr, aux["etf"] = analyse("etf", Retf, spy, matsE, fomc, vix, F, "1999-07-01", rng)
    ev["etf"] = pd.DataFrame(evr)
    # replication universe: the same 9-node sector network on FF48-built sectors (independent prices, adds 1994-99)
    Rsyn = load_ff_sectors(R49)
    res["ffsec"], evr, aux["ffsec"] = analyse("ffsec", Rsyn, mkt49, matsE, fomc, vix, F, "1994-01-01", rng)
    ev["ffsec"] = pd.DataFrame(evr)
    rep = {}
    e_etf, e_syn = ev["etf"].set_index("date"), ev["ffsec"].set_index("date")
    for key in ("supp_g1_s1", "supp_g1_s0", "cust_g1_s1", "both_g1_s1"):
        common = e_etf.index.intersection(e_syn.index)
        rep[key] = {"etf_1999_2026": compact_ev(event_stats(e_etf[key].values)),
                    "ffsec_same_events": compact_ev(event_stats(e_syn.loc[common, key].values)),
                    "ffsec_pre_etf_1994_1999": compact_ev(event_stats(e_syn.loc[:e_etf.index.min() - pd.Timedelta(days=1), key].values)),
                    "ffsec_all_1994_2026": compact_ev(event_stats(e_syn[key].values)),
                    "corr_etf_vs_ffsec_event_pnl": float(np.corrcoef(e_etf.loc[common, key], e_syn.loc[common, key])[0, 1])}
    res["replication_sector_signals"] = rep
    # FF48 restricted to the ETF event sample, for comparability
    sub = ev["ff49"][ev["ff49"]["date"] >= ev["etf"]["date"].min()]
    res["ff49_on_etf_event_sample"] = {k: compact_ev(event_stats(sub[k].values)) for k in sub.columns if k != "date"}

    # ---- headline table + minimum detectable effects
    head = {}
    for tag in ("ff49", "etf", "ffsec"):
        for kind in KINDS:
            for sg in SIGS:
                for s in SKIPS:
                    key = f"{kind}_{sg}_s{s}"
                    d = res[tag]["strategies"][key]
                    fa, fr = d["fomc"]["all"], d["fomc"]["2015-2026"]
                    fk = res[tag]["fdt_kernel"][key]
                    head[f"{tag}:{key}"] = {
                        "mean_bp": round(fa["mean_bp"], 2), "t": round(fa["t"], 2), "sr_ann": round(fa["sr_ann"], 3),
                        "sr_ann_2015_2026": round(fr.get("sr_ann", np.nan), 3), "mde_bp": round(fa["mde_bp"], 2),
                        "alpha_t": round(d["alpha"]["all"].get("alpha_t", np.nan), 2),
                        "incr_alpha_t": round(d["incremental_alpha"].get("alpha_t", np.nan), 2),
                        "p_vix": round(d["placebo_vix_matched"]["vix"]["p_one_sided"], 3),
                        "p_vix_year": round(d["placebo_vix_matched"]["vix_year"]["p_one_sided"], 3),
                        "clean_mean_bp": round(d["nonfomc_clean"]["mean_bp"], 2), "clean_t": round(d["nonfomc_clean"]["t_nw"], 2),
                        "fomc_minus_clean_t": round(d["fomc_minus_clean"]["t"], 2),
                        "b_fomc": round(fk["b_fomc"]["b"], 4), "b_fomc_t": round(fk["b_fomc"]["t"], 2),
                        "b_clean": round(fk["b_clean"]["b"], 4), "b_clean_t": round(fk["b_clean"]["t"], 2),
                        "b_diff_t": round(fk["fomc_minus_clean"]["t"], 2), "b_mde_diff": round(fk["fomc_minus_clean"]["mde_diff"], 4),
                        "b_p_vix": round(fk["placebo_vix_matched"]["vix"]["p_two_sided"], 3)}
    res["headline_table"] = head
    res["minimum_detectable_effects"] = {
        tag: {"n_events": res[tag]["n_events"],
              "per_event_sr_mde": Z_MDE / np.sqrt(res[tag]["n_events"]),
              "annualised_event_sr_mde": Z_MDE / np.sqrt(res[tag]["n_events"]) * np.sqrt(EV_PER_YEAR),
              "primary_mean_mde_bp": res[tag]["strategies"]["cust_g1_s1"]["fomc"]["all"]["mde_bp"],
              "primary_kernel_diff_mde": res[tag]["fdt_kernel"]["cust_g1_s1"]["fomc_minus_clean"]["mde_diff"],
              "primary_kernel_b_clean": res[tag]["fdt_kernel"]["cust_g1_s1"]["b_clean"]["b"],
              "note": "80% power, 5% two-sided: MDE = 2.80 x SE. Kernel MDE is in units of 5-day response per unit network shock."}
        for tag in ("ff49", "etf", "ffsec")}
    nv = sum(NVAR.values()) + 2  # + two pseudo-event matching schemes
    res["n_variants"] = dict(NVAR, matching_schemes=2, total=nv)
    log("n_variants", res["n_variants"])

    # ---- figures, per-event CSV, JSON
    fig_kernel(aux, core.RESULTS / "fig_R5_kernel.png")
    fig_placebo(aux, core.RESULTS / "fig_R5_placebo.png")
    fig_fdt(res, aux, core.RESULTS / "fig_R5_fdt.png")
    fig_cum(ev, core.RESULTS / "fig_R5_cum.png")
    evcsv = pd.concat([ev[t].set_index("date").add_prefix(f"{t}_") for t in ("ff49", "etf", "ffsec")], axis=1)
    f_ev = private_path(f"{NAME}_events.csv")       # per-event returns: private copy only, not published
    evcsv.to_csv(f_ev, float_format="%.6g")
    public_event_calendar(evcsv.index).to_csv(core.RESULTS / f"{NAME}_events.csv")   # meeting calendar only
    res["files"] = {"fomc_dates": rel(FOMC_CSV), "events_csv": f"{rel(f_ev)} (private, not published)",
                    "events_calendar_csv": rel(core.RESULTS / f"{NAME}_events.csv"),
                    "figures": [rel(core.RESULTS / f"fig_R5_{x}.png") for x in ("kernel", "placebo", "fdt", "cum")]}
    p = core.save_json(res, NAME)
    log("saved", p)
    for k, v in head.items():
        print(k, v)
    print("replication", res["replication_sector_signals"])
    for tag in ("ff49", "etf", "ffsec"):
        print(tag, "dispersion", res[tag]["dispersion"])
        print(tag, "G5", {s: {kk: (vv if not isinstance(vv, dict) else {a: (round(b, 4) if isinstance(b, float) else b)
                                                                           for a, b in vv.items()})
                              for kk, vv in d.items() if kk != "cust_g1_kernel"} for s, d in res[tag]["fdt_g5"].items()})
        print(tag, "G5 kernel", {s: d["cust_g1_kernel"] for s, d in res[tag]["fdt_g5"].items()})
        print(tag, "perm", {k: (round(v["mean_pnl"]["p_one_sided"], 3), round(v["kernel_b"]["p_two_sided"], 3))
                            for k, v in res[tag]["placebo_network_permutation_g1"].items()})
        print(tag, "per-asset", {s: {k: v for k, v in d.items() if not isinstance(v, list)} for s, d in res[tag]["per_asset_kernel_cust_g1"].items()})
        print(tag, "family-wise", {m: {k: v for k, v in d.items() if k != "p_adj_single_step_maxT"} for m, d in res[tag]["family_wise_placebo"].items()})
        print(tag, "best diag", res[tag]["best_variant_diagnostics"])


if __name__ == "__main__":
    main()
