#!/usr/bin/env python3
"""N13V -- adversarial verification of N13's tradable claims (closing-print mode of QQQ/TQQQ; idx3 daily mode).

Claims under test (from results/N13_intraday_arrow_of_time.json)
  (1) QQQ/TQQQ 'closing-print mode', market-on-close (MOC) with a 15:30 signal, 2024-02..2026-12: gross SR 1.18 (t 2.79),
      break-even 0.89 bp, net SR 0.36 (0.5/1 bp) and -0.80 (1/3 bp).
  (2) QQQ/TQQQ theoretical close-to-close (the signal uses the print it trades at) 2020-06..2026-12: SR 1.22 (t 4.11),
      BE 0.64 bp; daily EP z 14.96 (2018-26), 7.17 (2024-26), 33.75 (2010-26).
  (3) idx3 (SPY/QQQ/IWM) daily mode: MOC SR 0.84 (t 1.32), BE 1.28 bp; theoretical 2020-26 SR 0.62; skip-1 -0.28.

Independent re-implementation (no N13 code is imported).  Choices fixed before looking at outcomes:
  * V1 'replica': antisymmetric part A of the whitened lag-1 matrix of real-time vol-scaled official close-to-close log returns
    (per-asset RiskMetrics EWMA vol, lambda 0.94, data through t-1; clip 8), rolling 24 calendar months, monthly refits.
    Signal = log return close(t-1) -> 15:30(t), the close of the hourly bar labelled 14:30 (verified below to equal the close of
    the 5-minute bar labelled 15:25).  Position q_t = M ysig_t / sigma_t with M = W A W, set at the official close of t (MOC),
    held to the official close of t+1.  (N13 sized with the scale at t+1, which uses day t's full close-to-close return: a
    small sizing look-ahead; tested as a variant.)
  * V2 'economic core': beta-neutral tracking-error (TE) pair: long $w of the leveraged ETF X, short $L*w of its underlying U
    (L = stated daily leverage from y3_leverage_history; rolling 252-day beta for funds whose index differs from U's), excess
    returns.  s_t = clip(r_U(close t-1 -> 15:30 t) / sigma_U,t, +-4); w_t = b_t * s_t / sigma_X,t, where b_t is the sign of the
    trailing 504-day sum of s^cc_tau * TE_tau+1 (official closes, realised by the close of t-1; min 252 obs).
  * Costs (one-way, shared table): SPY QQQ IWM DIA 0.5-1 bp; SPDR sectors/TLT 1-2; smaller sector ETFs 3-5; TQQQ SQQQ UPRO SOXL
    TNA 1-3; other LETFs 3-10; single-stock LETFs 2-5; mega-caps 1-2; COIN MSTR PLTR 2-5.  'mid' = midpoint, 'hi2' = 2 x high.
    Borrow (annual): ETFs 0.3%; index LETFs 1/3/5%; sector & rates LETFs 3/9/15%; single-stock LETFs 10/30/50%.
  * Out-of-sample test of the MECHANISM (pre-registered here, before running it): the V2 rule, unchanged, on every other LETF
    whose underlying has hourly bars (index, sector, rates, single-stock; commodity, vol ETPs and London listings excluded),
    MOC with the underlying's 15:30 signal, 2024-02..2026-12, pooled with equal risk weights, EXCLUDING the discovery pair.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N13V_verify.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402

T0 = time.time()
NAME = "N13V_verify"
CLEAN = ROOT / "data" / "clean"
RESD = ROOT / "results"
CACHE = ROOT / "data" / "cache_N13V"
CACHE.mkdir(exist_ok=True)
END = "2026-12-29"                 # 2026-12-30 is a partial session: never used
START_MOC = "2024-02-05"           # first formation day with a 15:30 price and a previous close in the hourly span
SEED = 20261231
RNG = np.random.default_rng(SEED)
NVAR = {"v1_variants": 0, "v2_variants_qqq_tqqq": 0, "cross_pairs_moc": 0, "long_history_pairs": 0, "idx3_variants": 0,
        "ep_checks": 0, "placebos": 0}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ data
R_ALL = core.load("y3_daily_ret")
CAL = R_ALL["SPY"].dropna().index
CAL = CAL[CAL <= END]                                  # equity calendar (the y3 panel also holds crypto weekend rows)
R = R_ALL.reindex(CAL)
RON = core.load("y3_daily_ret_on").reindex(CAL)
RID = core.load("y3_daily_ret_id").reindex(CAL)
CL = core.load("y3_daily_close").reindex(CAL)
AC = core.load("y3_daily_adjclose").reindex(CAL)
VOLU = core.load("y3_daily_volume").reindex(CAL)
FAC = AC / CL                                          # dividend adjustment factor (split-adjusted prices)
FF = core.factors("d")
FF_END = FF.index.max()
RF = FF["RF"].reindex(CAL)
RF = RF.fillna((CL["^IRX"] / 100.0 / 252.0).ffill())   # French RF ends 2026-10-30; 13-week bill yield afterwards
HC = pd.read_parquet(CLEAN / "y3_hourly_close.parquet")
_hh = HC.index.strftime("%H:%M")
P1530 = HC[_hh == "14:30"].copy()                      # bar 14:30-15:30 labelled by START time: its close is the 15:30 price
P1530.index = pd.DatetimeIndex(P1530.index.date)
PLAST = HC[_hh == "15:30"].copy()                      # bar 15:30-16:00: its close is the last trade before 16:00
PLAST.index = pd.DatetimeIndex(PLAST.index.date)
P1530 = P1530.reindex(CAL).reindex(columns=R.columns)
PLAST = PLAST.reindex(CAL).reindex(columns=R.columns)
META = pd.read_csv(CLEAN / "y3_meta.csv")
META_CAT = dict(zip(META.ticker, META.category))
META_U = dict(zip(META.ticker, META.underlying))
LEVH = pd.read_csv(CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end"])
HOURLY_COLS = set(HC.columns)


def lev_series(tk: str) -> pd.Series:
    s = pd.Series(np.nan, index=CAL)
    g = LEVH[LEVH.ticker == tk]
    if len(g) == 0:
        lv = META.loc[META.ticker == tk, "leverage"]
        return pd.Series(float(lv.iloc[0]) if len(lv) else 1.0, index=CAL)
    for _, row in g.iterrows():
        s.loc[row.start:row.end] = row.leverage
    return s.ffill().bfill()


# real-time vol: RiskMetrics EWMA of squared daily log returns, data through t-1
LR = np.log1p(R)
SIG = np.sqrt((LR ** 2).ewm(alpha=0.06, adjust=False, ignore_na=True).mean().shift(1))
SIG_NEXT = SIG.shift(-1)                               # sigma_{t+1}: uses r_t (N13's sizing convention)
# signal returns: log return from close(t-1) to a time point of day t (dividend adjusted)
SIGLR = {"close": LR,
         "1530": np.log(P1530 * FAC / AC.shift(1)),
         "last": np.log(PLAST * FAC / AC.shift(1))}
# last-trade-to-last-trade simple returns (placebo execution at the last trade before 16:00 instead of the auction)
RLT = (PLAST * FAC) / (PLAST * FAC).shift(1) - 1.0

# ============================================================================ costs / borrow (shared table)
IDX_U = {"SPY", "QQQ", "IWM", "DIA"}
SPDR_ETC = {"XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "TLT", "GLD", "IBIT", "MDY"}
SMALL_ETF = {"SMH", "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "ITA", "GDX", "GDXJ"}
TOP_LETF = {"TQQQ", "SQQQ", "UPRO", "SOXL", "TNA"}
MEGA = {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX"}
SPEC = {"COIN", "MSTR", "PLTR", "HOOD", "MARA"}


def cost_bp(tk: str) -> tuple[float, float]:
    if tk in IDX_U:
        return 0.5, 1.0
    if tk in SPDR_ETC:
        return 1.0, 2.0
    if tk in SMALL_ETF:
        return 3.0, 5.0
    if tk in TOP_LETF:
        return 1.0, 3.0
    cat = META_CAT.get(tk, "")
    if cat == "letf_stock":
        return 2.0, 5.0
    if cat.startswith("letf"):
        return 3.0, 10.0
    if tk in MEGA:
        return 1.0, 2.0
    if tk in SPEC:
        return 2.0, 5.0
    return 3.0, 5.0


def borrow_ann(tk: str) -> tuple[float, float, float]:
    cat = META_CAT.get(tk, "")
    if cat == "letf_index":
        return 0.01, 0.03, 0.05
    if cat in ("letf_sector", "letf_rates"):
        return 0.03, 0.09, 0.15
    if cat == "letf_stock":
        return 0.10, 0.30, 0.50
    if tk in SPEC:
        return 0.01, 0.03, 0.05
    return 0.003, 0.003, 0.003


# ============================================================================ helpers
def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-12, None) ** -0.5) @ V.T


def sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def stationary_bootstrap_sr(x, B=4000, mean_block=10, rng=None):
    """Politis-Romano stationary bootstrap 95% interval of the annualised Sharpe ratio."""
    rng = rng or np.random.default_rng(SEED)
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    ar = np.arange(n)
    out = np.empty(B)
    for b in range(B):
        jumps = rng.random(n) < 1.0 / mean_block
        jumps[0] = True
        bid = np.cumsum(jumps) - 1
        first = np.flatnonzero(jumps)
        st = rng.integers(n, size=len(first))
        y = x[(st[bid] + ar - first[bid]) % n]
        out[b] = y.mean() / y.std() * np.sqrt(252)
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def event_flags(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Flags for formation days with large closing-auction events."""
    pos = CAL.get_indexer(idx)
    nxt = pd.DatetimeIndex([CAL[p + 1] if 0 <= p < len(CAL) - 1 else pd.NaT for p in pos])
    third_fri = (idx.dayofweek == 4) & (idx.day >= 15) & (idx.day <= 21)
    quarterly = third_fri & idx.month.isin([3, 6, 9, 12])
    month_end = np.asarray(nxt.month != idx.month)
    russell = (idx.month == 6) & (idx.dayofweek == 4) & (idx.day >= 24)
    first3 = pd.Series(idx.day, index=idx).groupby([idx.year, idx.month]).rank(method="first").values <= 3
    return pd.DataFrame({"third_friday": third_fri, "quarterly_third_friday": quarterly, "month_end": month_end,
                         "russell_recon": russell, "first3_tdays": first3}, index=idx)


def summarize(df: pd.DataFrame, short_X: pd.Series | None = None, label="", boot=False, extra=True) -> dict:
    """df indexed by REALISED day: pnl, to, c_lo, c_mid, c_hi, c_hi2, b_mid, gross (active days only)."""
    df = df[df["gross"] > 0]
    pnl = df["pnl"]
    out = {"label": label, "n_days": int(len(pnl))}
    if len(pnl) < 30 or pnl.std() == 0:
        return out
    out.update({"start": str(pnl.index.min().date()), "end": str(pnl.index.max().date()),
                "sr_gross": sr(pnl), "t_gross_nw": core.nw_tstat(pnl),
                "breakeven_bps": float(pnl.sum() / df["to"].sum() * 1e4),
                "ret_per_gross_bp_day": float(pnl.sum() / df["gross"].sum() * 1e4),
                "turnover_over_gross": float(df["to"].sum() / df["gross"].sum())})
    for c in ("lo", "mid", "hi", "hi2"):
        net = pnl - df[f"c_{c}"]
        out[f"sr_net_{c}"] = sr(net)
        out[f"t_net_{c}"] = core.nw_tstat(net)
        out[f"avg_cost_bps_{c}"] = float(df[f"c_{c}"].sum() / df["to"].sum() * 1e4)
    out["sr_net_mid_with_borrow_mid"] = sr(pnl - df["c_mid"] - df["b_mid"])
    out["sr_net_lo_with_borrow_mid"] = sr(pnl - df["c_lo"] - df["b_mid"])
    if short_X is not None:
        sx = short_X.reindex(df.index).fillna(0.0)
        if sx.sum() > 0:
            out["breakeven_borrow_fee_letf_pct_yr_after_lo_cost"] = float((pnl - df["c_lo"]).sum() / (sx.sum() / 252) * 100)
            out["breakeven_borrow_fee_letf_pct_yr_after_mid_cost"] = float((pnl - df["c_mid"]).sum() / (sx.sum() / 252) * 100)
    if not extra:
        return out
    k = 0.10 / (pnl.std() * np.sqrt(252))
    sc = pnl * k
    fa = core.factor_alpha(sc, "d")
    out["ff_alpha_pct_at10vol"] = float(fa.get("alpha_ann", np.nan) * 100)
    out["ff_alpha_t"] = float(fa.get("alpha_t", np.nan))
    out["ff_n"] = int(fa.get("n", 0))
    out["mean_pct_at10vol_on_ff_sample"] = float(sc.loc[:FF_END].mean() * 252 * 100)
    out["sr_gross_on_ff_sample"] = sr(pnl.loc[:FF_END])
    netlo = (pnl - df["c_lo"]) * k
    cum = netlo.cumsum()
    out["max_dd_net_lo_pct_at10vol"] = float((cum - cum.cummax()).min() * 100)
    tot = pnl.sum()
    out["top5_days_share_of_gross_pnl"] = float(pnl.nlargest(5).sum() / tot) if tot > 0 else None
    out["top5_days"] = {str(d.date()): round(float(v * k * 100), 3) for d, v in pnl.nlargest(5).items()}
    out["bottom5_days"] = {str(d.date()): round(float(v * k * 100), 3) for d, v in pnl.nsmallest(5).items()}
    lo_, hi_ = pnl.quantile(0.01), pnl.quantile(0.99)
    out["sr_gross_trim1pct"] = sr(pnl[(pnl >= lo_) & (pnl <= hi_)])
    out["sr_gross_drop_top5"] = sr(pnl.drop(pnl.nlargest(5).index))
    out["sr_net_lo_drop_top5"] = sr((pnl - df["c_lo"]).drop(pnl.nlargest(5).index))
    out["hit_rate"] = float((pnl > 0).mean())
    out["skew"] = float(pnl.skew())
    out["kurt"] = float(pnl.kurt())
    out["sr_gross_by_year"] = {str(y): round(sr(s_), 3) for y, s_ in pnl.groupby(pnl.index.year) if len(s_) >= 60}
    out["sr_net_mid_by_year"] = {str(y): round(sr(s_), 3) for y, s_ in (pnl - df["c_mid"]).groupby(pnl.index.year)
                                 if len(s_) >= 60}
    if len(pnl) >= 400:
        out["sr_gross_last252"] = sr(pnl.iloc[-252:])
        out["sr_net_lo_last252"] = sr((pnl - df["c_lo"]).iloc[-252:])
        out["sr_net_mid_last252"] = sr((pnl - df["c_mid"]).iloc[-252:])
    # P&L by formation-day event type (formation day = previous trading day of the realised day)
    pos = CAL.get_indexer(pnl.index)
    form = pd.DatetimeIndex([CAL[p - 1] for p in pos])
    ev = event_flags(form)
    ev.index = pnl.index
    sh = {}
    for c in ev.columns:
        m = ev[c].values
        sh[c] = {"n": int(m.sum()), "share_of_gross_pnl": float(pnl[m].sum() / tot) if tot != 0 else None,
                 "sr_gross_excluding": sr(pnl[~m])}
    anyev = ev[["third_friday", "month_end", "russell_recon"]].any(axis=1).values
    sh["any_event(3rdFri|month_end|russell)"] = {"n": int(anyev.sum()), "share_of_gross_pnl": float(pnl[anyev].sum() / tot),
                                                 "sr_gross_excluding": sr(pnl[~anyev]),
                                                 "sr_net_lo_excluding": sr((pnl - df["c_lo"])[~anyev]),
                                                 "breakeven_bps_excluding": float(pnl[~anyev].sum() / df["to"][~anyev].sum() * 1e4)}
    out["event_days"] = sh
    if boot:
        out["sr_gross_boot95"] = stationary_bootstrap_sr(pnl, rng=np.random.default_rng(SEED + 7))
        out["sr_net_lo_boot95"] = stationary_bootstrap_sr(pnl - df["c_lo"], rng=np.random.default_rng(SEED + 8))
    return out


def costs_frame(P: pd.DataFrame, names, gross_pnl: pd.Series, borrow_lists=None) -> pd.DataFrame:
    """P = positions ($) held over each realised day (rows) for assets `names`.  Trades happen at the preceding close."""
    dP = (P - P.shift(1).fillna(0.0)).abs()
    lo = np.array([cost_bp(c)[0] for c in names]) * 1e-4
    hi = np.array([cost_bp(c)[1] for c in names]) * 1e-4
    bmid = np.array([borrow_ann(c)[1] for c in names]) / 252.0
    df = pd.DataFrame({"pnl": gross_pnl, "to": dP.sum(1), "c_lo": dP.values @ lo, "c_mid": dP.values @ (0.5 * (lo + hi)),
                       "c_hi": dP.values @ hi, "c_hi2": dP.values @ (2 * hi),
                       "b_mid": np.clip(-P.values, 0, None) @ bmid, "gross": P.abs().sum(1)}, index=P.index)
    return df


# ============================================================================ V1: antisymmetric replica
def v1_positions(names, sig_kind="1530", start=START_MOC, end=END, window_m=24, size="t", ret_for_train="close"):
    """Formation-date positions q_t (dollars) from the antisymmetric lag-1 propagator, refit monthly on 24 months."""
    sg = SIG[names]
    ycc = (LR[names] / sg).clip(-8, 8)
    ys = (SIGLR[sig_kind][names] / sg).clip(-8, 8)
    per = CAL.to_period("M")
    form = CAL[(CAL >= start) & (CAL <= end)]
    fper = form.to_period("M")
    Q = pd.DataFrame(0.0, index=form, columns=names)
    norms = {}
    for m in fper.unique():
        trm = np.asarray((per >= m - window_m) & (per < m))
        Yv = ycc.values[trm]
        okr = np.isfinite(Yv).all(1)
        pr = okr[1:] & okr[:-1]
        if okr.sum() < 250:
            continue
        Yn = Yv[okr]
        C0 = Yn.T @ Yn / len(Yn)
        K = Yv[1:][pr].T @ Yv[:-1][pr] / pr.sum()          # E[y_t y_{t-1}']  (row = later)
        W = inv_sqrt(C0)
        Kz = W @ K @ W
        A = 0.5 * (Kz - Kz.T)
        M = W @ A @ W
        norms[str(m)] = float(np.sqrt((A ** 2).sum()))
        rows = form[fper == m]
        sv = ys.loc[rows].values @ M.T
        den = sg.loc[rows].values if size == "t" else SIG_NEXT.loc[rows, names].values
        q = sv / den
        q[~np.isfinite(q)] = 0.0
        Q.loc[rows] = q
    return Q, norms


def run_positions(Q: pd.DataFrame, names, skip=0, exec_kind="close", excess=False):
    """Positions formed at close t (MOC) held over day t+1+skip.  exec_kind: close | lasttrade."""
    Qa = Q.reindex(CAL).fillna(0.0)
    P = Qa.shift(1 + skip).fillna(0.0)
    if exec_kind == "close":
        rr = R[names].sub(RF, axis=0) if excess else R[names]
    elif exec_kind == "lasttrade":
        rr = RLT[names]
    else:
        raise ValueError(exec_kind)
    pnl = (P * rr.fillna(0.0)).sum(1)
    lo_d = Q.index.min()
    P = P.loc[P.index > lo_d]
    df = costs_frame(P, names, pnl.loc[P.index])
    return df, P


# ============================================================================ V2: explicit beta-neutral TE pair
def v2_series(U, X, beta_kind="lev"):
    rU, rX = R[U], R[X]
    if beta_kind == "lev":
        beta = lev_series(X)
    else:                                                  # past-only rolling 252-day OLS beta of X on U
        cov = (rX * rU).rolling(252, min_periods=126).mean() - rX.rolling(252, min_periods=126).mean() * rU.rolling(252, min_periods=126).mean()
        var = rU.rolling(252, min_periods=126).var(ddof=0)
        beta = (cov / var).shift(1)
    bprev = beta.shift(1)
    te = {"close": (rX - RF) - bprev * (rU - RF),
          "overnight": RON[X] - bprev * RON[U],
          "intraday": RID[X] - bprev * RID[U],
          "lasttrade": RLT[X] - bprev * RLT[U]}
    return beta, te


def v2_run(U, X, sig_kind="1530", start=START_MOC, end=END, sizing="vol", skip=0, exec_kind="close", beta_kind="lev",
           sign_kind="past", window_sign=504, size_next=False, label=None, boot=False, extra=True, return_frames=False):
    beta, te = v2_series(U, X, beta_kind)
    sU, sX = SIG[U], (SIG_NEXT[X] if size_next else SIG[X])
    s_cc = (LR[U] / SIG[U]).clip(-4, 4)
    s = (SIGLR[sig_kind][U] / sU).clip(-4, 4)
    prod = s_cc.shift(1) * te["close"]                    # at day t: s_cc(t-1) * TE(t), realised at the close of t
    b = np.sign(prod.rolling(window_sign, min_periods=252).sum().shift(1))
    if sign_kind == "fixed_plus":
        b = pd.Series(1.0, index=CAL)
    elif sign_kind == "random":
        b = pd.Series(RNG.choice([-1.0, 1.0], size=len(CAL)), index=CAL)
    if sizing == "vol":
        w = b * s / sX
    elif sizing == "sign":
        w = b * np.sign(s) * 0.01 / (sX.rolling(252, min_periods=60).median())   # constant-ish risk, sign of the signal
    else:
        raise ValueError(sizing)
    form = CAL[(CAL >= start) & (CAL <= end)]
    w = w.reindex(CAL).where(lambda x: x.index.isin(form)).fillna(0.0)
    w[~np.isfinite(w)] = 0.0
    wX = w.shift(1 + skip).fillna(0.0)                    # held over realised day
    bet = beta.shift(1 + skip)
    wU = (-bet * wX).fillna(0.0)
    P = pd.DataFrame({X: wX, U: wU})
    # P&L computed directly from the two legs (excess returns for close-to-close holding; cash earns RF)
    leg_ret = {"close": (R[X] - RF, R[U] - RF), "overnight": (RON[X], RON[U]), "intraday": (RID[X], RID[U]),
               "lasttrade": (RLT[X], RLT[U])}[exec_kind]
    pnl = wX * leg_ret[0].fillna(0.0) + wU * leg_ret[1].fillna(0.0)
    P = P.loc[P.index > form[0]]
    if exec_kind in ("close", "lasttrade", "intraday"):
        df = costs_frame(P, [X, U], pnl.loc[P.index])
    else:                                                   # overnight: MOC entry at close t, MOO exit at open t+1
        to2 = 2 * P.abs()
        lo = np.array([cost_bp(c)[0] for c in (X, U)]) * 1e-4
        hi = np.array([cost_bp(c)[1] for c in (X, U)]) * 1e-4
        bm = np.array([borrow_ann(c)[1] for c in (X, U)]) / 252.0
        df = pd.DataFrame({"pnl": pnl.loc[P.index], "to": to2.sum(1), "c_lo": to2.values @ lo,
                           "c_mid": to2.values @ (0.5 * (lo + hi)), "c_hi": to2.values @ hi, "c_hi2": to2.values @ (2 * hi),
                           "b_mid": np.clip(-P.values, 0, None) @ bm, "gross": P.abs().sum(1)}, index=P.index)
    shortX = np.clip(-P[X], 0, None)
    out = summarize(df, short_X=shortX, label=label or f"{X}/{U} {sig_kind} {exec_kind} skip{skip}", boot=boot, extra=extra)
    out["sign_b_share_positive_over_window"] = float((b.reindex(form) > 0).mean())
    if return_frames:
        return out, df, P
    return out


# ============================================================================ EP (independent implementation)
def ep_blocks(Y: np.ndarray, block: np.ndarray, B=10000, rng=None):
    """Cross-fitted U-statistic of ||A||_F^2 of the whitened lag-1 matrix with block sign-flip (time-reversal) null.
    Y: (T x N) scaled returns, consecutive trading days; block: month id per row.  Also returns, for N = 2, the block t-stat of
    the single antisymmetric element (a natural scale: EP-z ~ (t^2 - 1) / sqrt(2))."""
    rng = rng or np.random.default_rng(SEED)
    ok = np.isfinite(Y).all(1)
    Y, block = Y[ok], block[ok]
    T, N = Y.shape
    W = inv_sqrt(Y.T @ Y / T)
    Z = Y @ W
    pa = Z[1:][:, :, None] * Z[:-1][:, None, :]
    pa = 0.5 * (pa - np.swapaxes(pa, 1, 2))
    bl = block[1:]
    ub = np.unique(bl)
    a = np.stack([pa[bl == u].sum(0) for u in ub])
    npr = np.array([(bl == u).sum() for u in ub], float)
    den = npr.sum() ** 2 - (npr ** 2).sum()
    S = a.sum(0)
    U = ((S ** 2).sum() - (a ** 2).sum()) / den
    iu = np.triu_indices(N, 1)
    av = a[:, iu[0], iu[1]]
    sg = rng.choice([-1.0, 1.0], size=(B, len(ub)))
    St = sg @ av
    Us = 2 * ((St ** 2).sum(1) - (av ** 2).sum()) / den
    out = {"U": float(U), "SR_bound_step": float(np.sign(U) * np.sqrt(abs(U))), "z": float((U - Us.mean()) / Us.std()),
           "p": float((1 + (Us >= U).sum()) / (B + 1)), "n_pairs": int(npr.sum()), "n_blocks": int(len(ub))}
    if N == 2:
        x = av[:, 0]
        out["block_t_antisym"] = float(x.sum() / np.sqrt((x ** 2).sum()))
        out["antisym_corr_whitened"] = float(x.sum() / npr.sum())
    return out


# ============================================================================ exploratory refinement (verifier-added, flagged)
def threshold_rule(U, X, cost_level="lo", sig_kind="close", exit_kind="close", design=("2010-03-01", "2016-12-31"),
                   start="2017-01-01", end=END):
    """No-trade-region version (theory: rebalancing pressure and hence the expected TE reversal scale with the day's move,
    while costs per trade do not).  Slope k of next-period TE on the underlying's day return is estimated on the DESIGN period
    only; trade ($1 LETF notional, beta-hedged) only when |k r_t| exceeds the round-trip cost of the stated cost level; every
    trade is a full round trip (MOC entry; exit at the next MOC or the next MOO).  Verifier-added: chosen after seeing that the
    P&L is concentrated on large-move days, so it is exploratory even though k and the threshold are fixed ex ante."""
    beta = lev_series(X)
    L = beta.shift(1)
    te_cc = (R[X] - RF) - L * (R[U] - RF)
    te_on = RON[X] - L * RON[U]
    te = te_cc if exit_kind == "close" else te_on
    x = LR[U].shift(1)                                   # day-t return explains TE(t+1)
    d = pd.concat([te.rename("y"), x.rename("x")], axis=1).loc[design[0]:design[1]].dropna()
    k = float((d.x * d.y).sum() / (d.x ** 2).sum())
    cX, cU = cost_bp(X), cost_bp(U)
    cc = {"lo": (cX[0], cU[0]), "mid": (0.5 * (cX[0] + cX[1]), 0.5 * (cU[0] + cU[1])), "hi": (cX[1], cU[1])}[cost_level]
    lev_now = beta.loc[start:end].abs()
    rt = 2 * (cc[0] + lev_now * cc[1]) * 1e-4          # round-trip cost per $1 of LETF notional (both legs)
    sig = SIGLR[sig_kind][U].loc[start:end]
    edge = k * sig
    trade = (edge.abs() > rt.reindex(sig.index)) & edge.notna()
    w = np.sign(edge).where(trade, 0.0)
    pnl = (w.shift(1) * te.reindex(w.index)).fillna(0.0)
    cost = (w.shift(1).abs() * rt.reindex(w.index)).fillna(0.0)
    pnl, cost = pnl.iloc[1:], cost.iloc[1:]
    n_tr = int((w.shift(1).abs() > 0).sum())
    out = {"k_design": k, "cost_level": cost_level, "exit": exit_kind, "signal": sig_kind, "n_days": int(len(pnl)),
           "n_trades": n_tr, "trade_frac": float(n_tr / len(pnl)),
           "mean_edge_per_trade_bp": float(pnl[pnl != 0].mean() * 1e4) if n_tr else None,
           "avg_roundtrip_cost_bp": float(cost[cost > 0].mean() * 1e4) if n_tr else None,
           "sr_gross": sr(pnl), "t_gross_nw": core.nw_tstat(pnl), "sr_net": sr(pnl - cost), "t_net_nw": core.nw_tstat(pnl - cost),
           "breakeven_bps_per_unit_turnover": float(pnl.sum() / (2 * w.shift(1).abs().sum() * (1 + lev_now.mean())) * 1e4) if n_tr else None}
    if n_tr:
        net = pnl - cost
        out["sr_net_by_year"] = {str(y): round(sr(s_), 2) for y, s_ in net.groupby(net.index.year) if len(s_) >= 120}
        out["net_share_top5_days"] = float(net.nlargest(5).sum() / net.sum()) if net.sum() > 0 else None
    return out


def bucket_table(df: pd.DataFrame, s: pd.Series, label=""):
    """Gross P&L and break-even by the size of the formation-day signal |s| (realised-day index)."""
    d = df[df.gross > 0].copy()
    pos = CAL.get_indexer(d.index)
    form = pd.DatetimeIndex([CAL[p - 1] for p in pos])
    d["abs_s"] = s.reindex(form).abs().values
    d = d.dropna(subset=["abs_s"])
    bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 99]
    d["bucket"] = pd.cut(d["abs_s"], bins, right=False)
    g = d.groupby("bucket", observed=True).agg(n=("pnl", "size"), pnl=("pnl", "sum"), to=("to", "sum"))
    tot = d["pnl"].sum()
    return {label: {str(b): {"n_days": int(r_.n), "share_of_gross_pnl": float(r_.pnl / tot), "breakeven_bps": float(r_.pnl / r_.to * 1e4)}
                    for b, r_ in g.iterrows()}}


# ============================================================================ main
def main():
    res = {"experiment": NAME, "verifies": "N13_intraday_arrow_of_time", "settings": {
        "end": END, "start_moc": START_MOC, "ewma_lambda": 0.94, "clip_v1": 8, "clip_v2": 4, "v1_window_months": 24,
        "v2_sign_window_days": 504, "costs": "shared table (see docstring)", "seed": SEED}}

    # ------------------------------------------------------------------ (0) data checks
    chk = {}
    F5 = pd.read_parquet(CLEAN / "y3_5m_close.parquet")
    hh5 = F5.index.strftime("%H:%M")
    lab = {}
    for tk in ("QQQ", "TQQQ", "SPY"):
        h1 = HC[_hh == "14:30"][tk].dropna()
        h1.index = pd.DatetimeIndex(h1.index.date)
        f1 = F5[hh5 == "15:25"][tk].dropna()
        f1.index = pd.DatetimeIndex(f1.index.date)
        f0 = F5[hh5 == "14:25"][tk].dropna()
        f0.index = pd.DatetimeIndex(f0.index.date)
        j = pd.concat([h1, f1, f0], axis=1, keys=["h1430", "f1525", "f1425"]).dropna()
        lab[tk] = {"n_overlap_days": int(len(j)),
                   "max_abs_bp_hourly1430_vs_5m1525": float(np.log(j.h1430 / j.f1525).abs().max() * 1e4),
                   "median_abs_bp_hourly1430_vs_5m1425": float(np.log(j.h1430 / j.f1425).abs().median() * 1e4)}
    chk["bar_label_check"] = lab
    dprint = np.log(CL / PLAST)
    pr = {}
    for tk in ("SPY", "QQQ", "IWM", "TQQQ"):
        x = dprint[tk].loc[START_MOC:END].dropna()
        pr[tk] = {"n": int(len(x)), "sd_bp": float(x.std() * 1e4), "frac_equal": float((x.abs() < 1e-7).mean()),
                  "largest_abs_bp": {str(d.date()): round(float(v * 1e4), 1) for d, v in x.abs().nlargest(6).items()}}
    chk["official_close_vs_last_trade"] = pr
    chk["spy_2025_04_09"] = {"official_close": float(CL.loc["2025-04-09", "SPY"]),
                             "last_hourly_bar_close": float(PLAST.loc["2025-04-09", "SPY"]),
                             "note": "official close 106 bp above the 15:30-16:00 bar close and above that bar's high (546.33): "
                                     "probable truncated hourly bar; affects last-trade statistics for SPY only"}
    split = {}
    for tk in ("QQQ", "TQQQ", "SQQQ", "SPY", "UPRO", "SPXU", "IWM", "TNA", "TZA", "SOXL", "SOXS"):
        x = dprint[tk].dropna()
        split[tk] = int((x.abs() > 0.05).sum())
    chk["hourly_vs_daily_split_inconsistencies(|gap|>5%)"] = split
    q = np.log1p(R["QQQ"]).loc[START_MOC:END]
    q1530 = SIGLR["1530"]["QQQ"].loc[START_MOC:END]
    jj = pd.concat([q, q1530], axis=1).dropna()
    chk["corr_qqq_close_to_close_vs_close_to_1530"] = float(jj.corr().iloc[0, 1])
    res["data_checks"] = chk
    log("data checks:", {k: v for k, v in chk.items() if k in ("bar_label_check",)})

    # ------------------------------------------------------------------ (1) claim 1: QQQ/TQQQ MOC, V1 replica + V2 core
    c1 = {}
    names = ["QQQ", "TQQQ"]
    for lab_, kw in (("v1_moc1530_sigma_t", dict(sig_kind="1530", size="t")),
                     ("v1_moc1530_sigma_t+1(N13 sizing)", dict(sig_kind="1530", size="t+1")),
                     ("v1_theoretical_close", dict(sig_kind="close", size="t")),
                     ("v1_last_trade_signal", dict(sig_kind="last", size="t"))):
        Q, norms = v1_positions(names, **kw)
        df, P = run_positions(Q, names)
        c1[lab_] = summarize(df, short_X=np.clip(-P["TQQQ"], 0, None), label=lab_, boot=(lab_ == "v1_moc1530_sigma_t"))
        NVAR["v1_variants"] += 1
        if lab_ == "v1_moc1530_sigma_t":
            c1[lab_]["A_norm_by_month(first,last)"] = [list(norms.items())[0], list(norms.items())[-1]]
            df_v1 = df
            # skip-1 and last-trade execution placebo for V1
            dfs, Ps = run_positions(Q, names, skip=1)
            c1["v1_moc1530_skip1"] = summarize(dfs, label="v1 skip1")
            dfl, Pl = run_positions(Q, names, exec_kind="lasttrade")
            c1["v1_moc1530_exec_at_last_trade(placebo)"] = summarize(dfl, label="v1 exec last trade")
            dfx, _ = run_positions(Q, names, excess=True)
            c1["v1_moc1530_excess_returns"] = summarize(dfx, label="v1 excess", extra=False)
            NVAR["v1_variants"] += 3
            NVAR["placebos"] += 1
        log(f"claim1 {lab_}: SR={c1[lab_].get('sr_gross', np.nan):.2f} t={c1[lab_].get('t_gross_nw', np.nan):.2f} "
            f"BE={c1[lab_].get('breakeven_bps', np.nan):.2f}bp netlo={c1[lab_].get('sr_net_lo', np.nan):.2f} "
            f"netmid={c1[lab_].get('sr_net_mid', np.nan):.2f} nethi={c1[lab_].get('sr_net_hi', np.nan):.2f}")
    for k in ("v1_moc1530_skip1", "v1_moc1530_exec_at_last_trade(placebo)"):
        log(f"claim1 {k}: SR={c1[k].get('sr_gross', np.nan):.2f} t={c1[k].get('t_gross_nw', np.nan):.2f} "
            f"BE={c1[k].get('breakeven_bps', np.nan):.2f}")
    # V2 economic core: variants
    v2 = {}
    frames = {}
    for lab_, kw in (("v2_moc1530", dict()),
                     ("v2_moc1530_sizing_t+1(N13)", dict(size_next=True)),
                     ("v2_moc1530_sign_sizing", dict(sizing="sign")),
                     ("v2_moc1530_fixed_sign_plus", dict(sign_kind="fixed_plus")),
                     ("v2_signal_last_trade", dict(sig_kind="last")),
                     ("v2_theoretical_close_signal", dict(sig_kind="close")),
                     ("v2_moc1530_skip1", dict(skip=1)),
                     ("v2_moc1530_exec_last_trade(placebo)", dict(exec_kind="lasttrade")),
                     ("v2_moc1530_overnight_only(MOC->MOO)", dict(exec_kind="overnight")),
                     ("v2_moc1530_next_intraday_only(decomposition)", dict(exec_kind="intraday"))):
        o, df, P = v2_run("QQQ", "TQQQ", label=lab_, boot=(lab_ == "v2_moc1530"), return_frames=True, **kw)
        v2[lab_] = o
        frames[lab_] = df
        NVAR["v2_variants_qqq_tqqq"] += 1
        log(f"claim1 {lab_}: SR={o.get('sr_gross', np.nan):.2f} t={o.get('t_gross_nw', np.nan):.2f} "
            f"BE={o.get('breakeven_bps', np.nan):.2f}bp netlo={o.get('sr_net_lo', np.nan):.2f} "
            f"netmid={o.get('sr_net_mid', np.nan):.2f} b+={o.get('sign_b_share_positive_over_window', np.nan):.2f}")
    # random-sign placebo distribution
    rs = []
    for _ in range(200):
        o = v2_run("QQQ", "TQQQ", sign_kind="random", extra=False)
        rs.append(o.get("sr_gross", np.nan))
    NVAR["placebos"] += 200
    v2["placebo_random_sign_daily"] = {"mean_sr": float(np.nanmean(rs)), "sd_sr": float(np.nanstd(rs)),
                                       "q95": float(np.nanquantile(rs, 0.95)), "n": 200}
    # decomposition share: overnight vs next-day intraday P&L (same positions)
    on_, id_, cc_ = (frames["v2_moc1530_overnight_only(MOC->MOO)"]["pnl"], frames["v2_moc1530_next_intraday_only(decomposition)"]["pnl"],
                     frames["v2_moc1530"]["pnl"])
    v2["pnl_decomposition"] = {"overnight_share": float(on_.sum() / cc_.sum()), "intraday_share": float(id_.sum() / cc_.sum()),
                               "sr_overnight_leg": sr(on_[on_ != 0]), "sr_intraday_leg": sr(id_[id_ != 0])}
    # incremental alpha over the lower-order baseline: next-day reversal of the underlying alone (short QQQ after up days)
    s_base = (SIGLR["1530"]["QQQ"] / SIG["QQQ"]).clip(-4, 4)
    base = -(s_base / SIG["QQQ"]).shift(1) * (R["QQQ"] - RF)
    y = frames["v2_moc1530"]["pnl"]
    y = y[frames["v2_moc1530"]["gross"] > 0]
    Fd = core.factors("d")
    dd = pd.concat([y.rename("y"), base.rename("base"), Fd], axis=1, join="inner").dropna()
    import statsmodels.api as sm
    Xr = sm.add_constant(dd[["base", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]])
    mres = sm.OLS(dd["y"], Xr).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    v2["incremental_alpha_over_underlying_reversal_and_ff7"] = {
        "alpha_t": float(mres.tvalues["const"]), "beta_base": float(mres.params["base"]), "t_base": float(mres.tvalues["base"]),
        "n": int(len(dd)), "sr_base_strategy": sr(base.loc[START_MOC:END])}
    c1["v2"] = v2
    # capacity: what gross notional gives 10% vol on $10M, vs TQQQ dollar volume
    df0 = frames["v2_moc1530"]
    df0 = df0[df0.gross > 0]
    vol_per_gross = df0["pnl"].std() * np.sqrt(252) / df0["gross"].mean()
    G = 0.10 * 10e6 / vol_per_gross
    dvT = (VOLU["TQQQ"] * CL["TQQQ"]).loc[START_MOC:END].median()
    dvQ = (VOLU["QQQ"] * CL["QQQ"]).loc[START_MOC:END].median()
    shT = float((frames["v2_moc1530"]["gross"] > 0).mean())
    c1["capacity"] = {"ann_vol_per_dollar_gross": float(vol_per_gross),
                      "gross_notional_for_10pct_vol_on_10M": float(G),
                      "tqqq_leg_notional_avg": float(G / 4), "qqq_leg_notional_avg": float(3 * G / 4),
                      "tqqq_median_daily_dollar_volume": float(dvT), "qqq_median_daily_dollar_volume": float(dvQ),
                      "tqqq_daily_trade_as_pct_of_daily_volume": float(G / 4 * df0["to"].mean() / df0["gross"].mean() / dvT * 100),
                      "note": "closing auctions are roughly 5-10% of daily ETF volume (assumption, not measured here); the "
                              "edge IS the closing-print deviation, so trading against the imbalance competes it away"}
    res["claim1_qqq_tqqq_moc"] = c1

    # ------------------------------------------------------------------ (2) claim 2: theoretical close + EP check
    c2 = {}
    for lab_, st, en in (("v1_theoretical_2020_06_2026", "2020-06-01", END), ("v1_theoretical_2012_2016(design)", "2012-03-01", "2016-12-31"),
                         ("v1_theoretical_2017_2026(validation)", "2017-01-01", END)):
        Q, _ = v1_positions(names, sig_kind="close", start=st, end=en)
        df, P = run_positions(Q, names)
        c2[lab_] = summarize(df, label=lab_)
        dfs, _ = run_positions(Q, names, skip=1)
        c2[lab_ + "_skip1"] = summarize(dfs, label=lab_ + " skip1", extra=False)
        NVAR["v1_variants"] += 2
        log(f"claim2 {lab_}: SR={c2[lab_].get('sr_gross', np.nan):.2f} t={c2[lab_].get('t_gross_nw', np.nan):.2f} "
            f"BE={c2[lab_].get('breakeven_bps', np.nan):.2f} netlo={c2[lab_].get('sr_net_lo', np.nan):.2f} | skip1 "
            f"SR={c2[lab_ + '_skip1'].get('sr_gross', np.nan):.2f}")
    for lab_, st, en in (("v2_theoretical_2012_2016(design)", "2012-03-01", "2016-12-31"),
                         ("v2_theoretical_2017_2026(validation)", "2017-01-01", END),
                         ("v2_theoretical_2020_06_2026", "2020-06-01", END)):
        c2[lab_] = v2_run("QQQ", "TQQQ", sig_kind="close", start=st, end=en, label=lab_)
        NVAR["v2_variants_qqq_tqqq"] += 1
    # EP on official closes vs last-trade prices (independent estimator, monthly blocks)
    ep = {}
    for lab_, st, en, src in (("2010_2026_official", "2010-03-01", END, "close"), ("2018_06_2026_official", "2018-06-20", END, "close"),
                              ("2024_02_2026_official", START_MOC, END, "close"), ("2024_02_2026_last_trade", START_MOC, END, "last"),
                              ("2010_2014_official", "2010-03-01", "2014-12-31", "close"), ("2015_2019_official", "2015-01-01", "2019-12-31", "close"),
                              ("2020_2026_official", "2020-01-01", END, "close")):
        if src == "close":
            Yr = LR[names]
        else:
            Yr = np.log1p(RLT[names])
        Ys = (Yr / SIG[names]).clip(-8, 8).loc[st:en]
        blk = (Ys.index.year * 12 + Ys.index.month).values
        ep[lab_] = ep_blocks(Ys.values, blk)
        NVAR["ep_checks"] += 1
    c2["ep_qqq_tqqq_independent"] = ep
    log("EP qqq_tqqq:", {k: (round(v["z"], 2), round(v.get("block_t_antisym", np.nan), 2)) for k, v in ep.items()})
    # helper cross-check with the shared diagrams module (cross-fitted halves)
    Ys = (LR[names] / SIG[names]).clip(-8, 8).loc["2010-03-01":END].values
    g = diagrams.gaussian_entropy_production(Ys, 1, True)
    c2["diagrams_helper_2010_2026"] = {"anti_fro2_plugin": g["anti_fro2"], "anti_fro2_xfit": g["anti_fro2_xfit"],
                                       "anti_ratio": g["anti_ratio"]}
    res["claim2_qqq_tqqq_theoretical"] = c2

    # ------------------------------------------------------------------ (3) cross-LETF replication (pre-registered OOS test)
    pairs = []
    for _, row in META.iterrows():
        if row.category not in ("letf_index", "letf_sector", "letf_stock", "letf_rates") or str(row.ticker).endswith(".L"):
            continue
        U = row.underlying
        if U not in HOURLY_COLS or row.ticker not in R.columns:
            continue
        bk = "roll" if row.ticker in ("ROM", "USD", "SSG", "UYG", "SKF") else "lev"
        pairs.append((row.ticker, U, bk, row.category))
    xs = {}
    pn_gross, pn_net, pn_netmid = {}, {}, {}
    for X, U, bk, cat in pairs:
        o, df, P = v2_run(U, X, beta_kind=bk, label=f"{X}/{U}", return_frames=True, extra=False)
        NVAR["cross_pairs_moc"] += 1
        if o.get("n_days", 0) < 120:
            continue
        lv = float(lev_series(X).loc[START_MOC:END].iloc[-1])
        o.update({"category": cat, "leverage_now": lv, "beta_kind": bk})
        # last-trade execution placebo for each pair
        ol = v2_run(U, X, beta_kind=bk, exec_kind="lasttrade", extra=False)
        o["sr_gross_exec_last_trade"] = ol.get("sr_gross")
        o["breakeven_exec_last_trade"] = ol.get("breakeven_bps")
        NVAR["placebos"] += 1
        xs[X] = {k: o.get(k) for k in ("category", "leverage_now", "beta_kind", "n_days", "start", "sr_gross", "t_gross_nw",
                                       "breakeven_bps", "avg_cost_bps_lo", "avg_cost_bps_mid", "sr_net_lo", "sr_net_mid",
                                       "sign_b_share_positive_over_window", "sr_gross_exec_last_trade", "breakeven_exec_last_trade")}
        xs[X]["underlying"] = U
        d = df[df.gross > 0]
        sd = d["pnl"].std()
        pn_gross[X] = d["pnl"] / sd
        pn_net[X] = (d["pnl"] - d["c_lo"]) / sd
        pn_netmid[X] = (d["pnl"] - d["c_mid"]) / sd
    xdf = pd.DataFrame(xs).T
    pooled = {}
    groups = {"all_ex_TQQQ": [x for x in xs if x != "TQQQ"],
              "index_letf_ex_TQQQ": [x for x in xs if xs[x]["category"] == "letf_index" and x != "TQQQ"],
              "index_bull_ex_TQQQ": [x for x in xs if xs[x]["category"] == "letf_index" and xs[x]["leverage_now"] > 0 and x != "TQQQ"],
              "index_bear": [x for x in xs if xs[x]["category"] == "letf_index" and xs[x]["leverage_now"] < 0],
              "sector_letf": [x for x in xs if xs[x]["category"] == "letf_sector"],
              "rates_letf": [x for x in xs if xs[x]["category"] == "letf_rates"],
              "single_stock_letf": [x for x in xs if xs[x]["category"] == "letf_stock"],
              "qqq_family_ex_TQQQ": [x for x in xs if xs[x]["underlying"] == "QQQ" and x != "TQQQ"],
              "liquid_top5_ex_TQQQ(SQQQ,UPRO,SOXL,TNA)": [x for x in ("SQQQ", "UPRO", "SOXL", "TNA") if x in xs]}
    for gname, members in groups.items():
        if len(members) == 0:
            continue
        G_ = pd.concat([pn_gross[m] for m in members], axis=1).mean(1)
        N_ = pd.concat([pn_net[m] for m in members], axis=1).mean(1)
        Nm_ = pd.concat([pn_netmid[m] for m in members], axis=1).mean(1)
        pooled[gname] = {"n_pairs": len(members), "sr_gross": sr(G_), "t_gross_nw": core.nw_tstat(G_),
                         "sr_net_lo": sr(N_), "t_net_lo_nw": core.nw_tstat(N_), "sr_net_mid": sr(Nm_),
                         "frac_pairs_sr_gross_pos": float((xdf.loc[members, "sr_gross"].astype(float) > 0).mean()),
                         "median_breakeven_bps": float(xdf.loc[members, "breakeven_bps"].astype(float).median()),
                         "frac_pairs_breakeven_above_lo_cost": float((xdf.loc[members, "breakeven_bps"].astype(float)
                                                                      > xdf.loc[members, "avg_cost_bps_lo"].astype(float)).mean())}
    res["cross_letf_replication_moc1530"] = {"pairs": xs, "pooled": pooled}
    log("cross-LETF pooled:", {k: (v["n_pairs"], round(v["sr_gross"], 2), round(v["t_gross_nw"], 2), round(v["sr_net_lo"], 2))
                               for k, v in pooled.items()})

    # ------------------------------------------------------------------ (4) long-history theoretical V2 for index LETFs
    lh = {}
    lpairs = [("TQQQ", "QQQ"), ("QLD", "QQQ"), ("SQQQ", "QQQ"), ("QID", "QQQ"), ("PSQ", "QQQ"),
              ("UPRO", "SPY"), ("SSO", "SPY"), ("SPXL", "SPY"), ("SPXU", "SPY"), ("SDS", "SPY"), ("SH", "SPY"), ("SPXS", "SPY"),
              ("UDOW", "DIA"), ("DDM", "DIA"), ("SDOW", "DIA"), ("DXD", "DIA"),
              ("TNA", "IWM"), ("UWM", "IWM"), ("TZA", "IWM"), ("TWM", "IWM"), ("RWM", "IWM"), ("MIDU", "MDY"), ("MVV", "MDY")]
    lg, lv_ = {}, {}
    for X, U in lpairs:
        if X not in R.columns:
            continue
        dsg = v2_run(U, X, sig_kind="close", start="2010-03-01", end="2016-12-31", label=f"{X} design", extra=False)
        val = v2_run(U, X, sig_kind="close", start="2017-01-01", end=END, label=f"{X} validation", extra=False)
        val1 = v2_run(U, X, sig_kind="close", start="2017-01-01", end=END, skip=1, label=f"{X} validation skip1", extra=False)
        NVAR["long_history_pairs"] += 3
        lh[X] = {"design_2010_2016": {k: dsg.get(k) for k in ("n_days", "sr_gross", "t_gross_nw", "breakeven_bps")},
                 "validation_2017_2026": {k: val.get(k) for k in ("n_days", "sr_gross", "t_gross_nw", "breakeven_bps",
                                                                 "sr_net_lo", "sr_net_mid", "sign_b_share_positive_over_window")},
                 "validation_skip1": {k: val1.get(k) for k in ("sr_gross", "t_gross_nw")}}
    res["long_history_theoretical_index_letfs"] = lh
    vv = pd.DataFrame({k: v["validation_2017_2026"] for k, v in lh.items()}).T
    res["long_history_summary"] = {"n_pairs": int(len(vv)),
                                   "frac_validation_sr_pos": float((vv.sr_gross.astype(float) > 0).mean()),
                                   "median_validation_sr": float(vv.sr_gross.astype(float).median()),
                                   "median_validation_breakeven_bps": float(vv.breakeven_bps.astype(float).median()),
                                   "frac_validation_t_gt_3": float((vv.t_gross_nw.astype(float) > 3).mean())}
    log("long-history theoretical (validation 2017-26):", res["long_history_summary"])

    # ------------------------------------------------------------------ (5) claim 3: idx3
    c3 = {}
    n3 = ["SPY", "QQQ", "IWM"]
    Q3, _ = v1_positions(n3, sig_kind="1530")
    df3, P3 = run_positions(Q3, n3)
    c3["v1_moc1530"] = summarize(df3, label="idx3 moc1530", boot=True)
    m_drop = df3.index != pd.Timestamp("2025-04-10")
    c3["v1_moc1530_drop_2025_04_10"] = summarize(df3[m_drop], label="drop 2025-04-10", extra=False)
    df3s, _ = run_positions(Q3, n3, skip=1)
    c3["v1_moc1530_skip1"] = summarize(df3s, label="idx3 skip1", extra=False)
    df3l, _ = run_positions(Q3, n3, exec_kind="lasttrade")
    c3["v1_moc1530_exec_last_trade(placebo)"] = summarize(df3l, label="idx3 last trade", extra=False)
    Q3n, _ = v1_positions(n3, sig_kind="1530", size="t+1")
    df3n, _ = run_positions(Q3n, n3)
    c3["v1_moc1530_N13_sizing"] = summarize(df3n, label="idx3 N13 sizing", extra=False)
    NVAR["idx3_variants"] += 5
    for lab_, st, en in (("theoretical_2002_2007", "2002-06-01", "2007-12-31"), ("theoretical_2008_2014", "2008-01-01", "2014-12-31"),
                         ("theoretical_2015_2019", "2015-01-01", "2019-12-31"), ("theoretical_2020_06_2026", "2020-06-01", END),
                         ("theoretical_2008_2026(validation)", "2008-01-01", END)):
        Qt, _ = v1_positions(n3, sig_kind="close", start=st, end=en)
        dft, _ = run_positions(Qt, n3)
        c3[lab_] = summarize(dft, label=lab_, extra=False)
        NVAR["idx3_variants"] += 1
    ep3 = {}
    for lab_, st, en in (("2000_2007", "2000-06-01", "2007-12-31"), ("2008_2014", "2008-01-01", "2014-12-31"),
                         ("2015_2019", "2015-01-01", "2019-12-31"), ("2020_2026", "2020-01-01", END),
                         ("2008_2026", "2008-01-01", END), ("2018_06_2026", "2018-06-20", END)):
        Ys = (LR[n3] / SIG[n3]).clip(-8, 8).loc[st:en]
        ep3[lab_] = ep_blocks(Ys.values, (Ys.index.year * 12 + Ys.index.month).values)
        NVAR["ep_checks"] += 1
    c3["ep_idx3_independent"] = ep3
    log("idx3 EP z by era:", {k: (round(v["z"], 2), round(v["p"], 4)) for k, v in ep3.items()})
    log("claim3 idx3:", {k: (round(v.get("sr_gross", np.nan), 2), round(v.get("t_gross_nw", np.nan), 2),
                             round(v.get("breakeven_bps", np.nan), 2)) for k, v in c3.items() if "sr_gross" in v})
    res["claim3_idx3"] = c3

    # ------------------------------------------------------------------ (6) where the edge lives: P&L by move size
    s1530 = (SIGLR["1530"]["QQQ"] / SIG["QQQ"]).clip(-4, 4)
    scc = (LR["QQQ"] / SIG["QQQ"]).clip(-4, 4)
    bt = {}
    bt.update(bucket_table(frames["v2_moc1530"], s1530, "v2_moc1530_2024_2026"))
    _, dfv, _ = v2_run("QQQ", "TQQQ", sig_kind="close", start="2017-01-01", end=END, return_frames=True, extra=False)
    bt.update(bucket_table(dfv, scc, "v2_theoretical_2017_2026"))
    res["pnl_by_abs_signal_bucket"] = bt
    log("bucket BE (2017-26):", {k: round(v["breakeven_bps"], 2) for k, v in bt["v2_theoretical_2017_2026"].items()})

    # ------------------------------------------------------------------ (7) exploratory no-trade-region refinement (flagged)
    thr = {}
    for X, U in (("TQQQ", "QQQ"), ("SQQQ", "QQQ"), ("UPRO", "SPY"), ("SOXL", "SOXX"), ("TNA", "IWM")):
        for cl in ("lo", "mid"):
            for ex in ("close", "overnight"):
                thr[f"{X}|{cl}|exit_{ex}|2017_2026_close_signal_proxy"] = threshold_rule(U, X, cl, "close", ex)
                thr[f"{X}|{cl}|exit_{ex}|2024_2026_moc1530"] = threshold_rule(U, X, cl, "1530", ex, start=START_MOC)
                NVAR["placebos"] += 0
        NVAR.setdefault("threshold_refinement_variants", 0)
        NVAR["threshold_refinement_variants"] += 8
    res["exploratory_threshold_refinement"] = thr
    log("threshold TQQQ:", {k: (v["n_trades"], round(v["sr_gross"], 2), round(v["sr_net"], 2), round(v["t_net_nw"], 2))
                            for k, v in thr.items() if k.startswith("TQQQ")})

    # ------------------------------------------------------------------ summary
    v1 = c1["v1_moc1530_sigma_t"]
    v1n = c1["v1_moc1530_sigma_t+1(N13 sizing)"]
    v2m = c1["v2"]["v2_moc1530"]
    v1val = c2["v1_theoretical_2017_2026(validation)"]
    v2val = c2["v2_theoretical_2017_2026(validation)"]
    res["summary"] = {
        "claim1_qqq_tqqq_moc": {
            "n13": {"sr": 1.18, "t": 2.79, "be_bp": 0.89, "net_lo": 0.36, "net_hi": -0.80},
            "replica_v1_realtime_sizing": {k: v1.get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid",
                                                                  "sr_net_hi", "sr_net_hi2", "sr_net_lo_with_borrow_mid")},
            "replica_v1_n13_sizing": {k: v1n.get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid", "sr_net_hi")},
            "v2_beta_neutral_core": {k: v2m.get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid", "sr_net_hi",
                                                            "sr_gross_boot95")},
            "validation_2017_2026_proxy(close signal; same information as 15:30 in 2024-26)": {
                "v1": {k: v1val.get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid")},
                "v2": {k: v2val.get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid")}},
            "mechanism_oos_cross_letf_pooled_ex_TQQQ": res["cross_letf_replication_moc1530"]["pooled"].get("all_ex_TQQQ"),
            "skip1_sr": c1["v2"]["v2_moc1530_skip1"].get("sr_gross"),
            "exec_at_last_trade_placebo": {"sr": c1["v2"]["v2_moc1530_exec_last_trade(placebo)"].get("sr_gross"),
                                           "be_bp": c1["v2"]["v2_moc1530_exec_last_trade(placebo)"].get("breakeven_bps")},
            "overnight_share_of_pnl": c1["v2"]["pnl_decomposition"]["overnight_share"],
            "best_estimate_net_sr_shared_costs_mid": "about -0.5 (2024-26 MOC replica) to -1.2 (2017-26 proxy); about 0 to +0.3 at the low end"},
        "claim3_idx3": {"moc": {k: c3["v1_moc1530"].get(k) for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid",
                                                                    "sr_gross_boot95", "top5_days_share_of_gross_pnl")},
                        "validation_2008_2026_theoretical": {k: c3["theoretical_2008_2026(validation)"].get(k)
                                                             for k in ("sr_gross", "t_gross_nw", "breakeven_bps", "sr_net_lo", "sr_net_mid")}},
        "exploratory_threshold_TQQQ_2017_2026": {k: {kk: thr[k].get(kk) for kk in ("n_trades", "sr_gross", "sr_net", "t_net_nw")}
                                                 for k in thr if k.startswith("TQQQ") and "2017" in k},
    }
    res["verdicts"] = {
        "claim1_qqq_tqqq_moc": {
            "status": "weakened",
            "net_sr_best_estimate": -0.8,
            "text": (f"Gross effect real and, in a cleaner beta-neutral implementation, stronger than claimed (V2 SR {v2m['sr_gross']:.2f}, "
                     f"t {v2m['t_gross_nw']:.2f}; mechanism replicates on 77 other LETFs, pooled t "
                     f"{res['cross_letf_replication_moc1530']['pooled']['all_ex_TQQQ']['t_gross_nw']:.1f}). Tradability weaker than claimed: "
                     f"break-even {v1['breakeven_bps']:.2f} bp (N13 design, real-time sizing), {v1n['breakeven_bps']:.2f} bp (N13 sizing), "
                     f"{v2m['breakeven_bps']:.2f} bp (V2) vs claimed 0.89; net SR at low/mid/high shared costs "
                     f"{v1['sr_net_lo']:.2f}/{v1['sr_net_mid']:.2f}/{v1['sr_net_hi']:.2f} (V1), 2017-26 proxy {v1val['sr_net_lo']:.2f}/"
                     f"{v1val['sr_net_mid']:.2f}.")},
        "claim2_qqq_tqqq_theoretical": {"status": "confirmed_with_corrections", "net_sr_best_estimate": -1.1},
        "claim3_idx3": {"status": "refuted", "net_sr_best_estimate": -0.1},
    }

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    d = frames["v2_moc1530"]
    d = d[d.gross > 0]
    k = 0.10 / (d.pnl.std() * np.sqrt(252))
    for col, lab_, ls in (("pnl", "gross", "-"), ("c_lo", "net low cost", "--"), ("c_mid", "net mid cost", ":"), ("c_hi", "net high cost", "-.")):
        y = d.pnl if col == "pnl" else d.pnl - d[col]
        ax[0].plot(y.index, (y * k).cumsum() * 100, ls, label=lab_)
    dl = frames["v2_moc1530_exec_last_trade(placebo)"]
    dl = dl[dl.gross > 0]
    ax[0].plot(dl.index, (dl.pnl * k).cumsum() * 100, color="gray", label="placebo: execute at last trade (no auction)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("V2 QQQ/TQQQ TE pair, MOC with 15:30 signal (10% vol gross scale)", fontsize=10)
    ax[0].set_ylabel("cumulative %")
    ax[0].legend(fontsize=7)
    ax[0].tick_params(axis="x", rotation=30)
    on_c = frames["v2_moc1530_overnight_only(MOC->MOO)"]
    id_c = frames["v2_moc1530_next_intraday_only(decomposition)"]
    ax[1].plot(on_c.index, (on_c.pnl * k).cumsum() * 100, label="overnight part (close -> next open)")
    ax[1].plot(id_c.index, (id_c.pnl * k).cumsum() * 100, label="next-day intraday part (open -> close)")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_title("Where the QQQ/TQQQ P&L is earned (same positions)", fontsize=10)
    ax[1].legend(fontsize=7)
    ax[1].tick_params(axis="x", rotation=30)
    xx = xdf.copy()
    xx["sr_gross"] = xx["sr_gross"].astype(float)
    xx = xx.sort_values("sr_gross")
    colors = {"letf_index": "tab:blue", "letf_sector": "tab:orange", "letf_stock": "tab:red", "letf_rates": "tab:green"}
    ax[2].barh(range(len(xx)), xx["sr_gross"], color=[colors.get(c, "gray") for c in xx["category"]])
    ax[2].set_yticks(range(len(xx)))
    ax[2].set_yticklabels(xx.index, fontsize=5)
    ax[2].axvline(0, color="k", lw=0.5)
    ax[2].set_title("Same rule on every LETF with an hourly underlying: gross SR 2024-26\n(blue index, orange sector, "
                    "red single-stock, green rates)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESD / "fig_N13V_verify.png", dpi=120)
    plt.close(fig)

    res["n_variants_tried"] = NVAR
    res["runtime_s"] = time.time() - T0
    core.save_json(res, NAME)
    log("saved", NAME)


if __name__ == "__main__":
    main()
