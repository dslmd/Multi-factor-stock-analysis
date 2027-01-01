#!/usr/bin/env python3
"""V4 -- ADVERSARIAL VERIFICATION of the round-1 INDUSTRY-LEVEL survivors (French FF49 VW, excess returns).

Claims under test (definitions re-implemented independently from the round-1 scripts, then reproduced):
  C1 (E3)  vol-managed weekly 12-1 industry momentum.  signal = sum of log weekly returns t-51..t-4, rank L/S
           ($1/$1); exposure c_t = (expanding mean of the book's past realised returns) / (variance of the CURRENT
           book w_t over the 63 trading days ending at the formation Friday); one ex-post constant matches vol.
  C2 (E1)  monthly symmetric-part ridge propagator 0.5(G+G'), window 120m, lam 100, refit 1, rank L/S.
  C3 (E8)  1-month industry momentum: sum of the month's daily excess returns, rank L/S, 1-trading-day lag,
           factors compounded over the same holding windows.
  C4 (E2)  monthly BEA-IO 'both' 1-hop momentum: 48 industries (no 'Other'), A = rownorm(F+F') zero diagonal,
           table clip(Y-2, 1997, 2023)  [=> 1927-1998 uses the 1997 table: look-ahead on network structure].
Tests
  T0 exact reproduction of the round-1 numbers
  T1 (C1) timing audit of the volatility scaling: assertions that the variance window ends before the holding
          window and that the expanding mean is past-only; variance lagged 1 / 5 trading days; look-ahead positive
          control (variance window ending at the END of the holding week); circular-shift placebo (B = 200)
  T2 implementation-lag sweep in TRADING DAYS on daily-compounded holding windows (factors compounded over the
     SAME windows): C1 0..3 days; C2/C3/C4 0,1,2,3,5,10 days
  T3 transaction costs on actual turnover: constant 5/10 bp and VIX-scaled one-way costs c * VIX_t / 20
  T4 subperiod stability (1927-62, 1963-89, 1990-2004, 2005-14, 2015-26); C1 leave-one-year-out, NW-lag and
     block-bootstrap robustness of the managed-vs-unmanaged gain
  T5 known-effect test for C1: vol-managed UMD (Moreira-Muir), BSC-style 1/sigma (126d), MM-style 1/sigma^2 (21d),
     leverage cap
  T6 overlaps: correlations and spanning regressions among C1..C4 (monthly, 1990-2026)
  T7 benchmark dependence of the monthly alphas (CAPM / FF3 / FF5 / FF5+UMD / FF5+UMD+STR)
  T8 C4: permutation p-values with the (1+#)/(1+B) correction (B = 500), permutation test of the INCREMENTAL alpha
     over own 1-month + 12-1 momentum, and the 1999-2026 sample that has no IO look-ahead
  T9 multiple-testing haircut (Bonferroni, m = 5000 / 1000 / 500 / 100; Harvey-Liu haircut Sharpe)
Placebo: T1 circular-shift of the variance series (C1); T8 label permutation (C4).

Run:  cd research/feynman_alpha && timeout 1800 python3 experiments/V4_verify_industry_survivors.py
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import norm  # noqa: E402

import core  # noqa: E402
import diagrams  # noqa: E402

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
T0 = time.time()
NAME = "V4_verify_industry_survivors"
RNG = np.random.default_rng(42026_1231)
PPY = core.PPY
FACT = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PER = {"full": (None, None), "design": (None, "1989-12-31"), "val": ("1990-01-01", "2026-12-31"),
       "recent": ("2015-01-01", "2026-12-31")}
SUB = {"1927-1962": ("1926-07-01", "1962-12-31"), "1963-1989": ("1963-01-01", "1989-12-31"),
       "1990-2004": ("1990-01-01", "2004-12-31"), "2005-2014": ("2005-01-01", "2014-12-31"),
       "2015-2026": ("2015-01-01", "2026-12-31")}
VARIANTS: list[dict] = []
B_PLACEBO = 200
B_PERM = 500


def count(name, kind):
    VARIANTS.append({"name": name, "kind": kind})


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sl(x, a, b):
    return x.loc[a:b] if (a or b) else x


def sr(x, ppy):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 10 and x.std() > 0 else np.nan


# ============================================================================ data
Rd = core.industries(49, "vw", "d")
Rw = core.industries(49, "vw", "w")
Rm = core.industries(49, "vw", "m")
COLS = list(Rd.columns)
assert list(Rw.columns) == COLS and list(Rm.columns) == COLS
DIDX = Rd.index
XD = Rd.values.astype(float)
XD0 = np.nan_to_num(XD)
FD = core.factors("d")
FW = core.factors("w")
FM = core.factors("m")
VIXD = core.vix().reindex(DIDX).ffill(limit=5)
IDXW, IDXM = Rw.index, Rm.index


def csum0(X):
    X = np.asarray(X, dtype=float)
    C = np.zeros((X.shape[0] + 1,) + X.shape[1:])
    np.cumsum(np.nan_to_num(X, nan=0.0), axis=0, out=C[1:])
    return C


CLOG = csum0(np.log1p(XD))
CCNT = csum0(np.isfinite(XD).astype(float))
FDV = FD.reindex(DIDX)[FACT].values.astype(float)
FCLOG = csum0(np.log1p(FDV))
FCCNT = csum0(np.isfinite(FDV).astype(float))


# ============================================================================ generic helpers
def form_pos(labels) -> np.ndarray:
    """Position of the last trading day <= each period label (formation day)."""
    return DIDX.searchsorted(pd.DatetimeIndex(labels), side="right") - 1


def realize(obj, idx, skip: int = 0):
    """Relabel a formation-indexed object (on calendar idx) by the realisation label idx[k+1+skip]."""
    pos = idx.get_indexer(obj.index)
    rp = pos + 1 + skip
    keep = (pos >= 0) & (rp < len(idx))
    out = obj[keep].copy()
    out.index = idx[rp[keep]]
    return out


def hold_fwd(labels, skip: int):
    """Formation-indexed forward holding returns over trading-day window (p_k+skip, p_{k+1}+skip] (buy-and-hold,
    compounded daily excess returns) and the FF factors compounded over EXACTLY the same windows."""
    labels = pd.DatetimeIndex(labels)
    p = form_pos(labels)
    T = len(DIDX)
    K = len(labels)
    a = p + skip
    b = np.r_[p[1:], -10 ** 9] + skip
    ok = (np.arange(K) < K - 1) & (b < T) & (b > a) & (p >= 0)
    kk = np.where(ok)[0]
    H = np.full((K, XD.shape[1]), np.nan)
    Fh = np.full((K, len(FACT)), np.nan)
    lr = CLOG[b[kk] + 1] - CLOG[a[kk] + 1]
    n = CCNT[b[kk] + 1] - CCNT[a[kk] + 1]
    H[kk] = np.where(n > 0.5, np.expm1(lr), np.nan)
    flr = FCLOG[b[kk] + 1] - FCLOG[a[kk] + 1]
    fn = FCCNT[b[kk] + 1] - FCCNT[a[kk] + 1]
    need = (b[kk] - a[kk])[:, None]
    Fh[kk] = np.where(fn >= need - 0.5, np.expm1(flr), np.nan)
    return pd.DataFrame(H, index=labels, columns=COLS), pd.DataFrame(Fh, index=labels, columns=FACT)


def turnover_f(Wv: pd.DataFrame, H: pd.DataFrame, renorm: bool) -> pd.Series:
    """Formation-indexed trade at k: sum_i |w_k - w_{k-1}(1 + r over window k-1)|; renorm -> drifted book
    rescaled to gross 2 (unit-gross rank books), raw otherwise (time-varying exposure)."""
    Wf = Wv.fillna(0.0)
    drift = Wf.shift(1) * (1 + H.reindex(Wf.index).shift(1).fillna(0.0))
    if renorm:
        drift = drift.div(drift.abs().sum(axis=1).replace(0, np.nan) / 2.0, axis=0)
    drift = drift.fillna(0.0)
    return (Wf - drift).abs().sum(axis=1)


def raw_turnover(Wc: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """E3 definition (formation-indexed, no renormalisation)."""
    Wf = Wc.reindex(R.index).fillna(0.0)
    drifted = (Wf.shift(1) * (1 + R.fillna(0.0))).fillna(0.0)
    return (Wf - drifted).abs().sum(axis=1)


def vix_mult(labels, skip: int = 0) -> pd.Series:
    """VIX/20 on the trade day of formation k (NaN before 1990)."""
    p = form_pos(labels) + skip
    v = VIXD.values
    out = np.where((p >= 0) & (p < len(DIDX)), v[np.clip(p, 0, len(DIDX) - 1)], np.nan)
    return pd.Series(out / 20.0, index=pd.DatetimeIndex(labels))


def alpha(y, F, freq, bases=None, cols=FACT, lags=None) -> dict:
    """NW-HAC intercept of y on [bases] + factor columns (RMW/CMA dropped when unavailable)."""
    parts = [pd.Series(y).rename("y")]
    bn = []
    for k, b in (bases or {}).items():
        parts.append(pd.Series(b).rename(k))
        bn.append(k)
    df = pd.concat(parts + [F[list(cols)]], axis=1, join="inner")
    use = list(cols)
    if "RMW" in use and df[["RMW", "CMA"]].notna().mean().min() <= 0.95:
        use = [c for c in use if c not in ("RMW", "CMA")]
    df = df[["y"] + bn + use].dropna()
    n = len(df)
    if n < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(n)}
    L = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df[bn + use], has_constant="add")).fit(cov_type="HAC",
                                                                                cov_kwds={"maxlags": L})
    out = {"alpha_ann": float(m.params["const"] * PPY[freq]), "alpha_t": float(m.tvalues["const"]), "n": int(n),
           "r2": float(m.rsquared), "betas": {c: round(float(m.params[c]), 3) for c in bn + use},
           "model": "+".join(bn + use), "nw_lags": L,
           "info_ratio_ann": float(m.params["const"] / np.std(m.resid, ddof=1) * np.sqrt(PPY[freq]))}
    if bn:
        out["base_t"] = {c: round(float(m.tvalues[c]), 2) for c in bn}
    return out


def perf_block(x, freq, F, to=None, vixm=None, periods=None, costs=(5, 10)) -> dict:
    """Per-period: Sharpe, NW t, FF5+UMD+STR alpha (on factor panel F aligned to x), turnover, break-even,
    net Sharpe at constant and VIX-scaled one-way costs."""
    periods = periods or PER
    out = {}
    for nm, (a, b) in periods.items():
        xx = sl(x, a, b).dropna()
        if len(xx) < 24 or xx.std() == 0:
            continue
        d = {"start": str(xx.index.min().date()), "end": str(xx.index.max().date()), "n": int(len(xx)),
             "mean_ann": float(xx.mean() * PPY[freq]), "vol_ann": float(xx.std() * np.sqrt(PPY[freq])),
             "sharpe": sr(xx, PPY[freq]), "t_nw": float(core.nw_tstat(xx))}
        fa = alpha(xx, F, freq)
        d["alpha_ann"], d["alpha_t"] = fa["alpha_ann"], fa["alpha_t"]
        if to is not None:
            tt = to.reindex(xx.index)
            d["turnover"] = float(tt.mean())
            d["breakeven_bps"] = float(xx.mean() / tt.mean() * 1e4) if tt.mean() > 0 else np.nan
            for c in costs:
                d[f"sr_net{c}"] = sr(xx - c / 1e4 * tt.fillna(0.0), PPY[freq])
            if vixm is not None:
                vm = vixm.reindex(xx.index)
                ok = vm.notna() & tt.notna()
                if ok.mean() > 0.9:
                    cu = tt[ok] * vm[ok]
                    d["breakeven_bps_vixscaled"] = float(xx[ok].mean() / cu.mean() * 1e4)
                    for c in costs:
                        d[f"sr_net{c}_vix"] = sr(xx[ok] - c / 1e4 * cu, PPY[freq])
        out[nm] = d
    return out


def exp_mean_pred(yf: pd.Series, idx, lag: int, minp: int) -> pd.Series:
    """pred[p] = mean of formation-indexed returns at positions <= p-lag (realised by formation p)."""
    y = yf.reindex(idx).values.astype(float)
    ok = np.isfinite(y)
    cs = np.cumsum(np.where(ok, y, 0.0))
    cn = np.cumsum(ok)
    pred = np.full(len(idx), np.nan)
    q = np.arange(len(idx)) - lag
    g = q >= 0
    qq = q[g]
    pred[g] = np.where(cn[qq] >= minp, cs[qq] / np.maximum(cn[qq], 1), np.nan)
    return pd.Series(pred, index=idx)


def book_var(W: pd.DataFrame, win: int = 63, end_shift: int = 0, window=None) -> pd.Series:
    """Variance of daily returns of the CURRENT book w_t over `win` trading days ending `end_shift` days before
    the formation day (window=(start_pos, end_pos) arrays overrides; used for the look-ahead control)."""
    pos = form_pos(W.index) - end_shift
    Wv = np.nan_to_num(W.values.astype(float))
    has = np.isfinite(W.values.astype(float)).any(1)
    out = np.full(len(W), np.nan)
    for k in range(len(W)):
        if not has[k]:
            continue
        if window is None:
            e = pos[k]
            s = e - win + 1
        else:
            s, e = int(window[0][k]), int(window[1][k])
        if s < 0 or e >= len(DIDX) or e - s < 3:
            continue
        out[k] = np.var(XD0[s:e + 1] @ Wv[k], ddof=1)
    return pd.Series(out, index=W.index)


def haircut(t: float, sr_ann: float, m: int) -> dict:
    p = float(2 * (1 - norm.cdf(abs(t))))
    padj = min(1.0, p * m)
    tadj = float(norm.ppf(1 - padj / 2)) if padj < 1 else 0.0
    return {"m": m, "p_raw": p, "p_bonferroni": padj, "t_crit_5pct": float(norm.ppf(1 - 0.05 / (2 * m))),
            "t_haircut": tadj, "sr_haircut": float(sr_ann * tadj / abs(t)) if t else np.nan,
            "passes": bool(abs(t) > norm.ppf(1 - 0.05 / (2 * m)))}


def block_boot_sr_diff(a: np.ndarray, b: np.ndarray, ppy: int, B: int = 2000, L: int = 26) -> dict:
    n = len(a)
    nb = int(np.ceil(n / L))
    st = RNG.integers(0, n - L + 1, size=(B, nb))
    ix = (st[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]
    A, Bb = a[ix], b[ix]
    sa = A.mean(1) / A.std(1, ddof=1) * np.sqrt(ppy)
    sb = Bb.mean(1) / Bb.std(1, ddof=1) * np.sqrt(ppy)
    d = sa - sb
    return {"diff_point": float(a.mean() / a.std(ddof=1) * np.sqrt(ppy) - b.mean() / b.std(ddof=1) * np.sqrt(ppy)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_diff_le_0": float((d <= 0).mean()), "B": B, "block": L}


RES: dict = {"meta": {
    "experiment": NAME, "universe": "French FF49 VW excess returns (C4: 48, no 'Other')",
    "periods": PER, "subperiods": SUB,
    "cost_model": "net_t = r_t - c * turnover_t (one-way cost per unit of sum|dw|); VIX-scaled: c * VIX(trade day)/20",
    "lag_model": "holding window (p_k+s, p_{k+1}+s] trading days, buy-and-hold, factors compounded over the same "
                 "windows; s=0 reproduces the period panels",
    "notes": ["Managed books are multiplied by ONE ex-post constant matching the unmanaged full-sample vol (units "
              "only; Sharpe, t, break-even and net Sharpe are invariant to it)."]}}

# ============================================================================ C1: vol-managed weekly momentum
log("C1: reproduce E3 vol-managed weekly industry momentum")


def mom_w(R: pd.DataFrame) -> pd.DataFrame:
    L = np.log1p(R.clip(lower=-0.99))
    return L.shift(4).rolling(48, min_periods=44).sum().where(R.notna())


S1 = mom_w(Rw)
W1 = core.cs_rank_weights(S1)
yf1 = core.portfolio_returns(W1, Rw, 0, index_by="formation")
yr1 = core.portfolio_returns(W1, Rw, 0)
v1 = book_var(W1, 63)
pred1 = exp_mean_pred(yf1, IDXW, 1, 156)


def managed_from_c(c_raw: pd.Series, yf: pd.Series, yref_r: pd.Series, idx=IDXW):
    m_f = (c_raw * yf.reindex(idx)).dropna()
    m_r = realize(m_f, idx)
    k = yref_r.reindex(m_r.index).std() / m_r.std()
    return c_raw * k, m_f * k, m_r * k


c1, m1f, m1r = managed_from_c(pred1 / v1, yf1, yr1)
to_m1 = realize(raw_turnover(W1.mul(c1, axis=0), Rw), IDXW)
to_u1 = realize(core.turnover(W1.reindex(IDXW), Rw), IDXW)
cm1 = m1r.index.intersection(yr1.index)
count("C1_unmanaged_weekly_mom", "reproduction")
count("C1_volmanaged_weekly_mom", "reproduction")


def c1_summary(mr, ur, to_m, nm):
    cm = mr.index.intersection(ur.index)
    xa, xu = sl(mr.loc[cm], *PER[nm]), sl(ur.loc[cm], *PER[nm])
    to = to_m.reindex(xa.index).mean()
    return {"n": int(len(xa)), "sr_managed": sr(xa, 52), "sr_unmanaged": sr(xu, 52),
            "t_managed": float(core.nw_tstat(xa)), "turnover": float(to),
            "breakeven_bps": float(xa.mean() / to * 1e4), "ff": alpha(xa, FW, "w"),
            "incr_vs_unm": alpha(xa, FW, "w", bases={"unm": xu})}


rep1 = {nm: c1_summary(m1r, yr1, to_m1, nm) for nm in ("full", "val", "recent")}
RES["C1_reproduction"] = rep1
v_ = rep1["val"]
log(f"C1 val: SR managed {v_['sr_managed']:.3f} vs unmanaged {v_['sr_unmanaged']:.3f} | t {v_['t_managed']:.2f} | "
    f"alpha {v_['ff']['alpha_ann'] * 100:.2f}% t {v_['ff']['alpha_t']:.2f} | incr t {v_['incr_vs_unm']['alpha_t']:.2f} "
    f"| BE {v_['breakeven_bps']:.1f}bp | recent SR {rep1['recent']['sr_managed']:.2f} vs "
    f"{rep1['recent']['sr_unmanaged']:.2f} incr t {rep1['recent']['incr_vs_unm']['alpha_t']:.2f}")

# ---------------------------------------------------------------- T1: timing audit
pf = form_pos(IDXW)
first_hold = DIDX.searchsorted(IDXW, side="right")      # first trading day strictly after formation label k
okk = np.isfinite(v1.values) & (first_hold < len(DIDX))
okk[-1] = False
audit = {"n_formations_checked": int(okk.sum()),
         "variance_window_last_day_before_holding_first_day": bool((pf[okk] < first_hold[okk]).all()),
         "variance_window_last_day_le_formation_label": bool((DIDX[pf[okk]] <= IDXW[okk]).all()),
         "holding_first_day_after_formation_label": bool((DIDX[first_hold[okk]] > IDXW[okk]).all())}
chk_k = RNG.choice(np.where(okk)[0], 40, replace=False)
err_w, err_v, err_p = [], [], []
for k in chk_k:
    seg = Rd.iloc[first_hold[k]:pf[k + 1] + 1]
    comp = (1 + seg).prod(min_count=1) - 1
    err_w.append(float(np.nanmax(np.abs(comp.values - Rw.iloc[k + 1].values))))
    book = Rd.iloc[pf[k] - 62:pf[k] + 1].fillna(0.0).values @ W1.iloc[k].fillna(0.0).values
    err_v.append(float(abs(np.var(book, ddof=1) - v1.iloc[k]) / v1.iloc[k]))
    past = yf1.loc[:IDXW[k - 1]]
    if len(past) >= 156:
        err_p.append(float(abs(past.mean() - pred1.iloc[k])))
audit["max_abs_err_weekly_return_vs_daily_compounding_of_holding_window"] = max(err_w)
audit["max_rel_err_variance_independent_recompute"] = max(err_v)
audit["max_abs_err_expanding_mean_past_only_recompute"] = max(err_p) if err_p else None
assert audit["variance_window_last_day_before_holding_first_day"], "variance overlaps holding window!"
assert max(err_w) < 1e-9 and max(err_v) < 1e-8 and (not err_p or max(err_p) < 1e-12)
log("C1 timing audit:", audit)

tim = {}
for tag, kw in (("var_through_t", {}), ("var_lagged_1d", {"end_shift": 1}), ("var_lagged_5d", {"end_shift": 5})):
    v = v1 if not kw else book_var(W1, 63, **kw)
    _, _, mr = managed_from_c(pred1 / v, yf1, yr1)
    cm = mr.index.intersection(yr1.index)
    tim[tag] = {nm: {"sr_managed": sr(sl(mr.loc[cm], *PER[nm]), 52),
                     "incr_t": alpha(sl(mr.loc[cm], *PER[nm]), FW, "w",
                                     bases={"unm": sl(yr1.loc[cm], *PER[nm])})["alpha_t"]}
                for nm in ("val", "recent")}
    if kw:
        count(f"C1_{tag}", "timing robustness")
# look-ahead POSITIVE CONTROL: 63-day window ending at the END of the holding week (includes the realised week)
e_la = np.r_[pf[1:], -1]
v_la = book_var(W1, window=(e_la - 62, e_la))
_, _, mr_la = managed_from_c(pred1 / v_la, yf1, yr1)
cm = mr_la.index.intersection(yr1.index)
tim["LOOKAHEAD_var_window_includes_holding_week"] = {
    nm: {"sr_managed": sr(sl(mr_la.loc[cm], *PER[nm]), 52),
         "incr_t": alpha(sl(mr_la.loc[cm], *PER[nm]), FW, "w", bases={"unm": sl(yr1.loc[cm], *PER[nm])})["alpha_t"]}
    for nm in ("val", "recent")}
RES["C1_timing"] = {"audit": audit, "variants": tim}
log("C1 timing variants:", {k: round(v["val"]["sr_managed"], 3) for k, v in tim.items()})

# ---------------------------------------------------------------- placebo: circular-shifted variance
log("C1 placebo: circular shifts of the variance series")
vv = v1.values
pl_sr, pl_t, pl_sr_recent = [], [], []
for _ in range(B_PLACEBO):
    d = int(RNG.integers(104, len(vv) - 104))
    vs = pd.Series(np.roll(vv, d), index=IDXW)
    _, _, mr = managed_from_c(pred1 / vs, yf1, yr1)
    cm = mr.index.intersection(yr1.index)
    xa, xu = sl(mr.loc[cm], *PER["val"]), sl(yr1.loc[cm], *PER["val"])
    pl_sr.append(sr(xa, 52))
    pl_t.append(alpha(xa, FW, "w", bases={"unm": xu})["alpha_t"])
    pl_sr_recent.append(sr(sl(mr.loc[cm], *PER["recent"]), 52))
pl_sr, pl_t, pl_sr_recent = map(np.array, (pl_sr, pl_t, pl_sr_recent))
act_sr, act_t = rep1["val"]["sr_managed"], rep1["val"]["incr_vs_unm"]["alpha_t"]
RES["C1_placebo_circular_shift_variance"] = {
    "B": B_PLACEBO, "val_sr_mean": float(pl_sr.mean()), "val_sr_p95": float(np.percentile(pl_sr, 95)),
    "val_sr_max": float(pl_sr.max()), "val_incr_t_mean": float(pl_t.mean()),
    "val_incr_t_p95": float(np.percentile(pl_t, 95)), "recent_sr_mean": float(pl_sr_recent.mean()),
    "actual_val_sr": act_sr, "actual_val_incr_t": act_t,
    "p_sr": float((1 + (pl_sr >= act_sr).sum()) / (1 + B_PLACEBO)),
    "p_incr_t": float((1 + (pl_t >= act_t).sum()) / (1 + B_PLACEBO)),
    "unmanaged_val_sr": rep1["val"]["sr_unmanaged"]}
log("C1 placebo:", {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in RES["C1_placebo_circular_shift_variance"].items()})

# ---------------------------------------------------------------- T2/T3: trading-day lag sweep + VIX costs
log("C1 lag sweep (trading days) with matched factor windows and VIX-scaled costs")
C1_LAG = {}
C1_SER = {}
for s in (0, 1, 2, 3):
    H, Fh = hold_fwd(IDXW, s)
    Wv = W1.reindex(IDXW)
    yf_u = (Wv * H).sum(axis=1, min_count=1).where(Wv.notna().any(axis=1) & H.notna().any(axis=1)).dropna()
    yr_u = realize(yf_u, IDXW)
    Fr = realize(Fh, IDXW)
    to_u = realize(turnover_f(Wv, H, renorm=True), IDXW)
    pred = exp_mean_pred(yf_u, IDXW, 1 if s == 0 else 2, 156)     # with s>0 the k-1 return is realised after k
    c_raw = pred / v1
    c, mf, mr = managed_from_c(c_raw, yf_u, yr_u)
    to_m = realize(turnover_f(Wv.mul(c, axis=0), H, renorm=False), IDXW)
    vm = realize(vix_mult(IDXW, s), IDXW)
    cm = mr.index.intersection(yr_u.index)
    ent = {"unmanaged": perf_block(yr_u.loc[cm], "w", Fr, to_u, vm),
           "managed": perf_block(mr.loc[cm], "w", Fr, to_m, vm)}
    for nm in ("val", "recent"):
        xa, xu = sl(mr.loc[cm], *PER[nm]), sl(yr_u.loc[cm], *PER[nm])
        ent["managed"][nm]["incr_vs_unm"] = alpha(xa, Fr, "w", bases={"unm": xu})
    C1_LAG[f"lag{s}d"] = ent
    C1_SER[s] = (mr.loc[cm], yr_u.loc[cm], to_m, to_u, vm)
    count(f"C1_lag{s}d_managed", "lag sweep")
    count(f"C1_lag{s}d_unmanaged", "lag sweep")
    e = ent["managed"]["val"]
    log(f"  lag {s}d: managed val SR {e['sharpe']:.3f} incr t {e['incr_vs_unm']['alpha_t']:.2f} BE {e['breakeven_bps']:.1f} "
        f"BE_vix {e.get('breakeven_bps_vixscaled', np.nan):.1f} net5vix {e.get('sr_net5_vix', np.nan):.2f} "
        f"net10vix {e.get('sr_net10_vix', np.nan):.2f} | unmanaged {ent['unmanaged']['val']['sharpe']:.3f} | "
        f"recent {ent['managed']['recent']['sharpe']:.2f} vs {ent['unmanaged']['recent']['sharpe']:.2f}")
# sanity: s=0 holding-window version must equal the panel version
_s0 = C1_SER[0][0]
_cm = _s0.index.intersection(m1r.index)
RES["C1_hold0_vs_panel_max_abs_diff"] = float(np.nanmax(np.abs(_s0.loc[_cm].values - m1r.loc[_cm].values)))
assert RES["C1_hold0_vs_panel_max_abs_diff"] < 1e-8, RES["C1_hold0_vs_panel_max_abs_diff"]
RES["C1_lag_sweep"] = C1_LAG

# ---------------------------------------------------------------- T4: subperiods, LOYO, NW lags, bootstrap
sub1 = {}
for nm, (a, b) in SUB.items():
    xa, xu = m1r.loc[cm1].loc[a:b], yr1.loc[cm1].loc[a:b]
    if len(xa) < 52:
        continue
    sub1[nm] = {"sr_managed": sr(xa, 52), "sr_unmanaged": sr(xu, 52),
                "incr_t": alpha(xa, FW, "w", bases={"unm": xu})["alpha_t"],
                "incr_alpha_ann": alpha(xa, FW, "w", bases={"unm": xu})["alpha_ann"]}
xa_v, xu_v = sl(m1r.loc[cm1], *PER["val"]), sl(yr1.loc[cm1], *PER["val"])
loyo = {}
for y in range(1990, 2027):
    keep = xa_v.index.year != y
    loyo[y] = alpha(xa_v[keep], FW, "w", bases={"unm": xu_v[keep]})["alpha_t"]
yrs = np.array(list(loyo.values()))
diff_yr = (xa_v - xu_v * (xa_v.std() / xu_v.std())).groupby(xa_v.index.year).sum()
RES["C1_stability"] = {
    "subperiods": sub1,
    "leave_one_year_out_val_incr_t": {"min": float(yrs.min()), "max": float(yrs.max()),
                                      "year_whose_removal_hurts_most": int(list(loyo)[int(yrs.argmin())])},
    "val_incr_t_nw_lags": {L: alpha(xa_v, FW, "w", bases={"unm": xu_v}, lags=L)["alpha_t"] for L in (4, 13, 26, 52)},
    "val_block_bootstrap_sr_diff": block_boot_sr_diff(xa_v.values, xu_v.values, 52),
    "recent_block_bootstrap_sr_diff": block_boot_sr_diff(sl(m1r.loc[cm1], *PER["recent"]).values,
                                                         sl(yr1.loc[cm1], *PER["recent"]).values, 52),
    "val_managed_minus_volmatched_unmanaged_by_year_top5": {int(k): float(v) for k, v in
                                                            diff_yr.sort_values(ascending=False).head(5).items()},
    "val_managed_minus_volmatched_unmanaged_by_year_bottom5": {int(k): float(v) for k, v in
                                                               diff_yr.sort_values().head(5).items()},
    "frac_val_years_managed_beats_volmatched_unmanaged": float((diff_yr > 0).mean())}
log("C1 subperiods:", {k: (round(v["sr_managed"], 2), round(v["sr_unmanaged"], 2), round(v["incr_t"], 2))
                       for k, v in sub1.items()})
log("C1 LOYO incr t range:", RES["C1_stability"]["leave_one_year_out_val_incr_t"],
    "| boot:", RES["C1_stability"]["val_block_bootstrap_sr_diff"])

# ---------------------------------------------------------------- T5: is it the known vol-managed momentum?
log("C1 known-effect tests (vol-managed UMD, BSC, MM, leverage cap)")
umd_d = FD["UMD"].reindex(DIDX).values.astype(float)
umd_w = FW["UMD"].reindex(IDXW)
vu = np.full(len(IDXW), np.nan)
for k, p in enumerate(pf):
    if p >= 62:
        seg = umd_d[p - 62:p + 1]
        if np.isfinite(seg).sum() > 50:
            vu[k] = np.nanvar(seg, ddof=1)
vu = pd.Series(vu, index=IDXW)
yf_umd = umd_w.shift(-1).dropna()                         # formation-indexed forward weekly UMD
c_umd = exp_mean_pred(yf_umd, IDXW, 1, 156) / vu
vmumd_r = realize((c_umd * yf_umd.reindex(IDXW)).dropna(), IDXW)
vmumd_r = vmumd_r * (umd_w.reindex(vmumd_r.index).std() / vmumd_r.std())
count("vol_managed_UMD_weekly", "known-effect benchmark")
# BSC-style (target vol, 1/sigma over 126d) and MM-style (1/sigma^2 over 21d, no mean) on the SAME industry book
v126, v21 = book_var(W1, 126), book_var(W1, 21)
_, _, m_bsc = managed_from_c(1.0 / np.sqrt(v126), yf1, yr1)
_, _, m_mm21 = managed_from_c(1.0 / v21, yf1, yr1)
cap = 2.0 * c1.expanding(min_periods=156).median().shift(1)
c_cap = np.minimum(c1, cap)
_, _, m_cap = managed_from_c(c_cap, yf1, yr1)
for nm_ in ("C1_BSC_1oversigma_126d", "C1_MM_1oversigma2_21d", "C1_levcap_2x_past_median"):
    count(nm_, "known-effect / constraint variant")
ke = {}
for nm in ("val", "recent"):
    cm = cm1.intersection(vmumd_r.index)
    xa, xu, xv = sl(m1r.loc[cm], *PER[nm]), sl(yr1.loc[cm], *PER[nm]), sl(vmumd_r.loc[cm], *PER[nm])
    xumd = sl(umd_w.reindex(cm), *PER[nm])
    ke[nm] = {"corr_C1_managed_vs_volmanaged_UMD": float(np.corrcoef(xa, xv)[0, 1]),
              "corr_C1_unmanaged_vs_UMD": float(np.corrcoef(xu, xumd)[0, 1]),
              "sr_volmanaged_UMD": sr(xv, 52), "sr_UMD": sr(xumd, 52),
              "volmanaged_UMD_alpha_vs_FF7": alpha(xv, FW, "w"),
              "C1_incr_vs_unm": alpha(xa, FW, "w", bases={"unm": xu}),
              "C1_incr_vs_unm_and_volmanaged_UMD": alpha(xa, FW, "w", bases={"unm": xu, "vmUMD": xv}),
              "BSC_1oversigma_126d_sr": sr(sl(m_bsc, *PER[nm]), 52),
              "BSC_incr_vs_unm": alpha(sl(m_bsc, *PER[nm]), FW, "w", bases={"unm": sl(yr1, *PER[nm])})["alpha_t"],
              "MM_1oversigma2_21d_sr": sr(sl(m_mm21, *PER[nm]), 52),
              "MM_incr_vs_unm": alpha(sl(m_mm21, *PER[nm]), FW, "w", bases={"unm": sl(yr1, *PER[nm])})["alpha_t"],
              "levcap_sr": sr(sl(m_cap, *PER[nm]), 52),
              "levcap_incr_vs_unm": alpha(sl(m_cap, *PER[nm]), FW, "w", bases={"unm": sl(yr1, *PER[nm])})["alpha_t"]}
ke["leverage_dispersion_c"] = {"p50": float(c1.dropna().median()),
                               "p95_over_p50": float(c1.dropna().quantile(.95) / c1.dropna().median()),
                               "max_over_p50": float(c1.dropna().max() / c1.dropna().median()),
                               "frac_capped": float((c1 > cap).mean())}
RES["C1_known_effect"] = ke
log("C1 known effect val:", {k: (round(v, 3) if isinstance(v, float) else (round(v.get('alpha_t', np.nan), 2)
                                                                           if isinstance(v, dict) else v))
                             for k, v in ke["val"].items()})

# ============================================================================ C2: monthly symmetric propagator
log("C2: monthly symmetric-part propagator (window 120, lam 100)")
S2 = diagrams.rolling_propagator_forecast(Rm, window=120, refit=1, lam=100.0, part="sym", min_obs=119)
W2 = core.cs_rank_weights(S2)
pr2 = core.portfolio_returns(W2, Rm)
count("C2_sym_monthly", "reproduction")
rep2 = {nm: core.perf(sl(pr2, *PER[nm]), "m", W=W2, R=Rm) for nm in ("full", "design", "val", "recent")}
RES["C2_reproduction"] = {nm: {k: d[k] for k in ("n", "sharpe", "t_nw", "mean_ann", "turnover_per_period",
                                                 "breakeven_bps")} | {"alpha_ann": d["ff"]["alpha_ann"],
                                                                      "alpha_t": d["ff"]["alpha_t"],
                                                                      "betas": d["ff"].get("betas")}
                          for nm, d in rep2.items()}
log("C2 val:", core.fmt(rep2["val"]), "| recent:", core.fmt(rep2["recent"]))

# ============================================================================ C3: 1-month industry momentum (E8)
log("C3: 1-month industry momentum (E8 definition)")
pm = form_pos(IDXM)
pm_prev = np.r_[-1, pm[:-1]]
CR = csum0(XD)                       # sum of simple daily returns (E8 uses sums, not log)
own = CR[pm + 1] - CR[pm_prev + 1]
nv = CCNT[pm + 1] - CCNT[pm_prev + 1]
n252 = CCNT[pm + 1] - CCNT[np.maximum(pm + 1 - 252, 0)]
own_ok = (nv >= 15) & (n252 >= 200) & (np.asarray(IDXM) >= np.datetime64("1963-07-01"))[:, None] & (pm_prev >= 0)[:, None]
S3 = pd.DataFrame(np.where(own_ok, own, np.nan), index=IDXM, columns=COLS)
W3 = core.cs_rank_weights(S3)
count("C3_mom1m_E8", "reproduction")

# ============================================================================ C4: BEA-IO both 1-hop
log("C4: BEA-IO 'both' 1-hop momentum")
N48 = [c for c in COLS if c != "Other"]
Rm48 = Rm[N48]
_z = np.load(core.CLEAN / "io_ff49_flows.npz", allow_pickle=True)
_inds = [str(c) for c in _z["industries"]]
_pix = [_inds.index(n) for n in N48]
A_BY = {}
for _y in range(1997, 2024):
    _F = _z[f"y{_y}"].astype(float)[np.ix_(_pix, _pix)].copy()
    np.fill_diagonal(_F, 0.0)
    _A = diagrams.row_normalize(_F + _F.T)
    np.fill_diagonal(_A, 0.0)
    A_BY[_y] = _A
YEARS_M = np.clip(np.asarray(IDXM.year) - 2, 1997, 2023)


def hop1(R: pd.DataFrame, perm=None) -> pd.DataFrame:
    X = R.values.astype(float)
    m = np.isfinite(X)
    X0 = np.where(m, X, 0.0)
    out = np.full(X.shape, np.nan)
    yrs = np.clip(np.asarray(R.index.year) - 2, 1997, 2023)
    for y in np.unique(yrs):
        rows = yrs == y
        A = A_BY[int(y)] if perm is None else A_BY[int(y)][np.ix_(perm, perm)]
        num = X0[rows] @ A.T
        den = m[rows].astype(float) @ np.abs(A).T
        out[rows] = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)
    out[~m] = np.nan
    return pd.DataFrame(out, index=R.index, columns=R.columns)


S4 = hop1(Rm48)
W4 = core.cs_rank_weights(S4)
pr4 = core.portfolio_returns(W4, Rm48)
count("C4_io_both_hop1", "reproduction")
rep4 = {nm: core.perf(sl(pr4, *PER[nm]), "m", W=W4, R=Rm48) for nm in ("full", "design", "val", "recent")}
rep4["1999-2026_no_IO_lookahead"] = core.perf(pr4.loc["1999-01-01":], "m", W=W4, R=Rm48)
RES["C4_reproduction"] = {nm: {k: d[k] for k in ("start", "end", "n", "sharpe", "t_nw", "mean_ann",
                                                 "turnover_per_period", "breakeven_bps")}
                          | {"alpha_ann": d["ff"]["alpha_ann"], "alpha_t": d["ff"]["alpha_t"],
                             "betas": d["ff"].get("betas")} for nm, d in rep4.items()}
log("C4 full:", core.fmt(rep4["full"]), "| val:", core.fmt(rep4["val"]), "| 1999+:",
    core.fmt(rep4["1999-2026_no_IO_lookahead"]))

# ============================================================================ T2/T3 for monthly claims
log("Monthly lag sweep (trading days) + VIX-scaled costs for C2, C3, C4")
MON = {"C2": (W2, COLS), "C3": (W3, COLS), "C4": (W4, N48)}
MLAG = {k: {} for k in MON}
MSER = {k: {} for k in MON}
HF = {s: hold_fwd(IDXM, s) for s in (0, 1, 2, 3, 5, 10)}
for key, (W, cols) in MON.items():
    for s, (H, Fh) in HF.items():
        Hc = H[cols]
        Wv = W.reindex(IDXM)
        yf = (Wv * Hc).sum(axis=1, min_count=1).where(Wv.notna().any(axis=1) & Hc.notna().any(axis=1)).dropna()
        yr = realize(yf, IDXM)
        Fr = realize(Fh, IDXM)
        to = realize(turnover_f(Wv, Hc, renorm=True), IDXM)
        vm = realize(vix_mult(IDXM, s), IDXM)
        MLAG[key][f"lag{s}d"] = perf_block(yr, "m", Fr, to, vm)
        MSER[key][s] = (yr, Fr, to, vm)
        count(f"{key}_lag{s}d", "lag sweep")
    e1 = MLAG[key]["lag1d"]["val"]
    log(f"  {key}: val SR by lag " + " ".join(f"{s}d:{MLAG[key][f'lag{s}d']['val']['sharpe']:.2f}" for s in HF)
        + f" | lag1d alpha t {e1['alpha_t']:.2f} BE {e1['breakeven_bps']:.1f} BE_vix {e1.get('breakeven_bps_vixscaled', np.nan):.1f}"
        f" net5vix {e1.get('sr_net5_vix', np.nan):.2f} net10vix {e1.get('sr_net10_vix', np.nan):.2f}"
        f" | recent lag1d SR {MLAG[key]['lag1d']['recent']['sharpe']:.2f}")
RES["monthly_lag_sweep"] = MLAG


def hold_first_days(labels, d: int) -> pd.DataFrame:
    """Formation-indexed returns over the FIRST d trading days after formation: (p_k, min(p_k+d, p_{k+1})]."""
    p = form_pos(labels)
    pn = np.r_[p[1:], -10 ** 9]
    a = p
    b = np.minimum(p + d, pn)
    ok = (b > a) & (b < len(DIDX)) & (p >= 0)
    kk = np.where(ok)[0]
    H = np.full((len(labels), XD.shape[1]), np.nan)
    lr = CLOG[b[kk] + 1] - CLOG[a[kk] + 1]
    n = CCNT[b[kk] + 1] - CCNT[a[kk] + 1]
    H[kk] = np.where(n > 0.5, np.expm1(lr), np.nan)
    return pd.DataFrame(H, index=pd.DatetimeIndex(labels), columns=COLS)


FIRST = {}
for key, (W, cols) in MON.items():
    full_mean = {nm: float(sl(MSER[key][0][0], *PER[nm]).mean()) for nm in ("val", "recent")}
    FIRST[key] = {}
    for d in (1, 3, 5):
        Hd = hold_first_days(IDXM, d)[cols]
        Wv = W.reindex(IDXM)
        yfd = (Wv * Hd).sum(axis=1, min_count=1).where(Wv.notna().any(axis=1) & Hd.notna().any(axis=1)).dropna()
        yrd = realize(yfd, IDXM)
        FIRST[key][f"first{d}d"] = {nm: {"share_of_full_period_mean": float(sl(yrd, *PER[nm]).mean() / full_mean[nm]),
                                          "t_nw": float(core.nw_tstat(sl(yrd, *PER[nm])))} for nm in ("val", "recent")}
RES["monthly_first_days_share"] = FIRST
log("share of monthly mean earned in first d days (val):",
    {k: {dd: round(v[dd]["val"]["share_of_full_period_mean"], 2) for dd in v} for k, v in FIRST.items()})
# C3 exact E8 reproduction = lag1d holding windows (E8 'skip1')
RES["C3_reproduction_E8_skip1"] = MLAG["C3"]["lag1d"]
RES["C3_skip0"] = MLAG["C3"]["lag0d"]

# subperiods (monthly claims; lag0 = round-1 convention for C2/C4, lag1 for C3)
MSUB = {}
for key, s in (("C2", 0), ("C3", 1), ("C4", 0), ("C2", 1), ("C4", 1)):
    yr, Fr, to, vm = MSER[key][s]
    MSUB[f"{key}_lag{s}d"] = {nm: {kk: v for kk, v in d.items() if kk in ("n", "sharpe", "t_nw", "alpha_ann",
                                                                         "alpha_t", "breakeven_bps")}
                              for nm, d in perf_block(yr, "m", Fr, to, None, periods=SUB).items()}
RES["monthly_subperiods"] = MSUB
log("monthly subperiod SRs:", {k: {p: round(v["sharpe"], 2) for p, v in d.items()} for k, d in MSUB.items()})

# ============================================================================ T7: benchmark dependence
BENCH = {"CAPM": ["MKT"], "FF3": ["MKT", "SMB", "HML"], "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
         "FF5+UMD": ["MKT", "SMB", "HML", "RMW", "CMA", "UMD"], "FF5+UMD+STR": FACT,
         "FF5+STR": ["MKT", "SMB", "HML", "RMW", "CMA", "STR"]}
BD = {}
for key, s in (("C2", 0), ("C3", 1), ("C4", 0)):
    yr, Fr, _, _ = MSER[key][s]
    BD[key] = {}
    for nm in ("val", "recent"):
        x = sl(yr, *PER[nm])
        BD[key][nm] = {"raw_sr": sr(x, 12), "mean_ann": float(x.mean() * 12)}
        for bn, cols in BENCH.items():
            fa = alpha(x, Fr, "m", cols=cols)
            BD[key][nm][bn] = {"alpha_ann": fa["alpha_ann"], "alpha_t": fa["alpha_t"], "betas": fa.get("betas")}
        # decomposition of (alpha - mean) for FF5+UMD+STR: -sum beta_j * mean(F_j)
        fa = alpha(x, Fr, "m", cols=FACT)
        fm_ = Fr.reindex(x.index)[FACT].mean() * 12
        BD[key][nm]["alpha_minus_mean_contrib_FF7"] = {c: round(float(-fa["betas"][c] * fm_[c]), 4) for c in FACT}
RES["benchmark_dependence"] = BD
log("benchmark dependence (val alpha t):", {k: {b: round(v["val"][b]["alpha_t"], 2) for b in BENCH}
                                            for k, v in BD.items()})

# ---------------------------------------------------------------- T7b: factor-CONSTRUCTION dependence
# French daily STR is a daily-rebalanced reversal factor; compounding it over monthly holding windows (E8's
# convention) gives a factor with a very different premium from the monthly-rebalanced STR in the monthly file
# (README fix log).  Re-evaluate the monthly claims against the French MONTHLY factors.
FDm = core.compound(FD[FACT], "ME")
FDm.index = pd.DatetimeIndex(FDm.index).as_unit(FM.index.unit)
fac_means = {}
for nm in ("val", "recent"):
    a_, b_ = PER[nm]
    fac_means[nm] = {c: {"monthly_file_pct_yr": float(FM[c].loc[a_:b_].mean() * 1200),
                         "compounded_daily_pct_yr": float(FDm[c].reindex(FM[c].loc[a_:b_].index).mean() * 1200),
                         "corr": float(FM[c].loc[a_:b_].corr(FDm[c].reindex(FM[c].loc[a_:b_].index)))}
                     for c in ("MKT", "UMD", "STR")}
FAIR = {"factor_means": fac_means}
for key, W, R in (("C2", W2, Rm), ("C3", W3, Rm), ("C4", W4, Rm48)):
    pr0 = core.portfolio_returns(W, R)                     # lag 0 on the French monthly return file
    yl1, Fl1, _, _ = MSER[key][1]                          # 1-trading-day lag windows (labelled by month end)
    FAIR[key] = {}
    for nm in ("val", "recent"):
        x0, x1 = sl(pr0, *PER[nm]), sl(yl1, *PER[nm])
        FAIR[key][nm] = {
            "lag0_sr": sr(x0, 12), "lag1d_sr": sr(x1, 12),
            "lag0_alpha_FF7_monthly_factors": alpha(x0, FM, "m"),
            "lag0_alpha_FF5UMD_monthly_factors": alpha(x0, FM, "m", cols=FACT[:-1]),
            "lag0_alpha_CAPM": alpha(x0, FM, "m", cols=["MKT"]),
            "lag1d_alpha_FF7_monthly_factors_approx": alpha(x1, FM, "m"),
            "lag1d_alpha_FF7_compounded_daily_factors": alpha(x1, Fl1, "m"),
            "lag1d_alpha_FF5UMD_monthly_factors_approx": alpha(x1, FM, "m", cols=FACT[:-1])}
RES["fair_benchmark_monthly"] = FAIR
log("STR premium 1990-2026: monthly file %.2f%%/yr vs compounded daily %.2f%%/yr (corr %.2f)" % (
    fac_means["val"]["STR"]["monthly_file_pct_yr"], fac_means["val"]["STR"]["compounded_daily_pct_yr"],
    fac_means["val"]["STR"]["corr"]))
for key in ("C2", "C3", "C4"):
    f_ = FAIR[key]["val"]
    log(f"  {key} val: lag0 FF7(monthly) a={f_['lag0_alpha_FF7_monthly_factors']['alpha_ann'] * 100:.2f}% "
        f"t={f_['lag0_alpha_FF7_monthly_factors']['alpha_t']:.2f} | lag1d FF7(monthly, approx) "
        f"a={f_['lag1d_alpha_FF7_monthly_factors_approx']['alpha_ann'] * 100:.2f}% "
        f"t={f_['lag1d_alpha_FF7_monthly_factors_approx']['alpha_t']:.2f} | lag1d FF7(compounded daily) "
        f"t={f_['lag1d_alpha_FF7_compounded_daily_factors']['alpha_t']:.2f} | lag1d FF5+UMD(monthly) "
        f"t={f_['lag1d_alpha_FF5UMD_monthly_factors_approx']['alpha_t']:.2f}")
# C1 (weekly; protocol uses daily factors compounded to weeks): incremental alpha without the STR control
RES["C1_incr_without_STR"] = {nm: alpha(sl(m1r.loc[cm1], *PER[nm]), FW, "w", cols=FACT[:-1],
                                        bases={"unm": sl(yr1.loc[cm1], *PER[nm])}) for nm in ("val", "recent")}
log("C1 incr t without STR:", {k: round(v["alpha_t"], 2) for k, v in RES["C1_incr_without_STR"].items()})

# ============================================================================ T8: C4 permutation tests
log(f"C4 permutation tests (B={B_PERM})")
own1_48 = core.portfolio_returns(core.cs_rank_weights(Rm48), Rm48)            # own 1-month momentum (48)
_L48 = np.log1p(Rm48.clip(lower=-0.99))
mom12_48 = np.expm1(_L48.rolling(11, min_periods=9).sum().shift(1)).where(Rm48.notna())
pr_mom12_48 = core.portfolio_returns(core.cs_rank_weights(mom12_48), Rm48)
count("C4_baseline_own1m_48", "baseline")
count("C4_baseline_own12_1_48", "baseline")
real4 = {"sr_full": sr(pr4, 12), "sr_val": sr(sl(pr4, *PER["val"]), 12), "sr_1999": sr(pr4.loc["1999":], 12)}
for nm in ("full", "design", "val", "recent"):
    real4[f"incr_t_{nm}"] = alpha(sl(pr4, *PER[nm]), FM, "m",
                                  bases={"own1": own1_48, "mom12": pr_mom12_48})["alpha_t"]
real4["incr_t_1999"] = alpha(pr4.loc["1999":], FM, "m", bases={"own1": own1_48, "mom12": pr_mom12_48})["alpha_t"]
real4["incr_full_detail"] = alpha(pr4, FM, "m", bases={"own1": own1_48, "mom12": pr_mom12_48})
real4["incr_val_detail"] = alpha(sl(pr4, *PER["val"]), FM, "m", bases={"own1": own1_48, "mom12": pr_mom12_48})
perm_stats = {k: [] for k in ("sr_full", "sr_val", "sr_1999", "incr_t_full", "incr_t_val")}
for b in range(B_PERM):
    perm = RNG.permutation(len(N48))
    Sp = hop1(Rm48, perm)
    prp = core.portfolio_returns(core.cs_rank_weights(Sp), Rm48)
    perm_stats["sr_full"].append(sr(prp, 12))
    perm_stats["sr_val"].append(sr(sl(prp, *PER["val"]), 12))
    perm_stats["sr_1999"].append(sr(prp.loc["1999":], 12))
    perm_stats["incr_t_full"].append(alpha(prp, FM, "m", bases={"own1": own1_48, "mom12": pr_mom12_48})["alpha_t"])
    perm_stats["incr_t_val"].append(alpha(sl(prp, *PER["val"]), FM, "m",
                                          bases={"own1": own1_48, "mom12": pr_mom12_48})["alpha_t"])
perm_out = {"B": B_PERM, "real": real4}
for k, arr in perm_stats.items():
    arr = np.array(arr)
    rk = real4[k]
    perm_out[k] = {"perm_mean": float(np.nanmean(arr)), "perm_p95": float(np.nanpercentile(arr, 95)),
                   "real": float(rk), "n_ge_real": int((arr >= rk).sum()),
                   "p_corrected": float((1 + (arr >= rk).sum()) / (1 + B_PERM)),
                   "p_uncorrected_as_in_E2": float((arr >= rk).mean())}
RES["C4_permutation"] = perm_out
log("C4 permutation:", {k: (v["real"], round(v["perm_p95"], 3), v["p_corrected"]) for k, v in perm_out.items()
                        if isinstance(v, dict) and "p_corrected" in v})

# ============================================================================ T6: overlaps (monthly, 1990-2026)
log("Overlaps among C1..C4")


def wk_to_month(x: pd.Series) -> pd.Series:
    g = (1 + x).groupby(x.index.to_period("M")).prod() - 1
    g.index = pd.DatetimeIndex(g.index.to_timestamp(how="end")).normalize().as_unit(FM.index.unit)
    return g


mon = pd.DataFrame({
    "C1_managed": wk_to_month(m1r.loc[cm1]),
    "C1_unmanaged": wk_to_month(yr1.loc[cm1]),
    "C2_sym": pr2,
    "C3_mom1m_lag1d": MSER["C3"][1][0],
    "C4_io_both": pr4,
    "mom1_49_monthlyfile": core.portfolio_returns(core.cs_rank_weights(Rm), Rm),
})
mon.index = pd.DatetimeIndex(mon.index).normalize().as_unit(FM.index.unit)
monv = mon.loc["1990-01-01":"2026-12-31"].dropna()
corr = monv.corr().round(3)
span = {}
for tgt, bases in (("C2_sym", ["mom1_49_monthlyfile"]), ("C2_sym", ["C3_mom1m_lag1d", "C4_io_both"]),
                   ("C4_io_both", ["mom1_49_monthlyfile"]), ("C4_io_both", ["C2_sym", "C3_mom1m_lag1d"]),
                   ("C3_mom1m_lag1d", ["C2_sym", "C4_io_both"]),
                   ("C1_managed", ["C1_unmanaged", "C2_sym", "C3_mom1m_lag1d", "C4_io_both"])):
    for nm in ("val", "recent"):
        a_, b_ = PER[nm]
        span[f"{tgt}|{'+'.join(bases)}|{nm}"] = alpha(mon[tgt].loc[a_:b_], FM, "m",
                                                       bases={b: mon[b].loc[a_:b_] for b in bases})
RES["overlap"] = {"corr_val_monthly": corr.to_dict(), "n_months": int(len(monv)),
                  "spanning": {k: {kk: v.get(kk) for kk in ("alpha_ann", "alpha_t", "base_t", "betas", "n")}
                               for k, v in span.items()}}
log("overlap corr (val):\n" + corr.to_string())
log("spanning:", {k: round(v["alpha_t"], 2) for k, v in span.items()})

# ============================================================================ T9: multiple testing
log("Multiple-testing haircuts")
MT = {}
claims_t = {
    "C1_val_alpha_t": (rep1["val"]["ff"]["alpha_t"], rep1["val"]["sr_managed"]),
    "C1_val_incremental_t": (rep1["val"]["incr_vs_unm"]["alpha_t"], rep1["val"]["sr_managed"]),
    "C1_val_lag1d_incremental_t": (C1_LAG["lag1d"]["managed"]["val"]["incr_vs_unm"]["alpha_t"],
                                   C1_LAG["lag1d"]["managed"]["val"]["sharpe"]),
    "C2_val_alpha_t": (rep2["val"]["ff"]["alpha_t"], rep2["val"]["sharpe"]),
    "C2_val_lag1d_alpha_t": (MLAG["C2"]["lag1d"]["val"]["alpha_t"], MLAG["C2"]["lag1d"]["val"]["sharpe"]),
    "C3_val_alpha_t": (MLAG["C3"]["lag1d"]["val"]["alpha_t"], MLAG["C3"]["lag1d"]["val"]["sharpe"]),
    "C3_val_alpha_t_fair_monthly_factors": (
        FAIR["C3"]["val"]["lag1d_alpha_FF7_monthly_factors_approx"]["alpha_t"], MLAG["C3"]["lag1d"]["val"]["sharpe"]),
    "C4_full_sr_t": (rep4["full"]["t_nw"], rep4["full"]["sharpe"]),
    "C4_val_alpha_t": (rep4["val"]["ff"]["alpha_t"], rep4["val"]["sharpe"]),
}
for k, (t, s) in claims_t.items():
    MT[k] = {"t": float(t), "sr": float(s), "haircuts": [haircut(t, s, m) for m in (5000, 1000, 500, 100)]}
RES["multiple_testing"] = {"round1_variants_total_approx": 5000, "tests": MT,
                           "note": "Bonferroni is conservative for correlated variants; m=500/100 bracket an "
                                   "'effective number' of independent tests. Haircut SR = SR * t_adj / t "
                                   "(Harvey-Liu 2015)."}
for k, v in MT.items():
    h = {hh["m"]: (round(hh["t_crit_5pct"], 2), round(hh["sr_haircut"], 2)) for hh in v["haircuts"]}
    log(f"  {k}: t={v['t']:.2f} SR={v['sr']:.2f} -> (t_crit, haircut SR) by m: {h}")

# ============================================================================ figures
log("figures")
try:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(pl_sr, bins=30, color="0.6")
    ax[0].axvline(act_sr, color="C3", lw=2, label=f"actual managed {act_sr:.2f}")
    ax[0].axvline(rep1["val"]["sr_unmanaged"], color="C0", lw=2, ls="--",
                  label=f"unmanaged {rep1['val']['sr_unmanaged']:.2f}")
    ax[0].set_title("C1 placebo: variance series circularly shifted\nvalidation (1990-2026) Sharpe")
    ax[0].legend(fontsize=8)
    ax[1].hist(pl_t, bins=30, color="0.6")
    ax[1].axvline(act_t, color="C3", lw=2, label=f"actual {act_t:.2f}")
    ax[1].set_title("incremental alpha t over unmanaged + FF7")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_V4_C1_placebo.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for per_i, per in enumerate(("val", "recent")):
        a = ax[per_i]
        lags_w = [0, 1, 2, 3]
        a.plot(lags_w, [C1_LAG[f"lag{s}d"]["managed"][per]["sharpe"] for s in lags_w], "o-", label="C1 managed (w)")
        a.plot(lags_w, [C1_LAG[f"lag{s}d"]["unmanaged"][per]["sharpe"] for s in lags_w], "o--",
               label="C1 unmanaged (w)")
        for key in ("C2", "C3", "C4"):
            ls_ = list(HF)
            a.plot(ls_, [MLAG[key][f"lag{s}d"][per]["sharpe"] for s in ls_], "s-", label=key + " (m)")
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("implementation lag (trading days)")
        a.set_ylabel("annualised Sharpe (gross)")
        a.set_title({"val": "1990-2026", "recent": "2015-2026"}[per])
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_V4_lag_sweep.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    mr1, ur1, tom1, tou1, vm1 = C1_SER[1]
    series = {"C1 managed (1d lag)": (mr1, tom1, vm1), "C1 unmanaged (1d lag)": (ur1, tou1, vm1)}
    for key in ("C2", "C3", "C4"):
        yr, _, to, vm = MSER[key][1]
        series[f"{key} (1d lag)"] = (yr, to, vm)
    for lab, (x, to, vm) in series.items():
        x = sl(x, *PER["val"])
        g = np.log1p(x).cumsum()
        net = np.log1p(x - 5e-4 * to.reindex(x.index).fillna(0) * vm.reindex(x.index).fillna(1.0)).cumsum()
        p_ = ax.plot(g.index, g.values / x.std(), lw=1.2, label=lab + " gross")
        ax.plot(net.index, net.values / x.std(), lw=0.9, ls="--", color=p_[0].get_color())
    ax.set_title("Cumulative log return / per-period vol, 1990-2026 (dashed: net of 5bp x VIX/20 one-way costs)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_V4_cum_net.png", dpi=120)
    plt.close(fig)
except Exception as exc:  # figures are non-essential
    log("figure error:", repr(exc))

# ============================================================================ save
RES["n_variants_tried"] = len(VARIANTS)
RES["variants"] = VARIANTS
RES["runtime_sec"] = round(time.time() - T0, 1)
p = core.save_json(RES, NAME)
log("saved", p, "| variants", len(VARIANTS))
