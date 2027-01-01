"""R3 -- CROWDING AS A LOOP CORRECTION (H07; Lou-Polk 'comomentum' analogue for diagram strategies).

Physics picture
---------------
A tree-level diagram strategy earns E[R_s] = sum_i w_i E[r_i(t+1)|past] (coupling g).  If many arbitrageurs
hold the same book, their common trades add an internal line connecting all legs: a *connected 4-point
function* <w_i w_j r_i r_j>_c among same-sign legs, i.e. abnormal co-movement of residual returns inside each
leg.  The loop renormalises the coupling, g_eff ~ g / (1 + Pi), Pi ~ crowding: high CoX should predict low
subsequent strategy returns (Lou & Polk 2022 for stock momentum).

Crowding measure (pre-registered, PRIMARY = 'cox')
--------------------------------------------------
At each formation date t take the strategy's formation weights w_t.  Over the trailing 52 W-FRI weeks with
week-end <= t, residualise every asset's weekly return on [1, MKT, SMB, HML, RMW, CMA] (FF3 before 1963-07,
when RMW/CMA do not exist), keep assets with 52 complete weeks, unit-normalise the residual vectors u_i.
    c_leg  = sum_{i != j in leg} |w_i||w_j| rho_ij / sum_{i != j in leg} |w_i||w_j|      (leg = w>0 or w<0)
    c_U    = mean pairwise residual correlation over the whole universe
           = EXACT expectation of c_leg for random same-size (same-weight) baskets (each pair equally likely)
    CoX_t  = mean(c_long, c_short) - c_U          (removes market-wide correlation swings)
z_t = (CoX_t - expanding mean) / expanding sd, past-only (min 60 months; 104 weeks for the weekly strategy).
Robustness measures (diagnostic, counted as variants): cox_raw (no random-basket subtraction), cox_q (EW top /
bottom signal quintile: the literal Lou-Polk extreme-portfolio analogue), cox_abn (same legs: trailing-52w
CoX minus prior-52w CoX -> removes the legs' persistent 'fundamental similarity'), cox_long, cox_short.

Strategies
----------
 mom49  : FF49 VW industry 12-1 momentum, monthly, core.cs_rank_weights.
 sym49  : monthly 49-industry symmetric propagator, diagrams.rolling_propagator_forecast(part='sym', window=120,
          refit=1, lam=100, min_obs=119) -- the E1 configuration (E1 validation SR 0.36 is reproduced below).
 tsfm   : JKP (153 factors) time-series factor momentum: w_i = 2 sign(R_i,t-11..t)/N  (sum|w| = 2); legs = factors
          held long vs short.  Factor-position turnover has no drift (a factor notional does not compound).
 stkrev : (optional, exploratory) Yahoo S&P1500 within-sub-industry residual weekly reversal: signal = -(own week
          return - ex-self EW sub-industry mean; sector if < 3 peers); ADV60 >= $1M; 1-trading-day skip.
          Beta-free version of E8's RES_w.  SURVIVORSHIP-BIASED panel.

Tests (all fixed ex ante; nothing tuned)
---------------------------------------
* Predictive regressions of the strategy's next h-month summed returns on z_t (h = 1, 3, 6, 12 months; weekly
  strategy h = 1, 4, 13, 26, 52 weeks), HAC (NW lags max(auto, 1.5h)); design <= 1999 (stkrev 2000-07),
  validation 2000-2026 (stkrev 2008-26), recent 2015-2026.  Also with a volatility control (past-only z of log
  realised strategy vol) and Lou-Polk event-time fixed-leg returns (year 1, years 2-3) for mom49 / tsfm.
* Managed exposure c_t = max(0, 1 - 0.5 z_t) (crowd), vs a real-time vol-managed book c^v_t = min(3,
  sigma_bar_t / sigma_hat_t) (sigma_hat = 126-trading-day realised vol of the strategy's daily returns,
  sigma_bar = its expanding mean: Barroso-Santa-Clara style, real time per Cederburg et al.), and crowd x vol.
  All versions evaluated on the common sample.  Spanning / incremental alphas: crowd ~ unmanaged + vol-managed
  + FF5+UMD+STR.
* PLACEBO: circular-shift the z series against the returns (1000 random shifts >= 36 months / 156 weeks):
  null distribution of the validation predictive t and of the validation Sharpe gain from crowd management.

Costs used for net Sharpe (one-way, per unit of turnover): industries 10 bp (ETF-twin upper end), JKP factor
positions 20 bp (a $1 factor position is $1 long + $1 short stock; ignores the factors' own internal
rebalancing which the unmanaged book bears too), S&P1500 stocks 20 bp.

Run: cd research/feynman_alpha && timeout 1800 python3 experiments/R3_crowding_loop.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys  # noqa: E402
import warnings  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402

T0 = time.time()
NAME = "R3_crowding_loop"
RNG = np.random.default_rng(20261230)
WIN_W = 52            # crowding window (weeks)
ZMIN = {"m": 60, "w": 104}
VOL_D = 126           # realised-vol window (trading days)
VOL_MINOBS = 100
VCAP = 3.0            # leverage cap of the vol-managed book (rarely binds)
KAPPA = 0.5           # c = max(0, 1 - KAPPA z)
HS = {"m": (1, 3, 6, 12), "w": (1, 4, 13, 26, 52)}
PPY = {"m": 12, "w": 52, "d": 252}
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
F5 = ["MKT", "SMB", "HML", "RMW", "CMA"]
COST_BP = {"mom49": 10.0, "sym49": 10.0, "tsfm": 20.0, "stkrev": 20.0}
PER_M = {"full": ("1900-01-01", "2026-12-31"), "design": ("1900-01-01", "1999-12-31"),
         "valid": ("2000-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
PER_S = {"full": ("2000-01-01", "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
         "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
MEASURES = ["cox", "cox_raw", "cox_q", "cox_abn", "cox_long", "cox_short"]
N_PLACEBO = 1000
NVAR = {"count": 0, "log": []}
EPIS_M = {"ex_dotcom_2000_2002": ("2000-01-01", "2002-12-31"), "ex_gfc_2008_2009": ("2008-01-01", "2009-12-31")}
EPIS_S = {"ex_gfc_2008_2009": ("2008-01-01", "2009-12-31"), "ex_covid_2020": ("2020-01-01", "2020-12-31")}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def addvar(desc, k=1):
    NVAR["count"] += k
    NVAR["log"].append(f"{k} x {desc}")


def rnd(x, k=4):
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), k)


# ============================================================================ crowding engine
def unit_residuals(Rwin, Fwin):
    """Residualise complete-data columns of Rwin (L x N) on [1, F] (FF5, FF3 if RMW/CMA missing); unit norm."""
    ok = np.isfinite(Rwin).all(0)
    idx = np.where(ok)[0]
    if len(idx) < 6:
        return None, idx
    F = Fwin if np.isfinite(Fwin).all() else Fwin[:, :3]
    if not np.isfinite(F).all():
        return None, idx
    X = np.column_stack([np.ones(len(F)), F])
    Y = Rwin[:, idx]
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    E = Y - X @ beta
    nrm = np.sqrt((E ** 2).sum(0))
    good = nrm > 1e-10
    return E[:, good] / nrm[good], idx[good]


def leg_corr(U, a):
    """|w|-weighted mean pairwise correlation among columns of U (weights a >= 0; zeros not in leg)."""
    m = a > 0
    if m.sum() < 2:
        return np.nan
    aa = a[m]
    v = U[:, m] @ aa
    s1, s2 = aa.sum(), (aa ** 2).sum()
    return float((v @ v - s2) / (s1 ** 2 - s2))


def crowding_panel(Rw, F5w, wdates, form_dates, W_list, K_list, win=WIN_W, offset=0, perm=False):
    """For each formation date: legs' weighted residual correlation, universe mean, quintile legs.

    Rw (Tw x N) weekly returns, F5w (Tw x 5) weekly factors, wdates weekly labels (week-end dates);
    W_list / K_list: (Tf x N) weight and sort-key arrays aligned with form_dates.
    offset: shift the window back by `offset` weeks (prior-year baseline for cox_abn).
    perm: random relabelling of assets (placebo legs)."""
    e_pos = np.searchsorted(wdates.values, form_dates.values, side="right") - 1 - offset
    nS = len(W_list)
    Tf = len(form_dates)
    out = {k: {c: np.full(Tf, np.nan) for c in ("cL", "cS", "cLq", "cSq", "nL", "nS")} for k in range(nS)}
    cU = np.full(Tf, np.nan)
    nU = np.full(Tf, np.nan)
    for t, e in enumerate(e_pos):
        if e - win + 1 < 0:
            continue
        if not any(np.isfinite(W[t]).any() for W in W_list):
            continue
        U, idx = unit_residuals(Rw[e - win + 1:e + 1], F5w[e - win + 1:e + 1])
        if U is None:
            continue
        n = U.shape[1]
        b = U.sum(1)
        cU[t] = (b @ b - n) / (n * (n - 1))
        nU[t] = n
        for k in range(nS):
            w = W_list[k][t, idx]
            okw = np.isfinite(w)
            if okw.sum() < 4:
                continue
            if perm:
                w = w.copy()
                pidx = RNG.permutation(np.where(okw)[0])
                w[np.where(okw)[0]] = w[pidx]
            aL = np.where(okw & (w > 0), np.abs(w), 0.0)
            aS = np.where(okw & (w < 0), np.abs(w), 0.0)
            o = out[k]
            o["cL"][t], o["cS"][t] = leg_corr(U, aL), leg_corr(U, aS)
            o["nL"][t], o["nS"][t] = (aL > 0).sum(), (aS > 0).sum()
            key = K_list[k][t, idx]
            okk = okw & np.isfinite(key)
            m = okk.sum()
            if m >= 10:
                q = max(2, int(round(0.2 * m)))
                order = np.argsort(np.where(okk, key, np.nan))[:m]   # NaNs sorted last
                top, bot = order[-q:], order[:q]
                a1 = np.zeros(len(idx)); a1[top] = 1.0
                a2 = np.zeros(len(idx)); a2[bot] = 1.0
                o["cLq"][t], o["cSq"][t] = leg_corr(U, a1), leg_corr(U, a2)
    return out, cU, nU


def build_measures(out0, outP, cU0, cUP, index):
    """Assemble the crowding measures for one strategy (out0: trailing window, outP: prior-year window)."""
    cL, cS = out0["cL"], out0["cS"]
    legavg = np.nanmean(np.vstack([cL, cS]), axis=0)
    legavgP = np.nanmean(np.vstack([outP["cL"], outP["cS"]]), axis=0)
    df = pd.DataFrame({
        "cox": legavg - cU0,
        "cox_raw": legavg,
        "cox_q": np.nanmean(np.vstack([out0["cLq"], out0["cSq"]]), axis=0) - cU0,
        "cox_abn": (legavg - cU0) - (legavgP - cUP),
        "cox_long": cL - cU0,
        "cox_short": cS - cU0,
        "cU": cU0, "nL": out0["nL"], "nS": out0["nS"]}, index=index)
    return df


# ============================================================================ helpers
def zexp(s, zmin):
    s = pd.Series(s, dtype=float)
    m = s.expanding(min_periods=zmin).mean()
    sd = s.expanding(min_periods=zmin).std()
    return (s - m) / sd


def fmap_from_index(idx):
    """formation date -> realisation date (next entry of the calendar)."""
    return pd.Series(idx[1:], index=idx[:-1])


def to_real(s, fmap):
    s = s.reindex(fmap.index)
    return pd.Series(s.values, index=pd.DatetimeIndex(fmap.values))


def to_form(pr, fmap):
    """realised-date-labelled series -> value at formation t = return realised at t+1."""
    return pd.Series(pr.reindex(pd.DatetimeIndex(fmap.values)).values, index=fmap.index)


def fwd_sum(x_form, h):
    """sum of the next h realised returns (x_form already holds r_{t+1} at t)."""
    cols = [x_form.shift(-k) for k in range(h)]
    M = pd.concat(cols, axis=1)
    return M.sum(axis=1).where(M.notna().all(axis=1))


def hac_ols(y, X, lags=None):
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(df) < 30:
        return None
    if lags is None:
        lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"].values, sm.add_constant(df[list(X.columns)].values)).fit(
        cov_type="HAC", cov_kwds={"maxlags": int(lags)})
    names = ["const"] + list(X.columns)
    return {"coef": {n: float(m.params[i]) for i, n in enumerate(names)},
            "t": {n: float(m.tvalues[i]) for i, n in enumerate(names)},
            "n": int(len(df)), "r2": float(m.rsquared), "lags": int(lags)}


def auto_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def falpha(pr, fac, ppy, extra=None):
    """HAC alpha of pr on factors (FF5+UMD+STR; FF3+UMD+STR where RMW/CMA missing) + optional extra series."""
    F = fac.reindex(pr.index)
    cols = [c for c in FCOLS if c in F.columns]
    if F[["RMW", "CMA"]].notna().mean().min() < 0.95:
        cols = [c for c in cols if c not in ("RMW", "CMA")]
    X = F[cols]
    if extra is not None:
        X = pd.concat([X, extra.reindex(pr.index)], axis=1)
    r = hac_ols(pr, X)
    if r is None:
        return {"alpha_ann": None, "alpha_t": None, "n": 0}
    return {"alpha_ann": rnd(r["coef"]["const"] * ppy, 5), "alpha_t": rnd(r["t"]["const"], 3),
            "betas": {k: rnd(v, 3) for k, v in r["coef"].items() if k != "const"}, "n": r["n"], "r2": rnd(r["r2"], 3)}


def summarize(pr, ppy, fac, TO_real=None, cost_bp=None):
    pr = pr.dropna()
    if len(pr) < 24:
        return {"n": int(len(pr))}
    sd = pr.std()
    d = {"start": str(pr.index.min().date()), "end": str(pr.index.max().date()), "n": int(len(pr)),
         "mean_ann": rnd(pr.mean() * ppy, 5), "vol_ann": rnd(sd * np.sqrt(ppy), 5),
         "sharpe": rnd(pr.mean() / sd * np.sqrt(ppy), 3) if sd > 0 else None, "t_nw": rnd(core.nw_tstat(pr), 3)}
    cum = (1 + pr).cumprod()
    d["max_dd"] = rnd((cum / cum.cummax() - 1).min(), 4)
    d["ff"] = falpha(pr, fac, ppy)
    if TO_real is not None:
        to = TO_real.reindex(pr.index)
        if to.notna().sum() > 0.5 * len(pr):
            tom = to.mean()
            d["turnover_per_period"] = rnd(tom, 4)
            d["breakeven_bps"] = rnd(pr.mean() / tom * 1e4, 2) if tom > 0 else None
            if cost_bp is not None:
                net = pr - cost_bp * 1e-4 * to.fillna(tom)
                d["net_sharpe"] = rnd(net.mean() / net.std() * np.sqrt(ppy), 3)
                d["net_cost_bp"] = cost_bp
    return d


def turnover_custom(Wm, Rnext, drift=True):
    """TO_t = sum_i |W_t - drifted W_{t-1}|; drifted weights keep the book's own gross (Wm may have gross != 2).
    Rnext: asset returns realised over the holding period after each formation date (formation-aligned)."""
    Wf = Wm.fillna(0.0)
    prev = Wf.shift(1).fillna(0.0)
    if drift:
        Rp = Rnext.reindex(index=Wf.index, columns=Wf.columns).shift(1).fillna(0.0)
        port = (prev * Rp).sum(axis=1)
        prev = (prev * (1 + Rp)).div(1 + port, axis=0)
    TO = (Wf - prev).abs().sum(axis=1)
    has = Wm.notna().any(axis=1)
    TO[~has] = np.nan
    if has.any():
        TO.loc[has.idxmax()] = np.nan          # initial build-up excluded
    return TO


def daily_from_monthly(W, Rd):
    """Daily returns of the book formed at each month-end, held (constant weights) through the next month."""
    Wp = W.copy()
    Wp.index = Wp.index.to_period("M") + 1
    Wd = Wp.reindex(Rd.index.to_period("M"))
    Wd.index = Rd.index
    Wd = Wd.reindex(columns=Rd.columns)
    pr = (Wd * Rd).sum(axis=1, min_count=1)
    valid = Wd.notna().any(axis=1) & Rd.notna().any(axis=1)
    return pr.where(valid).dropna()


def vol_at(prd, dates):
    """Annualised trailing VOL_D-day realised vol of the daily series, read at the last trading day <= date."""
    sd = prd.rolling(VOL_D, min_periods=VOL_MINOBS).std() * np.sqrt(252)
    u = sd.reindex(sd.index.union(dates)).ffill()
    return u.reindex(dates)


def fwd_realized_vol(prd, fmap, nper):
    """Annualised realised vol of the daily strategy returns over (t, end of the nper-th next holding period]."""
    idx = prd.index
    x = prd.values.astype(float)
    c1, c2 = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x ** 2)]
    ends = fmap.shift(-(nper - 1))
    ok = ends.notna()
    form = fmap.index[ok.values]
    a = idx.searchsorted(form, side="right")
    b = idx.searchsorted(pd.DatetimeIndex(ends[ok].values), side="right")
    n = (b - a).astype(float)
    s1, s2 = c1[b] - c1[a], c2[b] - c2[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 ** 2 / n) / (n - 1)
    v = np.where(n >= 4, np.sqrt(np.clip(var, 0, None) * 252), np.nan)
    return pd.Series(v, index=form)


def zroll(s, win, zmin):
    s = pd.Series(s, dtype=float)
    m = s.rolling(win, min_periods=zmin).mean()
    sd = s.rolling(win, min_periods=zmin).std()
    return (s - m) / sd


# ============================================================================ evaluation of one strategy
def evaluate(tag, W, pr, Rnext, fmap, cox, sig, freq, fac, periods, drift, cost_bp, extra_note="", prd=None,
             episodes=None):
    """Predictive regressions, managed books, spanning regressions and the circular-shift placebo."""
    ppy = PPY[freq]
    zmin = ZMIN[freq]
    hs = HS[freq]
    res = {"tag": tag, "note": extra_note}
    Z = pd.DataFrame({m: zexp(cox[m], zmin) for m in MEASURES})
    zvol = zexp(np.log(sig), zmin)
    sbar = sig.expanding(min_periods=zmin).mean()
    cv = (sbar / sig).clip(upper=VCAP)
    cc = (1 - KAPPA * Z["cox"]).clip(lower=0)
    res["exposure_stats"] = {
        "crowd_mean": rnd(cc.mean(), 3), "crowd_sd": rnd(cc.std(), 3), "crowd_frac_zero": rnd((cc == 0).mean(), 3),
        "vol_mean": rnd(cv.mean(), 3), "vol_sd": rnd(cv.std(), 3), "vol_frac_cap": rnd((cv >= VCAP - 1e-9).mean(), 3),
        "corr_z_cox_vs_z_logvol": rnd(Z["cox"].corr(zvol), 3), "corr_crowd_vs_vol_exposure": rnd(cc.corr(cv), 3),
        "corr_cox_vs_cU": rnd(cox["cox"].corr(cox["cU"]), 3),
        "mean_cox_raw": rnd(cox["cox_raw"].mean(), 4), "mean_cU": rnd(cox["cU"].mean(), 4),
        "mean_cox": rnd(cox["cox"].mean(), 4), "sd_cox": rnd(cox["cox"].std(), 4),
        "ac1_cox": rnd(cox["cox"].autocorr(1), 3),
        "mean_leg_sizes": [rnd(cox["nL"].mean(), 1), rnd(cox["nS"].mean(), 1)]}
    # crowding by sub-period (descriptive)
    cx = cox["cox"].dropna()
    res["cox_by_period"] = {k: rnd(cx.loc[a:b].mean(), 4) for k, (a, b) in periods.items()}

    # ---------------- predictive regressions (formation-indexed: y at t = sum of the next h realised returns)
    x_form = to_form(pr, fmap)
    real_first = pd.Series(pd.DatetimeIndex(fmap.values), index=fmap.index)
    pred = {}
    for m in MEASURES:
        pred[m] = {}
        for h in (hs if m == "cox" else (hs[0], hs[-1])):
            y = fwd_sum(x_form, h)
            pred[m][f"h{h}"] = {}
            for pn, (a, b) in periods.items():
                sel = (real_first >= a) & (real_first <= b)
                yy = y[sel]
                n_ = int(yy.notna().sum())
                r = hac_ols(yy * ppy / h, Z[[m]].reindex(yy.index), lags=max(auto_lags(max(n_, 1)), int(np.ceil(1.5 * h))))
                if r is not None:
                    pred[m][f"h{h}"][pn] = {"slope_ann": rnd(r["coef"][m], 5), "t": rnd(r["t"][m], 3), "n": r["n"],
                                            "r2": rnd(r["r2"], 4)}
            addvar(f"{tag} predictive regression {m} h={h} (3 periods reported)")
    # raw (un-standardised) primary measure, h=1, in-sample standardised by its full-sample sd (scale only)
    y1 = fwd_sum(x_form, 1)
    craw = cox["cox"] / cox["cox"].std()
    pred["cox_insample_scaled"] = {}
    for pn, (a, b) in periods.items():
        sel = (real_first >= a) & (real_first <= b)
        r = hac_ols(y1[sel] * ppy, craw.rename("cox").to_frame().reindex(y1[sel].index))
        if r is not None:
            pred["cox_insample_scaled"][pn] = {"slope_ann": rnd(r["coef"]["cox"], 5), "t": rnd(r["t"]["cox"], 3), "n": r["n"]}
    addvar(f"{tag} raw-CoX h=1 regression")
    # volatility control: y on [z_cox, z_logvol]
    pred["with_vol_control"] = {}
    for h in (hs[0], hs[-1]):
        y = fwd_sum(x_form, h)
        pred["with_vol_control"][f"h{h}"] = {}
        for pn, (a, b) in periods.items():
            sel = (real_first >= a) & (real_first <= b)
            X = pd.concat([Z["cox"].rename("z_cox"), zvol.rename("z_logvol")], axis=1).reindex(y[sel].index)
            n_ = int(y[sel].notna().sum())
            r = hac_ols(y[sel] * ppy / h, X, lags=max(auto_lags(max(n_, 1)), int(np.ceil(1.5 * h))))
            if r is not None:
                pred["with_vol_control"][f"h{h}"][pn] = {k: {"slope_ann": rnd(r["coef"][k], 5), "t": rnd(r["t"][k], 3)}
                                                         for k in ("z_cox", "z_logvol")}
                pred["with_vol_control"][f"h{h}"][pn]["n"] = r["n"]
        addvar(f"{tag} vol-controlled regression h={h}")
    res["predictive"] = pred

    # ---------------- managed books on the common sample
    c_real = to_real(cc, fmap)
    cv_real = to_real(cv, fmap)
    common = pr.index[c_real.reindex(pr.index).notna().values & cv_real.reindex(pr.index).notna().values]
    prc = pr.reindex(common)
    books = {"unmanaged": prc,
             "crowd": prc * c_real.reindex(common),
             "vol": prc * cv_real.reindex(common),
             "crowd_x_vol": prc * c_real.reindex(common) * cv_real.reindex(common)}
    expo = {"unmanaged": pd.Series(1.0, index=cc.index), "crowd": cc, "vol": cv, "crowd_x_vol": cc * cv}
    for m in MEASURES[1:]:
        cm = (1 - KAPPA * Z[m]).clip(lower=0)
        books[f"crowd_{m}"] = prc * to_real(cm, fmap).reindex(common)
        expo[f"crowd_{m}"] = cm
    TOs = {}
    for k, e in expo.items():
        Wm = W.mul(e.reindex(W.index), axis=0)
        TOs[k] = to_real(turnover_custom(Wm, Rnext, drift=drift), fmap)
    perf = {}
    for k, s in books.items():
        perf[k] = {pn: summarize(s.loc[a:b], ppy, fac, TOs[k], cost_bp) for pn, (a, b) in periods.items()}
    addvar(f"{tag} managed books", len(books) - 1)
    res["books"] = perf

    # ---------------- spanning / incremental alphas
    span = {}
    for pn, (a, b) in periods.items():
        if pn == "full":
            continue
        B = {k: v.loc[a:b] for k, v in books.items()}
        span[pn] = {
            "crowd|unmanaged": falpha(B["crowd"], fac, ppy, extra=B["unmanaged"].rename("base_unmanaged")),
            "crowd|unmanaged+vol": falpha(B["crowd"], fac, ppy, extra=pd.concat(
                [B["unmanaged"].rename("base_unmanaged"), B["vol"].rename("base_vol")], axis=1)),
            "crowd_x_vol|vol": falpha(B["crowd_x_vol"], fac, ppy, extra=B["vol"].rename("base_vol")),
            "crowd_x_vol|unmanaged+vol": falpha(B["crowd_x_vol"], fac, ppy, extra=pd.concat(
                [B["unmanaged"].rename("base_unmanaged"), B["vol"].rename("base_vol")], axis=1)),
            "vol|unmanaged": falpha(B["vol"], fac, ppy, extra=B["unmanaged"].rename("base_unmanaged"))}
        # no-factor spanning (pure timing value)
        X1 = B["unmanaged"].rename("u").to_frame()
        r = hac_ols(B["crowd"], X1)
        span[pn]["crowd|unmanaged_nofactors"] = {"alpha_ann": rnd(r["coef"]["const"] * ppy, 5),
                                                 "alpha_t": rnd(r["t"]["const"], 3)} if r else None
        X2 = pd.concat([B["unmanaged"].rename("u"), B["vol"].rename("v")], axis=1)
        r = hac_ols(B["crowd"], X2)
        span[pn]["crowd|unmanaged+vol_nofactors"] = {"alpha_ann": rnd(r["coef"]["const"] * ppy, 5),
                                                     "alpha_t": rnd(r["t"]["const"], 3)} if r else None
    res["spanning"] = span

    # ---------------- Placebo: circular shifts of z(cox) against returns
    zc = Z["cox"]
    ok = zc.notna() & x_form.notna()
    zz, xx, rf = zc[ok].values, x_form[ok].values, real_first[ok]
    va, vb = periods["valid"]
    vsel = ((rf >= va) & (rf <= vb)).values
    Tn = len(zz)
    minshift = 36 if freq == "m" else 156

    L_nw = auto_lags(int(vsel.sum()))

    def stats_for(zarr):
        c = np.clip(1 - KAPPA * zarr, 0, None)
        y, x, cs = xx[vsel], zarr[vsel], c[vsel]
        xc = x - x.mean()
        sxx = xc @ xc
        b = (xc @ (y - y.mean())) / sxx
        e = (y - y.mean()) - b * xc
        u = xc * e                                          # Newey-West (Bartlett) robust se of the slope
        S = u @ u
        for lag in range(1, L_nw + 1):
            S += 2 * (1 - lag / (L_nw + 1)) * (u[lag:] @ u[:-lag])
        se = np.sqrt(S) / sxx
        man = cs * y
        g = man.mean() / man.std() - y.mean() / y.std()
        return b / se, g * np.sqrt(ppy)

    t_act, g_act = stats_for(zz)
    shifts = RNG.integers(minshift, Tn - minshift, size=N_PLACEBO)
    tp, gp = np.empty(N_PLACEBO), np.empty(N_PLACEBO)
    for i, s in enumerate(shifts):
        tp[i], gp[i] = stats_for(np.roll(zz, s))
    res["placebo_circular_shift"] = {
        "n_shifts": N_PLACEBO, "min_shift_periods": minshift,
        "valid_slope_t_nw_actual": rnd(t_act, 3), "valid_sharpe_gain_actual": rnd(g_act, 3),
        "p_slope_le_actual (one-sided, H: negative slope)": rnd((tp <= t_act).mean(), 4),
        "p_gain_ge_actual (one-sided)": rnd((gp >= g_act).mean(), 4),
        "placebo_t_mean_sd": [rnd(tp.mean(), 3), rnd(tp.std(), 3)],
        "placebo_gain_mean_sd": [rnd(gp.mean(), 3), rnd(gp.std(), 3)]}
    addvar(f"{tag} circular-shift placebo (1 spec)")

    # ---------------- stability: Sharpe of unmanaged / crowd / vol by decade (descriptive)
    def sr(x):
        x = x.dropna()
        return rnd(x.mean() / x.std() * np.sqrt(ppy), 3) if len(x) > 2 * ppy else None
    dec = {}
    for y0 in range(1930, 2030, 10):
        a, b = f"{y0}-01-01", f"{y0 + 9}-12-31"
        if len(books["unmanaged"].loc[a:b]) > 2 * ppy:
            dec[f"{y0}s"] = {k: sr(books[k].loc[a:b]) for k in ("unmanaged", "crowd", "vol", "crowd_x_vol")}
            dec[f"{y0}s"]["mean_z"] = rnd(Z["cox"].loc[a:b].mean(), 2)
    res["sharpe_by_decade"] = dec
    # ---------------- validation excluding single episodes (dot-com bust, GFC / 2009 momentum crash)
    va, vb = periods["valid"]
    exe = {}
    for en, (ea, eb) in (episodes or {}).items():
        exe[en] = {}
        for k in ("unmanaged", "crowd", "vol", "crowd_x_vol"):
            s = books[k].loc[va:vb]
            s = s[(s.index < ea) | (s.index > eb)]
            exe[en][k] = sr(s)
        s_c = books["crowd"].loc[va:vb]
        s_c = s_c[(s_c.index < ea) | (s_c.index > eb)]
        s_u = books["unmanaged"].reindex(s_c.index)
        s_v = books["vol"].reindex(s_c.index)
        exe[en]["crowd|unmanaged+vol_alpha_t"] = falpha(s_c, fac, ppy, extra=pd.concat(
            [s_u.rename("base_unmanaged"), s_v.rename("base_vol")], axis=1)).get("alpha_t")
    res["valid_ex_episodes"] = exe
    addvar(f"{tag} ex-episode validation checks", max(len(exe), 0))
    # ---------------- robustness: rolling-window z (adapts to the secular rise of CoX)
    rw = 120 if freq == "m" else 520
    zr = zroll(cox["cox"], rw, zmin)
    cr = (1 - KAPPA * zr).clip(lower=0)
    bk = prc * to_real(cr, fmap).reindex(common)
    res["rolling_z_book"] = {"window": rw, **{pn: {"sharpe": sr(bk.loc[a:b]), "sharpe_unmanaged": sr(prc.loc[a:b])}
                                             for pn, (a, b) in periods.items()}}
    addvar(f"{tag} rolling-z crowd book")
    # ---------------- does crowding predict RISK (next-period realised vol) beyond current vol?
    if prd is not None:
        nper = 1 if freq == "m" else 4
        fv = np.log(fwd_realized_vol(prd, fmap, nper))
        risk = {}
        for pn, (a, b) in periods.items():
            sel = (real_first >= a) & (real_first <= b)
            y = fv.reindex(real_first.index)[sel]
            X = pd.concat([Z["cox"].rename("z_cox"), zvol.rename("z_logvol")], axis=1).reindex(y.index)
            r = hac_ols(y, X, lags=max(auto_lags(max(int(y.notna().sum()), 1)), nper + 2))
            r0 = hac_ols(y, X[["z_cox"]])
            if r is not None and r0 is not None:
                risk[pn] = {"z_cox_alone": {"b": rnd(r0["coef"]["z_cox"], 4), "t": rnd(r0["t"]["z_cox"], 2)},
                            "z_cox_given_vol": {"b": rnd(r["coef"]["z_cox"], 4), "t": rnd(r["t"]["z_cox"], 2)},
                            "z_logvol": {"b": rnd(r["coef"]["z_logvol"], 4), "t": rnd(r["t"]["z_logvol"], 2)},
                            "n": r["n"], "r2": rnd(r["r2"], 3)}
        res["risk_prediction_log_fwd_vol"] = {"horizon_periods": nper, **risk}
        addvar(f"{tag} risk (fwd realised vol) regression")
    res["_placebo_arrays"] = (tp, gp, t_act, g_act)
    res["_series"] = {"z": Z["cox"], "books": books, "cc": cc, "cv": cv}
    return res


# ============================================================================ Lou-Polk event-time test
def event_time(W, Rm, k1, k2):
    """Fixed-leg return of the book formed at t over months t+k1..t+k2 (sum of monthly returns)."""
    Rv = Rm.reindex(index=W.index, columns=W.columns)
    C = Rv.fillna(0.0).cumsum()
    D = C.shift(-k2) - C.shift(-(k1 - 1)) if k1 > 1 else C.shift(-k2) - C
    Y = (W * D).sum(axis=1, min_count=1)
    Y[C.shift(-k2).isna().all(axis=1)] = np.nan
    return Y


def lou_polk(tag, W, Rm, z, periods):
    out = {}
    for (k1, k2) in ((1, 12), (13, 36)):
        Y = event_time(W, Rm, k1, k2)
        out[f"m{k1}_{k2}"] = {}
        for pn, (a, b) in periods.items():
            yy = Y.loc[a:b]
            r = hac_ols(yy * 12 / (k2 - k1 + 1), z.rename("z").to_frame().reindex(yy.index),
                        lags=max(auto_lags(max(int(yy.notna().sum()), 1)), int(1.5 * (k2 - k1 + 1))))
            if r is not None:
                out[f"m{k1}_{k2}"][pn] = {"slope_ann": rnd(r["coef"]["z"], 5), "t": rnd(r["t"]["z"], 3), "n": r["n"],
                                          "mean_ann": rnd(yy.mean() * 12 / (k2 - k1 + 1), 5)}
        addvar(f"{tag} Lou-Polk event-time months {k1}-{k2}")
    return out


# ============================================================================ industry + JKP strategies
def monthly_part():
    log("loading industry / factor data")
    R49m = core.industries(49, "vw", "m")
    R49d = core.industries(49, "vw", "d")
    R49w = core.industries(49, "vw", "w")
    Fw = core.factors("w")
    Fm = core.factors("m")

    # --- strategy weights (formation date = month end)
    S_mom = np.log1p(R49m).shift(1).rolling(11, min_periods=11).sum()           # months t-11..t-1
    W_mom = core.cs_rank_weights(S_mom)
    log("sym propagator forecast")
    F_sym = diagrams.rolling_propagator_forecast(R49m, window=120, refit=1, lam=100, part="sym", min_obs=119)
    W_sym = core.cs_rank_weights(F_sym)
    pr_mom = core.portfolio_returns(W_mom, R49m)
    pr_sym = core.portfolio_returns(W_sym, R49m)
    chk = core.perf(pr_sym.loc["1990":"2026"], "m", W=W_sym, R=R49m)
    log(f"check sym (E1 val SR 0.358): {core.fmt(chk)}")
    chk_mom = core.perf(pr_mom.loc["1990":"2026"], "m", W=W_mom, R=R49m)
    log(f"mom49 1990-2026: {core.fmt(chk_mom)}")

    # --- crowding (both industry strategies share the residual vectors)
    fd = R49m.index
    Rw = R49w.values.astype(float)
    F5w = Fw.reindex(R49w.index)[F5].values
    Wl = [W_mom.reindex(index=fd, columns=R49w.columns).values, W_sym.reindex(index=fd, columns=R49w.columns).values]
    Kl = [S_mom.reindex(index=fd, columns=R49w.columns).values, F_sym.reindex(index=fd, columns=R49w.columns).values]
    log("crowding engine: industries (trailing + prior-year windows)")
    o0, cU0, nU0 = crowding_panel(Rw, F5w, R49w.index, fd, Wl, Kl, offset=0)
    oP, cUP, _ = crowding_panel(Rw, F5w, R49w.index, fd, Wl, Kl, offset=WIN_W)
    cox_mom = build_measures(o0[0], oP[0], cU0, cUP, fd)
    cox_sym = build_measures(o0[1], oP[1], cU0, cUP, fd)

    # --- daily strategy returns -> trailing vol
    prd_mom = daily_from_monthly(W_mom, R49d)
    prd_sym = daily_from_monthly(W_sym, R49d)
    sig_mom = vol_at(prd_mom, fd)
    sig_sym = vol_at(prd_sym, fd)
    fmap = fmap_from_index(fd)
    Rnext = R49m.shift(-1)
    fac_m = Fm[FCOLS]

    out = {}
    out["mom49"] = evaluate("mom49", W_mom, pr_mom, Rnext, fmap, cox_mom, sig_mom, "m", fac_m, PER_M, True,
                            COST_BP["mom49"], "FF49 VW 12-1 industry momentum, rank weights", prd=prd_mom,
                            episodes=EPIS_M)
    out["mom49"]["lou_polk_event_time"] = lou_polk("mom49", W_mom, R49m, out["mom49"]["_series"]["z"], PER_M)
    out["sym49"] = evaluate("sym49", W_sym, pr_sym, Rnext, fmap, cox_sym, sig_sym, "m", fac_m, PER_M, True,
                            COST_BP["sym49"], "monthly 49-industry symmetric ridge propagator (E1 config)",
                            prd=prd_sym, episodes=EPIS_M)
    out["mom49"]["baseline_core_perf_1990_2026"] = {k: v for k, v in chk_mom.items() if k != "ff"}
    out["sym49"]["baseline_core_perf_1990_2026"] = {k: v for k, v in chk.items() if k != "ff"}
    out["sym49"]["baseline_core_perf_1990_2026"]["alpha_t"] = chk["ff"]["alpha_t"]

    # --- JKP time-series factor momentum
    log("JKP factor momentum")
    J = core.load("jkp_m").astype(float)
    Jd = core.load("jkp_d").astype(float)
    Jw = core.compound(Jd, "W-FRI")
    S_ts = np.log1p(J).rolling(12, min_periods=12).sum()                        # months t-11..t
    sgn = np.sign(S_ts)
    nfac = sgn.notna().sum(axis=1)
    W_ts = sgn.mul(2.0 / nfac.replace(0, np.nan), axis=0)
    W_ts[nfac < 20] = np.nan
    W_ts = W_ts.loc["1927-01-01":]
    pr_ts = core.portfolio_returns(W_ts, J.reindex(W_ts.index))
    fdJ = W_ts.index
    F5wJ = Fw.reindex(Jw.index)[F5].values
    log("crowding engine: JKP factors")
    oJ0, cUJ0, _ = crowding_panel(Jw.values, F5wJ, Jw.index, fdJ, [W_ts.reindex(columns=Jw.columns).values],
                                  [S_ts.reindex(index=fdJ, columns=Jw.columns).values], offset=0)
    oJP, cUJP, _ = crowding_panel(Jw.values, F5wJ, Jw.index, fdJ, [W_ts.reindex(columns=Jw.columns).values],
                                  [S_ts.reindex(index=fdJ, columns=Jw.columns).values], offset=WIN_W)
    cox_ts = build_measures(oJ0[0], oJP[0], cUJ0, cUJP, fdJ)
    prd_ts = daily_from_monthly(W_ts, Jd)
    sig_ts = vol_at(prd_ts, fdJ)
    fmapJ = fmap_from_index(fdJ)
    RnextJ = J.reindex(fdJ).shift(-1)
    out["tsfm"] = evaluate("tsfm", W_ts, pr_ts, RnextJ, fmapJ, cox_ts, sig_ts, "m", fac_m, PER_M, False,
                           COST_BP["tsfm"], "JKP 153-factor time-series factor momentum (12m sign), sum|w|=2",
                           prd=prd_ts, episodes=EPIS_M)
    out["tsfm"]["lou_polk_event_time"] = lou_polk("tsfm", W_ts, J.reindex(fdJ), out["tsfm"]["_series"]["z"], PER_M)
    chk_ts = core.perf(pr_ts.loc["2000":"2025"], "m")
    log(f"tsfm 2000-2025 unmanaged: {core.fmt(chk_ts)}")
    # --- random-leg placebo for mom49 (noise floor of a CoX built on random same-size baskets)
    log("random-leg placebo (mom49, 20 draws)")
    sr_rand = []
    for _ in range(20):
        oR, cUR, _ = crowding_panel(Rw, F5w, R49w.index, fd, [Wl[0]], [Kl[0]], offset=0, perm=True)
        legavg = np.nanmean(np.vstack([oR[0]["cL"], oR[0]["cS"]]), axis=0)
        zr = zexp(pd.Series(legavg - cUR, index=fd), ZMIN["m"])
        cr = (1 - KAPPA * zr).clip(lower=0)
        b = pr_mom * to_real(cr, fmap).reindex(pr_mom.index)
        b = b.loc["2000":"2026"].dropna()
        sr_rand.append(b.mean() / b.std() * np.sqrt(12))
    out["mom49"]["placebo_random_legs_valid_sharpe"] = {"draws": [rnd(x, 3) for x in sr_rand],
                                                        "mean": rnd(np.mean(sr_rand), 3), "sd": rnd(np.std(sr_rand), 3)}
    addvar("mom49 random-leg placebo (20 draws, 1 spec)")
    return out


# ============================================================================ stock-level weekly reversal
def period_end_pos(dates, rule):
    s = pd.Series(np.arange(len(dates)), index=dates)
    return s.resample(rule).last().dropna().astype(int).values


def stock_part():
    log("stocks: loading Yahoo S&P1500 panel")
    R = core.load("stk_ret_d")
    dates, tick = R.index, R.columns.astype(str)
    Rv = R.values.astype(np.float32)
    del R
    T, N = Rv.shape
    uni = pd.read_csv(core.CLEAN / "stk_universe.csv", index_col=0)
    uni.index = uni.index.astype(str)
    uni = uni.reindex(tick)

    def codes(col):
        c = pd.factorize(uni[col])[0]
        miss = c < 0
        c[miss] = c.max() + 1 + np.arange(miss.sum())
        return c
    sub, sec = codes("subindustry"), codes("sector")
    dv = core.load("stk_dollarvol_d")
    dv.columns = dv.columns.astype(str)
    dv = dv.reindex(index=dates, columns=tick).values.astype(np.float32)

    def csum0(X):
        C = np.zeros((X.shape[0] + 1,) + X.shape[1:], dtype=np.float64)
        np.cumsum(np.nan_to_num(X, nan=0.0), axis=0, dtype=np.float64, out=C[1:])
        return C
    pw = period_end_pos(dates, "W-FRI")
    K = len(pw)
    Clog = csum0(np.log1p(Rv))
    Ccnt = csum0(np.isfinite(Rv).astype(np.float32))
    # formation-week own returns over (pw[k-1], pw[k]] (complete weeks only)
    a = np.r_[pw[0] - 1, pw[:-1]]
    b = pw
    lr = Clog[b + 1] - Clog[a + 1]
    nv = Ccnt[b + 1] - Ccnt[a + 1]
    need = (b - a)[:, None]
    Rwk = np.where(nv >= need - 0.5, np.expm1(lr), np.nan)
    Rwk[0] = np.nan
    # holding returns, skip = 1 trading day: (pw[k]+1, pw[k+1]+1]
    ha = pw + 1
    hb = np.r_[pw[1:] + 1, T + 10]
    Rh = np.full((K, N), np.nan)
    okk = hb <= T - 1
    lrh = Clog[hb[okk] + 1] - Clog[ha[okk] + 1]
    nh = Ccnt[hb[okk] + 1] - Ccnt[ha[okk] + 1]
    Rh[okk] = np.where(nh > 0.5, np.expm1(lrh), np.nan)
    del Clog, Ccnt
    # liquidity: ADV60 >= $1M (past-only)
    Cdv, Cdn = csum0(dv), csum0(np.isfinite(dv).astype(np.float32))
    del dv
    lo = np.maximum(pw - 60, -1)
    adv = (Cdv[pw + 1] - Cdv[lo + 1]) / np.maximum(Cdn[pw + 1] - Cdn[lo + 1], 1)
    del Cdv, Cdn
    liquid = adv >= 1e6
    # peer means (ex-self) within sub-industry, sector fallback
    valid = np.isfinite(Rwk) & liquid
    X0 = np.where(valid, Rwk, 0.0)
    V = valid.astype(float)

    def ex_self(codes_):
        G = np.zeros((N, codes_.max() + 1))
        G[np.arange(N), codes_] = 1.0
        Sg, Cg = X0 @ G, V @ G
        s, c = Sg[:, codes_] - X0, Cg[:, codes_] - V
        return np.where(c >= 3, s / np.maximum(c, 1), np.nan)
    peer = ex_self(sub)
    peer_sec = ex_self(sec)
    peer = np.where(np.isfinite(peer), peer, peer_sec)
    S = np.where(valid & np.isfinite(peer), -(Rwk - peer), np.nan)
    wdates = dates[pw]
    Sdf = pd.DataFrame(S, index=wdates, columns=tick)
    W = core.cs_rank_weights(Sdf, min_assets=50)
    W = W.loc["1996-01-01":]
    W = W.reindex(wdates)
    Wv = W.values
    # weekly strategy returns, realised-date labelled (end of the holding window)
    pr_v = np.nansum(Wv * Rh, axis=1)
    okr = np.isfinite(Wv).any(1) & np.isfinite(Rh).any(1)
    real_dates = pd.DatetimeIndex([dates[min(x, T - 1)] for x in hb])
    pr = pd.Series(np.where(okr, pr_v, np.nan), index=real_dates).dropna()
    fmap = pd.Series(real_dates[okk], index=wdates[okk])
    # daily strategy returns for the vol estimate
    kd = np.searchsorted(pw + 2, np.arange(T), side="right") - 1
    prd = np.full(T, np.nan)
    has = kd >= 0
    Wd = np.where(np.isfinite(Wv[np.clip(kd, 0, None)]), Wv[np.clip(kd, 0, None)], 0.0).astype(np.float32)
    prd[has] = np.nansum(Wd[has] * np.nan_to_num(Rv[has]), axis=1)
    anyw = np.isfinite(Wv).any(1)[np.clip(kd, 0, None)] & has
    prd = pd.Series(np.where(anyw, prd, np.nan), index=dates).dropna()
    del Wd
    sig = vol_at(prd, wdates)
    sig.index = wdates
    # factors: weekly (formation weeks) for residualisation; holding windows for alpha
    Fd = core.factors("d").reindex(dates)
    Fv = Fd[FCOLS].values
    CF = csum0(np.log1p(Fv))
    CFn = csum0(np.isfinite(Fv).astype(float))
    F5w = np.expm1(CF[b + 1] - CF[a + 1])[:, :5]
    F5w[(CFn[b + 1] - CFn[a + 1])[:, 0] < (b - a) - 0.5] = np.nan
    Fh = np.full((K, len(FCOLS)), np.nan)
    Fh[okk] = np.expm1(CF[hb[okk] + 1] - CF[ha[okk] + 1])
    fac_w = pd.DataFrame(Fh[okk], index=real_dates[okk], columns=FCOLS)
    # crowding engine (weekly formation dates; legs = this week's book)
    log("stocks: crowding engine")
    W_l = [Wv]
    K_l = [S]
    o0, cU0, _ = crowding_panel(Rwk, F5w, wdates, wdates, W_l, K_l, offset=0)
    oP, cUP, _ = crowding_panel(Rwk, F5w, wdates, wdates, W_l, K_l, offset=WIN_W)
    cox = build_measures(o0[0], oP[0], cU0, cUP, wdates)
    Rnext = pd.DataFrame(Rh, index=wdates, columns=tick)
    log("stocks: evaluate")
    res = evaluate("stkrev", W, pr, Rnext, fmap, cox, sig, "w", fac_w, PER_S, True, COST_BP["stkrev"],
                   "Yahoo S&P1500 within-sub-industry residual weekly reversal, skip 1 day (survivorship-biased)",
                   prd=prd, episodes=EPIS_S)
    unm = summarize(pr.loc["2008":"2026"], 52, fac_w)
    log(f"stkrev unmanaged 2008-2026 SR {unm.get('sharpe')} alpha t {unm.get('ff', {}).get('alpha_t')}")
    return res


# ============================================================================ figures
def figures(R):
    tags = [t for t in ("mom49", "sym49", "tsfm", "stkrev") if t in R]
    fig, axes = plt.subplots(len(tags), 1, figsize=(11, 2.6 * len(tags)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tags):
        z = R[t]["_series"]["z"].dropna()
        ax.plot(z.index, z.values, lw=0.7, color="#1f4e79")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(pd.Timestamp("2000-01-01" if t != "stkrev" else "2008-01-01"), color="#c55a11", ls="--", lw=0.8)
        ax.set_ylabel("z(CoX)")
        ax.set_title(f"{t}: past-only standardised crowding (excess within-leg residual correlation)", fontsize=9)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R3_cox_timeseries.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.6))
    axes = np.atleast_1d(axes)
    cols = {"unmanaged": "#888888", "crowd": "#1f4e79", "vol": "#c55a11", "crowd_x_vol": "#2e8b57"}
    for ax, t in zip(axes, tags):
        a = "2000-01-01" if t != "stkrev" else "2008-01-01"
        for k, c in cols.items():
            s = R[t]["_series"]["books"][k].loc[a:].dropna()
            s = s / s.std() * 0.10 / np.sqrt(12 if t != "stkrev" else 52)   # 10% vol for comparability
            ax.plot(s.index, np.log1p(s).cumsum(), color=c, lw=1, label=k)
        ax.set_title(f"{t} validation (scaled to 10% vol)", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R3_managed_cum.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(tags), figsize=(4.2 * len(tags), 6))
    axes = np.atleast_2d(axes)
    for j, t in enumerate(tags):
        tp, gp, ta, ga = R[t]["_placebo_arrays"]
        axes[0, j].hist(tp, bins=40, color="#bbbbbb")
        axes[0, j].axvline(ta, color="#c00000")
        axes[0, j].set_title(f"{t}: valid slope t (circular-shift null)", fontsize=8)
        axes[1, j].hist(gp, bins=40, color="#bbbbbb")
        axes[1, j].axvline(ga, color="#c00000")
        axes[1, j].set_title(f"{t}: valid Sharpe gain crowd-managed", fontsize=8)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R3_placebo.png", dpi=120)
    plt.close(fig)


# ============================================================================ main
def cross_diagnostics(R):
    """Correlation of the crowding z's across strategies and with VIX (descriptive)."""
    zs = {}
    for t in ("mom49", "sym49", "tsfm", "stkrev"):
        if t in R and "_series" in R[t]:
            z = R[t]["_series"]["z"].dropna()
            if t == "stkrev":
                z = z.resample("ME").last()
            else:
                z.index = z.index + pd.offsets.MonthEnd(0)
            zs[t] = z
    Z = pd.DataFrame(zs)
    out = {"corr_z_all_overlap": {a: {b: rnd(Z[a].corr(Z[b]), 3) for b in Z.columns} for a in Z.columns},
           "corr_z_2000_on": {a: {b: rnd(Z.loc["2000":, a].corr(Z.loc["2000":, b]), 3) for b in Z.columns}
                              for a in Z.columns}}
    try:
        v = core.vix().resample("ME").last()
        out["corr_z_with_vix_level_1990_on"] = {t: rnd(Z.loc["1990":, t].corr(v.reindex(Z.loc["1990":].index)), 3)
                                                for t in Z.columns}
    except Exception as ex:  # VIX is optional
        out["vix_error"] = repr(ex)
    return out


def headline_lines(R):
    lines = []
    for t, r in R.items():
        if not isinstance(r, dict) or "books" not in r:
            continue
        b = r["books"]
        p = r["predictive"]["cox"]
        s = r["spanning"].get("valid", {})
        inc = s.get("crowd|unmanaged+vol", {}).get("alpha_t")
        line = (f"{t}: valid SR unmanaged {b['unmanaged']['valid'].get('sharpe')} | crowd {b['crowd']['valid'].get('sharpe')}"
                f" | vol {b['vol']['valid'].get('sharpe')} | crowdxvol {b['crowd_x_vol']['valid'].get('sharpe')}; "
                f"recent SR u/c/v {b['unmanaged']['recent'].get('sharpe')}/{b['crowd']['recent'].get('sharpe')}/"
                f"{b['vol']['recent'].get('sharpe')}; slope t h1 design {p['h1'].get('design', {}).get('t')} valid "
                f"{p['h1'].get('valid', {}).get('t')}; h{HS['w' if t == 'stkrev' else 'm'][-1]} valid "
                f"{p['h' + str(HS['w' if t == 'stkrev' else 'm'][-1])].get('valid', {}).get('t')}; "
                f"incr alpha t (crowd|unm+vol, valid) {inc}; placebo p(slope) "
                f"{r['placebo_circular_shift']['p_slope_le_actual (one-sided, H: negative slope)']} p(gain) "
                f"{r['placebo_circular_shift']['p_gain_ge_actual (one-sided)']}")
        lines.append(line)
    return lines


def main():
    R = monthly_part()
    if "--no-stocks" not in sys.argv:
        try:
            R["stkrev"] = stock_part()
        except Exception as ex:  # optional part: never lose the core results
            log(f"stock part failed: {ex!r}")
            R["stkrev_error"] = repr(ex)
    figures(R)
    R["cross_diagnostics"] = cross_diagnostics(R)
    lines = headline_lines(R)
    for ln in lines:
        log(ln)
    clean = {}
    for k, v in R.items():
        if isinstance(v, dict):
            clean[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        else:
            clean[k] = v
    out = {"experiment": NAME,
           "description": __doc__,
           "fixed_choices": {"window_weeks": WIN_W, "z_min_periods": ZMIN, "kappa": KAPPA, "vol_days": VOL_D,
                             "vol_cap": VCAP, "horizons": HS, "costs_bp_one_way": COST_BP,
                             "periods_monthly": PER_M, "periods_stocks": PER_S, "factor_model_resid": "FF5 (FF3 pre-1963-07)",
                             "alpha_model": "FF5+UMD+STR (FF3+UMD+STR pre-1963)"},
           "results": clean, "headline_lines": lines,
           "n_variants_tried": NVAR["count"], "variant_log": NVAR["log"],
           "runtime_s": round(time.time() - T0, 1)}
    p = core.save_json(out, NAME)
    log(f"saved {p}; n_variants_tried={NVAR['count']}")


if __name__ == "__main__":
    main()
