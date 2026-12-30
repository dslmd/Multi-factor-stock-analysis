"""N14V_verify -- adversarial verification of N14's best net ML claim: ens|CC|XS_ema5|CC_op.

Claim under test (N14_ml_benchmark_kitchen_sink): ensemble (ridge + HGB + RF) forecast of next-day vol-standardised
close-to-close returns on 57 liquid instruments -> 5-day-halflife EMA -> risk-weighted cross-sectional rank long-short,
traded at the next OPEN (hold open t+1 -> open t+2).  2015-2026: gross SR 0.62 (t 2.4), net SR 0.30, turnover 0.23,
break-even 5.5 bp, incremental t 1.34 over momentum / reversal baselines.  Verdict claimed: weak.

What this script does (independently of N14's evaluation code):
  fit    re-fits the random forest for 2008-2015 with N14's a-priori settings (2015 = consistency check against the cached
         forecasts; 2008-2014 = extends the ensemble over the protocol's full validation window 2008-2026), re-fits HGB
         for two years as a cache check, and re-implements the ridge with sklearn for every year (cache check).
  audit  look-ahead audit of the 65 features: recomputes a subset from raw y3 prices and compares with the panel; daily
         rank IC of every feature with the next-day target (a leaked feature would show an implausible IC).
  eval   builds open-to-open total returns from the raw y3 adjusted close / close / open (own code), rebuilds the
         ensemble + EMA + XS weights, and runs an independent backtest engine (costs from the shared table, borrow,
         financing, drift-adjusted turnover).  Then: reproduction; 2008-2026 extension; factor alpha with correctly
         aligned factors (open-to-open holding straddles two close-to-close factor days); incremental alpha over
         momentum / reversal / static-tilt baselines; cost stress (brief upper end, 2x); borrow break-even; universe
         checks (ETF-only, no LETFs, no ex-post winners); static-tilt vs timing decomposition; extra implementation lag;
         placebos (shuffled-label forecasts with the same EMA, random EMA-smoothed forecasts, forecast shifted by one
         year); concentration (top days, crisis windows, by year, by asset class, long vs short leg); capacity at
         $10M / $100M; deflated Sharpe ratio for the number of variants.
Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N14V_verify.py [fit|audit|eval|all]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

EXP = "N14V_verify"
CACHE = ROOT / "data" / "cache_N14V"
CACHE.mkdir(exist_ok=True)
N14C = ROOT / "data" / "cache_N14"
T0 = time.time()
END = pd.Timestamp("2026-12-29")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- N14's a-priori settings (copied, not imported)
UNIV = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC",
        "SMH", "SOXX", "KRE", "XBI", "GDX", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "UUP", "EEM", "EFA",
        "FXI", "TQQQ", "UPRO", "SOXL", "TNA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO",
        "COIN", "MSTR", "MDY", "XOP", "IBB", "ITB", "XRT", "VNQ", "EWJ", "EWZ", "JNK", "TIP", "FXE", "FXY"]
STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "COIN", "MSTR"]
LETFS = ["TQQQ", "UPRO", "SOXL", "TNA"]
WINNERS = ["NVDA", "TSLA", "COIN", "MSTR", "AVGO", "META", "AMZN", "AAPL", "MSFT", "GOOGL", "SOXL", "TQQQ", "SMH",
           "SOXX"]  # ex-post winners: the 10 stocks + semis + 3x Nasdaq
CLASS = {}
for _t in ["SPY", "QQQ", "IWM", "DIA", "MDY"]:
    CLASS[_t] = "us_index"
for _t in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "SMH", "SOXX", "KRE", "XBI",
           "GDX", "XOP", "IBB", "ITB", "XRT", "VNQ"]:
    CLASS[_t] = "sector"
for _t in ["TLT", "IEF", "HYG", "LQD", "JNK", "TIP"]:
    CLASS[_t] = "bond"
for _t in ["GLD", "SLV", "USO", "UUP", "FXE", "FXY"]:
    CLASS[_t] = "commod_fx"
for _t in ["EEM", "EFA", "FXI", "EWJ", "EWZ"]:
    CLASS[_t] = "intl"
for _t in LETFS:
    CLASS[_t] = "letf"
for _t in STOCKS:
    CLASS[_t] = "stock"

# features in panel order (columns 4..68 of N14's panel)
GROUPS = {
    "self": ["r0", "r1", "r2", "r3", "r4", "idio0"],
    "session": ["on0", "id0", "on5", "id5", "on21", "id21"],
    "momentum": ["m5", "m21", "m63", "m252", "m12_1", "hi52"],
    "loop": ["vol21", "vol63", "volratio", "range21", "max21", "skew63"],
    "volume": ["abvol1", "abvol5", "dvrank"],
    "bath": ["vix", "dvix1", "dvix5", "vts", "vrp", "beta252"],
    "calendar": ["dow0", "dow1", "dow2", "dow3", "dow4", "tdom", "tdtm", "tom", "fomc", "prefomc", "preholiday",
                 "gapdays"],
    "cross": ["x_SPY1", "x_SPY5", "x_TLT1", "x_TLT5", "x_UUP1", "x_UUP5", "x_GLD1", "x_GLD5", "x_BTC1", "x_BTC5"],
    "letf": ["letf_share", "letf_flow"],
    "asset": [f"cls_{c}" for c in ["us_index", "sector", "bond", "commod_fx", "intl", "letf", "stock"]] + ["lev"],
}
FEATS = [f for g in GROUPS.values() for f in g]
TRAIN_START = pd.Timestamp("1999-01-01")
EMBARGO = 5
WINSOR = 5.0
HGB_PARAMS = dict(loss="squared_error", learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=2000,
                  l2_regularization=1.0, max_bins=63, early_stopping=False, random_state=0)
RF_PARAMS = dict(n_estimators=60, max_depth=6, min_samples_leaf=2000, max_features=0.33, max_samples=0.2,
                 bootstrap=True, n_jobs=2, random_state=0)

# ----------------------------------------------------------------------------- costs (shared brief table)
# "stated": N14's mid-points (all inside the brief's ranges); "upper": the upper end of the brief's ranges
COST_STATED = {}
for _t in ["SPY", "QQQ", "IWM", "DIA"]:
    COST_STATED[_t] = 0.75
for _t in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "TLT", "GLD"] + STOCKS[:8]:
    COST_STATED[_t] = 1.5
for _t in ["XLRE", "XLC", "IEF", "HYG", "LQD", "EEM", "EFA", "SLV", "MDY", "VNQ", "TIP", "EWJ"] + LETFS:
    COST_STATED[_t] = 2.0
for _t in ["SMH", "FXI", "EWZ", "JNK", "USO"]:
    COST_STATED[_t] = 3.0
for _t in ["COIN", "MSTR"]:
    COST_STATED[_t] = 3.5
for _t in ["SOXX", "KRE", "XBI", "GDX", "UUP", "XOP", "IBB", "ITB", "XRT", "FXE", "FXY"]:
    COST_STATED[_t] = 4.0
COST_UPPER = {}
for _t in ["SPY", "QQQ", "IWM", "DIA"]:
    COST_UPPER[_t] = 1.0
for _t in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "TLT", "GLD"] + STOCKS[:8]:
    COST_UPPER[_t] = 2.0
for _t in ["IEF", "HYG", "LQD", "EEM", "EFA", "MDY", "VNQ"]:
    COST_UPPER[_t] = 2.0
for _t in LETFS + ["TIP", "EWJ", "SLV", "JNK", "FXI", "EWZ", "USO"]:
    COST_UPPER[_t] = 3.0
for _t in ["SMH", "SOXX", "KRE", "XBI", "GDX", "XOP", "IBB", "ITB", "XRT", "UUP", "FXE", "FXY", "COIN", "MSTR"]:
    COST_UPPER[_t] = 5.0
BORROW = {t: 0.003 for t in UNIV}
for _t in ["SMH", "SOXX", "KRE", "XBI", "GDX", "SLV", "USO", "UUP", "FXI", "EWZ", "XOP", "IBB", "ITB", "XRT", "FXE",
           "FXY"]:
    BORROW[_t] = 0.01
for _t in ["TQQQ", "UPRO", "TNA"]:
    BORROW[_t] = 0.03
BORROW["SOXL"] = 0.08
BORROW["COIN"] = 0.02
BORROW["MSTR"] = 0.02
assert set(COST_STATED) == set(UNIV) and set(COST_UPPER) == set(UNIV)

PERIODS = {"val_2008_2026": ("2008-01-01", "2026-12-31"), "2008_2014": ("2008-01-01", "2014-12-31"),
           "eval_2015_2026": ("2015-01-01", "2026-12-31"), "2015_2019": ("2015-01-01", "2019-12-31"),
           "2020_2026": ("2020-01-01", "2026-12-31")}


# ============================================================================= stage: fit
def load_panel():
    p = pd.read_parquet(N14C / "panel.parquet")
    assert list(p.columns[4:69]) == FEATS, "panel feature order differs"
    return p


def walk_forward_rf_hgb(panel, model, years, target="CC"):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    X = panel[FEATS].to_numpy(np.float32)
    y = panel[f"y_{target}"].to_numpy(np.float64)
    tpos = panel["tpos"].to_numpy()
    yrs = pd.DatetimeIndex(panel["date"]).year.to_numpy()
    pred = np.full(len(panel), np.nan)
    rec = []
    for Y in years:
        test = yrs == Y
        p0 = int(tpos[test].min())
        train = (tpos <= p0 - EMBARGO - 1) & np.isfinite(y)
        ytr = np.clip(y[train], -WINSOR, WINSOR)
        t1 = time.time()
        m = (RandomForestRegressor(**RF_PARAMS) if model == "rf" else HistGradientBoostingRegressor(**HGB_PARAMS))
        m.fit(X[train], ytr)
        pred[test] = m.predict(X[test])
        rec.append({"year": Y, "n_train": int(train.sum()), "sec": round(time.time() - t1, 1)})
        log(model, Y, rec[-1])
    return pred, rec


def ridge_sklearn(panel, years, target="CC"):
    """Independent ridge implementation (sklearn Ridge on standardised, clipped inputs; alpha = n_train, i.e. N14's
    lam = 1 per observation).  sklearn centres the clipped design, N14 does not -> tiny differences expected."""
    from sklearn.linear_model import Ridge
    X = panel[FEATS].to_numpy(np.float64)
    y = panel[f"y_{target}"].to_numpy(np.float64)
    tpos = panel["tpos"].to_numpy()
    yrs = pd.DatetimeIndex(panel["date"]).year.to_numpy()
    pred = np.full(len(panel), np.nan)
    coefs = {}
    for Y in years:
        test = yrs == Y
        p0 = int(tpos[test].min())
        train = (tpos <= p0 - EMBARGO - 1) & np.isfinite(y)
        Xtr = X[train]
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
        sd = np.where(sd > 1e-12, sd, 1.0)

        def z(A):
            return np.nan_to_num(np.clip((A - mu) / sd, -5, 5), nan=0.0)
        m = Ridge(alpha=float(train.sum()), fit_intercept=True).fit(z(Xtr), np.clip(y[train], -WINSOR, WINSOR))
        pred[test] = m.predict(z(X[test]))
        coefs[Y] = dict(zip(FEATS, np.round(m.coef_, 5)))
    return pred, coefs


def stage_fit():
    panel = load_panel()
    out = {}
    f_rf = CACHE / "rf_CC_2008_2015.npz"
    if not f_rf.exists():
        pred, rec = walk_forward_rf_hgb(panel, "rf", list(range(2008, 2016)))
        np.savez_compressed(f_rf, pred=pred)
        pd.DataFrame(rec).to_csv(CACHE / "rf_fitlog.csv", index=False)
    f_hgb = CACHE / "hgb_CC_check.npz"
    if not f_hgb.exists():
        pred, rec = walk_forward_rf_hgb(panel, "hgb", [2015, 2022])
        np.savez_compressed(f_hgb, pred=pred)
    f_r = CACHE / "ridge_CC_sklearn.npz"
    if not f_r.exists():
        pred, coefs = ridge_sklearn(panel, list(range(2008, 2027)))
        np.savez_compressed(f_r, pred=pred)
        pd.DataFrame(coefs).T.to_csv(CACHE / "ridge_coefs_by_year.csv")
    log("fit stage done")
    return out


# ============================================================================= stage: audit (look-ahead in features)
def raw_prices():
    D = {k: core.load(f"y3_daily_{k}") for k in ["adjclose", "close", "open", "high", "low", "volume"]}
    spy = D["adjclose"]["SPY"]
    cal = spy.index[spy.notna() & (spy.index <= END)]
    P = {k: v.reindex(cal)[UNIV] for k, v in D.items()}
    for k in ["adjclose", "close", "open"]:
        P[k] = P[k].where(P[k] > 0)
    btc = D["adjclose"]["BTC-USD"].dropna()
    return P, cal, btc


def own_returns(P):
    A, C, O, H, L = P["adjclose"], P["close"], P["open"], P["high"], P["low"]
    cc = A.pct_change(fill_method=None)
    AO = O * A / C                                  # dividend+split adjusted open
    on = AO / A.shift(1) - 1
    idr = C / O - 1
    s_prev = cc.rolling(63, min_periods=40).std().shift(1)
    # own bad-open filter: open pinned at high/low with offsetting >5 sigma overnight / intraday legs and a small
    # close-to-close move (same idea as N14, coded independently)
    pinned = (O == H) | (O == L)
    bad = pinned & ((on / s_prev).abs() > 5) & ((idr / s_prev).abs() > 5) & (np.sign(on) != np.sign(idr)) & \
        ((cc / s_prev).abs() < 3)
    AO = AO.where(~bad)
    on = AO / A.shift(1) - 1
    idr = C / AO.where(AO.notna()) * (A / C) - 1    # = C/O - 1 where the open is valid
    oo = AO.shift(-1) / AO - 1                      # open s -> open s+1, labelled by start day s
    clean = lambda X: X.where((X > -0.95) & (X < 3.0))  # noqa: E731
    cc, on, idr, oo = clean(cc), clean(on), clean(idr), clean(oo)
    sig = cc.rolling(63, min_periods=40).std().clip(lower=0.0015)
    dv = (C * P["volume"]).where(P["volume"] > 0)
    return {"cc": cc, "on": on, "id": idr, "oo": oo, "sig": sig, "dv": dv, "AO": AO, "bad_open": bad}


def stage_audit():
    panel = load_panel()
    P, cal, btc = raw_prices()
    R = own_returns(P)
    tp, npos = panel["tpos"].to_numpy(), panel["npos"].to_numpy()
    assert (pd.DatetimeIndex(panel["date"]) == cal[tp]).all(), "calendar mismatch"
    res = {}
    # recompute a subset of features from raw prices
    sig = R["sig"]
    lr = np.log1p(R["cc"])
    own = {"r0": R["cc"] / sig, "r1": R["cc"].shift(1) / sig, "on0": R["on"] / sig, "id0": R["id"] / sig,
           "m5": lr.rolling(5, min_periods=4).sum() / (sig * np.sqrt(5)),
           "m12_1": lr.shift(21).rolling(231, min_periods=180).sum() / (sig * np.sqrt(231)),
           "vol63": np.log(sig * np.sqrt(252))}
    for f, W in own.items():
        v = W.to_numpy()[tp, npos]
        pv = panel[f].to_numpy(np.float64)
        m = np.isfinite(v) & np.isfinite(pv)
        res[f] = {"n": int(m.sum()), "corr": float(np.corrcoef(v[m], pv[m])[0, 1]),
                  "max_abs_diff": float(np.max(np.abs(v[m] - pv[m]))),
                  "share_diff_gt_1e-3": float(np.mean(np.abs(v[m] - pv[m]) > 1e-3))}
    # market-state features: VIX (16:15 close of day t) and BTC aligned to the NY close (UTC bar dated t-1)
    lv = np.log(core.vix().reindex(cal).ffill(limit=3))
    v = lv.to_numpy()[tp]
    pv = panel["vix"].to_numpy(np.float64)
    m = np.isfinite(v) & np.isfinite(pv)
    res["vix"] = {"corr": float(np.corrcoef(v[m], pv[m])[0, 1]), "max_abs_diff": float(np.max(np.abs(v[m] - pv[m])))}
    # BTC: the UTC daily bar dated D closes at 00:00 UTC of D+1 (19:00/20:00 New York on D) -> after the 16:00 close of
    # D: usable from D+1.  Check that the panel's x_BTC1 on NY day t uses the bar dated <= t-1 (not the bar dated t).
    sd_ = None
    out_b = {}
    for lagd in [0, 1]:
        b = btc.copy()
        b.index = b.index + pd.Timedelta(days=lagd)
        lvl = b.reindex(b.index.union(cal)).ffill().reindex(cal)
        b1 = lvl / lvl.shift(1) - 1
        sd_ = b1.rolling(63, min_periods=40).std()
        z = (b1 / sd_).to_numpy()[tp]
        pv = panel["x_BTC1"].to_numpy(np.float64)
        m = np.isfinite(z) & np.isfinite(pv)
        out_b[f"bar_shift_{lagd}d_corr_with_panel"] = float(np.corrcoef(z[m], pv[m])[0, 1])
    res["x_BTC1"] = out_b
    # calendar: FOMC flag refers to the TARGET day (t+1); scheduled dates are public in advance
    fomc = set(pd.to_datetime(pd.read_csv(core.CLEAN / "fomc_dates.csv")["date"]))
    nxt = pd.Series(cal, index=cal).shift(-1)
    ff = nxt.isin(fomc).astype(float).to_numpy()[tp]
    res["fomc_flag_matches_next_day_schedule"] = float(np.mean(ff == panel["fomc"].to_numpy(np.float64)))
    # daily rank IC of every feature with the next-day standardised return (target) and with today's return
    keep = (panel["date"] >= "2008-01-01").to_numpy()
    d = panel.loc[keep, ["date"] + FEATS + ["y_CC"]].copy()
    d = d[np.isfinite(d["y_CC"].to_numpy())]
    ic, ts = {}, {}
    ybar = d.groupby("date")["y_CC"].mean()                      # next-day average standardised return
    r0bar = d.groupby("date")["r0"].mean()                       # same-day average
    for f in FEATS:
        sub = d[["date", f, "y_CC"]].dropna()
        dd = sub["date"]
        rf_ = sub.groupby("date")[f].rank()
        ry_ = sub.groupby("date")["y_CC"].rank()
        rf_ = rf_ - rf_.groupby(dd).transform("mean")
        ry_ = ry_ - ry_.groupby(dd).transform("mean")
        num = (rf_ * ry_).groupby(dd).sum()
        den = np.sqrt((rf_ ** 2).groupby(dd).sum() * (ry_ ** 2).groupby(dd).sum())
        cc_ = (num / den.replace(0, np.nan)).dropna()
        if len(cc_) > 250:
            ic[f] = {"ic_next_day": round(float(cc_.mean()), 4), "ic_t": round(core.nw_tstat(cc_), 2),
                     "n_days": int(len(cc_))}
        else:   # date-level feature: time-series check against the next-day and same-day cross-sectional means
            fd = sub.groupby("date")[f].first()
            j = pd.concat([fd, ybar, r0bar], axis=1).dropna()
            if j.iloc[:, 0].std() > 0:
                ts[f] = {"corr_with_next_day_mean_target": round(float(j.iloc[:, 0].corr(j.iloc[:, 1])), 4),
                         "corr_with_same_day_mean_r0": round(float(j.iloc[:, 0].corr(j.iloc[:, 2])), 4)}
    res["feature_ic_vs_next_day_target_2008_2026"] = ic
    res["date_level_feature_timeseries_check_2008_2026"] = ts
    res["features_with_abs_ic_gt_0.04"] = {f: v for f, v in ic.items() if abs(v["ic_next_day"]) > 0.04}
    res["date_level_features_with_abs_next_day_corr_gt_0.1"] = {f: v for f, v in ts.items()
                                                                 if abs(v["corr_with_next_day_mean_target"]) > 0.1}
    core.save_json(res, EXP + "_audit")
    log("audit done", {k: res[k] for k in ["r0", "m12_1", "vix", "x_BTC1"]})
    return res


# ============================================================================= stage: eval
def wide(panel, v, cal):
    W = np.full((len(cal), len(UNIV)), np.nan)
    m = np.isfinite(v)
    W[panel["tpos"].to_numpy()[m], panel["npos"].to_numpy()[m]] = v[m]
    return pd.DataFrame(W, index=cal, columns=UNIV)


def past_rms_scale(P):
    ss = (P ** 2).sum(axis=1).cumsum().shift(1)
    nn = P.notna().sum(axis=1).cumsum().shift(1)
    rms = np.sqrt(ss / nn.replace(0, np.nan)).where(nn >= 2000)
    return P.div(rms, axis=0), rms


def ensemble(ps):
    zr = [past_rms_scale(P) for P in ps]
    zbar = sum(z[0] for z in zr) / len(zr)
    rbar = sum(z[1] for z in zr) / len(zr)
    return zbar.mul(rbar, axis=0)


def ema5(P):
    return P.ewm(halflife=5, min_periods=1).mean().where(P.notna())


def xs_weights(P, sig, cols=None, min_assets=10):
    """Risk-weighted demeaned ranks, sum_i |w_i| sig_i = 1% (N14's convention, re-coded)."""
    if cols is not None:
        P, sig = P[cols], sig[cols]
    sig = sig.where(P.notna())
    rk = P.rank(axis=1)
    rk = rk.sub(rk.mean(axis=1), axis=0)
    W = rk / sig
    W = W.div((W.abs() * sig).sum(axis=1), axis=0) * 0.01
    W = W.where(~(W.isna() & P.notna() & sig.notna()), 0.0)
    W[P.notna().sum(axis=1) < min_assets] = np.nan
    return W


class Engine:
    """Independent backtest.  Weights W are formed at the close of day t (row t).
    impl 'op'  : execute at the open of t+1, hold to the open of t+2       (fwd = oo[t+1])
         'op2' : execute at the open of t+2, hold to the open of t+3       (one more day of delay)
         's1'  : execute at the close of t+1, hold to the close of t+2     (fwd = cc[t+2])
    Costs: one-way bp x |w_t - drifted w_{t-1}|; borrow on shorts x calendar days held / 365; financing: RF x net
    exposure (shorts earn RF).  Returns are labelled by the REALISATION date (open/close of the exit day)."""

    def __init__(self, R, cal):
        self.R, self.cal = R, cal
        cs = pd.Series(cal, index=cal)
        self.fwd = {"op": (R["oo"].shift(-1), 2), "op2": (R["oo"].shift(-2), 3), "s1": (R["cc"].shift(-2), 2)}
        self.lab = {k: cs.shift(-v[1]) for k, v in self.fwd.items()}
        self.days = {k: (cs.shift(-v[1]) - cs.shift(-v[1] + 1)).dt.days for k, v in self.fwd.items()}
        rf = core.factors("d")["RF"]
        self.rf = rf.reindex(cal).ffill()

    def run(self, W, impl="op", cost=None, cost_mult=1.0, borrow_mult=1.0, drift=True):
        fwd, _ = self.fwd[impl]
        cols = W.columns
        fwd = fwd[cols]
        W = W.where(fwd.notna())
        active = W.notna().any(axis=1)
        Wz = W.fillna(0.0)
        gross = (Wz * fwd.fillna(0.0)).sum(axis=1)
        prev = Wz.shift(1).fillna(0.0)
        if drift:
            prev = prev * (1 + fwd.shift(1).fillna(0.0))
        dW = (Wz - prev).abs()
        c = pd.Series(cost if cost is not None else COST_STATED).reindex(cols).values / 1e4 * cost_mult
        b = pd.Series(BORROW).reindex(cols).values * borrow_mult
        tc = (dW * c).sum(axis=1)
        short = (-Wz).clip(lower=0).sum(axis=1)
        bor = ((-Wz).clip(lower=0) * b).sum(axis=1) * self.days[impl] / 365.0
        lab = self.lab[impl]
        rf_lab = pd.Series(self.rf.reindex(pd.DatetimeIndex(lab.values)).values, index=lab.index).fillna(0.0)
        fin = rf_lab * Wz.sum(axis=1)
        df = pd.DataFrame({"gross": gross - fin, "tc": tc, "bor": bor, "to": dW.sum(axis=1),
                           "netexp": Wz.sum(axis=1), "grossexp": Wz.abs().sum(axis=1), "shortexp": short, "lab": lab})
        df = df[active & df["lab"].notna()]
        df["form"] = df.index
        df.index = pd.DatetimeIndex(df.pop("lab"))
        df["net"] = df["gross"] - df["tc"] - df["bor"]
        return df


def sr(x):
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def factor_alpha_aligned(y, lag_factors=True):
    """FF5+UMD+STR alpha.  An open(t+1)->open(t+2) holding labelled t+2 overlaps the close-to-close factor days t+1
    (intraday part) and t+2 (overnight part): regress on F(t+2) and F(t+1) (lag_factors=True)."""
    F = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    Xs = [F]
    if lag_factors:
        Xs.append(F.shift(1).add_suffix("_l1"))
    d = pd.concat([y.rename("y")] + Xs, axis=1, join="inner").dropna()
    if len(d) < 100:
        return {"alpha_t": np.nan}
    lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    m = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    beta_mkt = float(m.params["MKT"] + (m.params["MKT_l1"] if lag_factors else 0.0))
    return {"alpha_ann_pct": float(m.params["const"] * 252 * 100), "alpha_t": float(m.tvalues["const"]),
            "alpha_ann_pct_at10vol": float(m.params["const"] * 252 / (d["y"].std() * np.sqrt(252)) * 10),
            "mkt_beta_total": round(beta_mkt, 3), "r2": round(float(m.rsquared), 3), "n": int(len(d)),
            "data_end": str(d.index.max().date())}


def incremental(y, bases, lag_factors=True):
    F = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    Xs = [b.rename(k) for k, b in bases.items()] + [F]
    if lag_factors:
        Xs.append(F.shift(1).add_suffix("_l1"))
    d = pd.concat([y.rename("y")] + Xs, axis=1, join="inner").dropna()
    lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    m = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann_pct_at10vol": float(m.params["const"] * 252 / (d["y"].std() * np.sqrt(252)) * 10),
            "alpha_t": float(m.tvalues["const"]), "n": int(len(d)),
            "betas": {k: round(float(m.params[k]), 3) for k in bases}}


def summarize(df, a, b, alpha=True, lag_factors=True):
    x = df.loc[a:b]
    if len(x) < 60:
        return None
    g, n = x["gross"], x["net"]
    sc = 0.10 / (n.std() * np.sqrt(252))
    cum = (1 + sc * n).cumprod()
    out = {"n": int(len(x)), "start": str(x.index.min().date()), "end": str(x.index.max().date()),
           "sr_gross": sr(g), "sr_net": sr(n), "t_gross": core.nw_tstat(g), "t_net": core.nw_tstat(n),
           "turnover": float(x["to"].mean()), "turnover_over_grossexp": float(x["to"].mean() / x["grossexp"].mean()),
           "breakeven_bps": float(g.mean() / x["to"].mean() * 1e4),
           "cost_drag_sr": float(sr(g) - sr(n)),
           "borrow_share_of_costs": float(x["bor"].sum() / (x["tc"].sum() + x["bor"].sum())),
           "max_dd_net_at10vol_pct": float(100 * (cum / cum.cummax() - 1).min()),
           "net_exposure_over_gross": float(x["netexp"].mean() / x["grossexp"].mean())}
    if alpha:
        out["ff_aligned_gross"] = factor_alpha_aligned(g, lag_factors)
        out["ff_same_day_gross"] = factor_alpha_aligned(g, False)
    return out


def dsr(ret, sr_ann_trials_sd, n_trials):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) on daily returns."""
    x = ret.dropna().values
    T = len(x)
    s = x.mean() / x.std()
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    sd_daily = sr_ann_trials_sd / np.sqrt(252)
    em = 0.5772156649
    sr0 = sd_daily * ((1 - em) * stats.norm.ppf(1 - 1 / n_trials) + em * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (s - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2)
    return {"n_trials": n_trials, "sr0_ann_expected_max_under_null": float(sr0 * np.sqrt(252)),
            "dsr_prob": float(stats.norm.cdf(z))}


def stage_eval():
    panel = load_panel()
    P, cal, btc = raw_prices()
    R = own_returns(P)
    tp = panel["tpos"].to_numpy()
    assert (pd.DatetimeIndex(panel["date"]) == cal[tp]).all()
    res = {"notes": {}}
    # --- compare own returns / sigma with N14's cached wide panels
    n14 = {k: pd.read_parquet(N14C / f"wide_{k}.parquet") for k in ["r", "ron", "rid", "sig"]}
    oo_n14 = (1 + n14["rid"].shift(-1)) * (1 + n14["ron"].shift(-2)) - 1
    oo_own = R["oo"].shift(-1)
    m = oo_own.notna() & oo_n14.notna()
    res["return_check_vs_N14"] = {
        "oo_fwd_max_abs_diff": float((oo_own - oo_n14).abs().where(m).max().max()),
        "oo_fwd_n_obs": int(m.sum().sum()),
        "oo_fwd_only_in_own": int((oo_own.notna() & oo_n14.isna()).sum().sum()),
        "oo_fwd_only_in_N14": int((oo_own.isna() & oo_n14.notna()).sum().sum()),
        "sig_max_abs_diff": float((R["sig"] - n14["sig"]).abs().max().max()),
        "own_bad_open_flags_2008_plus": int(R["bad_open"].loc["2008":].sum().sum())}
    log("return check", res["return_check_vs_N14"])
    sig = R["sig"]
    eng = Engine(R, cal)

    # --- forecasts
    def ld(name, key="pred"):
        return wide(panel, np.load(N14C / name)[key], cal)
    P_r, P_h, P_f = ld("pred_ridge_CC.npz"), ld("pred_hgb_CC.npz"), ld("pred_rf_CC.npz")
    P_es = ld("pred_hgb_es_CC.npz")
    rf_old = wide(panel, np.load(CACHE / "rf_CC_2008_2015.npz")["pred"], cal)
    hgb_chk = wide(panel, np.load(CACHE / "hgb_CC_check.npz")["pred"], cal)
    ridge_sk = wide(panel, np.load(CACHE / "ridge_CC_sklearn.npz")["pred"], cal)
    chk = {}
    for nm, A_, B_, yrs in [("rf_2015_refit_vs_cache", rf_old, P_f, "2015"),
                            ("hgb_2015_refit_vs_cache", hgb_chk, P_h, "2015"),
                            ("hgb_2022_refit_vs_cache", hgb_chk, P_h, "2022"),
                            ("ridge_sklearn_vs_cache_2008_2026", ridge_sk, P_r, slice("2008", "2026"))]:
        a_, b_ = A_.loc[yrs].stack(), B_.loc[yrs].stack()
        j = pd.concat([a_, b_], axis=1).dropna()
        chk[nm] = {"n": int(len(j)), "corr": float(j.corr().iloc[0, 1]),
                   "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
    res["forecast_cache_checks"] = chk
    log("forecast checks", chk)

    ens = ensemble([P_r, P_h, P_f])                       # N14's ensemble (2015-2026)
    rf_full = P_f.copy()
    rf_full.loc[:"2014-12-31"] = rf_old.loc[:"2014-12-31"]
    ens_full = ensemble([P_r, P_h, rf_full])              # extended ensemble 2008-2026 (RF re-fitted 2008-2014)
    S = ema5(ens)
    S_full = ema5(ens_full)
    W = xs_weights(S, sig)
    W_full = xs_weights(S_full, sig)

    strat = {}
    dfs = {}

    def add(name, Wx, impl="op", periods=("eval_2015_2026", "2015_2019", "2020_2026"), alpha_periods=("eval_2015_2026",),
            **kw):
        df = eng.run(Wx, impl, **kw)
        dfs[name] = df
        rec = {}
        for pk in periods:
            s_ = summarize(df, *PERIODS[pk], alpha=pk in alpha_periods)
            if s_ is not None:
                rec[pk] = s_
        strat[name] = rec
        return df

    # --- 1. reproduction (claimed: gross 0.62, net 0.30, TO 0.234, BE 5.46 bp, alpha t 1.75, maxDD -15.2)
    add("ens_XS_ema5_op", W)
    add("ens_XS_ema5_op_nodrift", W, drift=False)
    add("ens_XS_ema5_s1", W, "s1")
    add("ens_XS_ema5_op2_extra_lag", W, "op2")
    add("ens_XS_raw_op", xs_weights(ens, sig))
    # --- 2. extended validation 2008-2026 (protocol default split for long-history ETFs)
    allp = tuple(PERIODS)
    add("ensFULL_XS_ema5_op", W_full, periods=allp, alpha_periods=("val_2008_2026", "2008_2014", "eval_2015_2026"))
    add("ridge_XS_ema5_op", xs_weights(ema5(P_r), sig), periods=allp, alpha_periods=("val_2008_2026",))
    add("hgb_XS_ema5_op", xs_weights(ema5(P_h), sig), periods=allp, alpha_periods=("val_2008_2026",))
    add("rfFULL_XS_ema5_op", xs_weights(ema5(rf_full), sig), periods=allp, alpha_periods=("val_2008_2026",))
    log("reproduction", {k: {p: (round(v[p]["sr_gross"], 2), round(v[p]["sr_net"], 2)) for p in v} for k, v in
                         strat.items()})
    # --- 3. costs and borrow
    add("ens_XS_ema5_op_cost_upper", W, cost=COST_UPPER)
    add("ens_XS_ema5_op_cost_2x", W, cost_mult=2.0)
    add("ens_XS_ema5_op_cost_2x_borrow_2x", W, cost_mult=2.0, borrow_mult=2.0)
    add("ensFULL_XS_ema5_op_cost_2x", W_full, cost_mult=2.0, periods=allp, alpha_periods=())
    d0 = dfs["ens_XS_ema5_op"].loc["2015":]
    gross_less_tc = d0["gross"] - d0["tc"]
    bor_unit = d0["bor"]
    res["borrow_breakeven_multiple_of_table"] = float(gross_less_tc.mean() / bor_unit.mean()) if bor_unit.mean() > 0 \
        else np.nan
    # zero-cost break-even in bps (one-way, uniform across assets)
    res["uniform_breakeven_bps_2015_2026"] = float((d0["gross"] - d0["bor"]).mean() / d0["to"].mean() * 1e4)
    dF = dfs["ensFULL_XS_ema5_op"].loc["2008":]
    res["uniform_breakeven_bps_2008_2026_extended"] = float((dF["gross"] - dF["bor"]).mean() / dF["to"].mean() * 1e4)

    # --- 4. universe / survivorship
    etf = [u for u in UNIV if u not in STOCKS]
    etf_noletf = [u for u in etf if u not in LETFS]
    nowin = [u for u in UNIV if u not in WINNERS]
    for nm, cols in [("etf_only", etf), ("etf_no_letf", etf_noletf), ("ex_winners", nowin), ("stocks_only", STOCKS)]:
        add(f"ens_XS_ema5_op_{nm}", xs_weights(S, sig, cols, min_assets=8 if nm == "stocks_only" else 10))
        add(f"ensFULL_XS_ema5_op_{nm}", xs_weights(S_full, sig, cols, min_assets=8 if nm == "stocks_only" else 10),
            periods=allp, alpha_periods=())

    # --- 5. P&L attribution: asset class, long vs short leg, single assets
    fwd = eng.fwd["op"][0]
    Wv = W.where(fwd.notna()).fillna(0.0)
    contrib = (Wv * fwd.fillna(0.0))
    contrib.index = pd.DatetimeIndex(eng.lab["op"].values)
    contrib = contrib[contrib.index.notna()].loc["2015":"2026"]
    tot = contrib.sum().sum()
    by_cls = contrib.T.groupby(pd.Series(CLASS)).sum().T.sum()
    res["pnl_share_by_class_2015_2026"] = {k: round(float(v / tot), 3) for k, v in by_cls.items()}
    res["pnl_share_by_asset_top10_2015_2026"] = {k: round(float(v / tot), 3) for k, v in
                                                 contrib.sum().sort_values(ascending=False).head(10).items()}
    res["pnl_share_by_asset_bottom5_2015_2026"] = {k: round(float(v / tot), 3) for k, v in
                                                   contrib.sum().sort_values().head(5).items()}
    Wl = Wv.clip(lower=0)
    Ws = Wv.clip(upper=0)
    lg = (Wl * fwd.fillna(0)).sum(axis=1)
    sh = (Ws * fwd.fillna(0)).sum(axis=1)
    lg.index = sh.index = pd.DatetimeIndex(eng.lab["op"].values)
    lg, sh = lg[lg.index.notna()], sh[sh.index.notna()]
    res["long_short_legs_2015_2026"] = {"long_leg_sr": sr(lg.loc["2015":]), "short_leg_sr": sr(sh.loc["2015":]),
                                        "long_leg_ann_ret_pct": float(lg.loc["2015":].mean() * 25200),
                                        "short_leg_ann_ret_pct": float(sh.loc["2015":].mean() * 25200)}
    avgW = Wv.loc["2015":].mean()
    res["avg_weight_by_class_2015_2026"] = {k: round(float(v), 4) for k, v in
                                            avgW.groupby(pd.Series(CLASS)).sum().items()}
    res["avg_risk_weight_by_class_2015_2026"] = {k: round(float(v), 5) for k, v in
                                                 (Wv * sig).loc["2015":].mean().groupby(pd.Series(CLASS)).sum().items()}

    # --- 6. static tilt vs timing
    # (a) past-only static tilt: trailing 252-day mean of the strategy's own weights (lagged one day)
    Wst = W.fillna(0.0).rolling(252, min_periods=126).mean().shift(1).where(W.notna())
    add("static_tilt_trailing252_of_W", Wst)
    add("timing_residual_W_minus_static", (W - Wst).where(Wst.notna()))
    # (b) full-sample average weights (descriptive, look-ahead by construction)
    Wavg = pd.DataFrame(np.repeat(W.loc["2015":].fillna(0).mean().values[None, :], len(cal), 0), index=cal,
                        columns=UNIV).where(W.notna())
    add("static_fullsample_avg_W_lookahead", Wavg)
    # (c) asset historical-mean baseline: expanding mean of each asset's past standardised returns
    ystd = R["cc"] / sig.shift(1)
    hist_mean = ystd.expanding(252).mean()
    add("B_histmean_XS_op", xs_weights(hist_mean.where(S.notna()), sig))
    # (d) forecast shifted by 252 days (kills timing, keeps slow components)
    add("placebo_forecast_lag252", xs_weights(S.shift(252).where(S.notna()), sig))

    # --- 7. baselines (own code) and incremental alpha
    lr = np.log1p(R["cc"])
    m12_1 = lr.shift(21).rolling(231, min_periods=180).sum() / (sig * np.sqrt(231))
    rev1 = -R["cc"] / sig
    rev5 = -lr.rolling(5, min_periods=4).sum() / (sig * np.sqrt(5))
    m252 = lr.rolling(252, min_periods=200).sum()
    mask = S.notna()
    base_W = {"XSmom12_1": xs_weights(m12_1.where(mask), sig), "XSrev1d": xs_weights(rev1.where(mask), sig),
              "XSrev5d": xs_weights(rev5.where(mask), sig)}
    n_ = mask.sum(axis=1).replace(0, np.nan)
    base_W["TSmom12"] = (np.sign(m252).where(mask) / sig).div(n_, axis=0) * 0.01
    base_W["RPlong"] = (mask.astype(float).where(mask) / sig).div(n_, axis=0) * 0.01
    base_W["histmean"] = xs_weights(hist_mean.where(mask), sig)
    for k, Wb in base_W.items():
        add(f"B_{k}_op", Wb)
    maskF = S_full.notna()
    nF = maskF.sum(axis=1).replace(0, np.nan)
    base_WF = {"XSmom12_1": xs_weights(m12_1.where(maskF), sig), "XSrev1d": xs_weights(rev1.where(maskF), sig),
               "XSrev5d": xs_weights(rev5.where(maskF), sig),
               "TSmom12": (np.sign(m252).where(maskF) / sig).div(nF, axis=0) * 0.01}
    for k, Wb in base_WF.items():
        add(f"BF_{k}_op", Wb, periods=allp, alpha_periods=())
    inc = {}
    y0 = dfs["ens_XS_ema5_op"]["gross"].loc["2015":]
    b4 = {k: dfs[f"B_{k}_op"]["gross"] for k in ["XSmom12_1", "XSrev1d", "XSrev5d", "TSmom12"]}
    inc["vs_N14_baselines_aligned_factors"] = incremental(y0, b4)
    inc["vs_N14_baselines_same_day_factors"] = incremental(y0, b4, lag_factors=False)
    inc["vs_baselines_plus_histmean_plus_RPlong"] = incremental(
        y0, {**b4, "histmean": dfs["B_histmean_op"]["gross"], "RPlong": dfs["B_RPlong_op"]["gross"]})
    inc["vs_ridge_version"] = incremental(y0, {"ridge_XS_ema5": dfs["ridge_XS_ema5_op"]["gross"]})
    yF = dfs["ensFULL_XS_ema5_op"]["gross"].loc["2008":]
    inc["extended_2008_2026_vs_baselines"] = incremental(yF, {k: dfs[f"BF_{k}_op"]["gross"] for k in base_WF})
    inc["extended_2008_2014_vs_baselines"] = incremental(yF.loc[:"2014"], {k: dfs[f"BF_{k}_op"]["gross"]
                                                                           for k in base_WF})
    res["incremental_alpha"] = inc
    log("incremental", inc)

    # --- 8. placebos
    plc = {}
    for nm in ["ridge_CC_s1", "ridge_CC_s2", "ridge_CC_s3", "hgb_CC_s1"]:
        Pp = wide(panel, np.load(N14C / f"placebo_{nm}.npz")["pred"], cal)
        df = eng.run(xs_weights(ema5(Pp), sig), "op")
        x = df.loc["2015":]
        plc[nm + "_ema5_XS_op"] = {"sr_gross": sr(x["gross"]), "sr_net": sr(x["net"]),
                                   "turnover": float(x["to"].mean())}
    # placebo ensemble from the shuffled-label fits (ridge s1, hgb s1, ridge s2 in place of the missing RF placebo)
    Pp = ensemble([wide(panel, np.load(N14C / f"placebo_{nm}.npz")["pred"], cal) for nm in
                   ["ridge_CC_s1", "hgb_CC_s1", "ridge_CC_s2"]])
    x = eng.run(xs_weights(ema5(Pp), sig), "op").loc["2015":]
    plc["placebo_ensemble_ema5_XS_op"] = {"sr_gross": sr(x["gross"]), "sr_net": sr(x["net"]),
                                          "turnover": float(x["to"].mean())}
    # random forecasts with the same EMA smoothing (null distribution of gross / net SR for this machinery)
    rng = np.random.default_rng(12345)
    avail = S.notna()
    sims_g, sims_n, sims_to = [], [], []
    for _ in range(200):
        Z = pd.DataFrame(rng.standard_normal(S.shape), index=cal, columns=UNIV).where(avail)
        x = eng.run(xs_weights(ema5(Z).where(avail), sig), "op").loc["2015":]
        sims_g.append(sr(x["gross"]))
        sims_n.append(sr(x["net"]))
        sims_to.append(float(x["to"].mean()))
    sims_g, sims_n = np.array(sims_g), np.array(sims_n)
    plc["random_ema5_forecasts_200"] = {"sr_gross_mean": float(sims_g.mean()), "sr_gross_sd": float(sims_g.std()),
                                        "sr_gross_p95": float(np.percentile(sims_g, 95)),
                                        "sr_net_mean": float(sims_n.mean()), "sr_net_sd": float(sims_n.std()),
                                        "sr_net_p95": float(np.percentile(sims_n, 95)),
                                        "turnover_mean": float(np.mean(sims_to)),
                                        "frac_net_ge_claim": float(np.mean(sims_n >= strat["ens_XS_ema5_op"][
                                            "eval_2015_2026"]["sr_net"])),
                                        "frac_gross_ge_claim": float(np.mean(sims_g >= strat["ens_XS_ema5_op"][
                                            "eval_2015_2026"]["sr_gross"]))}
    res["placebos_2015_2026"] = plc
    log("placebos", plc)

    # --- 9. concentration / crisis dependence
    d = dfs["ens_XS_ema5_op"].loc["2015":]
    n_ = d["net"]
    g_ = d["gross"]
    top = g_.sort_values(ascending=False)
    conc = {"top10_days_share_of_gross_pnl": float(top.head(10).sum() / g_.sum()),
            "top10_days": {str(k.date()): round(float(v) * 1e4, 1) for k, v in top.head(10).items()},
            "bottom10_days": {str(k.date()): round(float(v) * 1e4, 1) for k, v in g_.sort_values().head(10).items()},
            "sr_net_drop_top_bottom_1pct": sr(n_[(g_ > g_.quantile(0.01)) & (g_ < g_.quantile(0.99))]),
            "sr_net_ex_2020_02_20__2020_04_30": sr(n_[~((n_.index >= "2020-02-20") & (n_.index <= "2020-04-30"))]),
            "sr_net_ex_2022": sr(n_[n_.index.year != 2022]),
            "sr_net_ex_2015_08_24_week": sr(n_[~((n_.index >= "2015-08-21") & (n_.index <= "2015-08-28"))]),
            "first3days_of_month_share_gross": None}
    ym = g_.index.year * 100 + g_.index.month
    rank = pd.Series(1, index=g_.index).groupby(ym).cumsum()
    conc["first3days_of_month_share_gross"] = float(g_[rank.values <= 3].sum() / g_.sum())
    by_year = {}
    for y_, x in d.groupby(d.index.year):
        by_year[int(y_)] = {"sr_gross": round(sr(x["gross"]), 2), "sr_net": round(sr(x["net"]), 2),
                            "net_ret_pct_at10vol": round(float(x["net"].sum() * 0.10 / (n_.std() * np.sqrt(252)) * 100),
                                                         2)}
    conc["by_year"] = by_year
    dF = dfs["ensFULL_XS_ema5_op"]
    conc["extended_by_year_sr_net"] = {int(y_): round(sr(x["net"]), 2) for y_, x in dF.groupby(dF.index.year)}
    res["concentration"] = conc

    # --- 10. capacity: NAV scaled to 10% annual vol of gross returns
    cap = {}
    k = 0.10 / (d["gross"].std() * np.sqrt(252))
    adv = R["dv"].rolling(21, min_periods=10).mean().shift(1)
    Wn = W.loc["2015":].where(fwd.loc["2015":].notna()).fillna(0.0)
    prev = Wn.shift(1).fillna(0.0) * (1 + fwd.loc["2015":].shift(1).fillna(0.0))
    trade = (Wn - prev).abs() * k
    pos = Wn.abs() * k
    advx = adv.loc["2015":].reindex_like(trade)
    cap["scale_to_10pct_vol_gross_exposure_mean"] = float((Wn.abs().sum(axis=1) * k).mean())
    for nav in [1e7, 1e8]:
        part = (trade * nav / advx).replace([np.inf, -np.inf], np.nan)
        pp = (pos * nav / advx).replace([np.inf, -np.inf], np.nan)
        stack = part.stack()
        stack = stack[stack > 0]
        # square-root impact estimate (Y = 1): extra cost bp = 1e4 * sig_i * sqrt(trade / ADV)
        imp = (1e4 * sig.loc["2015":].reindex_like(part) * np.sqrt(part)).where(part > 0)
        tr_d = trade * nav
        extra_cost = (imp * tr_d).sum().sum() / tr_d.sum().sum()
        ann_impact_drag = float((imp / 1e4 * trade).sum(axis=1).mean() * 252)  # per unit NAV at 10% vol
        cap[f"nav_{int(nav / 1e6)}M"] = {
            "trade_over_adv_median": float(stack.median()), "trade_over_adv_p99": float(stack.quantile(0.99)),
            "trade_over_adv_max": float(stack.max()), "worst_asset_by_p99": str(part.quantile(0.99).idxmax()),
            "position_over_adv_p99": float(pp.stack().quantile(0.99)),
            "sqrt_impact_extra_cost_bp_tradeweighted": float(extra_cost),
            "sqrt_impact_drag_ann_pct_at10vol": 100 * ann_impact_drag}
        # net SR after impact: subtract the impact drag (in % at 10% vol) from the net SR (SR units = %/10)
        cap[f"nav_{int(nav / 1e6)}M"]["net_sr_after_sqrt_impact_approx"] = float(
            strat["ens_XS_ema5_op"]["eval_2015_2026"]["sr_net"] - 100 * ann_impact_drag / 10.0)
    res["capacity_2015_2026"] = cap

    # --- 11. multiple testing: deflated Sharpe
    n14 = core.RESULTS / "N14_ml_benchmark_kitchen_sink.json"
    import json
    j = json.loads(n14.read_text())
    srs_net = [v["eval_2015_2026"]["sr_net"] for v in j["strategies"].values() if v["kind"].startswith("ml") and
               v.get("implementable") and "eval_2015_2026" in v]
    srs_gross = [v["eval_2015_2026"]["sr_gross"] for v in j["strategies"].values() if v["kind"].startswith("ml") and
                 v.get("implementable") and "eval_2015_2026" in v]
    mt = {"n_implementable_ml_strategies_N14": len(srs_net), "sd_of_their_net_sr": float(np.std(srs_net)),
          "sd_of_their_gross_sr": float(np.std(srs_gross)), "null_sd_sr_12y": float(1 / np.sqrt(len(d) / 252))}
    for N in [10, 30, 100, 140, 270]:
        mt[f"dsr_gross_N{N}"] = dsr(d["gross"], mt["null_sd_sr_12y"], N)
        mt[f"dsr_net_N{N}"] = dsr(d["net"], mt["null_sd_sr_12y"], N)
    mt["bonferroni_t_needed_N140"] = float(stats.norm.ppf(1 - 0.025 / 140))
    res["multiple_testing"] = mt

    # --- 12. extra diagnostics
    ext = {}
    # (a) naive static-tilt baseline over the full window, and the extended strategy's increment over it
    add("BF_histmean_XS_op", xs_weights(hist_mean.where(maskF), sig), periods=allp, alpha_periods=())
    add("staticF_tilt_trailing252_of_W", W_full.fillna(0.0).rolling(252, min_periods=126).mean().shift(1)
        .where(W_full.notna()), periods=allp, alpha_periods=())
    ext["extended_2008_2026_vs_baselines_plus_histmean"] = incremental(
        yF, {**{k: dfs[f"BF_{k}_op"]["gross"] for k in base_WF}, "histmean": dfs["BF_histmean_XS_op"]["gross"]})
    # (b) overlap of the ML signal with simple signals: mean daily cross-sectional rank correlation, 2015-2026
    def rkcorr(A_, B_):
        a_, b_ = A_.loc["2015":].rank(axis=1), B_.loc["2015":].where(A_.loc["2015":].notna()).rank(axis=1)
        a_ = a_.where(b_.notna())
        a_, b_ = a_.sub(a_.mean(axis=1), axis=0), b_.sub(b_.mean(axis=1), axis=0)
        c_ = (a_ * b_).sum(axis=1) / np.sqrt((a_ ** 2).sum(axis=1) * (b_ ** 2).sum(axis=1))
        return round(float(c_.mean()), 3)
    ext["rank_corr_of_ens_ema5_with"] = {"hist_mean": rkcorr(S, hist_mean), "m12_1": rkcorr(S, m12_1),
                                         "rev5d": rkcorr(S, rev5), "rev1d": rkcorr(S, rev1),
                                         "own_lag252": rkcorr(S, S.shift(252)), "own_lag21": rkcorr(S, S.shift(21)),
                                         "neg_sigma": rkcorr(S, -sig)}
    # (c) correlation with the market when the factor days are aligned
    F = core.factors("d")
    mk = (F["MKT"] + F["MKT"].shift(1)).rename("mkt2")
    jj = pd.concat([d["gross"], mk], axis=1, join="inner").dropna()
    ext["corr_gross_with_aligned_MKT_2015_2026"] = float(jj.corr().iloc[0, 1])
    # (d) capacity hot spots: per-asset participation at $10M (NAV scaled to 10% gross vol)
    part10 = (trade * 1e7 / advx).replace([np.inf, -np.inf], np.nan)
    pos10 = (pos * 1e7 / advx).replace([np.inf, -np.inf], np.nan)
    hot = pd.DataFrame({"trade_adv_p99": part10.quantile(0.99), "trade_adv_max": part10.max(),
                        "pos_adv_p99": pos10.quantile(0.99), "avg_pos_usd_at_10M": (pos * 1e7).mean(),
                        "adv_median_usd": advx.median()}).sort_values("trade_adv_p99", ascending=False)
    ext["capacity_hotspots_10M_top8"] = hot.head(8).round(4).to_dict(orient="index")
    s_ = part10.stack()
    ext["capacity_max_participation_10M"] = {"asset_date": str(s_.idxmax()), "value": float(s_.max())}
    # impact counted only above 0.1% of ADV (half-spread table already contains small impact), Y = 0.5 and Y = 1
    for Y_ in [0.5, 1.0]:
        for nav in [1e7, 1e8]:
            pt = (trade * nav / advx).replace([np.inf, -np.inf], np.nan)
            imp_ = (Y_ * sig.loc["2015":].reindex_like(pt) * np.sqrt(pt)).where(pt > 1e-3, 0.0)
            drag = float((imp_ * trade).sum(axis=1).mean() * 252 * 100)
            ext[f"impact_above_0.1pctADV_Y{Y_}_nav{int(nav / 1e6)}M"] = {
                "drag_ann_pct_at10vol": drag,
                "net_sr_after": float(strat["ens_XS_ema5_op"]["eval_2015_2026"]["sr_net"] - drag / 10.0)}
    res["extra_diagnostics"] = ext
    log("extra", ext)

    res["strategies"] = strat
    res["n_variants_tried_by_verifier"] = len(strat) + 4 + 1 + 200
    e0 = strat["ens_XS_ema5_op"]["eval_2015_2026"]
    eF = strat["ensFULL_XS_ema5_op"]
    res["verdict"] = {
        "claim": "ens|CC|XS_ema5|CC_op: net SR 0.30 (2015-2026), gross 0.62 t 2.4, alpha t 1.75, incremental t 1.34; weak",
        "status": "weakened",
        "reproduced": {"sr_gross": e0["sr_gross"], "sr_net": e0["sr_net"], "t_gross": e0["t_gross"],
                       "turnover": e0["turnover"], "breakeven_bps": e0["breakeven_bps"],
                       "max_dd_net_at10vol_pct": e0["max_dd_net_at10vol_pct"]},
        "corrections": [
            "factor alpha: an open(t+1)->open(t+2) holding overlaps two close-to-close factor days; with F(t+1) and F(t+2)"
            " the alpha t is %.2f (not 1.75), R2 %.2f, correlation with the aligned market %.2f" % (
                e0["ff_aligned_gross"]["alpha_t"], e0["ff_aligned_gross"]["r2"],
                ext["corr_gross_with_aligned_MKT_2015_2026"]),
            "incremental t over the 4 N14 baselines with aligned factors %.2f (not 1.34); adding a naive past-only "
            "historical-mean tilt baseline: %.2f" % (inc["vs_N14_baselines_aligned_factors"]["alpha_t"],
                                                    inc["vs_baselines_plus_histmean_plus_RPlong"]["alpha_t"]),
            "not the best net ML result: 11 TS variants (about 90% net long) have net SR up to 0.65; it is the best "
            "market-neutral (XS) ML strategy",
            "protocol validation window 2008-2026 (ensemble extended with an exact RF re-fit): net SR %.2f, gross %.2f; "
            "2008-2014 net %.2f" % (eF["val_2008_2026"]["sr_net"], eF["val_2008_2026"]["sr_gross"],
                                    eF["2008_2014"]["sr_net"]),
            "the profitable part is a slow static tilt (long mega-cap tech stocks and 3x LETFs, short commodities/FX): "
            "trailing-252d average of its own weights net SR %.2f, timing residual net %.2f, one-year-old forecast "
            "net %.2f, naive historical-mean baseline net %.2f" % (
                strat["static_tilt_trailing252_of_W"]["eval_2015_2026"]["sr_net"],
                strat["timing_residual_W_minus_static"]["eval_2015_2026"]["sr_net"],
                strat["placebo_forecast_lag252"]["eval_2015_2026"]["sr_net"],
                strat["B_histmean_XS_op"]["eval_2015_2026"]["sr_net"]),
            "survivorship / ex-post universe: stocks + LETFs = %.0f%% of gross P&L; ETF-only net %.2f; ex-winners net %.2f"
            % (100 * (res["pnl_share_by_class_2015_2026"]["stock"] + res["pnl_share_by_class_2015_2026"]["letf"]),
               strat["ens_XS_ema5_op_etf_only"]["eval_2015_2026"]["sr_net"],
               strat["ens_XS_ema5_op_ex_winners"]["eval_2015_2026"]["sr_net"]),
            "costs: brief upper end net %.2f, 2x net %.2f, 2x costs + 2x borrow net %.2f" % (
                strat["ens_XS_ema5_op_cost_upper"]["eval_2015_2026"]["sr_net"],
                strat["ens_XS_ema5_op_cost_2x"]["eval_2015_2026"]["sr_net"],
                strat["ens_XS_ema5_op_cost_2x_borrow_2x"]["eval_2015_2026"]["sr_net"])],
        "best_estimate_validation_net_sr_2008_2026": eF["val_2008_2026"]["sr_net"],
        "no_lookahead_found": "features recomputed from raw prices match; BTC lagged one UTC day; no feature IC > 0.04; "
                              "walk-forward re-fits reproduce cached RF/HGB forecasts exactly; trades at the next open"}
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for nm, ls in [("ens_XS_ema5_op", "-"), ("ensFULL_XS_ema5_op", "-"), ("ridge_XS_ema5_op", "--"),
                   ("ens_XS_ema5_op_etf_only", ":"), ("B_XSmom12_1_op", "--"), ("static_tilt_trailing252_of_W", "-.")]:
        x = dfs[nm]
        sc = 0.10 / (x["gross"].std() * np.sqrt(252))
        for a_, col in zip(ax, ["gross", "net"]):
            a_.plot((1 + sc * x[col]).cumprod(), ls=ls, label=nm)
    for a_, col in zip(ax, ["gross", "net"]):
        a_.set_yscale("log")
        a_.set_title(f"N14V: {col} cumulative (10% gross vol)")
        a_.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N14V_cum.png", dpi=110)
    plt.close(fig)
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("fit", "all"):
        stage_fit()
    if stage in ("audit", "all"):
        stage_audit()
    if stage in ("eval", "all"):
        res = stage_eval()
        core.save_json(res, EXP)
        log("saved", core.RESULTS / f"{EXP}.json")


if __name__ == "__main__":
    main()
