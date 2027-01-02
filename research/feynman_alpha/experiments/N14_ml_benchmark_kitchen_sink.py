"""N14_ml_benchmark_kitchen_sink -- an honest machine-learning benchmark for the diagram programme.

Question: did the diagrammatic expansion miss something that a generic learner finds?

Universe (57 liquid, tradable instruments; the 45 named in the brief + 12 liquid ETFs to reach ~60):
  US index ETFs SPY QQQ IWM DIA MDY; sector/industry ETFs (11 SPDRs, SMH SOXX KRE XBI GDX XOP IBB ITB XRT VNQ);
  rates/credit TLT IEF HYG LQD JNK TIP; commodities/FX GLD SLV USO UUP FXE FXY; international EEM EFA FXI EWJ EWZ;
  3x index LETFs TQQQ UPRO SOXL TNA; stocks AAPL MSFT NVDA AMZN META GOOGL TSLA AVGO COIN MSTR.
  Universe choice is ex post (today's liquid survivors and winners: NVDA, TSLA, COIN, MSTR ...) -> an ETF-only
  sub-universe is reported for every headline strategy.

Features (65, all known at the close of day t), grouped by the diagram they belong to:
  self      own lags r(t-k)/sigma (k=0..4); idiosyncratic day-t return vs SPY (amputated leg)        self-propagator
  session   overnight / intraday components of day t and their 5/21-day sums                          time-of-day currents
  momentum  5/21/63/252-day and 12-1 momentum; distance to 52-week high                               RG-coarse-grained G_ii
  loop      realised vol 21/63, vol ratio 5/63, Parkinson range / vol, MAX21, skew63                  tadpoles / loops
  volume    abnormal dollar volume 1d/5d, cross-sectional liquidity rank                              vertex
  bath      log VIX, dlogVIX 1d/5d, log VIX/VIX3M, VIX - RV21(SPY), 252d beta to SPY                  self-energy / bath
  calendar  day-of-week, trading day of month, days to month end, turn-of-month, FOMC day, pre-FOMC,
            pre-holiday, calendar gap -- all of the TARGET day (known in advance)                     external sources
  cross     SPY TLT UUP GLD 1d/5d returns; BTC 1d/5d return ALIGNED to the NY close (UTC bar dated t-1) cross propagators
  letf      LETF forced-flow proxy: share_U = sum_k L_k(L_k-1) DV21_k / DV21_U and share_U * r_U(t)/sigma_U   one-loop forced flow
  asset     asset-class dummies, leverage                                                             labels
Targets (vol-standardised by the 63-day sigma known at t; winsorised at +-5 for TRAINING only):
  CC r(t+1) close-to-close; ON r_on(t+1) = adj open(t+1)/adj close(t) - 1; ID r_id(t+1) = close(t+1)/open(t+1) - 1.
Models (hyper-parameters fixed a priori; nothing is tuned on any evaluation year):
  ridge  closed form on z-scored, +-5-clipped inputs, penalty lam=1 per observation (as diagrams.ridge_propagator)
  hgb    sklearn HistGradientBoostingRegressor(lr 0.05, 200 trees, 8 leaves, min leaf 2000, l2 1, no early stopping)
  rf     sklearn RandomForestRegressor(60 trees, depth 6, min leaf 2000, max_features 1/3, 20% bootstrap rows)
  ens    average of the three forecasts, each divided by its expanding past RMS (equal weight; signs kept)
  hgb_es (variant added after seeing that the a-priori hgb over-disperses, OOS R2 ~ -1%): same trees with the number
         of boosting rounds chosen by TIME-ORDERED early stopping on the last 2 years of each training window
Walk-forward: expanding window starting 1999-01-01, annual refits, a 5-trading-day embargo between the last training
target and the first test day.  OOS years 2008-2026; the pre-registered evaluation window is 2015-2026.
Implementation (signal formed with the close of day t):
  CC_s0  earn close t -> close t+1  (needs the close of t: NOT implementable with daily data; diagnostic only)
  CC_op  trade at the next OPEN, hold open(t+1) -> open(t+2)            (implementable)
  CC_s1  trade at the next CLOSE, earn close(t+1) -> close(t+2)         (implementable)
  ON_s0  close t -> open t+1 (diagnostic);  ON_s1 buy close t+1, sell open t+2 (implementable)
  ID_s0  buy open t+1, sell close t+1 (implementable);  ID_s1 open t+2 -> close t+2
Strategies: XS = risk-weighted rank long-short (w_i ~ (rank_i - mean)/sigma_i); TS = per-asset sign(pred)/sigma_i
(equal risk, long/short).  Returns are excess of financing (RF on the net dollar exposure held overnight).  Costs: asset-specific one-way half-spread+impact (brief), round trips for session
strategies, borrow fees on shorts.  Baselines (same machinery): XS 12-1 momentum, XS 1-day / 5-day reversal,
TS 12-month momentum, risk-parity long (vol timing), EW long, SPY, vol-managed SPY, overnight-only and intraday-only
holding.  A turnover-reduced CC variant (EMA halflife 5d of the forecasts) was specified before the first evaluation.
Diagram drill-downs: 12-1 momentum and 21d overnight/intraday sums split by session; LETF share and LETF-flow
reversal; pooled and asset-specific-slope (FE) LETF-flow regressions with a derangement placebo of the share series.
Placebo: shuffled training labels (ridge seeds 1-3, hgb seed 1; all targets; 2015-2026).
Importance: grouped permutation importance on the 2015-2026 OOS rows; ridge single-group / leave-one-group-out.

DATA NOTES: the first y3 build (18:59 UTC) had y3_daily_ret / y3_daily_ret_on NaN on every Monday / post-holiday
day since 2014-09 (weekend crypto rows broke pct_change / shift); it was fixed in the 19:10 rebuild.  This script
recomputes all returns from adjusted close / open / close on the NYSE calendar regardless, masks bad open prints
(open pinned at the high/low with offsetting >5 sigma overnight and intraday moves) and drops the partial 2026-12-30 bar.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N14_ml_benchmark_kitchen_sink.py [stage]
      stage in {features, fit_ridge, fit_hgb, fit_rf, fit_hgb_es, placebo, eval, all}; every stage caches under data/cache_N14/.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

EXP = "N14_ml_benchmark_kitchen_sink"
CACHE = ROOT / "data" / "cache_N14"
CACHE.mkdir(exist_ok=True)
T0 = time.time()

# ----------------------------------------------------------------------------- a-priori settings
END = pd.Timestamp("2026-12-29")          # 2026-12-30 is a partial (intraday) bar in the y3 build -> dropped
TRAIN_START = pd.Timestamp("1999-01-01")
TEST_YEARS = list(range(2008, 2027))
RF_TEST_YEARS = list(range(2015, 2027))   # the random forest is the slowest model: evaluation window only
PLACEBO_YEARS = list(range(2015, 2027))
EMBARGO = 5
WINSOR = 5.0
LAM_RIDGE = 1.0
HGB_PARAMS = dict(loss="squared_error", learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=2000,
                  l2_regularization=1.0, max_bins=63, early_stopping=False, random_state=0)
ES_YEARS = 2                              # hgb_es: last 2 training years = time-ordered validation block
ES_MAX_ITER = 200
HGB_ES_TEST_YEARS = list(range(2015, 2027))
RF_PARAMS = dict(n_estimators=60, max_depth=6, min_samples_leaf=2000, max_features=0.33, max_samples=0.2,
                 bootstrap=True, n_jobs=2, random_state=0)
PERIODS = {"oos_2008_2026": ("2008-01-01", "2026-12-31"), "2008_2014": ("2008-01-01", "2014-12-31"),
           "eval_2015_2026": ("2015-01-01", "2026-12-31"), "2015_2019": ("2015-01-01", "2019-12-31"),
           "2020_2026": ("2020-01-01", "2026-12-31")}

UNIV_CORE = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC",
             "SMH", "SOXX", "KRE", "XBI", "GDX", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "UUP", "EEM", "EFA",
             "FXI", "TQQQ", "UPRO", "SOXL", "TNA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO",
             "COIN", "MSTR"]
UNIV_EXTRA = ["MDY", "XOP", "IBB", "ITB", "XRT", "VNQ", "EWJ", "EWZ", "JNK", "TIP", "FXE", "FXY"]
UNIV = UNIV_CORE + UNIV_EXTRA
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
for _t in ["TQQQ", "UPRO", "SOXL", "TNA"]:
    CLASS[_t] = "letf"
for _t in ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "COIN", "MSTR"]:
    CLASS[_t] = "stock"
CLASSES = ["us_index", "sector", "bond", "commod_fx", "intl", "letf", "stock"]
LEVER = {"TQQQ": 3.0, "UPRO": 3.0, "SOXL": 3.0, "TNA": 3.0}
ETF_ONLY = [t for t in UNIV if CLASS[t] != "stock"]

# one-way cost in bp (half-spread + small impact; brief's ranges, mid-points) and annual borrow fee for shorts
COST_BP = {}
for _t in ["SPY", "QQQ", "IWM", "DIA"]:
    COST_BP[_t] = 0.75
for _t in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "TLT", "GLD", "AAPL", "MSFT", "NVDA", "AMZN",
           "META", "GOOGL", "TSLA", "AVGO"]:
    COST_BP[_t] = 1.5
for _t in ["XLRE", "XLC", "IEF", "HYG", "LQD", "EEM", "EFA", "SLV", "MDY", "VNQ", "TIP", "EWJ", "TQQQ", "UPRO", "SOXL",
           "TNA"]:
    COST_BP[_t] = 2.0
for _t in ["SMH", "FXI", "EWZ", "JNK", "USO"]:
    COST_BP[_t] = 3.0
for _t in ["COIN", "MSTR"]:
    COST_BP[_t] = 3.5
for _t in ["SOXX", "KRE", "XBI", "GDX", "UUP", "XOP", "IBB", "ITB", "XRT", "FXE", "FXY"]:
    COST_BP[_t] = 4.0
BORROW = {t: 0.003 for t in UNIV}
for _t in ["SMH", "SOXX", "KRE", "XBI", "GDX", "SLV", "USO", "UUP", "FXI", "EWZ", "XOP", "IBB", "ITB", "XRT", "FXE",
           "FXY"]:
    BORROW[_t] = 0.01
for _t in ["TQQQ", "UPRO", "TNA"]:
    BORROW[_t] = 0.03
BORROW["SOXL"] = 0.08
BORROW["COIN"] = 0.02
BORROW["MSTR"] = 0.02

# LETF forced-flow proxy: LETFs whose daily rebalancing trades the underlying (leverage from y3_meta)
LETF_ON = {"SPY": ["UPRO", "SPXU", "SSO", "SDS", "SPXL", "SPXS", "SH"], "QQQ": ["TQQQ", "SQQQ", "QLD", "QID", "PSQ"],
           "DIA": ["UDOW", "SDOW", "DDM", "DXD"], "IWM": ["TNA", "TZA", "UWM", "TWM", "RWM"], "MDY": ["MIDU", "MVV"],
           "SOXX": ["SOXL", "SOXS", "USD", "SSG"], "SMH": ["SOXL", "SOXS", "USD", "SSG"], "XLK": ["TECL", "TECS", "ROM"],
           "XLF": ["FAS", "FAZ", "UYG", "SKF"], "XLE": ["ERX", "ERY"], "XOP": ["GUSH", "DRIP"], "XBI": ["LABU", "LABD"],
           "XLV": ["CURE"], "XLRE": ["DRN", "DRV"], "VNQ": ["DRN", "DRV"], "ITB": ["NAIL"], "KRE": ["DPST"],
           "XRT": ["RETL"], "XLU": ["UTSL"], "XLY": ["WANT"], "GDX": ["NUGT", "DUST"], "FXI": ["YINN", "YANG"],
           "TLT": ["TMF", "TMV", "UBT", "TBT"], "GLD": ["UGL", "GLL"], "SLV": ["AGQ", "ZSL"], "USO": ["UCO", "SCO"],
           "TSLA": ["TSLL", "TSLQ", "TSLT", "TSLR", "TSLZ", "TSLS"],
           "NVDA": ["NVDL", "NVDU", "NVDX", "NVDQ", "NVDD", "NVD"], "AAPL": ["AAPU", "AAPD"], "AMZN": ["AMZU", "AMZD"],
           "MSFT": ["MSFU", "MSFD"], "GOOGL": ["GGLL", "GGLS"], "META": ["METU", "METD"], "COIN": ["CONL"],
           "MSTR": ["MSTU", "MSTX", "MSTZ"], "AVGO": ["AVL"]}
LETF_PROXY_OF = {"TQQQ": "QQQ", "UPRO": "SPY", "SOXL": "SOXX", "TNA": "IWM"}
LEV_BEFORE_2020_04 = {"ERX": 3.0, "ERY": -3.0, "GUSH": 3.0, "DRIP": -3.0, "NUGT": 3.0, "DUST": -3.0}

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
    "asset": [f"cls_{c}" for c in CLASSES] + ["lev"],
}
FEATS = [f for g in GROUPS.values() for f in g]
TARGETS = ["CC", "ON", "ID"]
IMPLS = {"CC": ["CC_s0", "CC_op", "CC_s1"], "ON": ["ON_s0", "ON_s1"], "ID": ["ID_s0", "ID_s1"]}
IMPLEMENTABLE = {"CC_s0": False, "CC_op": True, "CC_s1": True, "ON_s0": False, "ON_s1": True, "ID_s0": True,
                 "ID_s1": True}
MODELS = ["ridge", "hgb", "rf", "ens", "hgb_es"]


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================= 1. data + features
def build_panel():
    """Clean NYSE-calendar prices, 65 past-only features and 3 targets; long panel cached to parquet."""
    D = {k: core.load(f"y3_daily_{k}") for k in ["adjclose", "close", "open", "high", "low", "volume"]}
    spy = D["adjclose"]["SPY"]
    cal = spy.index[spy.notna() & (spy.index <= END)]
    # sanity: no day where the big ETFs trade but SPY is missing
    other = D["adjclose"][["QQQ", "IWM", "DIA"]].reindex(D["adjclose"].index)
    extra_days = other.index[other.notna().any(axis=1) & spy.isna() & (other.index <= END)]
    extra_days = extra_days[extra_days.dayofweek < 5]
    A = D["adjclose"].reindex(cal)
    C = D["close"].reindex(cal)
    O = D["open"].reindex(cal)
    H = D["high"].reindex(cal)
    Lo = D["low"].reindex(cal)
    V = D["volume"].reindex(cal)
    A, C, O = A.where(A > 0), C.where(C > 0), O.where(O > 0)
    R = A.pct_change(fill_method=None)
    RON = (O * A / C) / A.shift(1) - 1
    RID = C / O - 1
    # bad / stale open prints: open pinned at the day's high or low with offsetting >5 sigma overnight and intraday
    # moves and a small close-to-close move (LQD 2006, HYG/UUP 2007, FXY 2012 ...) -> open set to NaN
    s_prev = R.rolling(63, min_periods=40).std().shift(1)
    zon, zid, zr = RON / s_prev, RID / s_prev, R / s_prev
    pinned = (O == H) | (O == Lo)
    bad_open = pinned & (zon.abs() > 5) & (zid.abs() > 5) & (np.sign(zon) != np.sign(zid)) & (zr.abs() < 3)
    bad_list = []
    bo = bad_open[UNIV]
    for t in UNIV:
        for d in bo.index[bo[t].to_numpy()]:
            bad_list.append((str(d.date()), t))
    O = O.where(~bad_open)
    RON = (O * A / C) / A.shift(1) - 1
    RID = C / O - 1
    R, RON, RID = [X.where((X > -0.95) & (X < 3.0)) for X in (R, RON, RID)]

    U = UNIV
    r, ron, rid = R[U], RON[U], RID[U]
    a = A[U]
    lr = np.log1p(r)
    sig = r.rolling(63, min_periods=40).std().clip(lower=0.0015)
    F = {}
    for k in range(5):
        F[f"r{k}"] = r.shift(k) / sig
    rs = R["SPY"]
    rs_m = (r * 0).add(rs, axis=0)  # SPY return on the rows where asset i has a return
    cov = (r * rs_m).rolling(252, min_periods=126).mean() - r.rolling(252, min_periods=126).mean() * \
        rs_m.rolling(252, min_periods=126).mean()
    var = rs_m.rolling(252, min_periods=126).var(ddof=0)
    beta = cov / var
    F["idio0"] = (r - beta.mul(1.0) * rs_m) / sig
    F["on0"], F["id0"] = ron / sig, rid / sig
    F["on5"] = ron.rolling(5, min_periods=4).sum() / (sig * np.sqrt(5))
    F["id5"] = rid.rolling(5, min_periods=4).sum() / (sig * np.sqrt(5))
    F["on21"] = ron.rolling(21, min_periods=17).sum() / (sig * np.sqrt(21))
    F["id21"] = rid.rolling(21, min_periods=17).sum() / (sig * np.sqrt(21))
    for h, mp in [(5, 4), (21, 17), (63, 50), (252, 200)]:
        F[f"m{h}"] = lr.rolling(h, min_periods=mp).sum() / (sig * np.sqrt(h))
    F["m12_1"] = lr.shift(21).rolling(231, min_periods=180).sum() / (sig * np.sqrt(231))
    F["hi52"] = np.log(a / a.rolling(252, min_periods=126).max())
    sd21 = r.rolling(21, min_periods=17).std()
    F["vol21"] = np.log((sd21 * np.sqrt(252)).clip(lower=1e-4))
    F["vol63"] = np.log(sig * np.sqrt(252))
    F["volratio"] = np.log((r.rolling(5, min_periods=4).std() / sig).clip(lower=1e-3))
    hl = np.log(H[U] / Lo[U]).where((H[U] > 0) & (Lo[U] > 0))
    pk = np.sqrt((hl ** 2 / (4 * np.log(2))).rolling(21, min_periods=17).mean())
    F["range21"] = np.log((pk / sd21).clip(lower=1e-3))
    F["max21"] = r.rolling(21, min_periods=17).max() / sig
    F["skew63"] = r.rolling(63, min_periods=50).skew()
    DV = (C * V).where(V > 0)
    dvu = DV[U]
    F["abvol1"] = np.log(dvu / dvu.shift(1).rolling(21, min_periods=15).mean())
    F["abvol5"] = np.log(dvu.rolling(5, min_periods=4).mean() / dvu.shift(5).rolling(63, min_periods=40).mean())
    F["dvrank"] = dvu.rolling(21, min_periods=15).mean().rank(axis=1, pct=True)
    F["beta252"] = beta
    # market state (broadcast)
    vix = core.vix().reindex(cal).ffill(limit=3)
    v3 = D["close"]["^VIX3M"].reindex(cal)
    p3 = core.CBOE_RAW / "VIX3M_History.csv"
    if p3.exists():
        cb = core.cboe_csv("VIX3M")  # cut at core.CBOE_ROUND3_END
        cb.index = pd.to_datetime(cb["DATE"], format="%m/%d/%Y")
        v3 = v3.fillna(cb["CLOSE"].reindex(cal))
    v3 = v3.ffill(limit=3)
    lv = np.log(vix)
    mkt = {"vix": lv, "dvix1": lv.diff(), "dvix5": lv.diff(5), "vts": np.log(vix / v3),
           "vrp": vix / 100 - rs.rolling(21, min_periods=17).std() * np.sqrt(252)}
    # calendar of the TARGET day (deterministic; known in advance)
    cs = pd.Series(cal, index=cal)
    nxt = cs.shift(-1)
    nxt2 = cs.shift(-2)
    ym = cal.year * 100 + cal.month
    tdom = pd.Series(pd.Series(1, index=cal).groupby(ym).cumsum().values, index=cal)
    msize = pd.Series(pd.Series(1, index=cal).groupby(ym).transform("sum").values, index=cal)
    tdtm = msize - tdom
    tdom_n, tdtm_n = tdom.shift(-1), tdtm.shift(-1)
    fomc = set(pd.to_datetime(pd.read_csv(core.CLEAN / "fomc_dates.csv")["date"]))
    dow_n = nxt.dt.dayofweek
    gap_n = (nxt - cs).dt.days
    gap_after_n = (nxt2 - nxt).dt.days
    cal_f = {f"dow{k}": (dow_n == k).astype(float).where(nxt.notna()) for k in range(5)}
    cal_f.update({"tdom": tdom_n, "tdtm": tdtm_n, "tom": ((tdtm_n == 0) | (tdom_n <= 3)).astype(float).where(nxt.notna()),
                  "fomc": nxt.isin(fomc).astype(float).where(nxt.notna()),
                  "prefomc": nxt2.isin(fomc).astype(float).where(nxt2.notna()),
                  "preholiday": ((gap_after_n > 3) | ((gap_after_n > 1) & (dow_n != 4))).astype(float).where(nxt2.notna()),
                  "gapdays": gap_n.astype(float)})
    # cross-asset propagators
    cross = {}
    for X in ["SPY", "TLT", "UUP", "GLD"]:
        sx = R[X].rolling(63, min_periods=40).std()
        cross[f"x_{X}1"] = R[X] / sx
        cross[f"x_{X}5"] = R[X].rolling(5, min_periods=4).sum() / (sx * np.sqrt(5))
    btc = D["adjclose"]["BTC-USD"].dropna()
    btc_av = btc.copy()
    btc_av.index = btc_av.index + pd.Timedelta(days=1)   # UTC bar dated D closes 19:00/20:00 ET on D -> usable on D+1
    lvl = btc_av.reindex(btc_av.index.union(cal)).ffill().reindex(cal)
    lvl[cal < btc_av.index.min()] = np.nan
    b1 = lvl / lvl.shift(1) - 1
    sb = b1.rolling(63, min_periods=40).std()
    cross["x_BTC1"] = b1 / sb
    cross["x_BTC5"] = (lvl / lvl.shift(5) - 1) / (sb * np.sqrt(5))
    # LETF forced-flow proxy
    meta = pd.read_csv(core.CLEAN / "y3_meta.csv", index_col=0)
    DV21 = DV.rolling(21, min_periods=5).mean()
    share = pd.DataFrame(0.0, index=cal, columns=U)
    flow = pd.DataFrame(0.0, index=cal, columns=U)
    letf_cover = {}
    for u in U:
        base = LETF_PROXY_OF.get(u, u)
        ks = [k for k in LETF_ON.get(base, []) if k in DV21.columns]
        if not ks:
            continue
        num = pd.Series(0.0, index=cal)
        for k in ks:
            Lk = pd.Series(float(meta.loc[k, "leverage"]), index=cal)
            if k in LEV_BEFORE_2020_04:
                Lk[cal < pd.Timestamp("2020-04-01")] = LEV_BEFORE_2020_04[k]
            num = num + (Lk * (Lk - 1)) * DV21[k].fillna(0.0)
        # bounded "dollar-volume share": L(L-1)-weighted LETF $ volume / (that + underlying ETF/stock $ volume)
        sh = (num / (num + DV21[base])).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        share[u] = sh
        sb_ = R[base].rolling(63, min_periods=40).std().clip(lower=0.0015)
        flow[u] = (sh * R[base] / sb_).fillna(0.0)
        letf_cover[u] = ks
    F["letf_share"] = share
    F["letf_flow"] = flow
    # targets (vol-standardised; unwinsorised here)
    Y = {"CC": r.shift(-1) / sig, "ON": ron.shift(-1) / sig, "ID": rid.shift(-1) / sig}
    # eligibility
    cnt = r.notna().cumsum()
    elig = (sig.notna() & r.notna() & (cnt >= 63)).to_numpy(copy=True)
    elig &= (cal >= TRAIN_START)[:, None]
    T, N = elig.shape
    ti, ni = np.nonzero(elig)
    cols = {"date": cal[ti], "ticker": np.array(U)[ni], "tpos": ti.astype(np.int32), "npos": ni.astype(np.int32)}
    for f in FEATS:
        if f in F:
            arr = F[f].values
        elif f in mkt:
            arr = np.repeat(mkt[f].values[:, None], N, axis=1)
        elif f in cal_f:
            arr = np.repeat(cal_f[f].values.astype(float)[:, None], N, axis=1)
        elif f in cross:
            arr = np.repeat(cross[f].values[:, None], N, axis=1)
        elif f.startswith("cls_"):
            c = f[4:]
            arr = np.repeat(np.array([1.0 if CLASS[u] == c else 0.0 for u in U])[None, :], T, axis=0)
        elif f == "lev":
            arr = np.repeat(np.array([LEVER.get(u, 1.0) for u in U])[None, :], T, axis=0)
        else:
            raise KeyError(f)
        x = arr[ti, ni].astype(np.float64)
        x[~np.isfinite(x)] = np.nan
        cols[f] = x.astype(np.float32)
    for k, Yk in Y.items():
        cols[f"y_{k}"] = Yk.values[ti, ni].astype(np.float32)
    cols["sig"] = sig.values[ti, ni].astype(np.float32)
    panel = pd.DataFrame(cols)
    panel.to_parquet(CACHE / "panel.parquet")
    wide = {"r": r, "ron": ron, "rid": rid, "sig": sig, "dv": dvu}
    for k, X in wide.items():
        X.to_parquet(CACHE / f"wide_{k}.parquet")
    info = {"calendar": [str(cal.min().date()), str(cal.max().date()), int(len(cal))],
            "days_where_QQQ_IWM_DIA_trade_but_SPY_missing": [str(d.date()) for d in extra_days],
            "rows": int(len(panel)), "letf_cover": letf_cover,
            "first_eligible": {u: str(cal[ti[ni == j].min()].date()) for j, u in enumerate(U) if (ni == j).any()},
            "nan_share_by_feature": {f: round(float(np.isnan(cols[f]).mean()), 3) for f in FEATS}}
    info["bad_open_prints_masked"] = bad_list
    # check of the shared-panel bug (first y3 build, 18:59 UTC: NaN Mondays since 2014-09; fixed in the 19:10 rebuild)
    yr = core.load("y3_daily_ret")["SPY"]
    ya = D["adjclose"]["SPY"]
    bad = (ya.notna() & yr.isna() & (ya.index >= "2014-01-01") & (ya.index <= END))
    info["y3_daily_ret_bug"] = {"SPY_days_with_price_but_NaN_return_since_2014": int(bad.sum()),
                                "share_of_trading_days": round(float(bad.sum() / ((ya.index >= "2014-01-01") &
                                                                                ya.notna() & (ya.index <= END)).sum()), 3),
                                "weekday_counts": {int(k): int(v) for k, v in
                                                   pd.Series(bad[bad].index.dayofweek).value_counts().items()}}
    pd.Series(info, dtype=object).to_pickle(CACHE / "panel_info.pkl")
    log("panel", panel.shape, "assets", N, "days", T)
    return panel


def load_panel():
    p = CACHE / "panel.parquet"
    if not p.exists():
        return build_panel()
    return pd.read_parquet(p)


def load_wide():
    return {k: pd.read_parquet(CACHE / f"wide_{k}.parquet") for k in ["r", "ron", "rid", "sig", "dv"]}


# ============================================================================= 2. models
class RidgeZ:
    """Ridge on z-scored, clipped inputs (NaN -> 0 after standardisation); penalty lam per observation."""

    def __init__(self, lam=LAM_RIDGE):
        self.lam = lam

    def fit(self, X, y):
        self.mu = np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        Z = self._z(X)
        self.ybar = float(y.mean())
        n = len(y)
        G = Z.T @ Z
        self.G, self.b, self.n = G, Z.T @ (y - self.ybar), n
        self.w = np.linalg.solve(G + self.lam * n * np.eye(Z.shape[1]), self.b)
        return self

    def _z(self, X):
        Z = (X - self.mu) / self.sd
        Z = np.clip(Z, -5, 5)
        return np.nan_to_num(Z, nan=0.0).astype(np.float64)

    def predict(self, X):
        return self.ybar + self._z(X) @ self.w

    def subset_predict(self, X, idx):
        """Refit on a column subset using the cached Gram matrix (single-group / leave-one-group-out)."""
        idx = np.asarray(idx)
        G = self.G[np.ix_(idx, idx)]
        w = np.linalg.solve(G + self.lam * self.n * np.eye(len(idx)), self.b[idx])
        return self.ybar + self._z(X)[:, idx] @ w


class HGBEarlyStop:
    """HistGradientBoosting with TIME-ORDERED early stopping inside the training window (past-only): fit on all but
    the last ES_YEARS of the training window (minus the embargo), choose the number of trees that minimises the
    validation MSE (0 trees = constant forecast), then refit on the whole training window with that number."""

    def __init__(self):
        self.best_iter = None

    def fit(self, X, y, dates):
        from sklearn.ensemble import HistGradientBoostingRegressor
        cut = dates.max() - pd.DateOffset(years=ES_YEARS)
        inner = np.asarray(dates < cut - pd.Timedelta(days=7))
        val = np.asarray(dates >= cut)
        prm = dict(HGB_PARAMS, max_iter=ES_MAX_ITER)
        m = HistGradientBoostingRegressor(**prm).fit(X[inner], y[inner])
        base = float(np.mean((y[val] - y[inner].mean()) ** 2))
        losses = [float(np.mean((y[val] - p) ** 2)) for p in m.staged_predict(X[val])]
        k = int(np.argmin(losses))
        self.best_iter = k + 1 if losses[k] < base else 0
        self.val_gain = base - (losses[k] if self.best_iter else base)
        if self.best_iter == 0:
            self.const = float(y.mean())
            self.m = None
        else:
            self.m = HistGradientBoostingRegressor(**dict(HGB_PARAMS, max_iter=self.best_iter)).fit(X, y)
        return self

    def predict(self, X):
        if self.m is None:
            return np.full(X.shape[0], self.const)
        return self.m.predict(X)


def make_model(name):
    if name == "ridge":
        return RidgeZ()
    if name == "hgb_es":
        return HGBEarlyStop()
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(**HGB_PARAMS)
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**RF_PARAMS)
    raise ValueError(name)


def walk_forward(panel, model_name, target, years, placebo_seed=None, importance=False):
    """Annual expanding-window refits with an embargo; returns OOS predictions (+ permuted-group predictions)."""
    X = panel[FEATS].to_numpy(np.float32)
    y = panel[f"y_{target}"].to_numpy(np.float64)
    tpos = panel["tpos"].to_numpy()
    dates = pd.DatetimeIndex(panel["date"])
    yrs = dates.year.to_numpy()
    cal_years = {}
    for Y in years:
        m = yrs == Y
        if m.any():
            cal_years[Y] = int(tpos[m].min())
    pred = np.full(len(panel), np.nan)
    perm = {g: np.full(len(panel), np.nan) for g in GROUPS} if importance else None
    sub = {} if (importance and model_name == "ridge") else None
    if sub is not None:
        for g in GROUPS:
            sub[f"only_{g}"] = np.full(len(panel), np.nan)
            sub[f"drop_{g}"] = np.full(len(panel), np.nan)
    rng = np.random.default_rng(1000 + (placebo_seed or 0))
    gidx = {g: [FEATS.index(f) for f in fs] for g, fs in GROUPS.items()}
    fit_log = []
    for Y, p0 in cal_years.items():
        test = yrs == Y
        train = (tpos <= p0 - EMBARGO - 1) & np.isfinite(y)
        ytr = np.clip(y[train], -WINSOR, WINSOR)
        if placebo_seed is not None:
            ytr = rng.permutation(ytr)
        t1 = time.time()
        mdl = make_model(model_name)
        Xtr = X[train].astype(np.float64) if model_name == "ridge" else X[train]
        if model_name == "hgb_es":
            mdl.fit(Xtr, ytr, dates[train])
        else:
            mdl.fit(Xtr, ytr)
        Xte = X[test].astype(np.float64) if model_name == "ridge" else X[test]
        pred[test] = mdl.predict(Xte)
        if importance:
            for g, cidx in gidx.items():
                Xp = Xte.copy()
                pi = rng.permutation(Xp.shape[0])
                Xp[:, cidx] = Xp[pi][:, cidx]
                perm[g][test] = mdl.predict(Xp)
            if sub is not None:
                allidx = np.arange(len(FEATS))
                for g, cidx in gidx.items():
                    sub[f"only_{g}"][test] = mdl.subset_predict(Xte, cidx)
                    sub[f"drop_{g}"][test] = mdl.subset_predict(Xte, np.setdiff1d(allidx, cidx))
        rec = {"year": Y, "n_train": int(train.sum()), "n_test": int(test.sum()), "sec": round(time.time() - t1, 2)}
        if model_name == "hgb_es":
            rec["best_iter"] = int(mdl.best_iter)
            rec["val_mse_gain"] = float(mdl.val_gain)
        fit_log.append(rec)
    return pred, perm, sub, fit_log


def stage_fit(panel, model_name):
    years = {"rf": RF_TEST_YEARS, "hgb_es": HGB_ES_TEST_YEARS}.get(model_name, TEST_YEARS)
    for target in TARGETS:
        f = CACHE / f"pred_{model_name}_{target}.npz"
        if f.exists():
            log("cached", f.name)
            continue
        pred, perm, sub, fl = walk_forward(panel, model_name, target, years, importance=True)
        out = {"pred": pred}
        for g, v in perm.items():
            out[f"perm_{g}"] = v
        if sub:
            for k, v in sub.items():
                out[f"sub_{k}"] = v
        np.savez_compressed(f, **out)
        pd.DataFrame(fl).to_csv(CACHE / f"fitlog_{model_name}_{target}.csv", index=False)
        log("fit", model_name, target, "total sec", round(sum(x["sec"] for x in fl), 1))


def stage_placebo(panel):
    for model_name, seeds in [("ridge", [1, 2, 3]), ("hgb", [1])]:
        for target in TARGETS:
            for seed in seeds:
                f = CACHE / f"placebo_{model_name}_{target}_s{seed}.npz"
                if f.exists():
                    continue
                pred, _, _, fl = walk_forward(panel, model_name, target, PLACEBO_YEARS, placebo_seed=seed)
                np.savez_compressed(f, pred=pred)
                log("placebo", model_name, target, seed, round(sum(x["sec"] for x in fl), 1), "s")


# ============================================================================= 3. evaluation helpers
def wide_from_long(panel, v, cal, U):
    W = np.full((len(cal), len(U)), np.nan)
    m = np.isfinite(v)
    W[panel["tpos"].to_numpy()[m], panel["npos"].to_numpy()[m]] = v[m]
    return pd.DataFrame(W, index=cal, columns=U)


def daily_ic(P, Y, min_assets=10):
    """Daily Spearman IC between predictions P (formation date) and realised standardised returns Y (same index)."""
    m = P.notna() & Y.notna()
    Pm = P.where(m)
    spread = (Pm.max(axis=1) - Pm.min(axis=1)).abs()
    ok = (m.sum(axis=1) >= min_assets) & (spread > 1e-9 * (1 + Pm.abs().max(axis=1)))  # date-level-only forecasts -> no IC
    a = Pm.rank(axis=1)
    b = Y.where(m).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return ic[ok].dropna()


def r2_stats(P, Y, a, b):
    """Pooled OOS R2 vs a zero forecast and cross-sectionally demeaned R2, on vol-standardised returns."""
    P, Y = P.loc[a:b], Y.loc[a:b]
    m = P.notna() & Y.notna()
    P, Y = P.where(m), Y.where(m)
    sse_d = ((Y - P) ** 2).sum(axis=1)
    sst_d = (Y ** 2).sum(axis=1)
    keep = m.sum(axis=1) > 0
    r2 = 1 - sse_d[keep].sum() / sst_d[keep].sum()
    Pc, Yc = P.sub(P.mean(axis=1), axis=0), Y.sub(Y.mean(axis=1), axis=0)
    r2cs = 1 - ((Yc - Pc) ** 2).sum().sum() / (Yc ** 2).sum().sum()
    d = (sst_d - sse_d)[keep]  # daily MSE improvement over zero forecast (Diebold-Mariano style)
    Yw = Y.clip(-WINSOR, WINSOR)
    r2w = 1 - ((Yw - P) ** 2).sum().sum() / (Yw ** 2).sum().sum()
    return {"r2_pct": 100 * float(r2), "r2_t": core.nw_tstat(d), "r2_winsor_pct": 100 * float(r2w),
            "r2_cs_pct": 100 * float(r2cs)}


def xs_weights(P, sig, universe=None, min_assets=10):
    if universe is not None:
        P = P[universe]
        sig = sig[universe]
    Rk = P.rank(axis=1)
    Rk = Rk.sub(Rk.mean(axis=1), axis=0)
    W = Rk / sig
    W = W.div((W.abs() * sig).sum(axis=1), axis=0) * 0.01
    # a date with a constant (tied) forecast is a FLAT day (zero weights), not a missing day
    W = W.where(~(W.isna() & P.notna() & sig.notna()), 0.0)
    W[P.notna().sum(axis=1) < min_assets] = np.nan
    return W


def ts_weights(P, sig, universe=None, kind="sign"):
    if universe is not None:
        P = P[universe]
        sig = sig[universe]
    if kind == "sign":
        S = np.sign(P)
    elif kind == "long":
        S = P.notna().astype(float).where(P.notna())
    elif kind == "longflat":
        S = (P > 0).astype(float).where(P.notna())
    else:
        raise ValueError(kind)
    n = P.notna().sum(axis=1).replace(0, np.nan)
    return S.div(sig).div(n, axis=0) * 0.01


class Evaluator:
    def __init__(self, wide, cal):
        self.cal = cal
        r, ron, rid, sig = wide["r"], wide["ron"], wide["rid"], wide["sig"]
        self.sig = sig
        oo = (1 + rid.shift(-1)) * (1 + ron.shift(-2)) - 1
        self.fwd = {"CC_s0": (r.shift(-1), 1, "hold"), "CC_op": (oo, 1, "hold"), "CC_s1": (r.shift(-2), 2, "hold"),
                    "ON_s0": (ron.shift(-1), 1, "rt_on"), "ON_s1": (ron.shift(-2), 2, "rt_on"),
                    "ID_s0": (rid.shift(-1), 1, "rt_id"), "ID_s1": (rid.shift(-2), 2, "rt_id")}
        cs = pd.Series(cal, index=cal)
        self.gap = {1: (cs.shift(-1) - cs).dt.days, 2: (cs.shift(-2) - cs.shift(-1)).dt.days}
        self.cost = pd.Series(COST_BP) / 1e4
        self.borrow = pd.Series(BORROW)
        self.lab = {1: cs.shift(-1), 2: cs.shift(-2)}
        rf = core.factors("d")["RF"]
        self.rf = rf.reindex(cal).ffill()  # French daily T-bill (per trading day); ffilled after its last date

    def run(self, W, impl):
        Rf, lag, kind = self.fwd[impl]
        cols = W.columns
        Rf = Rf[cols]
        W = W.where(Rf.notna())
        active = W.notna().any(axis=1)
        Wz = W.fillna(0.0)
        gross = (Wz * Rf.fillna(0.0)).sum(axis=1)
        c = self.cost.reindex(cols).values
        b = self.borrow.reindex(cols).values
        if kind == "hold":
            dW = Wz.diff().abs()
            dW.iloc[0] = Wz.iloc[0].abs()
            to = dW.sum(axis=1)
            tc = (dW * c).sum(axis=1)
            gap = self.gap[2 if impl == "CC_s1" else 1]
            bor = ((-Wz).clip(lower=0) * b).sum(axis=1) * gap / 365.0
        else:
            to = 2 * Wz.abs().sum(axis=1)
            tc = 2 * (Wz.abs() * c).sum(axis=1)
            if kind == "rt_on":
                gap = self.gap[2 if impl == "ON_s1" else 1]
                bor = ((-Wz).clip(lower=0) * b).sum(axis=1) * gap / 365.0
            else:
                bor = 0.0 * to
        lab = self.lab[1 if impl == "CC_op" else lag]
        # excess of financing: positions held overnight are financed at RF (shorts earn RF); intraday positions are not
        if kind == "rt_id":
            fin = 0.0 * gross
        else:
            rf_lab = pd.Series(self.rf.reindex(pd.DatetimeIndex(lab.values)).values, index=lab.index)
            fin = rf_lab.fillna(0.0) * Wz.sum(axis=1)
        gross = gross - fin
        df = pd.DataFrame({"gross": gross, "tc": tc, "bor": bor, "to": to, "lab": lab, "netexp": Wz.sum(axis=1),
                           "grossexp": Wz.abs().sum(axis=1)})
        df = df[active & df["lab"].notna()]
        df.index = pd.DatetimeIndex(df.pop("lab"))
        df["net"] = df["gross"] - df["tc"] - df["bor"]
        return df


def summarize(df, a, b, alpha=True):
    x = df.loc[a:b]
    if len(x) < 60:
        return None
    g, n = x["gross"], x["net"]
    out = {"n": int(len(x)), "sr_gross": float(g.mean() / g.std() * np.sqrt(252)) if g.std() > 0 else np.nan,
           "sr_net": float(n.mean() / n.std() * np.sqrt(252)) if n.std() > 0 else np.nan,
           "t_gross": core.nw_tstat(g), "t_net": core.nw_tstat(n),
           "mean_gross_ann_pct_at10vol": float(g.mean() * 252 / (g.std() * np.sqrt(252)) * 10) if g.std() > 0 else np.nan,
           "turnover": float(x["to"].mean()),
           "net_exposure_over_gross": float(x["netexp"].mean() / x["grossexp"].mean()) if x["grossexp"].mean() > 0 else np.nan,
           "breakeven_bps": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else np.nan,
           "cost_drag_ann_pct_at10vol": float((x["tc"] + x["bor"]).mean() * 252 / (g.std() * np.sqrt(252)) * 10)
           if g.std() > 0 else np.nan}
    sc = 0.10 / (n.std() * np.sqrt(252)) if n.std() > 0 else 1.0
    cum = (1 + sc * n).cumprod()
    out["max_dd_net_at10vol_pct"] = float(100 * (cum / cum.cummax() - 1).min())
    if alpha:
        fa = core.factor_alpha(g, "d")
        out["alpha_gross_ann_pct_at10vol"] = float(fa["alpha_ann"] / (g.std() * np.sqrt(252)) * 10) \
            if np.isfinite(fa.get("alpha_ann", np.nan)) else np.nan
        out["alpha_t"] = fa.get("alpha_t", np.nan)
        out["betas"] = fa.get("betas")
    return out


def incremental(df, base_dfs, a, b, col="gross"):
    """Alpha t of strategy returns over baseline strategy returns + FF5+UMD+STR (daily, NW)."""
    y = df[col].loc[a:b].rename("y")
    Xs = [bd[col].loc[a:b].rename(k) for k, bd in base_dfs.items()]
    F = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    d = pd.concat([y] + Xs + [F], axis=1, join="inner").dropna()
    if len(d) < 100:
        return {"alpha_t": np.nan}
    X = sm.add_constant(d.drop(columns="y"))
    lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    m = sm.OLS(d["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann_pct_at10vol": float(m.params["const"] * 252 / (d["y"].std() * np.sqrt(252)) * 10),
            "alpha_t": float(m.tvalues["const"]), "n": int(len(d)),
            "betas": {k: round(float(m.params[k]), 3) for k in base_dfs}}


def first_days_share(df, k=3, col="gross"):
    """Share of gross P&L earned on the first k trading days of each month (turn-of-month concentration)."""
    x = df[col]
    if len(x) == 0 or x.sum() == 0:
        return np.nan
    ym = x.index.year * 100 + x.index.month
    rank = pd.Series(1, index=x.index).groupby(ym).cumsum()
    return float(x[rank.values <= k].sum() / x.sum())


# ============================================================================= 4. evaluation stage
def stage_eval(panel):
    wide = load_wide()
    cal, U = wide["r"].index, list(wide["r"].columns)
    ev = Evaluator(wide, cal)
    sig = wide["sig"]
    Ystd = {"CC": wide["r"].shift(-1) / sig, "ON": wide["ron"].shift(-1) / sig, "ID": wide["rid"].shift(-1) / sig}
    Ystd1 = {k: v.shift(-1) for k, v in Ystd.items()}  # skip-1 realised targets
    res = {"config": {"universe": UNIV, "universe_core_from_brief": UNIV_CORE, "universe_extra": UNIV_EXTRA,
                      "classes": CLASS, "cost_bp_one_way": COST_BP, "borrow_annual": BORROW,
                      "features": GROUPS, "n_features": len(FEATS), "targets": TARGETS,
                      "hgb": HGB_PARAMS, "rf": RF_PARAMS, "ridge_lambda_per_obs": LAM_RIDGE, "embargo_days": EMBARGO,
                      "winsor_train": WINSOR, "train_start": str(TRAIN_START.date()), "test_years": TEST_YEARS,
                      "rf_test_years": RF_TEST_YEARS, "placebo_years": PLACEBO_YEARS, "end": str(END.date()),
                      "implementations": IMPLS, "implementable": IMPLEMENTABLE, "periods": PERIODS}}
    info = pd.read_pickle(CACHE / "panel_info.pkl").to_dict()
    res["panel_info"] = info
    # ---------------- load predictions
    preds, perms, subs = {}, {}, {}
    for mname in ["ridge", "hgb", "rf", "hgb_es"]:
        for tg in TARGETS:
            f = CACHE / f"pred_{mname}_{tg}.npz"
            if not f.exists():
                log("missing", f.name)
                continue
            z = np.load(f)
            preds[(mname, tg)] = wide_from_long(panel, z["pred"], cal, U)
            perms[(mname, tg)] = {g: wide_from_long(panel, z[f"perm_{g}"], cal, U) for g in GROUPS if f"perm_{g}" in z}
            subs[(mname, tg)] = {k[4:]: wide_from_long(panel, z[k], cal, U) for k in z.files if k.startswith("sub_")}
    def past_rms_scale(P):
        """Divide forecasts by their expanding (past-only, pooled) RMS so that models with different dispersion
        get equal weight in the ensemble; the sign of each forecast is preserved."""
        ss = (P ** 2).sum(axis=1).cumsum().shift(1)
        nn = P.notna().sum(axis=1).cumsum().shift(1)
        rms = np.sqrt(ss / nn.replace(0, np.nan))
        rms = rms.where(nn >= 2000)  # at least ~2000 past forecasts
        return P.div(rms, axis=0), rms

    for tg in TARGETS:
        ps = [preds[(m, tg)] for m in ["ridge", "hgb", "rf"] if (m, tg) in preds]
        if len(ps) == 3:
            # ensemble on the common (rf) window: average of the three RMS-normalised model forecasts, rescaled to
            # return units by the average past RMS (so that R2 is meaningful)
            zr = [past_rms_scale(P) for P in ps]
            zbar = (zr[0][0] + zr[1][0] + zr[2][0]) / 3.0
            rbar = (zr[0][1] + zr[1][1] + zr[2][1]) / 3.0
            preds[("ens", tg)] = zbar.mul(rbar, axis=0)
    placebo = {}
    for mname in ["ridge", "hgb"]:
        for tg in TARGETS:
            for s in [1, 2, 3]:
                f = CACHE / f"placebo_{mname}_{tg}_s{s}.npz"
                if f.exists():
                    placebo[(mname, tg, s)] = wide_from_long(panel, np.load(f)["pred"], cal, U)

    # ---------------- forecast accuracy: OOS R2, rank IC
    acc = {}
    ic_year = {}
    for (mname, tg), P in preds.items():
        acc.setdefault(mname, {})[tg] = {}
        for pk, (a, b) in PERIODS.items():
            Pp = P.loc[a:b]
            if Pp.notna().sum().sum() < 1000:
                continue
            st = r2_stats(P, Ystd[tg], a, b)
            ic0 = daily_ic(Pp, Ystd[tg].loc[a:b])
            ic1 = daily_ic(Pp, Ystd1[tg].loc[a:b])
            st.update({"ic_mean": float(ic0.mean()), "ic_t": core.nw_tstat(ic0), "ic_skip1_mean": float(ic1.mean()),
                       "ic_skip1_t": core.nw_tstat(ic1), "n_days": int(len(ic0)),
                       "pred_mean": float(np.nanmean(Pp.values)), "pred_sd": float(np.nanstd(Pp.values)),
                       "frac_pred_positive": float(np.nanmean(Pp.values > 0))})
            acc[mname][tg][pk] = st
        ic0 = daily_ic(P, Ystd[tg])
        ic_year[(mname, tg)] = ic0.groupby(ic0.index.year).mean()
    res["accuracy"] = acc
    plac_acc = {}
    for (mname, tg, s), P in placebo.items():
        a, b = PERIODS["eval_2015_2026"]
        st = r2_stats(P, Ystd[tg], a, b)
        ic0 = daily_ic(P.loc[a:b], Ystd[tg].loc[a:b])
        st.update({"ic_mean": float(ic0.mean()), "ic_t": core.nw_tstat(ic0)})
        plac_acc[f"{mname}_{tg}_seed{s}"] = st
    res["placebo_accuracy_2015_2026"] = plac_acc
    log("accuracy done")

    # ---------------- strategies
    strategies = {}
    dfs = {}

    def add(name, W, impl, meta):
        df = ev.run(W, impl)
        dfs[name] = df
        rec = {"impl": impl, "implementable": IMPLEMENTABLE[impl], **meta}
        for pk, (a, b) in PERIODS.items():
            s = summarize(df, a, b, alpha=pk in ("oos_2008_2026", "eval_2015_2026", "2008_2014"))
            if s is not None:
                rec[pk] = s
        rec["first3days_share_eval"] = first_days_share(df.loc["2015":], 3)
        strategies[name] = rec
        return df

    # baselines (diagram lower orders), computed on the same universe/costs
    pan = {f: wide_from_long(panel, panel[f].to_numpy(np.float64), cal, U) for f in ["m12_1", "r0", "m5", "m252"]}
    elig = pan["r0"].notna()
    base_specs = {
        "B_XSmom12_1": (lambda: xs_weights(pan["m12_1"], sig), ["CC_s0", "CC_op", "CC_s1"]),
        "B_XSrev1d": (lambda: xs_weights(-pan["r0"], sig), ["CC_s0", "CC_op", "CC_s1", "ON_s0", "ID_s0"]),
        "B_XSrev5d": (lambda: xs_weights(-pan["m5"], sig), ["CC_s0", "CC_op", "CC_s1"]),
        "B_TSmom12": (lambda: ts_weights(pan["m252"], sig), ["CC_s0", "CC_op", "CC_s1"]),
        "B_RPlong": (lambda: ts_weights(pan["r0"].where(elig, np.nan) * 0 + 1, sig, kind="long"),
                     ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
    }
    for bname, (fn, impls) in base_specs.items():
        W = fn()
        for impl in impls:
            add(f"{bname}|{impl}", W, impl, {"kind": "baseline"})
    # EW long and single-asset benchmarks
    W_ew = elig.astype(float).where(elig)
    W_ew = W_ew.div(W_ew.sum(axis=1), axis=0)
    add("B_EWlong|CC_s0", W_ew, "CC_s0", {"kind": "baseline"})
    W_spy = pd.DataFrame(np.nan, index=cal, columns=U)
    W_spy["SPY"] = 1.0
    for impl in ["CC_s0", "ON_s0", "ID_s0"]:
        add(f"B_SPY|{impl}", W_spy[["SPY"]], impl, {"kind": "baseline"})
    s2 = (wide["r"]["SPY"].rolling(63, min_periods=40).var())
    lev = (s2.expanding(252).mean() / s2).clip(upper=3.0)
    W_vm = W_spy[["SPY"]].copy()
    W_vm["SPY"] = lev
    add("B_SPYvolman|CC_s1", W_vm, "CC_s1", {"kind": "baseline"})
    log("baselines done")

    # drill-down: single-feature "diagram carriers" (no fitting) -- which feature carries the ML signal?
    for f in ["letf_share", "letf_flow", "on21", "id21"]:
        pan[f] = wide_from_long(panel, panel[f].to_numpy(np.float64), cal, U)
    covered = pan["letf_share"] > 0
    drill_specs = {
        "D_XSmom12_1": (xs_weights(pan["m12_1"], sig), ["ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
        "D_XSon21": (xs_weights(pan["on21"], sig), ["ON_s0", "ON_s1"]),
        "D_XSid21": (xs_weights(pan["id21"], sig), ["ID_s0", "ID_s1"]),
        "D_XSletf_share": (xs_weights(pan["letf_share"], sig), ["CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
        "D_XSletf_flow_rev": (xs_weights(-pan["letf_flow"], sig), ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
        "D_TSletf_flow_rev": (ts_weights(-pan["letf_flow"].where(covered), sig), ["CC_s0", "CC_s1", "ON_s0", "ON_s1",
                                                                                  "ID_s0"]),
        "D_TSrev1d_covered": (ts_weights(-pan["r0"].where(covered), sig), ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0"]),
    }
    for dname, (W, impls) in drill_specs.items():
        for impl in impls:
            add(f"{dname}|{impl}", W, impl, {"kind": "drilldown"})
    # pooled panel regression: does the LETF interaction share x r add to r alone? (date-clustered SEs)
    pooled = {}
    for tg in TARGETS:
        for pk in ["oos_2008_2026", "eval_2015_2026"]:
            a, b = PERIODS[pk]
            d = panel[(panel["date"] >= a) & (panel["date"] <= b)][["date", "r0", "letf_flow", "letf_share",
                                                                    f"y_{tg}"]].dropna()
            d = d[d["letf_share"] > 0]
            yv = d[f"y_{tg}"].clip(-WINSOR, WINSOR)
            X = sm.add_constant(d[["r0", "letf_flow", "letf_share"]].astype(float))
            mfit = sm.OLS(yv.astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]})
            pooled[f"{tg}_{pk}"] = {"coef": {k: float(v) for k, v in mfit.params.items()},
                                    "t": {k: float(v) for k, v in mfit.tvalues.items()}, "n": int(len(d))}
    res["letf_pooled_regression"] = pooled
    # robustness: asset-specific reversal slopes + intercepts (flow identified by within-asset time variation of the
    # LETF share), subperiods, and a placebo that assigns each covered asset ANOTHER covered asset's share series
    shares_w = pan["letf_share"]
    cov_cols = [j for j, u in enumerate(U) if (shares_w[u] > 0).any()]
    rng_pl = np.random.default_rng(7)

    def letf_fe_reg(d, tg, share_vals):
        yv = d[f"y_{tg}"].clip(-WINSOR, WINSOR).to_numpy(float)
        r0v = d["r0"].to_numpy(float)
        flow = share_vals * r0v
        codes, uniq = pd.factorize(d["ticker"])
        cols = [flow, share_vals]
        for j in range(len(uniq)):
            mj = (codes == j).astype(float)
            cols.append(mj * r0v)
            cols.append(mj)
        X = np.column_stack(cols)
        mfit = sm.OLS(yv, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]})
        return float(mfit.params[0]), float(mfit.tvalues[0])

    letf_rob = {}
    for tg in TARGETS:
        for pk, (a, b) in {"oos_2008_2026": PERIODS["oos_2008_2026"], "2008_2014": PERIODS["2008_2014"],
                           "eval_2015_2026": PERIODS["eval_2015_2026"], "2020_2026": PERIODS["2020_2026"]}.items():
            d = panel[(panel["date"] >= a) & (panel["date"] <= b)][["date", "ticker", "tpos", "npos", "r0",
                                                                    "letf_share", f"y_{tg}"]].dropna()
            d = d[d["letf_share"] > 0]
            c_act, t_act = letf_fe_reg(d, tg, d["letf_share"].to_numpy(float))
            rec = {"flow_coef": c_act, "flow_t": t_act, "n": int(len(d))}
            if tg == "ID" or pk == "eval_2015_2026":
                tpl = []
                for _ in range(40 if tg == "ID" else 20):
                    while True:
                        perm = rng_pl.permutation(cov_cols)
                        if not np.any(perm == np.array(cov_cols)):
                            break
                    mp = np.arange(len(U))
                    mp[cov_cols] = perm
                    sh_pl = shares_w.to_numpy()[d["tpos"].to_numpy(), mp[d["npos"].to_numpy()]]
                    tpl.append(letf_fe_reg(d, tg, np.nan_to_num(sh_pl))[1])
                tpl = np.array(tpl)
                rec.update({"placebo_t_mean": float(tpl.mean()), "placebo_t_sd": float(tpl.std()),
                            "placebo_frac_t_below_actual": float(np.mean(tpl <= t_act)), "n_placebo": int(len(tpl))})
            letf_rob[f"{tg}_{pk}"] = rec
    res["letf_fe_regression"] = letf_rob
    log("letf regressions done")

    model_list = [m for m in MODELS if any((m, tg) in preds for tg in TARGETS)]
    for mname in model_list:
        for tg in TARGETS:
            if (mname, tg) not in preds:
                continue
            P = preds[(mname, tg)]
            for sname, W in [("XS", xs_weights(P, sig)), ("TS", ts_weights(P, sig))]:
                for impl in IMPLS[tg]:
                    add(f"{mname}|{tg}|{sname}|{impl}", W, impl, {"kind": "ml", "model": mname, "target": tg,
                                                                  "strategy": sname})
            # ETF-only sub-universe (selection-bias check) on the implementable versions
            for sname, W in [("XS", xs_weights(P, sig, ETF_ONLY)), ("TS", ts_weights(P, sig, ETF_ONLY))]:
                for impl in IMPLS[tg]:
                    if IMPLEMENTABLE[impl]:
                        add(f"{mname}|{tg}|{sname}_etf|{impl}", W, impl,
                            {"kind": "ml_etf_only", "model": mname, "target": tg, "strategy": sname})
            # turnover-reduced CC version: EMA (halflife 5d) of the forecasts
            if tg == "CC":
                Ps = P.ewm(halflife=5, min_periods=1).mean().where(P.notna())
                for sname, W in [("XS", xs_weights(Ps, sig)), ("TS", ts_weights(Ps, sig))]:
                    for impl in ["CC_op", "CC_s1"]:
                        add(f"{mname}|{tg}|{sname}_ema5|{impl}", W, impl,
                            {"kind": "ml_smoothed", "model": mname, "target": tg, "strategy": sname})
    # placebo strategies
    plac_str = {}
    for (mname, tg, s), P in placebo.items():
        for sname, W in [("XS", xs_weights(P, sig)), ("TS", ts_weights(P, sig))]:
            for impl in IMPLS[tg]:
                df = ev.run(W, impl)
                a, b = PERIODS["eval_2015_2026"]
                sm_ = summarize(df, a, b, alpha=False)
                plac_str[f"{mname}|{tg}|{sname}|{impl}|seed{s}"] = {k: sm_[k] for k in ["sr_gross", "sr_net", "t_gross"]}
    res["placebo_strategies_2015_2026"] = plac_str
    log("strategies done", len(strategies))

    # ---------------- incremental alpha over the lower-order diagrams
    inc = {}
    base_for = {"CC_s0": ["B_XSmom12_1|CC_s0", "B_XSrev1d|CC_s0", "B_XSrev5d|CC_s0", "B_TSmom12|CC_s0", "B_RPlong|CC_s0"],
                "CC_op": ["B_XSmom12_1|CC_op", "B_XSrev1d|CC_op", "B_XSrev5d|CC_op", "B_TSmom12|CC_op"],
                "CC_s1": ["B_XSmom12_1|CC_s1", "B_XSrev1d|CC_s1", "B_XSrev5d|CC_s1", "B_TSmom12|CC_s1", "B_RPlong|CC_s1",
                          "B_SPYvolman|CC_s1"],
                "ON_s0": ["B_RPlong|ON_s0", "B_XSrev1d|ON_s0", "B_SPY|ON_s0", "D_XSmom12_1|ON_s0", "D_XSon21|ON_s0",
                          "D_XSletf_share|ON_s0"],
                "ON_s1": ["B_RPlong|ON_s1", "D_XSmom12_1|ON_s1", "D_XSon21|ON_s1", "D_XSletf_share|ON_s1"],
                "ID_s0": ["B_RPlong|ID_s0", "B_XSrev1d|ID_s0", "B_SPY|ID_s0", "D_XSmom12_1|ID_s0",
                          "D_XSletf_flow_rev|ID_s0", "D_XSletf_share|ID_s0"],
                "ID_s1": ["B_RPlong|ID_s1", "D_XSmom12_1|ID_s1", "D_XSletf_flow_rev|ID_s1", "D_XSletf_share|ID_s1"]}
    for name, rec in strategies.items():
        if rec["kind"] == "baseline":
            continue
        impl = rec["impl"]
        if rec["kind"] == "drilldown":   # drill-downs are judged against the B_ (lower-order) baselines only
            bases = {k: dfs[k] for k in base_for[impl] if k in dfs and k.startswith("B_") and k != name}
        else:
            bases = {k: dfs[k] for k in base_for[impl] if k in dfs}
        inc[name] = {pk: incremental(dfs[name], bases, *PERIODS[pk]) for pk in ["oos_2008_2026", "eval_2015_2026"]}
    res["incremental_alpha"] = inc
    log("incremental done")

    # ---------------- feature (diagram) importance on 2015-2026
    a, b = PERIODS["eval_2015_2026"]
    imp = {}
    for (mname, tg), pg in perms.items():
        P = preds[(mname, tg)].loc[a:b]
        Yt = Ystd[tg].loc[a:b]
        base_ic = daily_ic(P, Yt).mean()
        base_r2 = r2_stats(P, Ystd[tg], a, b)["r2_pct"]
        Wb = ts_weights(P, sig.loc[a:b])
        base_ts = ev.run(Wb.reindex(cal), IMPLS[tg][0])["gross"].loc[a:b]
        d = {}
        for g, Pg in pg.items():
            Pg = Pg.loc[a:b]
            icg = daily_ic(Pg, Yt).mean()
            r2g = r2_stats(Pg, Ystd[tg], a, b)["r2_pct"]
            tsg = ev.run(ts_weights(Pg, sig.loc[a:b]).reindex(cal), IMPLS[tg][0])["gross"].loc[a:b]
            d[g] = {"d_ic": float(base_ic - icg), "d_r2_pct": float(base_r2 - r2g),
                    "d_ts_sr": float(base_ts.mean() / base_ts.std() * np.sqrt(252) - tsg.mean() / tsg.std() * np.sqrt(252))}
        imp[f"{mname}_{tg}"] = {"base_ic": float(base_ic), "base_r2_pct": float(base_r2), "groups": d}
    res["permutation_importance_2015_2026"] = imp
    sub_res = {}
    for (mname, tg), sd in subs.items():
        if not sd:
            continue
        out = {}
        for k, Pk in sd.items():
            for pk in ["oos_2008_2026", "eval_2015_2026"]:
                a2, b2 = PERIODS[pk]
                icv = daily_ic(Pk.loc[a2:b2], Ystd[tg].loc[a2:b2])
                r2v = r2_stats(Pk, Ystd[tg], a2, b2)
                dts = ev.run(ts_weights(Pk, sig), IMPLS[tg][0])
                dxs = ev.run(xs_weights(Pk, sig), IMPLS[tg][0])
                sts, sxs = summarize(dts, a2, b2, alpha=False), summarize(dxs, a2, b2, alpha=False)
                out.setdefault(k, {})[pk] = {"ic": float(icv.mean()), "ic_t": core.nw_tstat(icv), "r2_pct": r2v["r2_pct"],
                                             "ts_sr_gross_" + IMPLS[tg][0]: sts["sr_gross"] if sts else np.nan,
                                             "xs_sr_gross_" + IMPLS[tg][0]: sxs["sr_gross"] if sxs else np.nan}
        sub_res[f"{mname}_{tg}"] = out
    res["ridge_group_ablation"] = sub_res
    # ridge coefficients of the last refit are not stored; report mean ridge-implied linear map via subsets instead
    log("importance done")

    res["strategies"] = strategies
    res["ic_by_year"] = {f"{m}_{t}": {int(k): float(v) for k, v in s.items()} for (m, t), s in ic_year.items()}
    n_var = sum(1 for r_ in strategies.values() if r_["kind"].startswith("ml"))
    res["n_variants"] = {"ml_strategy_definitions": n_var,
                         "baselines": sum(1 for r_ in strategies.values() if r_["kind"] == "baseline"),
                         "drilldown_strategies": sum(1 for r_ in strategies.values() if r_["kind"] == "drilldown"),
                         "model_target_fits": len(preds), "placebo_fits": len(placebo)}
    return res, dfs, ic_year, placebo, preds, Ystd


def make_figures(res, dfs, ic_year):
    # 1. IC by year
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, tg in zip(axes, TARGETS):
        for m, c in zip(["ridge", "hgb", "rf", "ens"], ["C0", "C1", "C2", "k"]):
            s = ic_year.get((m, tg))
            if s is not None:
                ax.plot(s.index, s.values, marker="o", ms=3, color=c, label=m)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"rank IC by year, target {tg}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N14_ic_by_year.png", dpi=120)
    plt.close(fig)
    # 2. importance
    imp = res["permutation_importance_2015_2026"]
    keys = [k for k in imp if k.split("_")[0] in ("hgb", "ridge", "rf")]
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(10, 9))
    for ax, tg in zip(axes, TARGETS):
        ks = [k for k in keys if k.endswith("_" + tg)]
        width = 0.8 / max(len(ks), 1)
        gs = list(GROUPS)
        for j, k in enumerate(ks):
            vals = [imp[k]["groups"][g]["d_ic"] * 100 for g in gs]
            ax.bar(np.arange(len(gs)) + j * width, vals, width, label=k)
        ax.set_xticks(np.arange(len(gs)) + 0.4 - width / 2)
        ax.set_xticklabels(gs, fontsize=8)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_ylabel("IC drop x100")
        ax.set_title(f"grouped permutation importance (2015-2026), target {tg}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N14_importance.png", dpi=120)
    plt.close(fig)
    # 3. cumulative gross and net returns (each scaled to 10% vol), 2015-2026
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=False)
    show = ["ens|CC|XS|CC_op", "ridge|CC|TS|CC_op", "ens|ON|XS|ON_s1", "ridge|ID|XS|ID_s0", "D_XSmom12_1|ON_s1",
            "D_XSletf_flow_rev|ID_s0", "B_RPlong|CC_s1", "B_TSmom12|CC_s1", "B_XSmom12_1|CC_s1", "B_SPY|ON_s0"]
    for ax, col in zip(axes, ["gross", "net"]):
        for k in show:
            if k in dfs:
                x = dfs[k][col].loc["2015":]
                sdv = dfs[k]["gross"].loc["2015":].std()
                if len(x) and sdv > 0:
                    sc = 0.10 / (sdv * np.sqrt(252))
                    ax.plot((1 + sc * x).cumprod(), label=k, lw=1.1 if k.startswith(("B_", "D_")) else 1.7,
                            ls="--" if k.startswith(("B_", "D_")) else "-")
        ax.set_yscale("log")
        ax.set_title(f"{col} cumulative return 2015-2026 (scaled to 10% gross vol); dashed = diagram baselines")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N14_cum_gross_net.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "features" or not (CACHE / "panel.parquet").exists():
        panel = build_panel()
    else:
        panel = load_panel()
    log("panel rows", len(panel))
    if stage in ("fit_ridge", "all"):
        stage_fit(panel, "ridge")
    if stage in ("fit_hgb", "all"):
        stage_fit(panel, "hgb")
    if stage in ("fit_rf", "all"):
        stage_fit(panel, "rf")
    if stage in ("fit_hgb_es", "all"):
        stage_fit(panel, "hgb_es")
    if stage in ("placebo", "all"):
        stage_placebo(panel)
    if stage in ("eval", "all"):
        res, dfs, ic_year, placebo, preds, Ystd = stage_eval(panel)
        core.save_json(res, EXP)
        make_figures(res, dfs, ic_year)
        log("saved", core.RESULTS / f"{EXP}.json")


if __name__ == "__main__":
    main()
