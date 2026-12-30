"""R4_etf_tradable_twins: do the round-1 industry-level effects exist in TRADABLE instruments (ETFs)?

Universes (data/clean/etf_ret_d: 9 original SPDR sector ETFs since 1998-12, XLRE 2015, XLC 2018, industry ETFs 2001-11)
  U9        : the 9 original Select Sector SPDRs (XLB XLE XLF XLI XLK XLP XLU XLV XLY)
  U_ind     : all sector + industry ETFs available at each date (excl. SPY/IWM/QQQ/MDY/IJR), growing 9 -> 33
  U_ind_liq : U_ind with a past-only liquidity screen (trailing 63d median $ volume >= $5M)          [robustness]
Non-tradable twins, evaluated over the SAME realisation dates as the U9 ETF strategy of the same family:
  FF49      : French VW industries with full history (= the round-1 signal; 48 ex 'Other' for IO)
  FF49t     : FF49 with history truncated to the ETF start (same information window as ETFs; propagators only)
  SYN9      : FF49 aggregated (lagged-mcap value weights) into the 9 SPDR sectors with the explicit partition
              below, truncated to the ETF start.  ETF U9 vs SYN9 isolates tradability / implementation (incl. SIC vs
              GICS definitions); SYN9 vs FF49 isolates granularity (9 vs 49 portfolios).
Timing (all signals past-only, ONE-DAY implementation lag): formation at the close of the second-to-last trading day
of each month / W-FRI week (or of each 10-day block), trade at the next close.  Monthly and weekly holding windows
are therefore exactly calendar months / W-FRI weeks and line up with core.factors('m') / core.factors('w').
Signals
  (a) cross-sectional momentum, 12-1 (log return over trading days (t-252, t-21]) and 1m ((t-21, t]); monthly and
      weekly rebalancing; unmanaged and vol-managed (exposure c_k = 1 / ex-ante variance of the CURRENT unit book over
      the trailing 63 trading days, normalised by the expanding median of past ex-ante variances -> fully past-only;
      a 3x-capped version as robustness).  Same construction as round-1 E3 (which used an expanding-mean numerator).
  (b) monthly ridge lag-1 propagator (E1 config): window = all available history up to 120 months (>= 36 pairs per
      asset, pairwise-complete moments for the growing ETF panel), sym part lam=100 and full part lam=1.
  (c) h=10-trading-day block propagator (E5 config): window up to 252 blocks (>= 78), lam=3, full and offdiag parts;
      10 phase-staggered sub-books combined into one daily P&L (primary) + the phase-0 block series (E5 comparable).
  (d) BEA input-output 1-hop momentum: FF49 flows (table for year Y-2) aggregated to the ETF level with the explicit
      ETF -> FF49 mapping below; links between ETFs whose industry sets overlap are dropped (nested ETFs would
      otherwise be own-momentum loops); a customer industry covered by several eligible ETFs is split equally.
      Primary direction 'both' (F+F'), fixed a priori; customer / supplier and a cross-BEA-code variant as robustness.
Costs: one-way 2 bp for XL* sector SPDRs, 5 bp for industry ETFs, charged on actual traded notional (drifted positions).
Hypothetical 2 bp (SYN9) / 5 bp (FF49) are applied to the non-tradable twins only to show the like-for-like net number.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402
from build_io_network import CROSSWALK  # noqa: E402  (read-only: FF49 -> BEA crosswalk, for the cross-BEA variant)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EXP = "R4_etf_tradable_twins"
T0 = time.time()

# ----------------------------------------------------------------------------- a-priori settings (fixed before running)
END = pd.Timestamp("2026-10-30")        # last date with French factors / FF49 returns
CAL_START = "1985-01-01"                # FF49 history kept for full-window FF49 propagators (120m before 1999)
ETF_FIRST = pd.Timestamp("1998-12-23")  # first daily return of the XL* SPDRs
SECTOR9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
BROAD = ["SPY", "IWM", "QQQ", "MDY", "IJR"]
SEASON = 252          # trading days of history before any asset can enter a universe
VOLWIN = 63           # ex-ante variance window (days) for vol-managed books (as E3)
VM_MIN_HIST = 12      # past ex-ante variances needed for the expanding-median normaliser
LEV_CAP = 3.0         # cap on the normalised vol-managed exposure (robustness variant)
WIN_M, MINP_M = 120, 36            # monthly propagator window / minimum pairs
LAM_SYM, LAM_FULL = 100.0, 1.0     # E1: sym lam=100, full lam=1 (chosen on <=1989 FF49)
H_BLK, WIN_B, MINP_B, LAM_B = 10, 252, 78, 3.0   # E5: h*=10, window 252 blocks, lam=3 (chosen on <=1989 FF49)
N_PHASE = 10
LIQ_MIN = 5e6
COST_SECTOR, COST_IND = 2e-4, 5e-4
N_PERM = 300
N_RAND = 200
SEED = 20261230
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PPY = {"d": 252.0, "w": 52.0, "m": 12.0, "b": 252.0 / H_BLK}

# ----------------------------------------------------------------------------- explicit ETF -> FF49 mapping
# The 9 original sectors form a PARTITION of FF48 (FF49 minus 'Other'); it also defines SYN9.
#  * Telcm sits in XLK: telecom services were in the Technology SPDR until the 2018 GICS reshuffle (XLC).
#  * FF49 'Fin' (Trading) contains REITs (SIC 6798) and 'RlEst' contains real-estate operators -> XLRE/IYR map to both.
#  * BusSv (IT/data processing, staffing, consulting) is split across XLK/XLI in GICS; put in XLI (with Whlsl).
ETF_MAP = {
    "XLB": ["Chems", "Rubbr", "BldMt", "Steel", "Mines", "Gold", "Paper", "Boxes"],
    "XLE": ["Oil", "Coal"],
    "XLF": ["Banks", "Insur", "RlEst", "Fin"],
    "XLI": ["FabPr", "Mach", "ElcEq", "Aero", "Ships", "Guns", "Trans", "Cnstr", "BusSv", "Whlsl"],
    "XLK": ["Hardw", "Softw", "Chips", "LabEq", "Telcm"],
    "XLP": ["Agric", "Food", "Soda", "Beer", "Smoke", "Hshld"],
    "XLU": ["Util"],
    "XLV": ["Hlth", "MedEq", "Drugs"],
    "XLY": ["Toys", "Fun", "Books", "Clths", "Txtls", "Autos", "PerSv", "Rtail", "Meals"],
    "XLRE": ["RlEst", "Fin"],
    "XLC": ["Telcm", "Fun", "Books"],
    "GDX": ["Gold"], "XME": ["Steel", "Mines"],
    "IBB": ["Drugs"], "XBI": ["Drugs"], "XPH": ["Drugs"], "XHE": ["MedEq"],
    "ITB": ["Cnstr", "BldMt"], "XHB": ["Cnstr", "BldMt"],
    "IYR": ["RlEst", "Fin"],
    "IYT": ["Trans"], "XTN": ["Trans"],
    "KBE": ["Banks"], "KRE": ["Banks"],
    "OIH": ["Oil"], "XES": ["Oil"], "XOP": ["Oil"],
    "SMH": ["Chips"], "XSD": ["Chips"],
    "XAR": ["Aero", "Guns"],
    "XRT": ["Rtail"],
    "XSW": ["Softw", "BusSv"],
    "XTL": ["Telcm"],
}

N_VARIANTS = 0


def count(n: int = 1):
    global N_VARIANTS
    N_VARIANTS += n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ data
def price_index(R: pd.DataFrame) -> np.ndarray:
    """Cumulative gross-return index; P = 1 at the close BEFORE the first valid return, NaN before.
    Interior NaNs (none in these panels after 1985; asserted) would be treated as zero returns."""
    X = R.values.astype(float)
    T, N = X.shape
    P = np.full((T, N), np.nan)
    for j in range(N):
        v = np.isfinite(X[:, j])
        if not v.any():
            continue
        i0 = int(np.argmax(v))
        r = X[i0:, j]
        assert np.isfinite(r).all(), (R.columns[j], "interior NaN")
        lp = np.concatenate([[0.0], np.cumsum(np.log1p(r))])
        if i0 >= 1:
            P[i0 - 1:, j] = np.exp(lp)
        else:
            P[:, j] = np.exp(lp[1:])
    return P


def make_universe(name, R: pd.DataFrame, cost, tradable: bool, liq: np.ndarray | None = None) -> dict:
    X = R.values.astype(float)
    P = price_index(R)
    age = np.cumsum(np.isfinite(X), axis=0)
    return {"name": name, "cols": list(R.columns), "R": X, "P": P, "logP": np.log(P), "age": age,
            "cost": np.asarray(cost, float), "tradable": tradable, "liq": liq}


def load_all():
    FF = core.industries(49, "vw", "d", excess=False).loc[CAL_START:END]
    cal = FF.index
    E = core.load("etf_ret_d").reindex(cal)
    E = E.loc[:, [c for c in E.columns if c not in BROAD]]
    E[E.index < ETF_FIRST] = np.nan
    DV = core.load("etf_dollarvol_d").reindex(cal)[E.columns]
    med_dv = DV.rolling(VOLWIN, min_periods=42).median().values
    etf_cost = np.array([COST_SECTOR if c.startswith("XL") else COST_IND for c in E.columns])
    assert set(E.columns) == set(ETF_MAP), set(E.columns) ^ set(ETF_MAP)
    U = {}
    U["U9"] = make_universe("U9", E[SECTOR9], etf_cost[[list(E.columns).index(c) for c in SECTOR9]], True)
    U["U_ind"] = make_universe("U_ind", E, etf_cost, True)
    U["U_ind_liq"] = make_universe("U_ind_liq", E, etf_cost, True, liq=np.nan_to_num(med_dv) >= LIQ_MIN)
    U["FF49"] = make_universe("FF49", FF, np.full(49, COST_IND), False)
    FFt = FF.copy()
    FFt[FFt.index < ETF_FIRST] = np.nan
    U["FF49t"] = make_universe("FF49t", FFt, np.full(49, COST_IND), False)
    # SYN9: lagged-mcap value-weighted aggregation of FF49 into the 9 sectors (weights = end of PREVIOUS month)
    mcap = (core.load("ind49_nfirms_m") * core.load("ind49_size_m"))[FF.columns]
    mcap.index = mcap.index.to_period("M")
    prev = mcap.shift(1)
    wd = prev.reindex(cal.to_period("M")).values
    wd = np.where(np.isfinite(wd) & (wd > 0), wd, 0.0)
    syn = {}
    for s in SECTOR9:
        idx = [list(FF.columns).index(a) for a in ETF_MAP[s]]
        num = np.nansum(FF.values[:, idx] * wd[:, idx], axis=1)
        den = wd[:, idx].sum(1)
        syn[s] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    SYN = pd.DataFrame(syn, index=cal)
    SYN[SYN.index < ETF_FIRST] = np.nan
    U["SYN9"] = make_universe("SYN9", SYN, np.full(9, COST_SECTOR), False)
    # FF48 for IO (E2 universe: FF49 minus 'Other')
    FF48 = FF.drop(columns=["Other"])
    U["FF48"] = make_universe("FF48", FF48, np.full(48, COST_IND), False)
    # diagnostics: FF49 restricted to the largest 2/3 of industries by lagged mcap at formation (FF49big / FF48big),
    # and FF49 restricted to the industries that have a dedicated (industry or pure-play sector) ETF (FF49cov)
    rk = pd.DataFrame(wd, index=cal, columns=FF.columns).rank(axis=1, ascending=False).values
    U["FF49big"] = make_universe("FF49big", FF, np.full(49, COST_IND), False, liq=rk <= 33)
    rk48 = pd.DataFrame(wd[:, :48], index=cal, columns=FF48.columns).rank(axis=1, ascending=False).values
    U["FF48big"] = make_universe("FF48big", FF48, np.full(48, COST_IND), False, liq=rk48 <= 32)
    cov_inds = sorted({a for c, v in ETF_MAP.items() if c not in SECTOR9 + ["XLRE", "XLC"] for a in v} | {"Util"})
    U["FF49cov"] = make_universe("FF49cov", FF[cov_inds], np.full(len(cov_inds), COST_IND), False)
    return cal, U, E, DV


# ============================================================================ schedules / books
def schedule(cal: pd.DatetimeIndex, kind: str, offset: int = 0):
    """Formation positions f_k and execution positions e_k = f_k + 1 (one-day implementation lag).
    'm'/'w': e_k = last trading day of the month / W-FRI week, f_k = the trading day before it.
    'b'   : 10-day block grid with phase `offset`: f_k = offset + 10(k+1) - 1."""
    pos = np.arange(len(cal))
    if kind in ("m", "w"):
        per = cal.to_period("M" if kind == "m" else "W-FRI")
        e = pd.Series(pos, index=per).groupby(level=0).max().values
        f = e - 1
        keep = f >= 0
        return f[keep], e[keep]
    f = np.arange(offset + H_BLK - 1, len(cal) - 1, H_BLK)
    return f, f + 1


def period_returns(Ugr: dict, f: np.ndarray) -> np.ndarray:
    """X[k] = return over (f_{k-1}, f_k] (the formation-grid period ending at the signal date)."""
    P = Ugr["P"]
    X = np.full((len(f), P.shape[1]), np.nan)
    X[1:] = P[f[1:]] / P[f[:-1]] - 1.0
    return X


def holding_returns(Ugr: dict, e: np.ndarray) -> np.ndarray:
    """H[k] = return over (e_k, e_{k+1}] (position set at the close of e_k); last row NaN."""
    P = Ugr["P"]
    H = np.full((len(e), P.shape[1]), np.nan)
    H[:-1] = P[e[1:]] / P[e[:-1]] - 1.0
    return H


def universe_mask(Ugr: dict, f: np.ndarray) -> np.ndarray:
    m = np.isfinite(Ugr["P"][f]) & (Ugr["age"][f] >= SEASON)
    if Ugr["liq"] is not None:
        m &= Ugr["liq"][f]
    return m


def rank_w(S: np.ndarray, mask: np.ndarray, min_assets: int = 5) -> np.ndarray:
    S = np.where(mask, S, np.nan)
    return core.cs_rank_weights(pd.DataFrame(S), min_assets=min_assets).values


def run_book(W: np.ndarray, H: np.ndarray, cost: np.ndarray, expo: np.ndarray | None = None):
    """Buy-and-hold book over each holding window, cost on |w_k - drifted w_{k-1}| (no renormalisation, so it is
    exact for time-varying gross exposure).  Arrays indexed by formation k, realised at e_{k+1}."""
    valid = np.isfinite(W).any(1) & np.isfinite(H).any(1)
    Wf = np.nan_to_num(W)
    if expo is not None:
        valid &= np.isfinite(expo)
        Wf = Wf * np.nan_to_num(expo)[:, None]
    Wf[~valid] = 0.0
    Hf = np.nan_to_num(H)
    held_bad = (Wf != 0) & ~np.isfinite(H)
    assert not held_bad[valid].any(), "held asset without holding return"
    gross = (Wf * Hf).sum(1)
    drift = np.zeros_like(Wf)
    drift[1:] = Wf[:-1] * (1.0 + Hf[:-1])
    trade = np.abs(Wf - drift)
    to = trade.sum(1)
    cst = (trade * cost[None, :]).sum(1)
    net = gross - cst
    gross[~valid] = np.nan
    net[~valid] = np.nan
    to[~valid] = np.nan
    return gross, net, to, Wf


def exante_var(Ugr: dict, W: np.ndarray, f: np.ndarray, win: int = VOLWIN) -> np.ndarray:
    R = np.nan_to_num(Ugr["R"])
    out = np.full(len(f), np.nan)
    for k in range(len(f)):
        w = W[k]
        if f[k] < win or not np.isfinite(w).any():
            continue
        out[k] = np.var(R[f[k] - win + 1:f[k] + 1] @ np.nan_to_num(w), ddof=1)
    return out


def vm_exposure(v: np.ndarray, cap: float | None = None) -> np.ndarray:
    """c_k = median(past ex-ante variances) / v_k (past-only; >= VM_MIN_HIST past values)."""
    c = np.full(len(v), np.nan)
    hist = []
    for k in range(len(v)):
        if np.isfinite(v[k]) and len(hist) >= VM_MIN_HIST and v[k] > 0:
            c[k] = np.median(hist) / v[k]
        if np.isfinite(v[k]):
            hist.append(v[k])
    if cap is not None:
        c = np.minimum(c, cap)
    return c


def to_series(x: np.ndarray, real_dates: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(x[:len(real_dates)], index=real_dates)
    return s[np.isfinite(s.values)]


def label(dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    if freq == "m":
        return pd.DatetimeIndex(dates.to_period("M").to_timestamp(how="end").normalize()).as_unit("ns")
    if freq == "w":
        return pd.DatetimeIndex(dates.to_period("W-FRI").to_timestamp(how="end").normalize()).as_unit("ns")
    return pd.DatetimeIndex(dates).as_unit("ns")


def book_series(gross, net, to, cal, e, freq, fac_block=None, real_pos=None):
    """Realisation-dated series (k -> e_{k+1}); monthly/weekly relabelled to the factor-file period ends.
    Monthly books are labelled by the month of the LAST trading day before e_{k+1} (= the holding month for both the
    T1 and the T2 timing)."""
    if real_pos is None:
        real_pos = e[1:] - 1 if freq == "m" else e[1:]
    real = label(cal[real_pos], freq)
    out = {"gross": to_series(gross, real), "net": to_series(net, real), "to": to_series(to, real), "freq": freq}
    if fac_block is not None:
        out["fac"] = pd.DataFrame(fac_block[:len(real)], index=real, columns=FCOLS)
    return out


# ============================================================================ statistics
FAC = {f: core.factors(f) for f in ("d", "w", "m")}
for _f in FAC:
    FAC[_f].index = pd.DatetimeIndex(FAC[_f].index).as_unit("ns")


def ols_hac(y: np.ndarray, X: np.ndarray):
    n = len(y)
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


def alpha_reg(y: pd.Series, freq: str, fac: pd.DataFrame | None = None, extra: list | None = None) -> dict:
    F = FAC[freq] if fac is None else fac
    df = pd.concat([y.rename("y"), F[FCOLS]], axis=1, join="inner")
    xcols = list(FCOLS)
    if extra:
        for i, b in enumerate(extra):
            df = df.join(b.rename(f"b{i}"), how="inner")
            xcols.append(f"b{i}")
    df = df.dropna()
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(len(df))}
    m = ols_hac(df["y"].values, sm.add_constant(df[xcols].values))
    out = {"alpha_ann": float(m.params[0] * PPY[freq]), "alpha_t": float(m.tvalues[0]), "n": int(len(df)),
           "r2": float(m.rsquared),
           "betas": {c: round(float(b), 3) for c, b in zip(xcols, m.params[1:])}}
    return out


def perf_stats(b: dict, a, z, fac_freq: str | None = None) -> dict:
    g = b["gross"].loc[a:z]
    if len(g) < 24 or g.std() == 0:
        return {}
    n = b["net"].reindex(g.index)
    to = b["to"].reindex(g.index)
    freq = b["freq"]
    ppy = PPY[freq]
    cum = (1 + g).cumprod()
    d = {"start": str(g.index.min().date()), "end": str(g.index.max().date()), "n": int(len(g)),
         "mean_ann": float(g.mean() * ppy), "vol_ann": float(g.std() * np.sqrt(ppy)),
         "sharpe": float(g.mean() / g.std() * np.sqrt(ppy)), "t_nw": float(core.nw_tstat(g)),
         "sharpe_net": float(n.mean() / n.std() * np.sqrt(ppy)), "mean_net_ann": float(n.mean() * ppy),
         "t_nw_net": float(core.nw_tstat(n)),
         "turnover": float(to.mean()), "breakeven_bps": float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan,
         "max_dd": float((cum / cum.cummax() - 1).min())}
    if freq == "b":
        al = alpha_reg(g, "b", fac=b["fac"].loc[a:z])
    else:
        al = alpha_reg(g, freq)
    d.update({"alpha_ann": al.get("alpha_ann"), "alpha_t": al.get("alpha_t"), "alpha_n": al.get("n"),
              "betas": al.get("betas")})
    return d


def incr(y: dict, bases: list, a, z) -> dict:
    g = y["gross"].loc[a:z]
    freq = y["freq"]
    fac = y["fac"].loc[a:z] if freq == "b" else None
    r = alpha_reg(g, freq, fac=fac, extra=[bb["gross"].loc[a:z] for bb in bases])
    return {"alpha_ann": r.get("alpha_ann"), "alpha_t": r.get("alpha_t"), "n": r.get("n"),
            "base_betas": {k: v for k, v in (r.get("betas") or {}).items() if k.startswith("b")}}


# ============================================================================ signals
def momentum_signal(Ugr: dict, f: np.ndarray, form: str) -> np.ndarray:
    L = Ugr["logP"]
    S = np.full((len(f), L.shape[1]), np.nan)
    ok = f >= 252
    if form == "121":
        S[ok] = L[f[ok] - 21] - L[f[ok] - 252]
    elif form == "1m":
        S[ok] = L[f[ok]] - L[f[ok] - 21]
    else:
        raise ValueError(form)
    return S


def prop_forecast(X: np.ndarray, uni: np.ndarray, window: int, lam: float, parts, min_pairs: int) -> dict:
    """Rolling ridge lag-1 propagator with pairwise-complete standardized moments (growing ETF panel).
    At formation i the fit uses pairs (X[s], X[s+1]) with lo <= s, s+1 <= i-1 -- the same (conservative) timing as
    diagrams.rolling_propagator_forecast, to which it reduces exactly on a balanced panel (checked in main)."""
    K, N = X.shape
    out = {p: np.full((K, N), np.nan) for p in parts}
    fin = np.isfinite(X)
    for i in range(2, K):
        lo = max(0, i - window)
        mx, my = fin[lo:i - 1], fin[lo + 1:i]
        cnt = (mx & my).sum(0)
        cols = uni[i] & fin[i] & (cnt >= min_pairs)
        n = int(cols.sum())
        if n < 5:
            continue
        Xw, Yw = X[lo:i - 1][:, cols], X[lo + 1:i][:, cols]
        mx, my = mx[:, cols], my[:, cols]
        mu_x, sd_x = np.nanmean(Xw, 0), np.nanstd(Xw, 0)
        mu_y, sd_y = np.nanmean(Yw, 0), np.nanstd(Yw, 0)
        Zx = np.where(mx, (Xw - mu_x) / sd_x, 0.0)
        Zy = np.where(my, (Yw - mu_y) / sd_y, 0.0)
        Mx, My = mx.astype(float), my.astype(float)
        C0 = (Zx.T @ Zx) / np.maximum(Mx.T @ Mx, 1.0)
        C1 = (Zx.T @ Zy) / np.maximum(Mx.T @ My, 1.0)
        pen = lam * np.trace(C0) / n
        G = np.linalg.solve(C0 + pen * np.eye(n), C1).T
        za = (X[i, cols] - mu_x) / sd_x
        for p in parts:
            out[p][i, cols] = (diagrams.select_part(G, p) @ za) * sd_y
    return out


# ---------------------------------------------------------------------------- IO network
_IO = np.load(core.CLEAN / "io_ff49_flows.npz", allow_pickle=True)
IND49 = [str(x) for x in _IO["industries"]]
FLOWS = {y: _IO[f"y{y}"].astype(float) for y in range(1997, 2024)}
IDX49 = {a: i for i, a in enumerate(IND49)}
SHARE_BEA = np.array([[bool(set(CROSSWALK[a]) & set(CROSSWALK[b])) for b in IND49] for a in IND49])


def io_year(Y: int) -> int:
    return min(max(Y - 2, 1997), 2023)


def flow_matrix(Y: int, direction: str, xbea: bool) -> np.ndarray:
    F = FLOWS[io_year(Y)].copy()
    if xbea:
        F = F * (~SHARE_BEA)
    np.fill_diagonal(F, 0.0)
    if direction == "cust":
        return F            # M[a, b] = a's output used by b (b = customer of a)
    if direction == "supp":
        return F.T          # M[a, b] = b's output used by a (b = supplier of a)
    return F + F.T


def etf_network(cols, alive: np.ndarray, M: np.ndarray, cover_min: float = 0.5) -> np.ndarray:
    """A[e, f] over ETFs: e's FF49 link weights to industries b (own industries excluded), each b split equally over
    the alive ETFs that contain b and do NOT overlap e; rows renormalised over covered weight (NaN if < cover_min)."""
    N = len(cols)
    sets = [set(IDX49[a] for a in ETF_MAP[c]) for c in cols]
    A = np.full((N, N), np.nan)
    for e in range(N):
        if not alive[e]:
            continue
        own = sets[e]
        fl = M[list(own)].sum(0)
        fl[list(own)] = 0.0
        fl[IDX49["Other"]] = 0.0
        tot = fl.sum()
        elig = [f for f in range(N) if alive[f] and f != e and not (sets[f] & own)]
        nb = np.zeros(49)
        for f in elig:
            for b in sets[f]:
                nb[b] += 1
        cov = fl[nb > 0].sum()
        if tot <= 0 or cov / tot < cover_min:
            continue
        row = np.zeros(N)
        for f in elig:
            row[f] = sum(fl[b] / nb[b] for b in sets[f]) / cov
        A[e] = row
    return A


def io_signal_etf(Ugr: dict, f: np.ndarray, cal, X: np.ndarray, uni: np.ndarray, direction: str, xbea: bool,
                  perm: np.ndarray | None = None) -> np.ndarray:
    cols = Ugr["cols"]
    years = cal[f].year
    S = np.full(X.shape, np.nan)
    cache = {}
    for k in range(len(f)):
        alive = uni[k] & np.isfinite(X[k])
        if alive.sum() < 5:
            continue
        key = (int(years[k]), alive.tobytes())
        if key not in cache:
            M = flow_matrix(int(years[k]), direction, xbea)
            A = etf_network(cols, alive, M)
            if perm is not None:
                A = A[np.ix_(perm, perm)]
            cache[key] = A
        A = cache[key]
        ok = np.isfinite(A).all(1) & alive
        S[k, ok] = A[ok] @ np.nan_to_num(X[k])
    return S


def io_signal_ff48(f: np.ndarray, cal, X: np.ndarray, direction: str, xbea: bool,
                   perm: np.ndarray | None = None) -> np.ndarray:
    """E2 replication on FF48: A = row-normalize(M) (zero diagonal), renormalised over available sources."""
    keep = [i for i, a in enumerate(IND49) if a != "Other"]
    years = cal[f].year
    S = np.full(X.shape, np.nan)
    Acache = {}
    for k in range(len(f)):
        Y = int(years[k])
        if Y not in Acache:
            M = flow_matrix(Y, direction, xbea)[np.ix_(keep, keep)]
            if perm is not None:
                M = M[np.ix_(perm, perm)]
            Acache[Y] = diagrams.row_normalize(M)
        A = Acache[Y]
        v = np.isfinite(X[k])
        num = A @ np.where(v, X[k], 0.0)
        cv = A @ v.astype(float)
        s = np.where(cv >= 0.5, num / np.where(cv > 0, cv, 1.0), np.nan)
        s[~v] = np.nan
        S[k] = s
    return S


# ============================================================================ strategy runners
def periods_from(start) -> dict:
    s = pd.Timestamp(start)
    return {"all": (s, END), "pre2015": (s, pd.Timestamp("2014-12-31")), "rec": (pd.Timestamp("2015-01-01"), END)}


def block_factor_returns(cal, e) -> np.ndarray:
    Fd = FAC["d"][FCOLS].reindex(cal).fillna(0.0).values
    Pf = np.cumprod(1.0 + Fd, axis=0)
    out = np.full((len(e), len(FCOLS)), np.nan)
    out[:-1] = Pf[e[1:]] / Pf[e[:-1]] - 1.0
    return out[:-1]


def staggered_daily(books_phase: list, T: int, cal) -> dict:
    """Combine phase sub-books (each 1/P of capital) into one daily P&L: pnl_d = sum_i w_i (P_d - P_{d-1}) / P_{e_k}
    over its holding window; trade cost charged on the first day of the new window."""
    P_ = len(books_phase)
    g = np.zeros(T)
    c = np.zeros(T)
    to = np.zeros(T)
    live = np.zeros(T, bool)
    for bp in books_phase:
        Wf, e, Pm, cost, valid, tov = bp["Wf"], bp["e"], bp["P"], bp["cost"], bp["valid"], bp["to"]
        K = len(e)
        kd = np.full(T, -1)
        for k in range(K - 1):
            if valid[k]:
                kd[e[k] + 1:e[k + 1] + 1] = k
        d = np.where(kd >= 0)[0]
        k = kd[d]
        with np.errstate(invalid="ignore", divide="ignore"):
            inc = (Pm[d] - Pm[d - 1]) / Pm[e[k]]
        inc = np.where(np.isfinite(inc), inc, 0.0)
        g[d] += (Wf[k] * inc).sum(1) / P_
        live[d] = True
        first = e[:-1][valid[:-1]] + 1
        kk = np.where(valid[:-1])[0]
        tr = bp["trade_cost"][kk]
        c[first] += tr / P_
        to[first] += tov[kk] / P_
    idx = pd.DatetimeIndex(cal).as_unit("ns")
    gs = pd.Series(np.where(live, g, np.nan), index=idx)
    ns = pd.Series(np.where(live, g - c, np.nan), index=idx)
    ts = pd.Series(np.where(live, to, np.nan), index=idx)
    m = gs.notna()
    return {"gross": gs[m], "net": ns[m], "to": ts[m], "freq": "d"}


def run_block_book(W, H, cost, e, Ugr):
    gross, net, to, Wf = run_book(W, H, cost)
    valid = np.isfinite(gross)
    drift = np.zeros_like(Wf)
    drift[1:] = Wf[:-1] * (1.0 + np.nan_to_num(H[:-1]))
    trade_cost = (np.abs(Wf - drift) * cost[None, :]).sum(1)
    return {"Wf": Wf, "e": e, "P": Ugr["P"], "cost": cost, "valid": valid, "to": np.nan_to_num(to),
            "trade_cost": trade_cost, "gross": gross, "net": net, "to_raw": to}


def phase_robustness_e5() -> dict:
    """Round-1 E5 verification: the ind49 h=10 propagator (window 252 blocks with min 251 pairs, lam=3, full part,
    skip1) was evaluated on ONE block phase.  Re-run it on all 10 phases (FF49 excess returns from 1975, so the window
    is full well before 1990) and on the 10-phase staggered book; report 1990-2026 and 2015-2026 Sharpe per phase."""
    FFx = core.industries(49, "vw", "d", excess=True).loc["1975-01-01":END]
    cal2 = FFx.index
    full_idx = core.industries(49, "vw", "d", excess=True).index
    n0 = int(full_idx.get_loc(cal2[0]))
    e5_phase = (-n0) % H_BLK                       # E5 blocks end at positions 9, 19, ... of the 1926 index
    Ug = make_universe("FF49x", FFx, np.full(49, COST_IND), False)
    Ug["age"] = Ug["age"] + 10 ** 6                # no seasoning filter here (E5 had none)
    out = {"e5_phase_offset": e5_phase, "per_phase": {}}
    lst = []
    for o in range(N_PHASE):
        f_b, e_b = schedule(cal2, "b", offset=o)
        X = period_returns(Ug, f_b)
        H = holding_returns(Ug, e_b)
        uni = np.isfinite(X)
        fc = prop_forecast(X, uni, WIN_B, LAM_B, ["full"], WIN_B - 1)
        W = rank_w(fc["full"], uni)
        bb = run_block_book(W, H, Ug["cost"], e_b, Ug)
        lst.append(bb)
        s_ = to_series(bb["gross"], label(cal2[e_b[1:]], "b"))
        d = {}
        for nm, (a, z) in (("1990-2026", ("1990-01-01", END)), ("2015-2026", ("2015-01-01", END)),
                           ("2002-2026", ("2002-03-01", END))):
            x = s_.loc[a:z]
            d[nm] = float(x.mean() / x.std() * np.sqrt(PPY["b"]))
        out["per_phase"][o] = d
        count()
    st = staggered_daily(lst, len(cal2), cal2)
    for nm, (a, z) in (("1990-2026", ("1990-01-01", END)), ("2015-2026", ("2015-01-01", END)),
                       ("2002-2026", ("2002-03-01", END))):
        x = st["gross"].loc[a:z]
        al = alpha_reg(x, "d")
        out.setdefault("staggered", {})[nm] = {"sharpe": float(x.mean() / x.std() * np.sqrt(252)),
                                               "alpha_ann": al["alpha_ann"], "alpha_t": al["alpha_t"]}
    for nm in ("1990-2026", "2015-2026", "2002-2026"):
        v = np.array([out["per_phase"][o][nm] for o in range(N_PHASE)])
        out.setdefault("phase_summary", {})[nm] = {"mean": float(v.mean()), "sd": float(v.std()),
                                                   "min": float(v.min()), "max": float(v.max()),
                                                   "e5_phase": float(v[e5_phase])}
    out["round1_reported_e5_validation_sr"] = 0.367
    return out


# ============================================================================ main
def main():
    rng = np.random.default_rng(SEED)
    cal, U, E, DV = load_all()
    T = len(cal)
    log("calendar", cal[0].date(), cal[-1].date(), "T", T, "| universes", {k: len(v["cols"]) for k, v in U.items()})
    res = {"meta": {
        "experiment": EXP,
        "question": "Do round-1 industry-level effects exist in tradable ETFs? ETF universes vs FF49 / SYN9 twins "
                    "over the same realisation dates.",
        "end": str(END.date()), "etf_first_return": str(ETF_FIRST.date()),
        "timing": "signal at close of 2nd-to-last trading day of month/W-FRI week (or block end), trade next close "
                  "(1-day implementation lag); monthly/weekly holding windows = calendar months / W-FRI weeks",
        "universes": {"U9": SECTOR9, "U_ind": "all sector+industry ETFs alive and seasoned (>=252d) at formation",
                      "U_ind_liq": f"U_ind with trailing-63d median $vol >= {LIQ_MIN:.0e}",
                      "FF49": "49 VW industries, full history", "FF49t": "FF49 truncated to the ETF start",
                      "SYN9": "FF49 aggregated to the 9 SPDR sectors (lagged mcap weights), truncated to ETF start",
                      "FF48": "FF49 ex Other (IO only, E2 universe)",
                      "FF49big/FF48big": "diagnostic: FF49/FF48 restricted to the largest 33/32 industries by lagged "
                                         "mcap at formation (drops the smallest third)",
                      "FF49cov": "diagnostic: the 20 FF49 industries with a dedicated industry ETF (or pure-play XLU)"},
        "etf_map": ETF_MAP,
        "costs": {"XL* sector SPDRs": "2 bp one-way", "industry ETFs": "5 bp one-way",
                  "twins": "hypothetical 2 bp (SYN9) / 5 bp (FF49) -- not tradable"},
        "hyper": {"SEASON": SEASON, "VOLWIN": VOLWIN, "VM_MIN_HIST": VM_MIN_HIST, "LEV_CAP": LEV_CAP,
                  "WIN_M": WIN_M, "MINP_M": MINP_M, "LAM_SYM": LAM_SYM, "LAM_FULL": LAM_FULL,
                  "H_BLK": H_BLK, "WIN_B": WIN_B, "MINP_B": MINP_B, "LAM_B": LAM_B, "N_PHASE": N_PHASE,
                  "io_direction_primary": "both (F+F'), fixed a priori; E2 design SR cust/supp/both 0.36/0.39/0.38",
                  "note": "all hyper-parameters copied from round-1 design choices (<=1989 FF49) or fixed a priori; "
                          "no ETF-sample tuning"},
        "alpha_models": "monthly: core.factors('m'); weekly: core.factors('w') (W-FRI weeks = holding windows); "
                        "staggered daily books: core.factors('d'); phase-0 10d blocks: daily factors compounded "
                        "over the exact holding windows. FF5+UMD+STR, NW-HAC.",
    }}
    res["data_checks"] = {
        "etf_zero_return_share_2011_13": {c: float((E.loc["2011":"2013", c] == 0).mean()) for c in
                                          ["XAR", "XSW", "XTL", "XHE", "XTN"]},
        "etf_median_dollar_volume_2024_musd": {c: float(DV.loc["2024", c].median() / 1e6) for c in E.columns},
        "u_ind_size_by_year": {},
    }
    books = {}     # (family, universe, variant) -> series dict
    starts = {}    # family -> evaluation start (first U9 ETF realisation date)

    # ------------------------------------------------------------------ schedules shared by all universes
    S_m = schedule(cal, "m")
    S_w = schedule(cal, "w")
    # T2 timing (robustness): signal through the month-end close, trade at the close of the first trading day of the
    # next month, hold until the close of the first trading day of the month after (holding window shifted by 1 day)
    _e = S_m[1]
    _keep = _e + 1 < T
    S_mT2 = (_e[_keep], _e[_keep] + 1)
    TIMINGS_M = [("m", S_m), ("mT2", S_mT2)]
    for y in (2000, 2003, 2007, 2010, 2013, 2016, 2020, 2026):
        p = int(np.searchsorted(cal, pd.Timestamp(f"{y}-06-30")))
        res["data_checks"]["u_ind_size_by_year"][y] = {
            "U_ind": int((np.isfinite(U["U_ind"]["P"][p]) & (U["U_ind"]["age"][p] >= SEASON)).sum()),
            "U_ind_liq": int((np.isfinite(U["U_ind_liq"]["P"][p]) & (U["U_ind_liq"]["age"][p] >= SEASON)
                              & U["U_ind_liq"]["liq"][p]).sum())}

    # ------------------------------------------------------------------ (a) momentum, unmanaged vs vol-managed
    log("(a) momentum")
    lev_stats = {}
    for uname in ["U9", "U_ind", "U_ind_liq", "FF49", "SYN9", "FF49big", "FF49cov"]:
        Ug = U[uname]
        for freq, (f, e) in (("m", S_m), ("w", S_w), ("mT2", S_mT2)):
            sfreq = "w" if freq == "w" else "m"
            H = holding_returns(Ug, e)
            uni = universe_mask(Ug, f)
            for form in ("121", "1m"):
                fam = f"mom{form}_{freq}"
                S = momentum_signal(Ug, f, form)
                W = rank_w(S, uni)
                v = exante_var(Ug, W, f)
                c = vm_exposure(v)
                ccap = vm_exposure(v, cap=LEV_CAP)
                for var, ex in (("raw", None), ("vm", c), ("vm_cap3", ccap)):
                    g, n, to, _ = run_book(W, H, Ug["cost"], ex)
                    books[(fam, uname, var)] = book_series(g, n, to, cal, e, sfreq)
                    count()
                cc = c[np.isfinite(c)]
                lev_stats[f"{fam}|{uname}"] = {"p50": float(np.median(cc)), "p95": float(np.percentile(cc, 95)),
                                               "max": float(cc.max()), "share_capped": float((cc > LEV_CAP).mean())}
                if uname == "U9":
                    starts[fam] = books[(fam, "U9", "vm")]["gross"].index.min()
    res["a_leverage"] = lev_stats

    # ------------------------------------------------------------------ (b) monthly propagator
    log("(b) monthly propagator")
    check = {}
    for tag, (f, e), uname in [(t_, s_, u_) for t_, s_ in TIMINGS_M
                               for u_ in ["U9", "U_ind", "U_ind_liq", "FF49", "FF49t", "SYN9", "FF49big", "FF49cov"]]:
        Ug = U[uname]
        X = period_returns(Ug, f)
        H = holding_returns(Ug, e)
        uni = universe_mask(Ug, f)
        fc_sym = prop_forecast(X, uni, WIN_M, LAM_SYM, ["sym", "anti"], MINP_M)
        fc_full = prop_forecast(X, uni, WIN_M, LAM_FULL, ["full"], MINP_M)
        if uname == "FF49" and tag == "m":   # exactness check vs the core implementation on a balanced panel
            Xdf = pd.DataFrame(X, index=cal[f], columns=Ug["cols"])
            ref = diagrams.rolling_propagator_forecast(Xdf, window=WIN_M, refit=1, lam=LAM_SYM, part="sym",
                                                       min_obs=MINP_M).values
            m = np.isfinite(ref) & np.isfinite(fc_sym["sym"])
            check["max_abs_diff_vs_core_sym"] = float(np.abs(ref[m] - fc_sym["sym"][m]).max())
            check["n_compared"] = int(m.sum())
            ref2 = diagrams.rolling_propagator_forecast(Xdf, window=WIN_M, refit=1, lam=LAM_FULL, part="full",
                                                        min_obs=MINP_M).values
            m2 = np.isfinite(ref2) & np.isfinite(fc_full["full"])
            check["max_abs_diff_vs_core_full"] = float(np.abs(ref2[m2] - fc_full["full"][m2]).max())
        for part, F_ in (("sym", fc_sym["sym"]), ("anti", fc_sym["anti"]), ("full", fc_full["full"])):
            W = rank_w(F_, uni)
            g, n, to, _ = run_book(W, H, Ug["cost"])
            books[(f"prop_{part}_{tag}", uname, "raw")] = book_series(g, n, to, cal, e, "m")
            count()
        if uname == "U9":
            for part in ("sym", "full", "anti"):
                starts[f"prop_{part}_{tag}"] = books[(f"prop_{part}_{tag}", "U9", "raw")]["gross"].index.min()
    res["b_core_equivalence_check"] = check
    log("   core equivalence", check)

    # ------------------------------------------------------------------ (c) h=10 block propagator, 10 staggered phases
    log("(c) h=10 block propagator")
    for uname in ["U9", "U_ind", "U_ind_liq", "FF49", "FF49t", "SYN9", "FF49big", "FF49cov"]:
        Ug = U[uname]
        per_fam = {"prop_full_h10": [], "prop_offdiag_h10": [], "mom_h10": []}
        for o in range(N_PHASE):
            f_b, e_b = schedule(cal, "b", offset=o)
            X = period_returns(Ug, f_b)
            H = holding_returns(Ug, e_b)
            uni = universe_mask(Ug, f_b)
            fc = prop_forecast(X, uni, WIN_B, LAM_B, ["full", "offdiag"], MINP_B)
            sig = {"prop_full_h10": fc["full"], "prop_offdiag_h10": fc["offdiag"], "mom_h10": X}
            for fam, S in sig.items():
                if fam == "mom_h10":    # own-momentum baseline on the same assets/dates as the propagator
                    S = np.where(np.isfinite(fc["full"]), S, np.nan)
                W = rank_w(S, uni)
                bb = run_block_book(W, H, Ug["cost"], e_b, Ug)
                per_fam[fam].append(bb)
                if o == 0:
                    fb = block_factor_returns(cal, e_b)
                    books[(fam, uname, "phase0")] = book_series(bb["gross"], bb["net"], bb["to_raw"], cal, e_b,
                                                                "b", fac_block=fb)
        for fam, lst in per_fam.items():
            books[(fam, uname, "stag")] = staggered_daily(lst, T, cal)
            count(2)
        if uname == "U9":
            for fam in per_fam:
                starts[fam] = books[(fam, "U9", "stag")]["gross"].index.min()
        log("   ", uname, "done")

    log("(c') E5 phase robustness (FF49 from 1975, exact E5 config, all 10 phases)")
    res["c_phase_robustness_e5_ff49"] = phase_robustness_e5()
    log("   ", res["c_phase_robustness_e5_ff49"]["phase_summary"], res["c_phase_robustness_e5_ff49"]["staggered"])

    # ------------------------------------------------------------------ (d) IO 1-hop momentum
    log("(d) IO 1-hop")
    io_variants = [("both", False), ("cust", False), ("supp", False), ("both", True)]
    io_sig_cache = {}
    for tag, (f, e), uname in [(t_, s_, u_) for t_, s_ in TIMINGS_M
                               for u_ in ["U9", "U_ind", "U_ind_liq", "SYN9", "FF48", "FF48big"]]:
        Ug = U[uname]
        X = period_returns(Ug, f)
        H = holding_returns(Ug, e)
        uni = universe_mask(Ug, f)
        for direction, xbea in io_variants:
            fam = f"io_{direction}{'_xbea' if xbea else ''}_{tag}"
            if uname in ("FF48", "FF48big"):
                S = io_signal_ff48(f, cal, X, direction, xbea)
            else:
                if uname == "SYN9":   # same cols as U9 -> same network
                    Ug2 = dict(Ug)
                    Ug2["cols"] = SECTOR9
                    S = io_signal_etf(Ug2, f, cal, X, uni, direction, xbea)
                else:
                    S = io_signal_etf(Ug, f, cal, X, uni, direction, xbea)
            io_sig_cache[(fam, uname)] = S
            W = rank_w(S, uni)
            g, n, to, _ = run_book(W, H, Ug["cost"])
            books[(fam, uname, "raw")] = book_series(g, n, to, cal, e, "m")
            count()
            if uname == "U9":
                starts[fam] = books[(fam, "U9", "raw")]["gross"].index.min()
        # baselines on the same universe (own 1m and 12-1 momentum, monthly) for incremental alpha
        for form in ("1m", "121"):
            S = momentum_signal(Ug, f, form)
            W = rank_w(S, uni)
            g, n, to, _ = run_book(W, H, Ug["cost"])
            books[(f"mom{form}_{tag}", uname, "raw")] = books.get((f"mom{form}_{tag}", uname, "raw")) or \
                book_series(g, n, to, cal, e, "m")
    # IO coverage diagnostics (share of ETFs with a defined signal) and an example network row
    cov = {}
    f, e = S_m
    for (fam, uname), S in io_sig_cache.items():
        if fam == "io_both_m":
            uni = universe_mask(U[uname], f)
            ok = uni & np.isfinite(period_returns(U[uname], f))
            cov[uname] = float(np.isfinite(S)[ok].mean())
    res["d_io_signal_coverage"] = cov
    A_ex = etf_network(SECTOR9, np.ones(9, bool), flow_matrix(2020, "both", False))
    res["d_io_network_U9_2020_both"] = {SECTOR9[i]: {SECTOR9[j]: round(float(A_ex[i, j]), 3) for j in range(9)}
                                        for i in range(9)}
    log("   IO done; coverage", cov)

    # ------------------------------------------------------------------ evaluation
    log("evaluation")
    ev = {}
    for (fam, uname, var), b in books.items():
        base_fam = fam
        st = starts.get(base_fam)
        if st is None:
            continue
        if b["freq"] == "b":   # phase-0 block books: start at the first U9 phase-0 date
            st = books[(fam, "U9", "phase0")]["gross"].index.min()
        pers = periods_from(st)
        if uname in ("FF49", "FF48", "FF49big", "FF48big", "FF49cov"):
            pers["val1990"] = (pd.Timestamp("1990-01-01"), END)   # round-1 validation window (replication check)
        ev.setdefault(fam, {}).setdefault(uname, {})[var] = {p: perf_stats(b, a, z) for p, (a, z) in pers.items()}
    res["performance"] = ev

    # incremental alphas
    inc = {}
    for fam in ["mom121_m", "mom1m_m", "mom121_w", "mom1m_w", "mom121_mT2", "mom1m_mT2"]:
        pers = periods_from(starts[fam])
        for uname in ["U9", "U_ind", "U_ind_liq", "FF49", "SYN9", "FF49big", "FF49cov"]:
            y, base = books[(fam, uname, "vm")], books[(fam, uname, "raw")]
            inc.setdefault(f"{fam}:vm|raw", {})[uname] = {p: incr(y, [base], a, z) for p, (a, z) in pers.items()}
            count()
    for fam in ["prop_sym_m", "prop_full_m", "prop_anti_m", "prop_sym_mT2", "prop_full_mT2", "prop_anti_mT2"]:
        pers = periods_from(starts[fam])
        tag = fam.split("_")[-1]
        for uname in ["U9", "U_ind", "U_ind_liq", "FF49", "FF49t", "SYN9", "FF49big", "FF49cov"]:
            y = books[(fam, uname, "raw")]
            bkey = (f"mom1m_{tag}", uname if uname != "FF49t" else "FF49", "raw")
            inc.setdefault(f"{fam}|mom1m", {})[uname] = {p: incr(y, [books[bkey]], a, z) for p, (a, z) in pers.items()}
            count()
    for fam in ["prop_full_h10", "prop_offdiag_h10"]:
        pers = periods_from(starts[fam])
        for uname in ["U9", "U_ind", "U_ind_liq", "FF49", "FF49t", "SYN9", "FF49big", "FF49cov"]:
            y = books[(fam, uname, "stag")]
            bs = books[("mom_h10", uname, "stag")]
            inc.setdefault(f"{fam}|mom_h10", {})[uname] = {p: incr(y, [bs], a, z) for p, (a, z) in pers.items()}
            count()
    for fam in [f"io_{d_}_{t_}" for t_ in ("m", "mT2") for d_ in ("both", "cust", "supp", "both_xbea")]:
        pers = periods_from(starts[fam])
        tag = fam.split("_")[-1]
        for uname in ["U9", "U_ind", "U_ind_liq", "SYN9", "FF48", "FF48big"]:
            y = books[(fam, uname, "raw")]
            bases = [books[(f"mom1m_{tag}", uname, "raw")], books[(f"mom121_{tag}", uname, "raw")]]
            inc.setdefault(f"{fam}|mom1m+mom121", {})[uname] = {p: incr(y, bases, a, z) for p, (a, z) in pers.items()}
            count()
    res["incremental"] = inc

    # ETF vs twin return correlations (same family, same dates)
    corr = {}
    for (fam, uname, var), b in books.items():
        if uname not in ("U9", "U_ind") or var not in ("raw", "stag", "vm"):
            continue
        st = starts.get(fam)
        for tw in ("FF49", "SYN9", "FF48", "FF49t"):
            k2 = (fam, tw, var)
            if k2 in books:
                xy = pd.concat([b["gross"].loc[st:END], books[k2]["gross"].loc[st:END]], axis=1).dropna()
                if len(xy) > 24:
                    corr.setdefault(f"{fam}|{var}", {})[f"{uname}~{tw}"] = round(float(xy.corr().iloc[0, 1]), 3)
    res["etf_twin_correlations"] = corr

    # ------------------------------------------------------------------ placebos
    log("placebos")
    plc = {}
    # (P1) IO network label permutation: does the economic network matter beyond generic cross-averaging?
    f, e = S_m
    for uname in ["U9", "FF48"]:
        Ug = U[uname]
        X = period_returns(Ug, f)
        H = holding_returns(Ug, e)
        uni = universe_mask(Ug, f)
        st = starts["io_both_m"]
        act = ev["io_both_m"][uname]["raw"]["all"]["sharpe"]
        act_rec = ev["io_both_m"][uname]["raw"]["rec"]["sharpe"]
        srs, srs_rec = [], []
        n = len(Ug["cols"])
        for _ in range(N_PERM):
            perm = rng.permutation(n)
            if uname == "FF48":
                S = io_signal_ff48(f, cal, X, "both", False, perm=perm)
            else:
                S = io_signal_etf(Ug, f, cal, X, uni, "both", False, perm=perm)
            W = rank_w(S, uni)
            g, nn, to, _ = run_book(W, H, Ug["cost"])
            bs = book_series(g, nn, to, cal, e, "m")["gross"]
            x = bs.loc[st:END]
            xr = bs.loc["2015-01-01":END]
            srs.append(x.mean() / x.std() * np.sqrt(12))
            srs_rec.append(xr.mean() / xr.std() * np.sqrt(12))
        srs, srs_rec = np.array(srs), np.array(srs_rec)
        plc[f"io_both_label_permutation_{uname}"] = {
            "actual_sharpe_all": act, "perm_mean": float(srs.mean()), "perm_sd": float(srs.std()),
            "p_value_one_sided": float((1 + (srs >= act).sum()) / (1 + len(srs))),
            "actual_sharpe_rec": act_rec, "perm_mean_rec": float(srs_rec.mean()),
            "p_value_rec": float((1 + (srs_rec >= act_rec).sum()) / (1 + len(srs_rec))), "n_perm": N_PERM}
        count()
    # (P2) random signals through the full pipeline (vol-managed + costs) on U9, monthly
    Ug = U["U9"]
    f, e = S_m
    H = holding_returns(Ug, e)
    uni = universe_mask(Ug, f)
    st = starts["mom121_m"]
    rr = {"raw_gross": [], "raw_net": [], "vm_gross": [], "vm_net": []}
    for _ in range(N_RAND):
        S = rng.standard_normal(H.shape)
        W = rank_w(S, uni)
        for var, ex in (("raw", None), ("vm", vm_exposure(exante_var(Ug, W, f)))):
            g, nn, to, _ = run_book(W, H, Ug["cost"], ex)
            b = book_series(g, nn, to, cal, e, "m")
            x, xn = b["gross"].loc[st:END], b["net"].loc[st:END]
            rr[f"{var}_gross"].append(x.mean() / x.std() * np.sqrt(12))
            rr[f"{var}_net"].append(xn.mean() / xn.std() * np.sqrt(12))
    plc["random_signal_pipeline_U9_monthly"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)),
                                                    "p95": float(np.percentile(v, 95))} for k, v in rr.items()}
    plc["random_signal_pipeline_U9_monthly"]["n"] = N_RAND
    res["placebo"] = plc
    log("   placebo", {k: (round(v.get("actual_sharpe_all", np.nan), 2), v.get("p_value_one_sided"))
                       for k, v in plc.items() if "perm" in k})

    # ------------------------------------------------------------------ summary table
    rows = []
    def row(fam, var, label_):
        for uname in ["U9", "U_ind", "U_ind_liq", "SYN9", "FF49", "FF49t", "FF48", "FF49big", "FF48big", "FF49cov"]:
            d = ev.get(fam, {}).get(uname, {}).get(var)
            if not d or not d.get("all"):
                continue
            a_, r_ = d["all"], d.get("rec") or {}
            rows.append({"family": fam, "variant": var, "label": label_, "universe": uname,
                         "tradable": uname.startswith("U"),
                         "start": a_.get("start"), "sr": a_.get("sharpe"), "sr_net": a_.get("sharpe_net"),
                         "t_nw": a_.get("t_nw"), "alpha_ann": a_.get("alpha_ann"), "alpha_t": a_.get("alpha_t"),
                         "to": a_.get("turnover"), "be_bps": a_.get("breakeven_bps"),
                         "sr_pre2015": (d.get("pre2015") or {}).get("sharpe"),
                         "sr_rec": r_.get("sharpe"), "sr_net_rec": r_.get("sharpe_net"),
                         "alpha_t_rec": r_.get("alpha_t"),
                         "sr_val1990": (d.get("val1990") or {}).get("sharpe"),
                         "alpha_t_val1990": (d.get("val1990") or {}).get("alpha_t")})
    for fam in ["mom121_m", "mom1m_m", "mom121_w", "mom1m_w", "mom121_mT2", "mom1m_mT2"]:
        for var in ("raw", "vm", "vm_cap3"):
            row(fam, var, f"{fam} {var}")
    for fam in ["prop_sym_m", "prop_full_m", "prop_anti_m", "prop_sym_mT2", "prop_full_mT2", "prop_anti_mT2"]:
        row(fam, "raw", fam)
    for fam in ["prop_full_h10", "prop_offdiag_h10", "mom_h10"]:
        row(fam, "stag", fam + " (10 staggered phases, daily)")
        row(fam, "phase0", fam + " (phase 0, 10d blocks, E5-comparable)")
    for fam in [f"io_{d_}_{t_}" for t_ in ("m", "mT2") for d_ in ("both", "cust", "supp", "both_xbea")]:
        row(fam, "raw", fam)
    res["summary_table"] = rows
    res["n_variants_tried"] = N_VARIANTS
    res["runtime_sec"] = round(time.time() - T0, 1)

    # print compact table
    log("SUMMARY (all = family start..2026-10; rec = 2015-01..2026-10)")
    for r in rows:
        print(f"  {r['label'][:44]:44s} {r['universe']:9s} {r['start']} SR {r['sr']:5.2f} net {r['sr_net']:5.2f} "
              f"a_t {r['alpha_t'] if r['alpha_t'] is not None else float('nan'):5.2f} TO {r['to']:.2f} "
              f"BE {r['be_bps']:6.1f} | pre15 {r['sr_pre2015'] if r['sr_pre2015'] is not None else float('nan'):5.2f}"
              f" rec {r['sr_rec'] if r['sr_rec'] is not None else float('nan'):5.2f} "
              f"net {r['sr_net_rec'] if r['sr_net_rec'] is not None else float('nan'):5.2f}"
              + (f" | v1990 {r['sr_val1990']:5.2f} a_t {r['alpha_t_val1990']:5.2f}" if r.get("sr_val1990") is not None
                 else ""))
    for k, v in inc.items():
        print("  INC", k, {u: (round(d["all"]["alpha_t"], 2) if d["all"].get("alpha_t") is not None else None,
                               round(d["rec"]["alpha_t"], 2) if d["rec"].get("alpha_t") is not None else None)
                           for u, d in v.items()})

    # ------------------------------------------------------------------ figures
    make_figs(books, starts, rows)
    p = core.save_json(res, EXP)
    log("saved", p, "| n_variants", N_VARIANTS)


def make_figs(books, starts, rows):
    keys = [("mom121_w", "vm", "12-1 mom, weekly, vol-managed"), ("mom121_m", "raw", "12-1 mom, monthly"),
            ("prop_sym_m", "raw", "monthly sym propagator"), ("prop_full_h10", "stag", "h=10 propagator (staggered)"),
            ("io_both_m", "raw", "IO 1-hop (both)"), ("mom1m_m", "raw", "1m mom, monthly")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (fam, var, ttl) in zip(axes.ravel(), keys):
        st = starts[fam]
        for uname, col, ls, which in (("U9", "C0", "-", "net"), ("U_ind", "C1", "-", "net"),
                                      ("SYN9", "C2", "--", "gross"), ("FF49", "C3", "--", "gross"),
                                      ("FF48", "C3", "--", "gross")):
            b = books.get((fam, uname, var))
            if b is None:
                continue
            x = b[which].loc[st:END]
            if b["freq"] == "d":   # vol-normalise for display only
                pass
            ax.plot(x.index, np.cumsum(x.values), color=col, ls=ls, lw=1.3,
                    label=f"{uname} ({which})")
        ax.axvline(pd.Timestamp("2015-01-01"), color="grey", lw=0.8, ls=":")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("R4: ETF tradable twins (ETFs net of 2/5 bp costs, solid) vs non-tradable FF49 / SYN9 twins (gross, "
                 "dashed); cumulative simple sum of returns", fontsize=11)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R4_cum_net.png", dpi=110)
    plt.close(fig)

    # Sharpe bars: full period and 2015+ for each family label, ETF gross/net vs twins
    labs = ["mom121_m raw", "mom121_m vm", "mom1m_m raw", "mom121_w raw", "mom121_w vm", "mom1m_w raw",
            "prop_sym_m", "prop_full_m", "prop_full_h10 (10 staggered phases, daily)", "io_both_m"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, which, ttl in ((axes[0], "all", "ETF sample (2000/2002 - 2026-10)"), (axes[1], "rec", "2015 - 2026-10")):
        xs = np.arange(len(labs))
        series = [("U9", "sr", "U9 gross", "C0", 0.0), ("U9", "sr_net", "U9 net", "#7fb3d5", 0.0),
                  ("U_ind", "sr", "U_ind gross", "C1", 0.0), ("U_ind", "sr_net", "U_ind net", "#f5b041", 0.0),
                  ("SYN9", "sr", "SYN9 gross", "C2", 0.0), ("FF49", "sr", "FF49/FF48 gross", "C3", 0.0)]
        wdt = 0.13
        for j, (u, key, lab, col, _) in enumerate(series):
            vals = []
            for L in labs:
                v = np.nan
                for r in rows:
                    uu = r["universe"]
                    if r["label"] == L and (uu == u or (u == "FF49" and uu == "FF48" and L.startswith("io"))):
                        v = r[key if which == "all" else (key + "_rec" if key == "sr_net" else "sr_rec")]
                vals.append(np.nan if v is None else v)
            ax.bar(xs + (j - 2.5) * wdt, vals, wdt, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([L.replace(" (10 staggered phases, daily)", " stag") for L in labs], rotation=35,
                           ha="right", fontsize=8)
        ax.set_title(ttl)
        ax.set_ylabel("annualised Sharpe")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R4_sharpe_bars.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
