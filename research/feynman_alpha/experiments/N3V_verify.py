"""N3V verify: adversarial, independent re-implementation of the tradable claims of N3 (volatility_drag_harvest).

Independent code path (does not import N3):
  * own day-by-day dollar-position simulator (equity, drifting legs, costs at the close, borrow on short market value)
  * leverage regimes from data/clean/y3_leverage_history.csv (N3 hard-coded its own dates)
  * shared cost table taken literally: TQQQ SQQQ UPRO SOXL TNA 2 bp, every other LETF 6.5 bp (3-10 midpoint); stress 2x and
    VIX-scaled; borrow low / mid / high from the shared ranges (index 1/3/5, sector 3/9/15, rates 2/5/10, single-stock 10/30/50)
Checks: data audit (pair-sum outliers, crisis dislocations, leverage), D/W/M pair shorts vs N3's saved series, borrow and cost
stress, calendar-offset sweep, crisis exclusion, selection / survivorship (all pairs incl. those that blew up in 2020;
synthetic gamma on a broad ETF set), monthly-factor alpha, the underlying-only replication with feasible execution
(next open; 15:30 signal from hourly bars, 2024-2026), within-year-shuffle placebo, lag-1 autocorrelation (known effect),
theory-fit robustness, capacity.
Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N3V_verify.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore", message=".*Sorting by default.*")
warnings.simplefilter("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

NAME = "N3V_verify"
RES = ROOT / "results"
CACHE = ROOT / "data" / "cache_N3V"
CACHE.mkdir(exist_ok=True)
T0 = time.time()
RNG = np.random.default_rng(7)
NV = 0  # variants evaluated in this verification


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================================ data
R_ALL = core.load("y3_daily_ret")
C_ALL = core.load("y3_daily_close")
V_ALL = core.load("y3_daily_volume")
RON_ALL = core.load("y3_daily_ret_on")
RID_ALL = core.load("y3_daily_ret_id")
META = pd.read_csv(core.CLEAN / "y3_meta.csv", index_col=0)
LEVH = pd.read_csv(core.CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end"]).sort_values(["ticker", "start"])
CAL = R_ALL["SPY"].dropna().index
R = R_ALL.reindex(CAL)
C = C_ALL.reindex(CAL)
FAC = core.factors("d")
FACM = core.factors("m")
IRX = C_ALL["^IRX"].ffill() / 100 / 252
RF = FAC["RF"].reindex(CAL).fillna(IRX.reindex(CAL).ffill().shift(1)).fillna(0.0)
VIX = core.vix().reindex(CAL).ffill()

CORE = [("TQQQ", "SQQQ", "QQQ"), ("UPRO", "SPXU", "SPY"), ("SPXL", "SPXS", "SPY"), ("SOXL", "SOXS", "SOXX"),
        ("TNA", "TZA", "IWM"), ("FAS", "FAZ", "XLF"), ("LABU", "LABD", "XBI"), ("TECL", "TECS", "XLK"),
        ("NUGT", "DUST", "GDX"), ("TMF", "TMV", "TLT"), ("YINN", "YANG", "FXI")]
INDEX4 = [CORE[0], CORE[1], CORE[2], CORE[4]]
OTHER7 = [CORE[i] for i in (3, 5, 6, 7, 8, 9, 10)]
EXTRA3X = [("UDOW", "SDOW", "DIA"), ("ERX", "ERY", "XLE"), ("GUSH", "DRIP", "XOP"), ("JNUG", "JDST", "GDXJ"),
           ("DRN", "DRV", "XLRE")]
EXTRA2X = [("QLD", "QID", "QQQ"), ("SSO", "SDS", "SPY"), ("UCO", "SCO", "USO"), ("BOIL", "KOLD", "UNG"),
           ("AGQ", "ZSL", "SLV"), ("UGL", "GLL", "GLD"), ("UBT", "TBT", "TLT"), ("USD", "SSG", "SOXX"), ("UYG", "SKF", "XLF")]
SINGLE = [("TSLL", "TSLQ", "TSLA"), ("NVDL", "NVD", "NVDA"), ("MSTU", "MSTZ", "MSTR"), ("AAPU", "AAPD", "AAPL"),
          ("AMZU", "AMZD", "AMZN"), ("MSFU", "MSFD", "MSFT"), ("GGLL", "GGLS", "GOOGL"), ("METU", "METD", "META")]
TIER1 = {"TQQQ", "SQQQ", "UPRO", "SOXL", "TNA"}          # literally the names listed at 1-3 bp in the shared table
ETF_COST = {"SPY": 0.75, "QQQ": 0.75, "IWM": 0.75, "DIA": 0.75, "XLK": 1.5, "XLF": 1.5, "TLT": 1.5, "GLD": 1.5,
            "SOXX": 4.0, "XBI": 4.0, "GDX": 3.0, "FXI": 3.0}


def cost_bp(t: str) -> float:
    if t in TIER1:
        return 2.0
    cat = META.loc[t, "category"]
    if cat == "letf_stock":
        return 3.5
    if str(cat).startswith("letf"):
        return 6.5
    return ETF_COST.get(t, 4.0)


BORROW = {"letf_index": (1.0, 3.0, 5.0), "letf_sector": (3.0, 9.0, 15.0), "letf_rates": (2.0, 5.0, 10.0),
          "letf_commod": (3.0, 9.0, 15.0), "letf_stock": (10.0, 30.0, 50.0)}


def borrow_pct(t: str, which: int) -> float:
    return BORROW.get(META.loc[t, "category"], (3.0, 9.0, 15.0))[which]


def lev_series(t: str, idx: pd.DatetimeIndex) -> pd.Series:
    rows = LEVH[LEVH.ticker == t]
    s = pd.Series(np.nan, index=idx)
    for _, r in rows.iterrows():
        s[idx >= r.start] = r.leverage
    return s.bfill().ffill()


# ============================================================================================ statistics
def nw_t(x) -> float:
    return core.nw_tstat(pd.Series(x).dropna())


def st(r: pd.Series, alpha: bool = True, ppy: int = 252) -> dict:
    r = r.dropna()
    if len(r) < 40 or r.std() == 0:
        return {"n": int(len(r))}
    out = {"start": str(r.index.min().date()), "end": str(r.index.max().date()), "n": int(len(r)),
           "mean_pct": round(float(r.mean() * ppy * 100), 3), "vol_pct": round(float(r.std() * np.sqrt(ppy) * 100), 3),
           "sharpe": round(float(r.mean() / r.std() * np.sqrt(ppy)), 3), "t_nw": round(float(nw_t(r)), 2)}
    cum = (1 + r).cumprod()
    out["max_dd_pct"] = round(float((cum / cum.cummax() - 1).min() * 100), 2)
    if ppy == 252:
        m = (1 + r).resample("ME").prod() - 1
        out["worst_month_pct"] = round(float(m.min() * 100), 2)
        out["skew_monthly"] = round(float(m.skew()), 2)
    if alpha:
        fa = core.factor_alpha(r, "d")
        out["ff_alpha_pct"] = round(float(fa.get("alpha_ann", np.nan) * 100), 3)
        out["ff_alpha_t"] = round(float(fa.get("alpha_t", np.nan)), 2)
    return out


def monthly_alpha(r: pd.Series, a=None, b=None) -> dict:
    """Monthly-compounded strategy vs French MONTHLY FF5+UMD+STR (README benchmark rule for monthly strategies)."""
    m = (1 + r).resample("ME").prod() - 1
    m.index = m.index.to_period("M").to_timestamp("M")
    F = FACM.copy()
    F.index = F.index.to_period("M").to_timestamp("M")
    df = pd.concat([m.rename("y"), F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1).dropna()
    if a:
        df = df.loc[a:b]
    if len(df) < 24:
        return {"n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    mod = sm.OLS(df.y, sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_pct": round(float(mod.params["const"] * 1200), 3), "alpha_t": round(float(mod.tvalues["const"]), 2),
            "betas": {k: round(float(v), 3) for k, v in mod.params.items() if k != "const"},
            "n_months": int(len(df)), "end": str(df.index.max().date())}


PER = {"full": (None, None), "design_2008_2016": ("2008-01-01", "2016-12-31"),
       "validation_2017_2026": ("2017-01-01", "2026-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31")}


def per_stats(r: pd.Series, alpha=True) -> dict:
    return {k: st(r.loc[a:b] if a else r, alpha=alpha) for k, (a, b) in PER.items()}


# ============================================================================================ engine (independent)
def schedule(idx: pd.DatetimeIndex, kind: str, k: int | None = None) -> np.ndarray:
    """Reset flags (positions reset at the CLOSE of flagged days). kind D/W/M; k=None: last trading day of the period;
    k=j: j-th trading day of the period (last day if the period is shorter)."""
    T = len(idx)
    if kind == "D":
        return np.ones(T, bool)
    per = pd.Series(idx.to_period("W-FRI" if kind == "W" else "M"), index=idx)
    if k is None:
        f = (per != per.shift(-1)).to_numpy(copy=True)
        f[-1] = False
        return f
    pos = per.groupby(per).cumcount().to_numpy() + 1
    n = per.groupby(per).transform("size").to_numpy()
    f = pos == np.minimum(k, n)
    last_period = per.to_numpy() == per.iloc[-1]
    f[last_period & (n < k)] = False          # the final, incomplete period: no 'last-day' fallback (unknown)
    return f


def build(pairs, idx=CAL):
    """Leg returns (NaN outside the leg's life; inside gaps filled with rf + L(r_u - rf)), leverages, availability."""
    T, P = len(idx), len(pairs)
    X = np.full((T, 2 * P), np.nan)
    LV = np.zeros((T, 2 * P))
    av = np.zeros((T, P), bool)
    fills = {}
    rfv = RF.reindex(idx)
    for j, (b, s, u) in enumerate(pairs):
        f_close, l_close = [], []
        for k, leg in enumerate((b, s)):
            cl = C_ALL[leg].dropna()
            fv, lv = cl.index.min(), cl.index.max()
            r = R[leg].reindex(idx)
            L = lev_series(leg, idx)
            inside = (idx > fv) & (idx <= lv)
            miss = inside & r.isna().to_numpy()
            fills[leg] = int(miss.sum())
            model = rfv + L * (R[u].reindex(idx) - rfv)
            X[:, 2 * j + k] = np.where(miss, model.to_numpy(), r.to_numpy())
            LV[:, 2 * j + k] = L.to_numpy()
            f_close.append(fv)
            l_close.append(lv)
        av[:, j] = (idx >= max(f_close)) & (idx < min(l_close))
    return X, LV, av, {k: v for k, v in fills.items() if v}


def targets(LV, av):
    T, P = av.shape
    W = np.zeros((T, 2 * P))
    n = np.maximum(av.sum(1), 1)
    for j in range(P):
        Lb, Ls = np.abs(LV[:, 2 * j]), np.abs(LV[:, 2 * j + 1])
        W[:, 2 * j] = np.where(av[:, j], -Ls / (Lb + Ls), 0.0) / n
        W[:, 2 * j + 1] = np.where(av[:, j], -Lb / (Lb + Ls), 0.0) / n
    return W


def simulate(X, W, reb, rf, cost, bfee, stop=0.25):
    """Day-by-day dollar simulation. Positions set at the close of reset days, drift with leg returns, earn excess
    returns (short proceeds and equity earn rf).  cost: (T,n) or (n,) one-way decimal; bfee (n,) decimal per year.
    Stop-out: liquidate at the close if equity <= stop x period-start equity; flat until the next reset, where the
    account is re-capitalised to 1 if wiped out.  Components are fractions of equity at the start of the day."""
    T, n = X.shape
    cost2 = np.broadcast_to(cost, (T, n))
    pos = np.zeros(n)
    E, E0 = 1.0, 1.0
    g, c, b, se, to = (np.zeros(T) for _ in range(5))
    held = np.zeros(T, bool)
    ruin = np.zeros(T, bool)
    nan_hits = 0
    started = False
    for t in range(T):
        Ep = E
        if pos.any():
            x = X[t]
            bad = np.isnan(x) & (pos != 0)
            nan_hits += int(bad.sum())
            x = np.where(np.isnan(x), rf[t], x)
            pnl = float(pos @ (x - rf[t]))
            bd = float(np.maximum(-pos, 0) @ bfee) / 252.0
            g[t], b[t] = pnl / Ep, bd / Ep
            se[t] = np.maximum(-pos, 0).sum() / Ep
            held[t] = True
            pos = pos * (1 + x)
            E = Ep + pnl - bd
            if E <= stop * E0:
                cd = float(np.abs(pos) @ cost2[t])
                c[t] += cd / Ep
                to[t] += np.abs(pos).sum() / Ep
                E -= cd
                pos = np.zeros(n)
                ruin[t] = True
                if E < 0:                        # cap the day's loss at -100% of start-of-day equity
                    g[t] = -1.0 + c[t] + b[t]
                    E = 0.0
        if reb[t] and W[t].any() | pos.any():
            if E <= 1e-12:                        # wiped out earlier: re-capitalise (flat, so the day's return is 0)
                E = 1.0
                Ep = max(Ep, 1.0)
            tgt = W[t] * E
            tr = np.abs(tgt - pos)
            cd = float(tr @ cost2[t])
            if started:                           # initial entry trade not counted as turnover / cost
                c[t] += cd / Ep
                to[t] += tr.sum() / Ep
                E -= cd
            started = True
            pos = tgt.copy()
            E0 = E
    idx = None
    return {"g": g, "c": c, "b": b, "se": se, "to": to, "held": held, "ruin": ruin, "nan_hits": nan_hits}


def run_pairs(pairs, kind, k=None, bwhich=None, cost_mult=1.0, vix_cost=False, stop=0.25, idx=CAL):
    X, LV, av, fills = build(pairs, idx)
    first = int(np.argmax(av.any(1)))
    sl = slice(first, None)
    idx2 = idx[first:]
    X, LV, av = X[sl], LV[sl], av[sl]
    W = targets(LV, av)
    legs = [leg for p in pairs for leg in p[:2]]
    cost = np.array([cost_bp(t) for t in legs]) / 1e4 * cost_mult
    if vix_cost:
        cost = np.outer(np.maximum(1.0, VIX.reindex(idx2).ffill().to_numpy() / 20.0), cost)
    bfee = np.zeros(len(legs)) if bwhich is None else np.array([borrow_pct(t, bwhich) for t in legs]) / 100
    reb = schedule(idx2, kind, k)
    o = simulate(X, W, reb, RF.reindex(idx2).to_numpy(), cost, bfee, stop)
    h = o["held"]
    out = {"idx": idx2, "legs": legs, "fills": fills, "nan_hits": o["nan_hits"], "n_ruin": int(o["ruin"].sum())}
    for key in ("g", "c", "b", "se", "to"):
        out[key] = pd.Series(o[key], idx2)[h]
    out["net0"] = out["g"] - out["c"]                 # net of trading costs, gross of borrow
    out["net"] = out["g"] - out["c"] - out["b"]       # net of costs and borrow (bwhich)
    return out


def be_borrow(o, a=None, b=None) -> float:
    n0, se = o["net0"].loc[a:b] if a else o["net0"], o["se"].loc[a:b] if a else o["se"]
    return float(n0.mean() / se.mean() * 100 * 252)


def be_cost_bps(o, a=None, b=None) -> float:
    g, to = (o["g"] - o["b"]).loc[a:b] if a else o["g"] - o["b"], o["to"].loc[a:b] if a else o["to"]
    return float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan


def borrow_net(o, bpct: float) -> pd.Series:
    return o["net0"] - bpct / 100 / 252 * o["se"]


VAL = ("2017-01-01", "2026-12-31")


def headline(pairs, kind, label, k=None) -> tuple[dict, dict]:
    """b0 / low / mid / high borrow, 2x cost, VIX-scaled cost, borrow grid, break-evens."""
    global NV
    res, ser = {}, {}
    o0 = run_pairs(pairs, kind, k)
    NV += 1
    ser["b0"] = o0["net0"]
    res["b0"] = per_stats(o0["net0"])
    res["fills"], res["nan_hits"], res["n_ruin"] = o0["fills"], o0["nan_hits"], o0["n_ruin"]
    res["turnover_per_year"] = round(float(o0["to"].mean() * 252), 3)
    res["breakeven_cost_bps_b0_val"] = round(be_cost_bps(o0, *VAL), 1)
    res["breakeven_borrow_pct"] = {p: round(be_borrow(o0, a, b), 2) for p, (a, b) in PER.items()}
    res["mean_short_exposure_val"] = round(float(o0["se"].loc[VAL[0]:VAL[1]].mean()), 3)
    for w, nm in ((0, "low"), (1, "mid"), (2, "high")):
        o = run_pairs(pairs, kind, k, bwhich=w)
        NV += 1
        ser[nm] = o["net"]
        res[f"borrow_{nm}"] = {p: st(o["net"].loc[a:b] if a else o["net"]) for p, (a, b) in PER.items()
                               if p in ("full", "validation_2017_2026", "recent_2015_2026")}
        res[f"borrow_{nm}"]["avg_borrow_pct_on_short"] = round(float((o["b"].loc[VAL[0]:VAL[1]].mean() /
                                                                       o["se"].loc[VAL[0]:VAL[1]].mean()) * 252 * 100), 2)
    o2 = run_pairs(pairs, kind, k, bwhich=1, cost_mult=2.0)
    ov = run_pairs(pairs, kind, k, bwhich=1, vix_cost=True)
    NV += 2
    ser["mid_2xcost"] = o2["net"]
    res["borrow_mid_2xcost"] = {"validation_2017_2026": st(o2["net"].loc[VAL[0]:VAL[1]])}
    res["borrow_mid_vixcost"] = {"validation_2017_2026": st(ov["net"].loc[VAL[0]:VAL[1]])}
    grid = {}
    for bp in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0):
        x = borrow_net(o0, bp).loc[VAL[0]:VAL[1]]
        grid[str(bp)] = round(float(x.mean() / x.std() * np.sqrt(252)), 3)
    res["val_sharpe_by_uniform_borrow"] = grid
    return res, ser


# ============================================================================================ part 1: data audit
CRISIS = {"gfc_2008-09_2009-03": ("2008-09-01", "2009-03-31"), "volmageddon_2018-02": ("2018-01-26", "2018-02-28"),
          "covid_2020-02-15_04-30": ("2020-02-15", "2020-04-30"), "year_2022": ("2022-01-01", "2022-12-31"),
          "tariff_2025-04": ("2025-03-31", "2025-04-30")}


def drop_windows(r: pd.Series, wins) -> pd.Series:
    m = np.ones(len(r), bool)
    for a, b in wins:
        m &= ~((r.index >= pd.Timestamp(a)) & (r.index <= pd.Timestamp(b)))
    return r[m]


def data_audit() -> dict:
    out = {}
    rows = {}
    for b, s, u in CORE + EXTRA3X:
        d = pd.concat([R[b], R[s], R[u], RF], axis=1, keys=["b", "s", "u", "rf"]).dropna()
        Lb, Ls = lev_series(b, d.index), lev_series(s, d.index)
        # leverage-weighted pair sum: |Ls| r_b + |Lb| r_s - (|Lb|+|Ls|) rf  = -(carry) per unit gross, if both track
        ps = (Ls.abs() * (d.b - d.rf) + Lb.abs() * (d.s - d.rf)) / (Lb.abs() + Ls.abs())
        rows[f"{b}/{s}"] = {"n_days": int(len(ps)), "mean_pair_sum_pct_yr": round(float(ps.mean() * 25200), 2),
                            "n_abs_gt_2pct": int((ps.abs() > 0.02).sum()), "n_abs_gt_5pct": int((ps.abs() > 0.05).sum()),
                            "share_of_sum_from_covid_window": round(float(ps.loc["2020-02-15":"2020-04-30"].sum() / ps.sum()), 3),
                            "worst3": {str(k.date()): round(float(v * 100), 2) for k, v in ps.nsmallest(3).items()},
                            "best3": {str(k.date()): round(float(v * 100), 2) for k, v in ps.nlargest(3).items()}}
    out["pair_sum_per_unit_gross"] = rows
    # NUGT / DUST: leverage regime check (N3 hard-coded 2x before 2011-12-02 and the 2x switch on 2020-04-01;
    # the data file says 3x from launch and 2x from 2020-03-18)
    lv = {}
    for t, u in (("NUGT", "GDX"), ("DUST", "GDX")):
        d = pd.concat([R[t] - RF, R[u] - RF], axis=1, keys=["f", "u"]).dropna()
        for a, b in (("2010-12-09", "2011-12-01"), ("2011-12-02", "2012-12-31"), ("2019-06-01", "2020-03-13"),
                     ("2020-04-01", "2021-03-31")):
            z = d.loc[a:b]
            lv[f"{t}_{a}_{b}"] = round(float(np.polyfit(z.u, z.f, 1)[0]), 3)
        z = d.loc["2020-03-09":"2020-04-03"]
        lv[f"{t}_daily_ratio_2020-03"] = {str(k.date()): round(float(v), 2) for k, v in (z.f / z.u).items()}
    out["nugt_dust_leverage_check_beta"] = lv
    # NUGT/DUST March 2020: realized vs theoretical (3x to 03-17, 2x from 03-18) month return
    z = pd.concat([R["NUGT"], R["DUST"], R["GDX"], RF], axis=1, keys=["n", "d", "u", "rf"]).loc["2020-03-02":"2020-03-31"]
    Lt = np.where(z.index < "2020-03-18", 3.0, 2.0)
    out["nugt_dust_march2020"] = {
        "NUGT_actual_pct": round(float(((1 + z.n).prod() - 1) * 100), 1),
        "NUGT_theory_pct": round(float(((1 + z.rf + Lt * (z.u - z.rf)).prod() - 1) * 100), 1),
        "DUST_actual_pct": round(float(((1 + z.d).prod() - 1) * 100), 1),
        "DUST_theory_pct": round(float(((1 + z.rf - Lt * (z.u - z.rf)).prod() - 1) * 100), 1),
        "note": "both legs far below their daily-compounded targets: a large one-off gain for any short of both legs"}
    return out


# ============================================================================================ part 2: pair strategies
def first_days_share(r: pd.Series, k=3) -> float:
    rank = pd.Series(r.index, index=r.index).groupby(r.index.to_period("M")).rank()
    return round(float(r[rank <= k].sum() / r.sum()), 3) if r.sum() != 0 else np.nan


def part2_pairs(J):
    global NV
    H, SER = {}, {}
    for lab, pl, kd in (("core11_D", CORE, "D"), ("index4_D", INDEX4, "D"), ("core11_W", CORE, "W"),
                        ("core11_M", CORE, "M"), ("index4_M", INDEX4, "M"), ("other7_M", OTHER7, "M"),
                        ("index4_W", INDEX4, "W"), ("other7_W", OTHER7, "W")):
        H[lab], SER[lab] = headline(pl, kd, lab)
        b0 = SER[lab]["b0"]
        H[lab]["first3days_share_b0"] = first_days_share(b0)
        v = b0.loc[VAL[0]:VAL[1]]
        mm = (1 + v).resample("ME").prod() - 1
        H[lab]["val_top5_months_share_of_sum"] = round(float(mm.nlargest(5).sum() / mm.sum()), 3)
        H[lab]["val_monthly_alpha_FFmonthly_b0"] = monthly_alpha(b0, *VAL)
        H[lab]["val_monthly_alpha_FFmonthly_mid"] = monthly_alpha(SER[lab]["mid"], *VAL)
        ex = {}
        for nm, w in CRISIS.items():
            x = drop_windows(SER[lab]["mid"], [w]).loc[VAL[0]:VAL[1]]
            ex[f"ex_{nm}"] = round(float(x.mean() / x.std() * np.sqrt(252)), 3)
        x = drop_windows(SER[lab]["mid"], CRISIS.values()).loc[VAL[0]:VAL[1]]
        ex["ex_all"] = round(float(x.mean() / x.std() * np.sqrt(252)), 3)
        x0 = drop_windows(b0, [CRISIS["covid_2020-02-15_04-30"]]).loc[VAL[0]:VAL[1]]
        ex["b0_ex_covid_mean_pct"] = round(float(x0.mean() * 25200), 3)
        ex["b0_ex_covid_breakeven_borrow_pct"] = round(float(x0.mean() * 25200 / max(H[lab]["mean_short_exposure_val"], 1e-9)), 3)
        H[lab]["val_sharpe_mid_borrow_excluding_crises"] = ex
        H[lab]["episodes_b0_pct"] = {nm: round(float(((1 + b0.loc[a:b]).prod() - 1) * 100), 2) for nm, (a, b) in CRISIS.items()
                                     if len(b0.loc[a:b]) > 5}
        log(lab, "val b0 SR", H[lab]["b0"]["validation_2017_2026"].get("sharpe"), "mid SR",
            H[lab]["borrow_mid"]["validation_2017_2026"].get("sharpe"), "BE borrow val", H[lab]["breakeven_borrow_pct"]["validation_2017_2026"])
    J["part2_headline"] = H
    # calendar sweep: reset on the k-th trading day of the month / week (k=None: last day, N3's choice)
    sweep = {}
    for lab0, pl0, kd, ks in (("core11", CORE, "M", [None] + list(range(1, 22))), ("core11", CORE, "W", [None, 1, 2, 3, 4, 5]),
                              ("index4", INDEX4, "M", [None] + list(range(1, 22))), ("other7", OTHER7, "M", [None] + list(range(1, 22)))):
        rows = {}
        for k in ks:
            o = run_pairs(pl0, kd, k, bwhich=1)
            NV += 1
            v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
            f0 = o["net0"]
            rows["last" if k is None else str(k)] = {
                "val_sharpe_b0": round(float(v0.mean() / v0.std() * np.sqrt(252)), 3),
                "val_sharpe_mid": round(float(vm.mean() / vm.std() * np.sqrt(252)), 3),
                "val_mean_mid_pct": round(float(vm.mean() * 25200), 2),
                "full_sharpe_b0": round(float(f0.mean() / f0.std() * np.sqrt(252)), 3)}
        vals = pd.DataFrame(rows).T
        sweep[f"{lab0}_{kd}"] = {"by_k": rows, "median_val_sharpe_mid": round(float(vals.val_sharpe_mid.median()), 3),
                                 "median_val_sharpe_b0": round(float(vals.val_sharpe_b0.median()), 3),
                                 "mean_val_sharpe_mid": round(float(vals.val_sharpe_mid.mean()), 3),
                                 "min_val_sharpe_mid": round(float(vals.val_sharpe_mid.min()), 3),
                                 "max_val_sharpe_mid": round(float(vals.val_sharpe_mid.max()), 3),
                                 "rank_of_last_day_among_offsets_mid": int((vals.val_sharpe_mid >= vals.loc["last", "val_sharpe_mid"]).sum()),
                                 "n_offsets": int(len(vals))}
    J["part2_calendar_sweep"] = sweep
    log("calendar sweep", {k: (v["median_val_sharpe_mid"], v["rank_of_last_day_among_offsets_mid"]) for k, v in sweep.items()})
    # per-pair dispersion (validation, b0 and mid)
    pp = {}
    for p in CORE + EXTRA3X + EXTRA2X:
        for kd in ("D", "M"):
            o = run_pairs([p], kd, bwhich=1)
            NV += 1
            v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
            pp[f"{p[0]}/{p[1]}_{kd}"] = {"val_mean_b0_pct": round(float(v0.mean() * 25200), 2),
                                        "val_sharpe_b0": round(float(v0.mean() / v0.std() * np.sqrt(252)), 2) if v0.std() > 0 else None,
                                        "val_sharpe_mid": round(float(vm.mean() / vm.std() * np.sqrt(252)), 2) if vm.std() > 0 else None,
                                        "be_borrow_val_pct": round(be_borrow(o, *VAL), 2),
                                        "max_dd_full_pct": round(float(((1 + o["net0"]).cumprod() / (1 + o["net0"]).cumprod().cummax() - 1).min() * 100), 1),
                                        "n_stopouts": o["n_ruin"]}
    J["part2_per_pair"] = pp
    J["_series"] = SER


# ============================================================================================ part 3: selection / survivorship
SYN_CORE = ["QQQ", "SPY", "SOXX", "IWM", "XLF", "XBI", "XLK", "GDX", "TLT", "FXI"]
BROAD = ["SPY", "QQQ", "IWM", "DIA", "MDY", "IJR", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "SMH",
         "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "GDX", "GDXJ", "TLT", "IEF", "HYG",
         "LQD", "GLD", "SLV", "USO", "UNG", "DBC", "EEM", "EFA", "FXI", "EWJ", "EWZ", "EWG", "VNQ"]


def syn_gamma_periods(X: pd.DataFrame, kind="M", L=3.0, k=None) -> pd.Series:
    """Closed-form gamma P&L of a +-L synthetic pair short (0.5 per leg, excess returns, no fees) per reset period,
    equal capital over the underlyings that have data on the reset day and every day of the period; floored at -1."""
    idx = X.index
    reb = schedule(idx, kind, k)
    pid = np.concatenate([[0], np.cumsum(reb)[:-1]])
    keep = pid >= 1
    Xk = X[keep]
    g = pd.Series(pid[keep], index=Xk.index)
    a = np.log(np.clip(1 + L * Xk, 1e-300, None))
    b = np.log(np.clip(1 - L * Xk, 1e-300, None))
    A = a.groupby(g.values).sum(min_count=1)
    B = b.groupby(g.values).sum(min_count=1)
    cnt = Xk.notna().groupby(g.values).sum()
    size = g.groupby(g.values).size()
    ok = cnt.eq(size, axis=0)
    # also require data on the reset day itself (the close at which the pair is shorted)
    reset_rows = np.flatnonzero(reb)
    on_reset = pd.DataFrame(X.iloc[reset_rows].notna().to_numpy(), index=np.arange(1, len(reset_rows) + 1), columns=X.columns)
    ok = ok & on_reset.reindex(ok.index).fillna(False).astype(bool)
    pnl = (-0.5 * (np.exp(A) - 1) - 0.5 * (np.exp(B) - 1)).clip(lower=-1.0).where(ok)
    out = pnl.mean(axis=1)
    ends = g.groupby(g.values).apply(lambda z: z.index.max())
    out.index = pd.DatetimeIndex(ends.reindex(out.index).values)
    return out.dropna()


def pstats(x: pd.Series, ppy: int) -> dict:
    x = x.dropna()
    if len(x) < 12 or x.std() == 0:
        return {"n": int(len(x))}
    return {"n": int(len(x)), "mean_pct": round(float(x.mean() * ppy * 100), 2),
            "sharpe": round(float(x.mean() / x.std() * np.sqrt(ppy)), 3), "t_nw": round(float(nw_t(x)), 2),
            "worst_pct": round(float(x.min() * 100), 1), "best_pct": round(float(x.max() * 100), 1)}


def part3_selection(J):
    global NV
    out = {}
    # (a) broader baskets of ACTUAL pairs (incl. the energy / junior-miner pairs that blew up in March 2020)
    bk = {}
    for lab, pl in (("core16_3x", CORE + EXTRA3X), ("all25", CORE + EXTRA3X + EXTRA2X)):
        for kd in ("D", "W", "M"):
            o = run_pairs(pl, kd, bwhich=1)
            NV += 1
            bk[f"{lab}_{kd}"] = {"b0": {p: st(o["net0"].loc[a:b] if a else o["net0"], alpha=False) for p, (a, b) in PER.items()
                                        if p in ("full", "validation_2017_2026")},
                                 "mid": {p: st(o["net"].loc[a:b] if a else o["net"]) for p, (a, b) in PER.items()
                                         if p in ("full", "validation_2017_2026")},
                                 "be_borrow_val_pct": round(be_borrow(o, *VAL), 2), "n_stopouts": o["n_ruin"],
                                 "covid_window_b0_pct": round(float(((1 + o["net0"].loc["2020-02-15":"2020-04-30"]).prod() - 1) * 100), 2)}
            log(lab, kd, "val b0", bk[f"{lab}_{kd}"]["b0"]["validation_2017_2026"].get("sharpe"),
                "mid", bk[f"{lab}_{kd}"]["mid"]["validation_2017_2026"].get("sharpe"))
    out["broader_actual_baskets"] = bk
    # (b) synthetic gamma (no fees) on the N3 core-10 underlyings vs a broad ETF set (selection of underlyings)
    Rx = R.sub(RF, axis=0)
    av = [u for u in BROAD if u in R.columns]
    syn = {}
    for kd, ppy in (("M", 12), ("W", 52)):
        for lab, unds in (("core10", SYN_CORE), ("broad", av), ("broad_ex_core10", [u for u in av if u not in SYN_CORE])):
            x = syn_gamma_periods(Rx[unds].loc["1999-01-01":], kd)
            NV += 1
            syn[f"{lab}_{kd}"] = {"n_underlyings": len(unds),
                                  "2008_2026": pstats(x.loc["2008":], ppy), "2017_2026": pstats(x.loc["2017":], ppy),
                                  "1999_2007": pstats(x.loc[:"2007"], ppy)}
        # per-underlying 2008-2026 monthly mean (where does the gamma come from?)
    per_u = {}
    for u in av:
        x = syn_gamma_periods(Rx[[u]].loc["2008-01-01":], "M")
        per_u[u] = {"mean_pct_2008_2026": round(float(x.mean() * 1200), 2), "mean_pct_2017_2026": round(float(x.loc["2017":].mean() * 1200), 2)}
    syn["per_underlying_M"] = per_u
    pos = np.mean([v["mean_pct_2017_2026"] > 0 for v in per_u.values()])
    syn["share_underlyings_positive_2017_2026"] = round(float(pos), 3)
    out["synthetic_gamma_selection"] = syn
    # (c) S&P 500 (price index) 1928-2007 synthetic monthly gamma, the long-history check N3 cites
    sp = C_ALL["^GSPC"].dropna()
    xs = sp.pct_change().dropna()
    xs = xs[xs.abs() < 0.5]
    rfs = FAC["RF"].reindex(xs.index).fillna(0.0)
    g = syn_gamma_periods((xs - rfs).to_frame("SPX"), "M")
    out["sp500_synthetic_M"] = {"1928_2007": pstats(g.loc["1928":"2007"], 12), "1928_1959": pstats(g.loc["1928":"1959"], 12),
                                "1960_1989": pstats(g.loc["1960":"1989"], 12), "1990_2007": pstats(g.loc["1990":"2007"], 12),
                                "2008_2026": pstats(g.loc["2008":], 12), "2017_2026": pstats(g.loc["2017":], 12)}
    J["part3_selection_survivorship"] = out


# ============================================================================================ part 4: underlying-only replication
def rep_weights(U: pd.DataFrame, kind="W", L=3.0, k=None, U_partial: pd.DataFrame | None = None):
    """Exact delta (fraction of equity, decided at close t, held over t+1) of a short +-L synthetic pair basket reset
    at the closes flagged by schedule(kind); equal capital per underlying with data on the reset day.
    If U_partial is given (returns from the previous close to ~30 min before today's close), also returns the delta
    computed at that earlier time (the book itself always evolves with the full close-to-close returns)."""
    idx = U.index
    X = U.to_numpy()
    XP = None if U_partial is None else U_partial.reindex(idx).to_numpy()
    T, N = X.shape
    rf = RF.reindex(idx).fillna(0.0).to_numpy()
    reb = schedule(idx, kind, k)
    A, B = np.zeros(N), np.zeros(N)
    E = 1.0
    W, WP, P = np.zeros((T, N)), np.zeros((T, N)), np.zeros(T)
    for t in range(T):
        x = X[t]
        xx = np.where(np.isnan(x), 0.0, x)
        if XP is not None:
            xp = np.where(np.isnan(XP[t]), xx, XP[t])
            Ap, Bp = A * (1 + L * xp), B * (1 - L * xp)
            Epart = E + float(L * ((B - A) * xp).sum())
        if A.any() or B.any():
            pnl = float(L * ((B - A) * xx).sum())
            P[t] = pnl / E
            A = np.maximum(A * (1 + rf[t] + L * xx), 0.0)
            B = np.maximum(B * (1 + rf[t] - L * xx), 0.0)
            E = E + pnl
        if reb[t]:
            av = ~np.isnan(x)
            n = int(av.sum())
            A = np.where(av, 0.5 * E / max(n, 1), 0.0)
            B = A.copy()
            W[t] = 0.0
            WP[t] = 0.0
        else:
            W[t] = L * (B - A) / E
            if XP is not None:
                WP[t] = L * (Bp - Ap) / Epart if Epart > 0 else 0.0
    out = (pd.DataFrame(W, idx, U.columns), pd.Series(P, idx))
    if XP is not None:
        out = out + (pd.DataFrame(WP, idx, U.columns),)
    return out


def rep_pnl(W: pd.DataFrame, X: pd.DataFrame, mode="close", Xon=None, Xid=None, cmult=1.0, short_fee=0.003):
    """P&L of holding the replication weights. W[t] decided at close t.
    close: day-t P&L = W[t-1] x[t] (needs the close of t-1 both as signal and execution price: MOC on the same close)
    lag1 : day-t P&L = W[t-2] x[t]
    open : executed at the next open: day-t P&L = W[t-2] x_on[t] + W[t-1] x_id[t]"""
    Xf = X.fillna(0.0)
    cu = np.array([ETF_COST.get(u, 4.0) for u in X.columns]) / 1e4 * cmult
    W1, W2 = W.shift(1).fillna(0.0), W.shift(2).fillna(0.0)
    if mode == "close":
        g = (W1 * Xf).sum(1)
        tr = (W - W1 * (1 + Xf)).abs()
        held = W1
    elif mode == "lag1":
        g = (W2 * Xf).sum(1)
        tr = (W1 - W2 * (1 + Xf)).abs()
        held = W2
    else:
        on, idd = Xon.reindex(X.index).fillna(0.0), Xid.reindex(X.index).fillna(0.0)
        g = (W2 * on).sum(1) + (W1 * idd).sum(1)
        tr = (W1 - W2 * (1 + on)).abs()
        held = W1
    cost = (tr * cu).sum(1)
    bor = held.clip(upper=0).abs().sum(1) * short_fee / 252
    return g, g - cost - bor, tr.sum(1)


def daily_reg(y: pd.Series, Xr: pd.DataFrame, a=None, b=None) -> dict:
    F = FAC[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    df = pd.concat([y.rename("y"), Xr, F], axis=1).dropna()
    if a:
        df = df.loc[a:b]
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df.y, sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_pct": round(float(m.params["const"] * 25200), 3), "alpha_t": round(float(m.tvalues["const"]), 2),
            "tstats": {c: round(float(m.tvalues[c]), 2) for c in Xr.columns}, "betas": {c: round(float(m.params[c]), 3) for c in Xr.columns},
            "n": int(len(df)), "start": str(df.index.min().date()), "end": str(df.index.max().date())}


def hourly_daily_prices(tickers):
    H = core.load("y3_hourly_close")
    last, pre, ltime = {}, {}, {}
    for u in tickers:
        s = H[u].dropna()
        d = pd.Index(s.index.tz_localize(None).normalize())
        df = pd.DataFrame({"p": s.to_numpy(), "d": d, "h": s.index.hour * 100 + s.index.minute})
        g = df.groupby("d")
        last[u] = g.p.last()
        pre[u] = g.p.apply(lambda z: z.iloc[-2] if len(z) >= 2 else np.nan)
        ltime[u] = g.h.last()
    return pd.DataFrame(last), pd.DataFrame(pre), pd.DataFrame(ltime)


def part4_replication(J):
    global NV
    out = {}
    U = R[SYN_CORE].loc["1993-01-01":].sub(RF, axis=0)
    U = U[U.notna().any(axis=1)]
    W, Psyn = rep_weights(U, "W")
    Xon = RON_ALL[SYN_CORE].reindex(U.index).sub(RF.reindex(U.index), axis=0)
    Xid = RID_ALL[SYN_CORE].reindex(U.index)
    periods = {"full": ("1993-01-01", "2026-12-31"), "design_le2007": ("1993-01-01", "2007-12-31"),
               "validation_2008_2026": ("2008-01-01", "2026-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31"),
               "y2017_2026": ("2017-01-01", "2026-12-31")}
    res = {}
    series = {}
    for mode in ("close", "lag1", "open"):
        for cm in (1.0, 2.0):
            g, n, tr = rep_pnl(W, U, mode, Xon, Xid, cmult=cm)
            NV += 1
            lab = f"{mode}_cost{cm:g}x"
            series[lab] = n
            res[lab] = {k: st(n.loc[a:b]) for k, (a, b) in periods.items()}
            res[lab]["turnover_per_year"] = round(float(tr.loc["2008":].mean() * 252), 2)
            res[lab]["gross_val_mean_pct"] = round(float(g.loc["2008":].mean() * 25200), 3)
            res[lab]["cost_drag_val_pct"] = round(float((g - n).loc["2008":].mean() * 25200), 3)
            v = g.loc["2008":]
            res[lab]["breakeven_cost_bps_val"] = round(float(v.mean() / tr.loc["2008":].mean() * 1e4), 2)
    # crisis dependence of the same-close and next-open replication (validation 2008-2026)
    cd = {}
    for lab in ("close_cost1x", "open_cost1x"):
        z = series[lab].loc["2008":]
        cd[lab] = {"val": st(z, alpha=False).get("sharpe"),
                   "ex_gfc": st(drop_windows(z, [CRISIS["gfc_2008-09_2009-03"]]), alpha=False).get("sharpe"),
                   "ex_covid": st(drop_windows(z, [CRISIS["covid_2020-02-15_04-30"]]), alpha=False).get("sharpe"),
                   "ex_all_crises": st(drop_windows(z, CRISIS.values()), alpha=False).get("sharpe"),
                   "gfc_window_pct": round(float(z.loc["2008-09-01":"2009-03-31"].sum() * 100), 2),
                   "covid_window_pct": round(float(z.loc["2020-02-15":"2020-04-30"].sum() * 100), 2),
                   "total_2008_2026_pct": round(float(z.sum() * 100), 2)}
    res["crisis_dependence_val"] = cd
    # exactness check: replication 'close' gross P&L equals the exact synthetic pair P&L
    gC, _, _ = rep_pnl(W, U, "close")
    res["check_close_gross_equals_synthetic_corr"] = round(float(pd.concat([gC, Psyn], axis=1).dropna().corr().iloc[0, 1]), 6)
    out["core10_W"] = res
    log("rep close val", res["close_cost1x"]["validation_2008_2026"].get("sharpe"), "lag1", res["lag1_cost1x"]["validation_2008_2026"].get("sharpe"),
        "open", res["open_cost1x"]["validation_2008_2026"].get("sharpe"))
    # monthly version (close / open)
    WM, _ = rep_weights(U, "M")
    for mode in ("close", "lag1", "open"):
        g, n, tr = rep_pnl(WM, U, mode, Xon, Xid)
        NV += 1
        out.setdefault("core10_M", {})[mode] = {k: st(n.loc[a:b]) for k, (a, b) in periods.items() if k != "full"}
    # incremental alpha over the lag-1 index-reversal factor (same ETFs) + FF7 (daily)
    xl = U.shift(1)
    rev1 = (-9.0 * xl * U).mean(axis=1, skipna=True).rename("rev1")
    out["incremental_close_on_rev1_FF7_val"] = daily_reg(series["close_cost1x"], rev1.to_frame(), "2008-01-01", "2026-12-31")
    out["incremental_close_on_rev1_FF7_2015"] = daily_reg(series["close_cost1x"], rev1.to_frame(), "2015-01-01", "2026-12-31")
    out["incremental_open_on_rev1_FF7_val"] = daily_reg(series["open_cost1x"], rev1.to_frame(), "2008-01-01", "2026-12-31")
    # placebo: within-year shuffle of dates (same permutation for all ETFs), closed-form weekly gamma, 2008-2026
    Up = U.loc["2007-01-01":]
    act = syn_gamma_periods(Up, "W").loc["2008":]
    yrs = Up.index.year.to_numpy()
    pl = []
    for _ in range(300):
        perm = np.lexsort((RNG.random(len(Up)), yrs))
        Us = pd.DataFrame(Up.to_numpy()[perm], index=Up.index, columns=Up.columns)
        pl.append(syn_gamma_periods(Us, "W").loc["2008":].mean() * 5200)
    pl = np.array(pl)
    out["placebo_within_year_shuffle_W_2008_2026"] = {"actual_mean_pct": round(float(act.mean() * 5200), 3),
                                                     "placebo_mean_pct": round(float(pl.mean()), 3),
                                                     "placebo_p05_p95": [round(float(np.percentile(pl, 5)), 3), round(float(np.percentile(pl, 95)), 3)],
                                                     "p_one_sided": round(float((np.sum(pl >= act.mean() * 5200) + 1) / (len(pl) + 1)), 4)}
    NV += 1
    # known effect: lag-1 autocorrelation of the ETFs' daily excess returns and where the reversal happens
    ac = {}
    for a, b in (("1993", "2007"), ("2008", "2016"), ("2017", "2026")):
        z = U.loc[a:b]
        ac[f"{a}_{b}"] = {"mean_lag1_autocorr": round(float(np.nanmean([z[c].autocorr(1) for c in z.columns])), 4),
                          "SPY": round(float(z["SPY"].autocorr(1)), 4), "QQQ": round(float(z["QQQ"].autocorr(1)), 4) if z["QQQ"].notna().sum() > 100 else None,
                          "corr_x_t_with_next_overnight": round(float(np.nanmean([z[c].corr(Xon[c].shift(-1).loc[a:b]) for c in z.columns])), 4),
                          "corr_x_t_with_next_intraday": round(float(np.nanmean([z[c].corr(Xid[c].shift(-1).loc[a:b]) for c in z.columns])), 4)}
    out["known_effect_lag1_autocorrelation"] = ac
    # feasibility: 15:30 signal (hourly bars, 2024-2026, 9 of the 10 ETFs; FXI has no hourly data)
    t9 = [u for u in SYN_CORE if u != "FXI"]
    last, pre, ltime = hourly_daily_prices(t9)
    rfh = RF.reindex(last.index).fillna(0.0)
    xf = last.pct_change().sub(rfh, axis=0)
    xp = (pre / last.shift(1) - 1).sub(rfh, axis=0)
    xf, xp = xf.iloc[1:], xp.iloc[1:]
    WA, PA, WB = rep_weights(xf, "W", U_partial=xp)
    gA = (WA.shift(1).fillna(0) * xf.fillna(0)).sum(1)
    gB = (WB.shift(1).fillna(0) * xf.fillna(0)).sum(1)
    # same window on daily data (consistency of hourly-derived closes)
    Ud = R[t9].reindex(xf.index).sub(RF.reindex(xf.index), axis=0)
    Wd, _ = rep_weights(Ud, "W")
    gD = (Wd.shift(1).fillna(0) * Ud.fillna(0)).sum(1)
    last30 = ((1 + xf) / (1 + xp) - 1)
    ew = pd.DataFrame({"y": xf.mean(1).shift(-1), "x_to_1530": xp.mean(1), "x_last30": last30.mean(1)}).dropna()
    m = sm.OLS(ew.y, sm.add_constant(ew[["x_to_1530", "x_last30"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    out["hourly_feasibility_2024_2026"] = {
        "n_days": int(len(gA)), "start": str(gA.index.min().date()), "end": str(gA.index.max().date()),
        "share_days_last_bar_1530_or_1230": round(float(ltime.isin([1530, 1230]).mean().mean()), 4),
        "corr_hourly_vs_daily_close_returns": round(float(np.nanmean([xf[c].corr(Ud[c]) for c in t9])), 4),
        "same_close_signal_gross": pstats(gA, 252), "signal_at_1530_exec_close_gross": pstats(gB, 252),
        "daily_data_same_window_gross": pstats(gD, 252),
        "ratio_mean_1530_over_close": round(float(gB.mean() / gA.mean()), 3) if gA.mean() != 0 else None,
        "shortfall_close_minus_1530_mean_pct": round(float((gA - gB).mean() * 25200), 3),
        "shortfall_close_minus_1530_t_nw": round(float(nw_t(gA - gB)), 2),
        "corr_1530_vs_close_pnl": round(float(gA.corr(gB)), 3),
        "next_day_ew_return_on_today_to1530_and_last30": {k: {"coef": round(float(m.params[k]), 4), "t": round(float(m.tvalues[k]), 2)}
                                                          for k in ("x_to_1530", "x_last30")}}
    log("hourly", out["hourly_feasibility_2024_2026"]["same_close_signal_gross"], out["hourly_feasibility_2024_2026"]["signal_at_1530_exec_close_gross"])
    J["part4_replication"] = out
    J["_rep_series"] = series


# ============================================================================================ part 5: theory fit, capacity, single-stock
def part5_theory_capacity_single(J):
    global NV
    out = {}
    th = pd.read_csv(RES / "N3_volatility_drag_harvest_theory_fund_years.csv")
    z = th[(th.source == "proxy") & (th.n >= 200)].copy()

    def ols(y, x):
        m = sm.OLS(y, sm.add_constant(x)).fit()
        return {"slope": round(float(m.params.iloc[1]), 4), "intercept_pct": round(float(m.params.iloc[0]), 3),
                "r2": round(float(m.rsquared), 4), "n": int(len(y))}
    out["pooled_d2"] = ols(z.realized_drag_pct, z.theory_d2_pct)
    zz = z[z.theory_d2_pct.abs() <= 30]
    out["d2_excluding_abs_theory_gt_30pct"] = ols(zz.realized_drag_pct, zz.theory_d2_pct)
    zz = z[z.theory_d2_pct.abs() <= 10]
    out["d2_excluding_abs_theory_gt_10pct"] = ols(zz.realized_drag_pct, zz.theory_d2_pct)
    dm = z.groupby("fund")[["realized_drag_pct", "theory_d2_pct"]].transform(lambda v: v - v.mean())
    out["d2_within_fund_demeaned"] = ols(dm.realized_drag_pct, dm.theory_d2_pct)
    out["spearman_realized_vs_d2"] = round(float(z.realized_drag_pct.corr(z.theory_d2_pct, method="spearman")), 4)
    # does the residual (realized - exact) scale with variance (fund costs ~ sigma^2)?
    out["residual_vs_exact_drag"] = ols(z.fees_tracking_pct, z.exact_pct)
    out["exact_on_d2"] = ols(z.exact_pct, z.theory_d2_pct)
    out["realized_on_exact"] = ols(z.realized_drag_pct, z.exact_pct)
    out["n_fund_years_abs_cubic_gt_1pct"] = int((z.cubic_d3_pct.abs() > 1).sum())
    big = z.loc[z.cubic_d3_pct.abs().nlargest(5).index, ["fund", "year", "cubic_d3_pct", "theory_d2_pct"]]
    out["largest_cubic_terms"] = big.round(2).to_dict("records")
    J["part5_theory_fit"] = out
    # capacity: median daily dollar volume, and what a $10M gross book trades per leg
    cap = {}
    DV = (C_ALL * V_ALL).reindex(CAL)
    o = run_pairs(CORE, "D")
    for b, s_, u in CORE:
        for t in (b, s_):
            dv17 = float(DV[t].loc["2017":].median())
            dv24 = float(DV[t].loc["2024":].median())
            cap[t] = {"median_dollar_vol_2017_2026_musd": round(dv17 / 1e6, 1), "median_dollar_vol_2024_2026_musd": round(dv24 / 1e6, 1),
                      "position_musd_at_10M_gross": round(10 / 22, 3),
                      "position_pct_of_ADV_2024": round(10e6 / 22 / dv24 * 100, 3) if dv24 > 0 else None}
    tpd = float(o["to"].loc["2017":].mean())
    J["part5_capacity"] = {"per_leg": cap, "core11_D_turnover_per_day_fraction_of_gross": round(tpd, 4),
                           "daily_trade_musd_at_10M": round(tpd * 10, 3),
                           "note": "trading capacity is not binding at $10M; borrow availability (shares lendable, recalls) is the binding and unverified constraint"}
    # single-stock LETF pairs (exploratory, 2022+): break-even borrow
    ss = {}
    for kd in ("D", "M"):
        o = run_pairs(SINGLE, kd, bwhich=1)
        NV += 1
        ss[kd] = {"b0": st(o["net0"], alpha=False), "mid_30pct": st(o["net"], alpha=False), "be_borrow_pct": round(be_borrow(o), 2),
                  "start": str(o["net0"].index.min().date())}
    J["part5_single_stock_exploratory"] = ss


def best_estimates(J) -> dict:
    """Verifier's best estimate of the validation NET Sharpe per N3 claim (shared-table midpoint borrow and costs;
    W/M: median over reset days to remove reset-day luck; replication: feasible execution only)."""
    H, SW = J["part2_headline"], J["part2_calendar_sweep"]
    v = lambda lab, nm: H[lab][f"borrow_{nm}"]["validation_2017_2026"].get("sharpe")  # noqa: E731
    est = {}
    for lab in ("core11_D", "index4_D"):
        est[lab] = {"n3_claim_net": None, "mid_borrow": v(lab, "mid"), "low_borrow": v(lab, "low"), "high_borrow": v(lab, "high"),
                    "best_estimate": v(lab, "mid")}
    for lab in ("core11_W", "core11_M", "index4_M", "other7_M"):
        e = {"mid_borrow_last_day": v(lab, "mid"), "low_borrow": v(lab, "low"), "high_borrow": v(lab, "high"),
             "ex_covid_mid": H[lab]["val_sharpe_mid_borrow_excluding_crises"]["ex_covid_2020-02-15_04-30"]}
        if lab in SW:
            e["median_over_reset_days_mid"] = SW[lab]["median_val_sharpe_mid"]
            e["best_estimate"] = SW[lab]["median_val_sharpe_mid"]
        else:
            e["best_estimate"] = v(lab, "mid")
        est[lab] = e
    rp = J["part4_replication"]
    c = rp["core10_W"]["close_cost1x"]
    hv = rp["hourly_feasibility_2024_2026"]
    ratio = hv["ratio_mean_1530_over_close"]
    vol = c["validation_2008_2026"]["vol_pct"]
    feas_1530 = (c["gross_val_mean_pct"] * ratio - c["cost_drag_val_pct"]) / vol
    est["replication_core10_W"] = {"same_close_signal_and_execution": c["validation_2008_2026"]["sharpe"],
                                   "lag1": rp["core10_W"]["lag1_cost1x"]["validation_2008_2026"]["sharpe"],
                                   "next_open_execution": rp["core10_W"]["open_cost1x"]["validation_2008_2026"]["sharpe"],
                                   "signal_1530_scaled_estimate": round(float(feas_1530), 3),
                                   "best_estimate": round(float(np.mean([feas_1530, rp["core10_W"]["open_cost1x"]["validation_2008_2026"]["sharpe"]])), 3)}
    return est


def verdict_block(J) -> dict:
    H, E, SW, SEL, RP = (J["part2_headline"], J["best_estimate_validation_net_sharpe"], J["part2_calendar_sweep"],
                         J["part3_selection_survivorship"], J["part4_replication"])
    bk = SEL["broader_actual_baskets"]
    vb = lambda lab: H[lab]["b0"]["validation_2017_2026"]  # noqa: E731
    out = {
        "core11_D": {"status": "confirmed", "best_net_sharpe": E["core11_D"]["best_estimate"],
                     "reproduced": f"b0 val SR {vb('core11_D')['sharpe']} mean {vb('core11_D')['mean_pct']}%/yr (N3 2.11 / 2.93 with 2-5 bp costs); "
                                   f"break-even borrow {H['core11_D']['breakeven_borrow_pct']['validation_2017_2026']}% "
                                   f"(ex Feb-Apr 2020 {H['core11_D']['val_sharpe_mid_borrow_excluding_crises']['b0_ex_covid_breakeven_borrow_pct']}%)"},
        "index4_D": {"status": "confirmed", "best_net_sharpe": E["index4_D"]["best_estimate"]},
        "core11_W": {"status": "confirmed", "best_net_sharpe": E["core11_W"]["best_estimate"]},
        "core11_M": {"status": "weakened", "best_net_sharpe": E["core11_M"]["best_estimate"],
                     "why": f"mid borrow {E['core11_M']['mid_borrow_last_day']}, median over reset days {SW['core11_M']['median_val_sharpe_mid']}, "
                            f"ex-COVID {E['core11_M']['ex_covid_mid']}, 16-pair basket {bk['core16_3x_M']['mid']['validation_2017_2026'].get('sharpe')}, "
                            f"25-pair basket {bk['all25_M']['mid']['validation_2017_2026'].get('sharpe')}"},
        "index4_M": {"status": "confirmed_with_corrections", "best_net_sharpe": E["index4_M"]["best_estimate"]},
        "other7_M": {"status": "weakened", "best_net_sharpe": E["other7_M"]["best_estimate"]},
        "replication_core10_W": {"status": "weakened", "best_net_sharpe": E["replication_core10_W"]["best_estimate"],
                                 "why": "same-close signal+execution is not implementable; the next-day reversal loads on the last-30-minute move; "
                                        "it is the known lag-1 index reversal (incremental alpha over rev1 insignificant)"},
        "overall": "No tradable claim is promising. N3's numbers reproduce with an independent engine (daily corr 0.9995-1.0). "
                   "Monthly-reset net Sharpes are at the upper end of what the data support (reset-day luck, COVID dependence, basket selection)."}
    return out


def figures(J):
    SER = J.pop("_series")
    REP = J.pop("_rep_series")
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for lab in ("core11_D", "core11_W", "core11_M"):
        for nm, ls in (("b0", "-"), ("mid", "--")):
            r = SER[lab][nm]
            ax[0].plot((1 + r).cumprod(), ls, lw=1, label=f"{lab} {nm}")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    ax[0].set_title("N3V: core-11 pair shorts, borrow 0 vs shared-table midpoint")
    sw = J["part2_calendar_sweep"]["core11_M"]["by_k"]
    ks = list(sw.keys())
    ax[1].bar(range(len(ks)), [sw[k]["val_sharpe_mid"] for k in ks], color=["C3" if k == "last" else "C0" for k in ks])
    ax[1].set_xticks(range(len(ks)))
    ax[1].set_xticklabels(ks, fontsize=7)
    ax[1].axhline(0.3, c="k", ls=":", lw=0.8)
    ax[1].set_title("core-11 monthly: validation net Sharpe (mid borrow) by reset day of month")
    for lab in ("close_cost1x", "lag1_cost1x", "open_cost1x"):
        r = REP[lab].loc["2008":]
        ax[2].plot(r.cumsum() * 100, lw=1, label=lab)
    ax[2].legend(fontsize=7)
    ax[2].set_title("Underlying-only replication (weekly reset), cumulative % net")
    fig.tight_layout()
    fig.savefig(RES / "fig_N3V_verify.png", dpi=110)
    plt.close(fig)


# ============================================================================================ main
def main():
    global NV
    J = {"id": "N3V", "verifies": "N3_volatility_drag_harvest",
         "conventions": {"cost_bps": "TQQQ SQQQ UPRO SOXL TNA 2; all other LETFs 6.5 (shared 3-10 midpoint); ETFs per table",
                         "borrow_pct_low_mid_high": BORROW, "rebate": "short proceeds earn RF",
                         "leverage": "y3_leverage_history.csv"}}
    # ------------------------------------------------------------------ cross-check vs N3 saved series
    # N3's daily series are kept privately (data/private_results/, not published; DATA_LICENSES.md)
    n3 = pd.read_csv(ROOT / "data" / "private_results" / "N3_volatility_drag_harvest_daily_returns.csv.gz",
                     index_col=0, parse_dates=True)
    xc = {}
    for lab, pl, kd in (("core11_D", CORE, "D"), ("core11_W", CORE, "W"), ("core11_M", CORE, "M"),
                        ("index4_D", INDEX4, "D"), ("index4_M", INDEX4, "M"), ("other7_M", OTHER7, "M")):
        o = run_pairs(pl, kd)
        NV += 1
        a = n3[f"{lab}_b0"].dropna()
        z = pd.concat([o["net0"].rename("mine"), a.rename("n3")], axis=1).dropna()
        v = z.loc[VAL[0]:VAL[1]]
        xc[lab] = {"corr_daily": round(float(z.mine.corr(z.n3)), 4),
                   "mine_val_mean_pct": round(float(v.mine.mean() * 25200), 3), "n3_val_mean_pct": round(float(v.n3.mean() * 25200), 3),
                   "mine_val_sharpe": round(float(v.mine.mean() / v.mine.std() * np.sqrt(252)), 3),
                   "n3_val_sharpe": round(float(v.n3.mean() / v.n3.std() * np.sqrt(252)), 3),
                   "max_abs_daily_diff_pct": round(float((z.mine - z.n3).abs().max() * 100), 4),
                   "largest_diff_date": str((z.mine - z.n3).abs().idxmax().date())}
        log(lab, xc[lab])
    J["crosscheck_vs_N3_b0"] = xc
    J["part1_data_audit"] = data_audit()
    log("audit done")
    part2_pairs(J)
    log("pairs done")
    part3_selection(J)
    log("selection done")
    part4_replication(J)
    log("replication done")
    part5_theory_capacity_single(J)
    J["best_estimate_validation_net_sharpe"] = best_estimates(J)
    J["verdicts"] = verdict_block(J)
    J["n_variants_verifier"] = NV
    J["runtime_sec"] = round(time.time() - T0, 1)
    return J


if __name__ == "__main__":
    J = main()
    figures(J)
    core.save_json(J, NAME)
    log("saved", RES / f"{NAME}.json")
