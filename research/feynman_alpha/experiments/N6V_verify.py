"""N6V_verify: adversarial verification of the tradable claims of N6_overnight_intraday_channels.

Independent re-implementation (own code) of the four claims:
  (B) ON_only_IWM               overnight-only IWM (buy at the close auction, sell at the next open auction)
  (C) TOP_ON ETFs               hold overnight the top third of 30 ETFs ranked by past-21-day overnight return
  (D) TOP_ON 38 stocks          same rule on the 38 liquid stocks (hindsight list), 2008+
  (E) DD_rev EW4                day-session reversal: day position at the open of t+1 = -clip(z_id_t, -2, 2)/2
Checks: return construction (own vs shared y3_daily_ret* files), open-print quality, look-ahead / alignment,
costs (shared-table low end, N6 level, 2x stress), capacity, crisis and top-day dependence, placebos,
known-effect baselines (close-to-close reversal, buy-and-hold, static overnight clientele), multiple testing.

Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N6V_verify.py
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
from data_terms import private_figure  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
EXP = "N6V_verify"
CACHE = ROOT / "data" / "cache_N6V"
CACHE.mkdir(exist_ok=True)
T0 = time.time()
RNG = np.random.default_rng(7)
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PER = {"full": (None, None), "design": (None, "2007-12-31"), "validation": ("2008-01-01", "2026-12-31"),
       "recent": ("2015-01-01", "2026-12-31"), "post2020": ("2020-01-01", "2026-12-31"),
       "v2017": ("2017-01-01", "2026-12-31")}
CRISES = {"GFC_2008-09_2009-06": ("2008-09-01", "2009-06-30"), "2011_downgrade": ("2011-08-01", "2011-10-31"),
          "2015_Aug": ("2015-08-17", "2015-09-30"), "Volmageddon_2018-02": ("2018-02-01", "2018-02-28"),
          "Q4_2018": ("2018-10-01", "2018-12-31"), "COVID_2020-02_05": ("2020-02-20", "2020-05-31"),
          "bear_2022": ("2022-01-01", "2022-12-31")}
IDX4 = ["SPY", "QQQ", "IWM", "DIA"]
SPDR = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
INDUSTRY = ["SMH", "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "ITA", "GDX", "GDXJ"]
STOCKS38 = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO",
            "SMCI", "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY",
            "UNH", "WMT", "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
MEGA = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "AVGO", "TSLA", "BRK-B", "JPM", "XOM", "LLY", "UNH", "WMT",
        "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "NFLX", "AMD", "INTC", "MU", "TSM", "BA"]
CRYPTO_LINKED = ["COIN", "MSTR", "MARA", "RIOT", "CLSK", "HOOD"]
UNSEEN_US = ["VNQ", "MTUM", "QUAL", "USMV", "VLUE", "SPLV", "SPHB", "ARKK"]       # not used by N6 at all
UNSEEN_INTL = ["EWJ", "EWG", "EWZ", "INDA", "KWEB", "FXI", "EFA", "EEM"]
UNSEEN_OTHER = ["TLT", "IEF", "HYG", "LQD", "GLD", "SLV"]
N_VARIANTS = []
VERDICTS: dict = {}   # filled in below main() definitions after inspecting results (judgment, see verdict text)


def var(n):
    N_VARIANTS.append(n)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def rnd(o):
    if isinstance(o, dict):
        return {str(k): rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


# ============================================================================= data (own construction)
def build():
    f = CACHE / "rets.pkl"
    if f.exists():
        return pd.read_pickle(f)
    tick = sorted(set(IDX4 + SPDR + INDUSTRY + STOCKS38 + UNSEEN_US + UNSEEN_INTL + UNSEEN_OTHER + ["MDY", "IJR", "RSP"]))
    raw = {k: core.load(f"y3_daily_{k}") for k in ("open", "close", "adjclose", "volume")}
    raw = {k: v[[t for t in tick if t in v.columns]] for k, v in raw.items()}
    cal = raw["adjclose"]["SPY"].dropna().index
    out = {k: {} for k in ("r", "on", "id", "dv", "open_eq_prevclose")}
    for t in raw["adjclose"].columns:
        a, c, o, v = (raw[k][t] for k in ("adjclose", "close", "open", "volume"))
        ok = a.notna() & c.notna() & o.notna() & (a > 0) & (c > 0) & (o > 0)
        a, c, o, v = a[ok], c[ok], o[ok], v[ok]
        if len(a) < 100:
            continue
        # total-return overnight leg: the open is converted to the adjusted (dividend) scale of ITS OWN day
        adj_open = o * (a / c)
        r = a.pct_change()
        on = adj_open / a.shift(1) - 1
        idr = c / o - 1
        bad = (r.abs() > 0.9) | (on.abs() > 0.9) | (idr.abs() > 0.9)          # bad ticks (none in ETFs)
        out["r"][t], out["on"][t], out["id"][t] = r.mask(bad), on.mask(bad), idr.mask(bad)
        out["dv"][t] = c * v
        out["open_eq_prevclose"][t] = (o == c.shift(1)).astype(float)
    D = {k: pd.DataFrame(v).reindex(cal) for k, v in out.items()}
    # daily RF: French monthly RF / number of NYSE days in the month (French daily RF is rounded to 1bp/day);
    # after the French file ends: previous day's ^IRX / 252
    fm = core.factors("m")["RF"].copy()
    fm.index = fm.index.to_period("M")
    per = cal.to_period("M")
    nd = pd.Series(per).value_counts()
    rf = pd.Series(fm.reindex(per).values / nd.reindex(per).values, index=cal)
    irx = core.load("y3_daily_close")["^IRX"].reindex(cal).ffill().shift(1) / 100 / 252
    D["rf"] = rf.fillna(irx)
    D["cal"] = cal
    # shared files (built by src/build_round3.py) for a cross-check
    sh = {k: core.load(f"y3_daily_{k}") for k in ("ret", "ret_on", "ret_id")}
    D["shared"] = {k: v[[t for t in D["r"].columns if t in v.columns]].reindex(cal) for k, v in sh.items()}
    pd.to_pickle(D, f)
    return D


def sl(x, p):
    a, b = PER[p] if isinstance(p, str) else p
    return x.loc[a:b]


def sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def st(x, ff=True):
    x = pd.Series(x).dropna()
    if len(x) < 100:
        return None
    cum = (1 + x).cumprod()
    o = {"start": str(x.index.min().date()), "end": str(x.index.max().date()), "n": len(x),
         "mean_ann_pct": x.mean() * 25200, "vol_ann_pct": x.std() * np.sqrt(252) * 100, "sharpe": sr(x),
         "t_nw": core.nw_tstat(x), "max_dd_pct": float((cum / cum.cummax() - 1).min() * 100)}
    if ff:
        a = core.factor_alpha(x, "d")
        o["ff7_alpha_ann_pct"] = a.get("alpha_ann", np.nan) * 100
        o["ff7_alpha_t"] = a.get("alpha_t")
    return o


def hac(y, X):
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(df) < 100:
        return {"alpha_ann_pct": np.nan, "alpha_t": np.nan, "n": len(df)}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann_pct": float(m.params["const"] * 25200), "alpha_t": float(m.tvalues["const"]),
            "betas": {c: round(float(m.params[c]), 3) for c in X.columns if c in m.params.index and c not in FCOLS},
            "n": int(len(df))}


def ewma_vol(x, lam=0.94, minp=40):
    """Past-only EWMA vol: the value at t uses data through t-1."""
    return np.sqrt((x ** 2).ewm(alpha=1 - lam, min_periods=minp, adjust=False, ignore_na=True).mean()).shift(1)


def crisis_table(x):
    out = {"all": sr(sl(x, "validation"))}
    v = sl(x, "validation")
    keep = pd.Series(True, index=v.index)
    for k, (a, b) in CRISES.items():
        m = (v.index >= a) & (v.index <= b)
        out[f"ex_{k}"] = sr(v[~m])
        keep &= ~m
    out["ex_all_crises"] = sr(v[keep.values])
    out["only_crises_share_of_pnl"] = float(v[~keep.values].sum() / v.sum()) if v.sum() != 0 else np.nan
    out["frac_days_in_crises"] = float((~keep).mean())
    return out


def topday_table(x):
    v = sl(x, "validation").dropna()
    s = v.sort_values()
    k1 = max(int(len(v) * 0.01), 1)
    return {"share_pnl_top1pct_days": float(s.iloc[-k1:].sum() / v.sum()) if v.sum() != 0 else np.nan,
            "sharpe_drop_best10": sr(s.iloc[:-10]), "sharpe_drop_best10_worst10": sr(s.iloc[10:-10]),
            "best5_days": {str(d.date()): float(r_ * 1e4) for d, r_ in s.iloc[-5:].items()},
            "frac_positive_years": float((v.groupby(v.index.year).sum() > 0).mean())}


# ============================================================================= A: data checks
def part_a(D):
    log("A: data checks")
    out = {}
    sh = D["shared"]
    cmp_ = {}
    for t in IDX4 + SPDR + INDUSTRY + STOCKS38:
        if t not in D["on"].columns or t not in sh["ret_on"].columns:
            continue
        a = pd.concat([D["on"][t], sh["ret_on"][t]], axis=1).dropna()
        b = pd.concat([D["id"][t], sh["ret_id"][t]], axis=1).dropna()
        c = pd.concat([D["r"][t], sh["ret"][t]], axis=1).dropna()
        cmp_[t] = {"n_on": len(a), "maxabs_on_bp": float((a.iloc[:, 0] - a.iloc[:, 1]).abs().max() * 1e4),
                   "maxabs_id_bp": float((b.iloc[:, 0] - b.iloc[:, 1]).abs().max() * 1e4),
                   "maxabs_r_bp": float((c.iloc[:, 0] - c.iloc[:, 1]).abs().max() * 1e4)}
    out["own_vs_shared_returns"] = {"n_tickers": len(cmp_),
                                    "max_abs_diff_bp_on": max(v["maxabs_on_bp"] for v in cmp_.values()),
                                    "max_abs_diff_bp_id": max(v["maxabs_id_bp"] for v in cmp_.values()),
                                    "max_abs_diff_bp_r": max(v["maxabs_r_bp"] for v in cmp_.values()),
                                    "worst": sorted(cmp_.items(), key=lambda kv: -kv[1]["maxabs_on_bp"])[:3]}
    # compounding identity (1+on)(1+id) = 1+r
    e = ((1 + D["on"]) * (1 + D["id"]) - 1 - D["r"]).abs().max().max()
    out["identity_max_err"] = float(e)
    # open == previous close frequency, 2008-2026, by group
    eq = D["open_eq_prevclose"]
    out["open_eq_prevclose_2008plus_pct"] = {g: float(sl(eq[[t for t in tk if t in eq.columns]], "validation").mean().mean() * 100)
                                             for g, tk in (("IDX4", IDX4), ("SPDR", SPDR), ("INDUSTRY", INDUSTRY), ("STOCKS38", STOCKS38))}
    # hourly cross-check (2024-02..2026-12): daily open vs hourly 09:30 open, daily close vs 15:30 bar close
    ho, hc = core.load("y3_hourly_open"), core.load("y3_hourly_close")
    op, cl = core.load("y3_daily_open"), core.load("y3_daily_close")
    hx = {}
    for t in IDX4 + ["XLK", "XLF", "SMH", "KRE", "XBI", "GDX"]:
        if t not in ho.columns:
            continue
        o_ = ho[t].dropna()
        idx = o_.index.tz_convert("America/New_York") if o_.index.tz is not None else o_.index
        df = pd.DataFrame({"o": o_.values, "c": hc[t].reindex(o_.index).values, "day": idx.tz_localize(None).normalize(),
                           "hm": idx.strftime("%H:%M")})
        o930 = df[df.hm == "09:30"].set_index("day")["o"]
        c1530 = df[df.hm == "15:30"].set_index("day")["c"]
        do = op[t].reindex(o930.index)
        dc = cl[t].reindex(c1530.index)
        ro = (o930 / do - 1).dropna()
        rc = (c1530 / dc - 1).dropna()
        hx[t] = {"n": len(ro), "median_abs_open_diff_bp": float(ro.abs().median() * 1e4),
                 "p95_abs_open_diff_bp": float(ro.abs().quantile(0.95) * 1e4),
                 "median_abs_close_diff_bp": float(rc.abs().median() * 1e4),
                 "p95_abs_close_diff_bp": float(rc.abs().quantile(0.95) * 1e4)}
    out["hourly_vs_daily_prints"] = hx
    return out


# ============================================================================= B: overnight-only IWM
def part_b(D):
    log("B: overnight-only IWM (and SPY QQQ DIA)")
    out = {}
    series = {}
    for t in IDX4:
        d = pd.concat([D["r"][t], D["on"][t], D["id"][t], D["rf"]], axis=1, keys=["r", "on", "id", "rf"]).dropna()
        d = d.iloc[1:]
        BH, ON, ID = d.r - d.rf, d.on - d.rf, d.id
        o = {"first_date": str(d.index.min().date()), "periods": {}}
        for p in ("full", "design", "validation", "recent", "v2017", "post2020"):
            on_p, bh_p = sl(ON, p), sl(BH, p)
            if len(on_p) < 200:
                continue
            q = {"BH": st(bh_p), "ON_gross": st(on_p), "ID_gross": st(sl(ID, p), ff=False),
                 "breakeven_bp_one_way": float(on_p.mean() / 2 * 1e4)}
            for c in (0.5, 1.0, 2.0):
                q[f"ON_net_{c}bp"] = st(on_p - 2 * c / 1e4, ff=False)
            q["inc_net1bp_vs_BH"] = hac(on_p - 2e-4, bh_p.to_frame("BH"))
            F = core.factors("d")[FCOLS]
            q["inc_net1bp_vs_BH_FF7"] = hac(on_p - 2e-4, pd.concat([bh_p.rename("BH"), F], axis=1))
            q["inc_net1bp_vs_BH_FF7_SMB_beta"] = None
            o["periods"][p] = q
        var(f"B_{t}")
        series[t] = {"BH": BH, "ON": ON, "ON_net1": ON - 2e-4, "ON_net2": ON - 4e-4}
        if t == "IWM":
            # how much of the validation edge over BH comes from size: regress ON_net on BH, SMB only
            F = core.factors("d")
            v = sl(ON - 2e-4, "validation")
            o["inc_vs_BH_plus_SMB_only"] = hac(v, pd.concat([sl(BH, "validation").rename("BH"), F["SMB"]], axis=1))
            o["crises_net1bp"] = crisis_table(ON - 2e-4)
            o["topdays_net1bp"] = topday_table(ON - 2e-4)
            o["topdays_gross"] = topday_table(ON)
            diff = (ON - 2e-4 - BH)
            yr = sl(diff, "validation").groupby(sl(diff, "validation").index.year).sum()
            o["net1bp_minus_BH_by_year_pct"] = {int(k): float(v_ * 100) for k, v_ in yr.items()}
            o["frac_years_net1bp_beats_BH_validation"] = float((yr > 0).mean())
            # moving-block bootstrap of the Sharpe difference (net 1bp minus BH), validation
            a = pd.concat([sl(ON - 2e-4, "validation"), sl(BH, "validation")], axis=1).dropna().values
            n, L = len(a), 21
            diffs = []
            for _ in range(500):
                s0 = RNG.integers(0, n - L, size=n // L)
                ix = (s0[:, None] + np.arange(L)).ravel()
                b = a[ix]
                s_ = b.mean(0) / b.std(0) * np.sqrt(252)
                diffs.append(s_[0] - s_[1])
            s0 = a.mean(0) / a.std(0) * np.sqrt(252)
            o["sharpe_diff_net1bp_minus_BH_validation"] = {"diff": float(s0[0] - s0[1]), "boot_se": float(np.std(diffs)),
                                                           "p_le0": float((np.array(diffs) <= 0).mean())}
            # day-of-week
            vv = sl(ON, "validation")
            o["share_gross_on_profit_monday_validation"] = float(vv[vv.index.dayofweek == 0].sum() / vv.sum())
            o["frac_days_monday"] = float((vv.index.dayofweek == 0).mean())
        out[t] = o
    # multiple-testing context: IWM is the best of the four index ETFs (and of 29 part-1 instruments in N6)
    out["selection_note"] = ("IWM chosen ex post as the only index ETF beating buy-and-hold in every period; "
                             "N6 tested 29 part-1 instruments")
    return out, series


# ============================================================================= C/D: overnight rotation
def xs_overnight(D, tk, start, cost, liq=False, signal="on21", lag=0, cost_mult=1.0, exclude=None):
    tk = [t for t in tk if t in D["on"].columns and (exclude is None or t not in exclude)]
    ON, ID, R = D["on"][tk].loc[start:], D["id"][tk].loc[start:], D["r"][tk].loc[start:]
    rf = D["rf"].reindex(ON.index)
    lon = np.log1p(ON)
    if signal == "on21":
        S = lon.rolling(21, min_periods=20).sum()
    elif signal == "on252":
        S = lon.rolling(252, min_periods=240).sum()
    elif signal == "onexp":
        S = lon.expanding(min_periods=252).mean()
    elif signal == "rev21_cc":                         # close-to-close past month (placebo-ish baseline)
        S = np.log1p(R).rolling(21, min_periods=20).sum()
    else:
        raise ValueError(signal)
    elig = (R.notna().rolling(63).sum() >= 60) & S.notna()
    if liq:
        med = D["dv"][tk].loc[start:].rolling(63, min_periods=40).median()
        elig &= (med >= 20e6) & (R.notna().rolling(252).sum() >= 240)
    S = S.where(elig)
    if lag:
        S = S.shift(lag)
    n = S.notna().sum(axis=1)
    ok = (n >= 6).values[:, None]
    rk = S.rank(axis=1, pct=True)
    cvec = np.array([cost[t] for t in tk]) * cost_mult / 1e4
    res = {}
    for nm, m in (("TOP", (rk > 2 / 3).values & ok), ("BOT", (rk <= 1 / 3).values & ok),
                  ("EW", S.notna().values & ok)):
        w = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        wl = pd.DataFrame(w, index=S.index, columns=tk).shift(1)       # set at close t, held overnight into t+1
        act = wl.sum(axis=1) > 0
        g_on = (wl * ON.fillna(0)).sum(axis=1) - rf * wl.sum(axis=1)
        g_id = (wl * ID.fillna(0)).sum(axis=1)
        c2 = 2 * (wl * cvec).sum(axis=1)
        res[nm] = {"on": g_on[act], "id": g_id[act], "cost": c2[act], "w": wl[act]}
    bh = R.where(elig.shift(1).fillna(False)).mean(axis=1) - rf
    res["BH_EW"] = bh.dropna()
    res["S"], res["ON"], res["elig"], res["tk"] = S, ON, elig, tk
    return res


def xs_report(D, res, label):
    top, ew = res["TOP"], res["EW"]
    F = core.factors("d")[FCOLS]
    o = {"periods": {}}
    for p in ("full", "design", "validation", "recent", "post2020"):
        g = sl(top["on"], p)
        if len(g) < 200:
            continue
        n_ = sl(top["on"] - top["cost"], p)
        q = {"TOP_gross": st(g), "TOP_net": st(n_, ff=False), "EW_ON_gross_sharpe": sr(sl(ew["on"], p)),
             "EW_ON_net_sharpe": sr(sl(ew["on"] - ew["cost"], p)), "BH_EW_sharpe": sr(sl(res["BH_EW"], p)),
             "TOP_ID_gross_sharpe": sr(sl(top["id"], p)), "avg_cost_bp_one_way": float(sl(top["cost"], p).mean() / 2 * 1e4),
             "breakeven_bp_one_way": float(g.mean() / 2 * 1e4)}
        d_ = (sl(top["on"], p) - sl(ew["on"], p)).dropna()
        q["TOP_minus_EW_gross"] = {"mean_ann_pct": float(d_.mean() * 25200), "t_nw": core.nw_tstat(d_)}
        q["inc_net_vs_BH_FF7"] = hac(n_, pd.concat([sl(res["BH_EW"], p).rename("BH_EW"), F], axis=1))
        q["inc_net_vs_EWONnet_BH_FF7"] = hac(n_, pd.concat([sl(ew["on"] - ew["cost"], p).rename("EW_ON_net"),
                                                            sl(res["BH_EW"], p).rename("BH_EW"), F], axis=1))
        o["periods"][p] = q
    return o


def xs_placebo(res, period="validation", n=200):
    S = sl(res["S"], period)
    ON = res["ON"].reindex(S.index)
    nxt = ON.shift(-1).values                     # overnight return realised at t+1 for membership set at close t
    mask = S.notna().values & ((S.notna().sum(axis=1) >= 6).values[:, None])
    okrow = mask.any(axis=1) & np.isfinite(np.where(mask, nxt, np.nan)).any(axis=1)

    def spread(score):
        sc = np.where(mask, score, np.nan)
        rk = pd.DataFrame(sc).rank(axis=1, pct=True).values
        top = rk > 2 / 3
        x = np.where(np.isfinite(nxt), nxt, 0.0)
        tr = (top * x).sum(axis=1) / np.maximum(top.sum(axis=1), 1)
        er = (mask * x).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        d = (tr - er)[okrow]
        return np.nanmean(d)

    obs = spread(S.values)
    null = np.array([spread(RNG.random(mask.shape)) for _ in range(n)])
    return {"obs_mean_ann_pct": obs * 25200, "null_mean_ann_pct": null.mean() * 25200, "null_sd_ann_pct": null.std() * 25200,
            "p_one_sided": float((null >= obs).mean()), "n_perm": n}


def xs_extras(D, res, label, cost_tbl):
    out = {}
    top, ew = res["TOP"], res["EW"]
    v = slice("2008-01-01", None)
    w = top["w"].loc[v]
    out["avg_weight_in_TOP_validation"] = {k: round(float(x), 3) for k, x in w.mean().sort_values(ascending=False).items() if x > 0}
    # contribution of each name to the TOP-EW spread (validation, gross, %/yr)
    ON = res["ON"].reindex(w.index).fillna(0)
    wew = ew["w"].reindex(w.index).fillna(0)
    contrib = ((w.fillna(0) - wew) * ON).mean() * 25200
    out["contrib_TOP_minus_EW_pct_per_yr"] = {k: round(float(x), 3) for k, x in contrib.sort_values(ascending=False).items()}
    out["crises_net"] = crisis_table(top["on"] - top["cost"])
    out["crises_TOP_minus_EW_gross"] = crisis_table(top["on"] - ew["on"])
    out["topdays_TOP_minus_EW_gross"] = topday_table(top["on"] - ew["on"])
    # capacity: median $ volume (2020-2026) of names held, and a $10M book's per-name order as % of that
    dv = D["dv"][res["tk"]].loc["2020":].median()
    wt = top["w"].loc["2020":].mean()
    held = wt[wt > 0.01].index
    per_name = 10e6 * wt[held]
    out["capacity_10M"] = {"median_dollar_vol_held_names_musd": {k: round(float(dv[k] / 1e6), 1) for k in held},
                           "max_order_pct_of_daily_dollar_volume": float((per_name / dv[held]).max() * 100),
                           "median_order_pct_of_daily_dollar_volume": float((per_name / dv[held]).median() * 100)}
    return out


def part_cd(D):
    log("C: TOP_ON overnight rotation, ETFs")
    out = {}
    tkE = IDX4 + SPDR + INDUSTRY
    costs = {"N6_level(1/2/5)": {t: (1.0 if t in IDX4 else 2.0 if t in SPDR else 5.0) for t in tkE},
             "table_low(0.5/1/3)": {t: (0.5 if t in IDX4 else 1.0 if t in SPDR else 3.0) for t in tkE}}
    resE = xs_overnight(D, tkE, None, costs["N6_level(1/2/5)"])
    var("C_TOP_ON_ETF_ALL")
    oE = {"main_N6_costs": xs_report(D, resE, "ETF_ALL")}
    for nm, mult, ck in (("table_low_costs", 1.0, "table_low(0.5/1/3)"), ("stress_2x_N6_costs", 2.0, "N6_level(1/2/5)")):
        rr = xs_overnight(D, tkE, None, costs[ck], cost_mult=mult)
        q = {}
        for p in ("validation", "recent"):
            n_ = sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p)
            q[p] = {"TOP_net_sharpe": sr(n_), "EW_ON_net_sharpe": sr(sl(rr["EW"]["on"] - rr["EW"]["cost"], p)),
                    "BH_EW_sharpe": sr(sl(rr["BH_EW"], p)),
                    "inc_net_vs_BH_FF7": hac(n_, pd.concat([sl(rr["BH_EW"], p).rename("BH_EW"), core.factors("d")[FCOLS]], axis=1))}
        oE[nm] = q
        var(f"C_cost_{nm}")
    oE["placebo_random_terciles"] = xs_placebo(resE)
    oE["extras"] = xs_extras(D, resE, "ETF_ALL", costs)
    # static clientele vs short-run persistence: long-window signals
    for sig in ("on252", "onexp", "rev21_cc"):
        rr = xs_overnight(D, tkE, None, costs["N6_level(1/2/5)"], signal=sig)
        q = {}
        for p in ("validation", "recent"):
            d_ = (sl(rr["TOP"]["on"], p) - sl(rr["EW"]["on"], p)).dropna()
            q[p] = {"TOP_minus_EW_gross_mean_ann_pct": float(d_.mean() * 25200), "t_nw": core.nw_tstat(d_),
                    "TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p))}
        oE[f"signal_{sig}"] = q
        var(f"C_signal_{sig}")
    # liquid-only universe (drop the HOLDRS-era SMH/OIH and the thinner industry ETFs)
    liquid = IDX4 + SPDR + ["SMH", "XBI", "KRE", "GDX", "XOP", "IBB"]
    rr = xs_overnight(D, liquid, "2012-01-01", costs["N6_level(1/2/5)"])
    d_ = (sl(rr["TOP"]["on"], "validation") - sl(rr["EW"]["on"], "validation")).dropna()
    oE["liquid_subset_2012plus"] = {"tickers": liquid, "TOP_minus_EW_mean_ann_pct": float(d_.mean() * 25200),
                                    "t_nw": core.nw_tstat(d_), "TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], "validation")),
                                    "BH_EW_sharpe": sr(sl(rr["BH_EW"], "validation"))}
    var("C_liquid_subset")
    out["ETF_ALL"] = oE

    log("D: TOP_ON overnight rotation, 38 stocks")
    costS = {t: (2.0 if t in MEGA else 5.0) for t in STOCKS38}
    resS = xs_overnight(D, STOCKS38, "2008-01-01", costS, liq=True)
    var("D_TOP_ON_STK38")
    oS = {"main_N6_costs": xs_report(D, resS, "STK38")}
    rr = xs_overnight(D, STOCKS38, "2008-01-01", costS, liq=True, cost_mult=2.0)
    oS["stress_2x"] = {p: {"TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p)),
                           "BH_EW_sharpe": sr(sl(rr["BH_EW"], p))} for p in ("validation", "recent")}
    rr = xs_overnight(D, STOCKS38, "2008-01-01", {t: (1.0 if t in MEGA else 2.0) for t in STOCKS38}, liq=True)
    oS["table_low_costs_1_2bp"] = {p: {"TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p)),
                                       "BH_EW_sharpe": sr(sl(rr["BH_EW"], p)),
                                       "inc_net_vs_BH_FF7": hac(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p),
                                                                pd.concat([sl(rr["BH_EW"], p).rename("BH_EW"), core.factors("d")[FCOLS]], axis=1))}
                                   for p in ("validation", "recent")}
    var("D_cost_variants")
    oS["placebo_random_terciles"] = xs_placebo(resS)
    oS["extras"] = xs_extras(D, resS, "STK38", costS)
    rr = xs_overnight(D, STOCKS38, "2008-01-01", costS, liq=True, exclude=CRYPTO_LINKED)
    d_ = (sl(rr["TOP"]["on"], "validation") - sl(rr["EW"]["on"], "validation")).dropna()
    oS["ex_crypto_linked"] = {"TOP_minus_EW_mean_ann_pct": float(d_.mean() * 25200), "t_nw": core.nw_tstat(d_),
                              "TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], "validation")),
                              "BH_EW_sharpe": sr(sl(rr["BH_EW"], "validation")),
                              "inc_net_vs_BH_FF7": hac(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], "validation"),
                                                       pd.concat([sl(rr["BH_EW"], "validation").rename("BH_EW"), core.factors("d")[FCOLS]], axis=1))}
    var("D_ex_crypto")
    # names that existed and were large in 2008 (reduces, does not remove, hindsight)
    old = [t for t in MEGA if t not in ("META", "TSLA", "AVGO")]
    rr = xs_overnight(D, old, "2008-01-01", costS, liq=True)
    d_ = (sl(rr["TOP"]["on"], "validation") - sl(rr["EW"]["on"], "validation")).dropna()
    oS["mega_names_listed_by_2008"] = {"tickers": old, "TOP_minus_EW_mean_ann_pct": float(d_.mean() * 25200),
                                       "t_nw": core.nw_tstat(d_), "TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], "validation")),
                                       "BH_EW_sharpe": sr(sl(rr["BH_EW"], "validation")),
                                       "inc_net_vs_BH_FF7": hac(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], "validation"),
                                                                pd.concat([sl(rr["BH_EW"], "validation").rename("BH_EW"), core.factors("d")[FCOLS]], axis=1))}
    var("D_old_mega")
    # eligible-set size and garbage-print exposure (MARA/CLSK pre-2018 penny-stock prints)
    el = resS["elig"]
    oS["eligible_count_by_year"] = {int(k): float(v) for k, v in el.sum(axis=1).groupby(el.index.year).mean().items()}
    big = (resS["ON"].abs() > 0.25) & resS["TOP"]["w"].reindex(resS["ON"].index).fillna(0).gt(0).shift(-1).fillna(False)
    oS["n_TOP_overnight_moves_gt25pct"] = int(big.sum().sum())
    out["STK38"] = oS
    series = {"ETF_TOP_net": resE["TOP"]["on"] - resE["TOP"]["cost"], "ETF_EW_net": resE["EW"]["on"] - resE["EW"]["cost"],
              "ETF_BH": resE["BH_EW"], "STK_TOP_net": resS["TOP"]["on"] - resS["TOP"]["cost"], "STK_BH": resS["BH_EW"]}
    return out, series


# ============================================================================= E: day-session reversal
def dd_components(D, t):
    d = pd.concat([D["on"][t], D["id"][t], D["r"][t], D["rf"]], axis=1, keys=["on", "id", "r", "rf"]).dropna()
    vid, vr = ewma_vol(d["id"]), ewma_vol(d["r"])
    z_id = (d["id"] / vid).clip(-2, 2)
    z_r = (d["r"] / vr).clip(-2, 2)
    w = (-z_id / 2).shift(1)                       # day position for the session of t+1, from id_t (close of t)
    wc = (-z_r / 2).shift(1)
    comp = {
        "DD": w * d["id"],                                    # the claim
        "DD_lag2": (-z_id / 2).shift(2) * d["id"],            # signal one day older
        "CCrev": wc * (d["r"] - d["rf"]),                     # known close-to-close reversal
        "CCsig_day": wc * d["id"],                            # close-to-close signal, day-session execution
        "IDsig_cc": w * (d["r"] - d["rf"]),                   # day signal, close-to-close execution
        "DD_voltarget": (w * (0.008 / vid).clip(upper=2.0)) * d["id"],   # equalised risk over time (target 0.8%/day)
    }
    absw = {"DD": w.abs(), "DD_lag2": (-z_id / 2).shift(2).abs(), "CCsig_day": wc.abs(),
            "DD_voltarget": (w * (0.008 / vid).clip(upper=2.0)).abs()}
    trades_cc = wc.diff().abs()                    # close-to-close book trades only the change in position
    return d, comp, absw, trades_cc


def part_e(D):
    log("E: day-session reversal DD_rev")
    out = {}
    G, A, TC = {}, {}, {}
    for t in IDX4:
        d, comp, absw, tcc = dd_components(D, t)
        G[t], A[t], TC[t] = comp, absw, tcc
    ew = {k: pd.concat({t: G[t][k] for t in IDX4}, axis=1).mean(axis=1).dropna() for k in G["SPY"]}
    ewabs = {k: pd.concat({t: A[t][k] for t in IDX4}, axis=1).mean(axis=1) for k in A["SPY"]}
    ewtc = pd.concat(TC, axis=1).mean(axis=1)
    g = ew["DD"]
    q = {}
    for p in ("full", "design", "validation", "recent", "post2020"):
        x = sl(g, p)
        aw = sl(ewabs["DD"], p).mean()
        q[p] = {"gross": st(x), "avg_abs_w": float(aw), "turnover_one_way_per_day": float(2 * aw),
                "breakeven_bp_one_way": float(x.mean() / (2 * aw) * 1e4)}
        for c in (0.5, 1.0, 2.0):
            q[p][f"net_{c}bp"] = st(x - 2 * c / 1e4 * ewabs["DD"].reindex(x.index), ff=False)
    out["EW4_DD"] = q
    var("E_DD_EW4")
    F = core.factors("d")[FCOLS]
    inc = {}
    for p in ("design", "validation", "recent", "post2020"):
        x = sl(g, p)
        inc[p] = {"vs_CCrev_FF7": hac(x, pd.concat([sl(ew["CCrev"], p).rename("CCrev"), F], axis=1)),
                  "vs_CCrev_CCsigday_FF7": hac(x, pd.concat([sl(ew["CCrev"], p).rename("CCrev"),
                                                             sl(ew["CCsig_day"], p).rename("CCsig_day"), F], axis=1)),
                  "corr_DD_CCrev": float(x.corr(sl(ew["CCrev"], p))),
                  "corr_DD_CCsig_day": float(x.corr(sl(ew["CCsig_day"], p)))}
        # net-of-cost comparison: DD (2|w| trades per day) vs CC reversal (|w_t - w_{t-1}| trades per day)
        xn = x - 2e-4 * ewabs["DD"].reindex(x.index)
        ccn = sl(ew["CCrev"], p) - 1e-4 * ewtc.reindex(sl(ew["CCrev"], p).index).fillna(0)
        inc[p]["net1bp_DD_sharpe"] = sr(xn)
        inc[p]["net1bp_CCrev_sharpe"] = sr(ccn)
        inc[p]["net1bp_DD_vs_net1bp_CCrev_FF7"] = hac(xn, pd.concat([ccn.rename("CCrev_net"), F], axis=1))
    out["EW4_incremental"] = inc
    out["EW4_known_baselines_sharpe"] = {k: {p: sr(sl(v, p)) for p in ("design", "validation", "recent", "post2020")}
                                         for k, v in ew.items()}
    var("E_baselines")
    # robustness
    out["EW4_crises_net1bp"] = crisis_table(g - 2e-4 * ewabs["DD"].reindex(g.index))
    # added after seeing the figure (not in the pre-set crisis list): also drop the April 2025 tariff shock
    gn = sl(g - 2e-4 * ewabs["DD"].reindex(g.index), "validation")
    m = pd.Series(False, index=gn.index)
    for a, b in list(CRISES.values()) + [("2025-04-01", "2025-04-30")]:
        m |= (gn.index >= a) & (gn.index <= b)
    out["EW4_net1bp_ex_crises_and_2025_04"] = {"sharpe": sr(gn[~m.values]), "share_pnl_in_windows": float(gn[m.values].sum() / gn.sum()),
                                               "frac_days_in_windows": float(m.mean())}
    var("E_ex_2025_04")
    out["EW4_topdays_gross"] = topday_table(g)
    vt = ew["DD_voltarget"]
    out["EW4_voltarget"] = {p: {"gross_sharpe": sr(sl(vt, p)),
                                "net1bp_sharpe": sr(sl(vt - 2e-4 * ewabs["DD_voltarget"].reindex(vt.index), p)),
                                "avg_abs_w": float(sl(ewabs["DD_voltarget"], p).mean())}
                            for p in ("design", "validation", "recent", "post2020")}
    var("E_voltarget")
    yrs = sl(g, "full").groupby(sl(g, "full").index.year).apply(lambda x: x.mean() / x.std() * np.sqrt(252))
    out["EW4_sharpe_by_year"] = {int(k): float(v) for k, v in yrs.items()}
    v = sl(g, "validation")
    out["EW4_frac_positive_years_validation"] = float((v.groupby(v.index.year).sum() > 0).mean())
    rk = pd.Series(np.arange(len(v)), index=v.index).groupby(v.index.to_period("M")).rank(method="first")
    out["EW4_share_pnl_first3_days_of_month"] = float(v[(rk <= 3).values].sum() / v.sum())
    out["EW4_share_pnl_monday"] = float(v[v.index.dayofweek == 0].sum() / v.sum())
    # placebo: circular shift of each ETF's signal by the same random offset (keeps cross-ETF dependence)
    obs = sr(v)
    Zs = {}
    for t in IDX4:
        d = pd.concat([D["id"][t]], axis=1, keys=["id"]).dropna()
        z = (-(d["id"] / ewma_vol(d["id"])).clip(-2, 2) / 2)
        Zs[t] = pd.DataFrame({"z": z, "id": d["id"]})
    null = []
    for _ in range(500):
        k = int(RNG.integers(63, 2500))
        parts = []
        for t in IDX4:
            z = Zs[t]["z"].values
            zz = np.roll(z, k)                              # signal from an unrelated date
            parts.append(pd.Series(zz, index=Zs[t].index).shift(1) * Zs[t]["id"])
        e = pd.concat(parts, axis=1).mean(axis=1)
        null.append(sr(sl(e, "validation")))
    null = np.array(null)
    out["EW4_placebo_circular_shift"] = {"obs_sharpe": obs, "null_mean": float(np.nanmean(null)),
                                         "null_sd": float(np.nanstd(null)), "p_one_sided": float(np.nanmean(null >= obs))}
    var("E_placebo")
    # per ETF
    per = {}
    for t in IDX4:
        x = G[t]["DD"].dropna()
        per[t] = {p: {"gross_sharpe": sr(sl(x, p)), "t_nw": core.nw_tstat(sl(x, p)),
                      "net1bp_sharpe": sr(sl(x - 2e-4 * A[t]["DD"].reindex(x.index), p))}
                  for p in ("design", "validation", "recent")}
    out["per_ETF"] = per
    # not-seen instruments (N6 never looked at them); US equity ETFs, international ETFs, bonds/commodities
    oos = {}
    for grp, tks in (("unseen_US_equity", UNSEEN_US), ("unseen_international", UNSEEN_INTL), ("unseen_other", UNSEEN_OTHER)):
        gs = {}
        for t in tks:
            if t not in D["id"].columns:
                continue
            _, comp, absw, _ = dd_components(D, t)
            gs[t] = comp["DD"].dropna()
        e = pd.concat(gs, axis=1).mean(axis=1).dropna()
        oos[grp] = {"tickers": list(gs), "EW_validation": st(sl(e, "validation"), ff=False),
                    "EW_recent_sharpe": sr(sl(e, "recent")),
                    "per_ticker_validation_sharpe": {t: sr(sl(x, "validation")) for t, x in gs.items()},
                    "corr_with_EW4_DD_validation": float(sl(e, "validation").corr(sl(g, "validation")))}
        var(f"E_oos_{grp}")
    out["other_instruments"] = oos
    series = {"DD_net1": g - 2e-4 * ewabs["DD"].reindex(g.index), "CCrev": ew["CCrev"]}
    return out, series


# ============================================================================= F: execution realism
def part_f(D):
    """Mid-range costs, opening liquidity (capacity), signed open/close print bias, one-hour entry delay for DD_rev."""
    log("F: execution realism")
    out = {}
    # (1) mid-range costs of the shared table
    tkE = IDX4 + SPDR + INDUSTRY
    mid = {t: (0.75 if t in IDX4 else 1.5 if t in SPDR else 4.0) for t in tkE}
    rr = xs_overnight(D, tkE, None, mid)
    F7 = core.factors("d")[FCOLS]
    out["ETF_TOP_ON_mid_costs_0.75_1.5_4"] = {p: {"TOP_net_sharpe": sr(sl(rr["TOP"]["on"] - rr["TOP"]["cost"], p)),
                                                   "BH_EW_sharpe": sr(sl(rr["BH_EW"], p))} for p in ("validation", "recent")}
    midS = {t: (1.5 if t in MEGA else 3.5) for t in STOCKS38}
    rs = xs_overnight(D, STOCKS38, "2008-01-01", midS, liq=True)
    out["STK38_TOP_ON_mid_costs_1.5_3.5"] = {p: {"TOP_net_sharpe": sr(sl(rs["TOP"]["on"] - rs["TOP"]["cost"], p)),
                                                  "BH_EW_sharpe": sr(sl(rs["BH_EW"], p)),
                                                  "inc_net_vs_BH_FF7": hac(sl(rs["TOP"]["on"] - rs["TOP"]["cost"], p),
                                                                           pd.concat([sl(rs["BH_EW"], p).rename("BH_EW"), F7], axis=1))}
                                              for p in ("validation", "recent")}
    var("F_mid_costs")
    # (2) opening liquidity: first 5-minute bar (09:30-09:35, includes the opening cross) and first hourly bar, $ volume
    liq = {}
    for kind in ("5m", "hourly"):
        o_, v_ = core.load(f"y3_{kind}_open"), core.load(f"y3_{kind}_volume")
        for t in ["SPY", "QQQ", "IWM", "DIA"] + SPDR + ["SMH", "SOXX", "KRE", "XBI", "GDX"] + ["TSLA", "NVDA", "AAPL", "MSFT", "COIN", "MSTR"]:
            if t not in o_.columns:
                continue
            x = pd.DataFrame({"o": o_[t], "v": v_[t]}).dropna()
            if x.empty:
                continue
            idx = x.index.tz_convert("America/New_York") if x.index.tz is not None else x.index
            first = x[idx.strftime("%H:%M") == "09:30"]
            dv1 = (first["o"] * first["v"])
            liq.setdefault(t, {})[f"median_first_{kind}_bar_musd"] = float(dv1.median() / 1e6)
    out["opening_liquidity"] = liq
    # (3) signed print bias, 2024-02..2026-12: daily open vs hourly 09:30 first print; daily close vs 15:30-bar close
    ho, hc = core.load("y3_hourly_open"), core.load("y3_hourly_close")
    op, cl = core.load("y3_daily_open"), core.load("y3_daily_close")
    bias = {}
    for t in IDX4 + ["XLK", "XLF", "XLE", "SMH", "KRE", "XBI", "GDX", "TSLA", "NVDA", "AAPL"]:
        if t not in ho.columns:
            continue
        o_ = ho[t].dropna()
        idx = o_.index.tz_convert("America/New_York")
        df = pd.DataFrame({"o": o_.values, "c": hc[t].reindex(o_.index).values, "day": idx.tz_localize(None).normalize(),
                           "hm": idx.strftime("%H:%M")})
        o930 = df[df.hm == "09:30"].set_index("day")["o"]
        c1530 = df[df.hm == "15:30"].set_index("day")["c"]
        ro = (op[t].reindex(o930.index) / o930 - 1).dropna()
        rc = (cl[t].reindex(c1530.index) / c1530 - 1).dropna()
        bias[t] = {"mean_daily_open_minus_first_print_bp": float(ro.mean() * 1e4), "t": core.nw_tstat(ro),
                   "mean_official_close_minus_1530bar_close_bp": float(rc.mean() * 1e4), "t_close": core.nw_tstat(rc)}
    out["print_bias_2024_2026"] = bias
    # (4) DD_rev with entry one hour late (10:30 price = open of the 10:30 bar), exit at the official close, 2024-02+
    dd = {}
    parts_open, parts_1030 = [], []
    for t in IDX4:
        o_ = ho[t].dropna()
        idx = o_.index.tz_convert("America/New_York")
        df = pd.DataFrame({"o": o_.values, "day": idx.tz_localize(None).normalize(), "hm": idx.strftime("%H:%M")})
        p1030 = df[df.hm == "10:30"].set_index("day")["o"]
        d = pd.concat([D["id"][t], D["r"][t]], axis=1, keys=["id", "r"]).dropna()
        z = (-(d["id"] / ewma_vol(d["id"])).clip(-2, 2) / 2).shift(1)
        clo = cl[t].reindex(d.index)
        id1030 = (clo / p1030.reindex(d.index) - 1)
        x = pd.DataFrame({"open": z * d["id"], "e1030": z * id1030}).loc["2024-02-05":].dropna()
        dd[t] = {"n": len(x), "sharpe_entry_open": sr(x["open"]), "sharpe_entry_1030": sr(x["e1030"])}
        parts_open.append(x["open"])
        parts_1030.append(x["e1030"])
    eo, e1 = pd.concat(parts_open, axis=1).mean(axis=1), pd.concat(parts_1030, axis=1).mean(axis=1)
    dd["EW4"] = {"sharpe_entry_open": sr(eo), "sharpe_entry_1030": sr(e1), "t_open": core.nw_tstat(eo), "t_1030": core.nw_tstat(e1),
                 "corr": float(eo.corr(e1))}
    out["DD_rev_entry_delay_2024_2026"] = dd
    var("F_DD_entry_1030")
    # (5) IWM overnight-only at the midpoint cost
    d = pd.concat([D["on"]["IWM"], D["rf"]], axis=1, keys=["on", "rf"]).dropna()
    out["IWM_ON_net_0.75bp"] = {p: sr(sl(d.on - d.rf - 1.5e-4, p)) for p in ("validation", "recent")}
    return out


# ============================================================================= G: uncertainty and live-product window
def block_boot_ci(x, B=1000, L=21, period="validation"):
    v = sl(x, period).dropna().values
    n = len(v)
    s = []
    for _ in range(B):
        st0 = RNG.integers(0, n - L, size=n // L)
        b = v[(st0[:, None] + np.arange(L)).ravel()]
        s.append(b.mean() / b.std() * np.sqrt(252))
    return {"sharpe": sr(sl(x, period)), "ci90": [float(np.percentile(s, 5)), float(np.percentile(s, 95))],
            "p_le0": float((np.array(s) <= 0).mean())}


def part_g(D, sB, sCD, sE):
    log("G: bootstrap CIs, NightShares window")
    out = {"block_bootstrap_validation_net": {
        "IWM_ON_net_1bp": block_boot_ci(sB["IWM"]["ON_net1"]),
        "ETF_TOP_ON_net_N6_costs": block_boot_ci(sCD["ETF_TOP_net"]),
        "STK38_TOP_ON_net_N6_costs": block_boot_ci(sCD["STK_TOP_net"]),
        "DD_rev_EW4_net_1bp": block_boot_ci(sE["DD_net1"])}}
    # Sharpe difference vs the relevant buy-and-hold (validation)
    diffs = {}
    for k, a, b in (("ETF_TOP_net_minus_BH", sCD["ETF_TOP_net"], sCD["ETF_BH"]),
                    ("STK_TOP_net_minus_BH", sCD["STK_TOP_net"], sCD["STK_BH"])):
        m = pd.concat([sl(a, "validation"), sl(b, "validation")], axis=1).dropna().values
        n, L = len(m), 21
        ds = []
        for _ in range(500):
            st0 = RNG.integers(0, n - L, size=n // L)
            bb = m[(st0[:, None] + np.arange(L)).ravel()]
            s_ = bb.mean(0) / bb.std(0) * np.sqrt(252)
            ds.append(s_[0] - s_[1])
        s0 = m.mean(0) / m.std(0) * np.sqrt(252)
        diffs[k] = {"diff": float(s0[0] - s0[1]), "boot_se": float(np.std(ds)), "p_le0": float((np.array(ds) <= 0).mean())}
    out["sharpe_diff_vs_BH_validation"] = diffs
    # NightShares NSPY / NIWM (overnight-only ETFs) traded 2022-06 .. 2023-07-31, then closed
    w = ("2022-06-28", "2023-07-31")
    rr = {}
    for t in ("SPY", "IWM"):
        rr[t] = {"ON_gross_excess_cum_pct": float(((1 + sl(sB[t]["ON"], w)).prod() - 1) * 100),
                 "ON_net1bp_cum_pct": float(((1 + sl(sB[t]["ON_net1"], w)).prod() - 1) * 100),
                 "BH_excess_cum_pct": float(((1 + sl(sB[t]["BH"], w)).prod() - 1) * 100)}
    out["NightShares_window_2022-06-28_2023-07-31"] = rr
    # multiple testing: Bonferroni two-sided 5% critical t for N6's 222 variants (+ this script's)
    from scipy.stats import norm
    out["bonferroni_t_crit_5pct_222"] = float(norm.ppf(1 - 0.025 / 222))
    out["bonferroni_t_crit_5pct_222_plus_verifier"] = float(norm.ppf(1 - 0.025 / (222 + len(N_VARIANTS))))
    return out


# ============================================================================= figure
def figure(sB, sCD, sE):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    panels = [("IWM overnight-only (net 1bp, 2bp) vs buy-and-hold", {"ON net 1bp": sB["IWM"]["ON_net1"],
                                                                     "ON net 2bp": sB["IWM"]["ON_net2"], "BH": sB["IWM"]["BH"]}),
              ("ETFs: TOP_ON net vs EW overnight net vs BH", {"TOP_ON net": sCD["ETF_TOP_net"], "EW_ON net": sCD["ETF_EW_net"],
                                                              "BH EW": sCD["ETF_BH"]}),
              ("38 stocks: TOP_ON net vs BH (hindsight universe)", {"TOP_ON net": sCD["STK_TOP_net"], "BH EW": sCD["STK_BH"]}),
              ("EW4 day-session reversal net 1bp vs close-to-close reversal (gross)", {"DD_rev net": sE["DD_net1"],
                                                                                         "CC reversal": sE["CCrev"]})]
    for ax, (title, ser) in zip(axes.ravel(), panels):
        for k, x in ser.items():
            x = x.dropna()
            ax.plot(x.index, np.log1p(x).cumsum(), lw=1, label=k)
        for a, b in CRISES.values():
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="grey", alpha=0.15)
        ax.axvline(pd.Timestamp("2008-01-01"), color="k", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("N6V: excess log wealth (grey = crisis windows; vertical line = start of validation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N6V_verify.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


VERDICTS.update({
    "ON_only_IWM": {
        "status": "confirmed_with_corrections",
        "reproduced": "validation gross 0.743 (BH 0.387), net 1bp 0.389, 0.5bp 0.566, 2bp 0.035; 2015-26 0.854/0.489; inc vs BH t 0.99, +FF7 t 0.44",
        "key_corrections": ["net 1bp Sharpe equals buy-and-hold (0.389 vs 0.387, bootstrap p 0.49); beats BH in 8 of 19 validation years",
                            "2x cost (2bp) -> 0.04; dropping the 10 best overnight days -> 0.19",
                            "known overnight premium; NightShares NIWM/NSPY overnight ETFs closed 2023-07-31 (IWM overnight leg -4.2% vs BH +10.5% in their live window)"],
        "best_estimate_validation_net_sharpe": 0.39},
    "TOP_ON_overnight_rotation_ETFs": {
        "status": "confirmed_with_corrections",
        "reproduced": "validation gross 1.297, net -0.130, TOP-EW +5.78%/yr t 5.20, inc vs EW_ON+BH+FF7 t 4.53, vs BH+FF7 t -2.42",
        "key_corrections": ["net Sharpe set by costs: -0.13 (1/2/5bp), +0.17 (0.75/1.5/4), +0.47 (0.5/1/3), -1.56 (2x); always below BH 0.53",
                            "persistence is mostly a slow ETF clientele: 252-day signal +8.2%/yr t 8.7 (Lou-Polk-Skouras 2019)",
                            "carried by thin industry ETFs; daily open above first print by 1.1bp for SMH (t 4.0)"],
        "best_estimate_validation_net_sharpe": 0.0},
    "TOP_ON_overnight_rotation_38_stocks": {
        "status": "confirmed_with_corrections",
        "reproduced": "validation gross 1.391, net 0.729 (BH 1.125), TOP-EW +8.26%/yr t 4.45, inc vs BH+FF7 +1.85% t 0.56",
        "key_corrections": ["increment over BH is cost-sensitive: t 0.56 (2/5bp), 1.53 (1.5/3.5bp), 2.50 (1/2bp; recent 2.04); 2x cost -> net 0.07",
                            "hindsight universe (BH Sharpe 1.12) inflates net Sharpe; N6's MEGA8 variant (net 1.35, inc t 3.46) is omitted from the headline",
                            "known overnight persistence (Lou-Polk-Skouras 2019)"],
        "best_estimate_validation_net_sharpe": 0.5},
    "DD_rev_day_session_reversal_EW_index4": {
        "status": "weakened",
        "reproduced": "validation gross 0.756 t 3.45, net 1bp 0.526 t 2.40, design 0.483, post2020 0.741, BE 3.27bp, maxDD net -18.8%",
        "key_corrections": ["known post-2000 daily index reversal (Baltussen-van Bekkum-Da 2019); EW4 inc vs EW4 CC reversal + FF7 t 2.48; net-vs-net t 1.59 (recent 1.05)",
                            "53% of net P&L from 15% of days in pre-set crisis windows (ex-crises 0.38); adding 2025-04: 76% of net P&L, ex-windows 0.22; vol-targeted net 0.27; 2023, 2024, 2026 negative (crisis liquidity-provision reversal, cf. Nagel 2012)",
                            "post hoc with 222 variants (Bonferroni t 3.69); design-period pooled G_DD ~0 (t -0.2); 2x cost -> 0.30"],
        "best_estimate_validation_net_sharpe": 0.35},
})


def main():
    D = build()
    log("data", D["r"].shape)
    A = part_a(D)
    B, sB = part_b(D)
    CD, sCD = part_cd(D)
    E, sE = part_e(D)
    Fx = part_f(D)
    Gx = part_g(D, sB, sCD, sE)
    figure(sB, sCD, sE)
    out = {"experiment": EXP, "A_data": A, "B_ON_only": B, "C_D_overnight_rotation": CD, "E_DD_rev": E,
           "F_execution": Fx, "G_uncertainty": Gx, "verdict_summary": VERDICTS,
           "n_variants_this_script": len(N_VARIANTS), "variants": N_VARIANTS, "n_variants_N6": 222,
           "runtime_s": time.time() - T0}
    core.save_json(rnd(out), EXP)
    log("saved")


if __name__ == "__main__":
    main()
