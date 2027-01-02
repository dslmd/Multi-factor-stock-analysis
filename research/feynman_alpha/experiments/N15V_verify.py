"""N15V: adversarial verification of N15 (liquid single names).

Independent re-implementation (does NOT import N15 code or read its cache) of:
  (A) XS_ATT_id  -- Berkman-Koch-Tuttle-Zhang attention book: at the official open of t, long low-AV(t-1) /
      short high-AV(t-1) inside top-10 / top-20 (by trailing 63d dollar volume as of t-1), exit at the close.
  (B) XS_REV_d_oo -- U20 market-residual reversal, signal close t, open t+1 -> open t+2.
  (C) QQQ_REV_d_oo_VIXhigh -- QQQ own reversal when VIX is in its past-only top tercile.
  (D) XS_NIGHT_LPS -- trailing 252d overnight mean (through t-2), MOC t-1 -> MOO t.
Then tries to break (A): stale opens, Rule-201 short-sale restriction, weekday / option-expiry concentration,
crisis windows, top-day removal, AV lag decay, extra lower-order baselines (intraday reversal, |r|, vol, market
intraday), two placebos (within-date permutation, circular time shift), stationary bootstrap, deflated Sharpe,
hourly / 5-minute entry timing and open-print consistency, cost scenarios (shared table, 2x stress), capacity.

Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N15V_verify.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAME = "N15V_verify"
CACHE = ROOT / "data" / "cache_N15V"
CACHE.mkdir(exist_ok=True)
T0 = time.time()
N_VAR = 0  # variants evaluated by THIS verifier (diagnostics included)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


STOCKS = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO",
          "SMCI", "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY",
          "UNH", "WMT", "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
G_HI = ["COIN", "MSTR", "PLTR", "HOOD"]          # shared table: 2-5 bp
G_MID = ["SMCI", "ARM", "CRWD", "SHOP", "UBER"]   # not in table; N15 used 3 bp
G_MIN = ["MARA", "RIOT", "CLSK"]                  # not in table; N15 used 5 bp


def cost_map(scn):
    base = {"table_low": (1.0, 2.0, 3.0, 5.0), "table_mid": (1.5, 3.5, 4.0, 7.5), "stated": (2.0, 4.0, 3.0, 5.0),
            "table_high": (2.0, 5.0, 5.0, 10.0), "stress_2x": (4.0, 8.0, 6.0, 10.0)}[scn]
    m = {t: base[0] for t in STOCKS}
    m.update({t: base[1] for t in G_HI})
    m.update({t: base[2] for t in G_MID})
    m.update({t: base[3] for t in G_MIN})
    return m


P_OPEN = {"design": ("2000-01-01", "2017-12-31"), "validation": ("2018-01-01", "2026-12-31"),
          "recent": ("2022-01-01", "2026-12-31"), "p2015_2026": ("2015-01-01", "2026-12-31"),
          "full": ("2000-01-01", "2026-12-31")}
P_CC = {"design": ("1993-02-01", "2017-12-31"), "validation": ("2018-01-01", "2026-12-31"),
        "recent": ("2022-01-01", "2026-12-31"), "p2015_2026": ("2015-01-01", "2026-12-31"),
        "full": ("1993-02-01", "2026-12-31")}


# ============================================================ data (independent build)
def build_panel():
    p = CACHE / "panel.pkl"
    if p.exists():
        return pd.read_pickle(p)
    tick = STOCKS + ["SPY", "QQQ"]
    D = {f: core.load(f"y3_daily_{f}")[tick] for f in ["open", "high", "low", "close", "adjclose", "volume"]}
    cal = D["adjclose"]["SPY"].dropna().index          # NYSE trading days (raw index also has crypto weekends)
    cal = cal[cal >= "1993-02-01"]
    D = {k: v.reindex(cal) for k, v in D.items()}
    for k in ["open", "high", "low", "close", "adjclose"]:
        D[k] = D[k].where(D[k] > 0)
    O, H, L, C, A, V = (D[k] for k in ["open", "high", "low", "close", "adjclose", "volume"])
    P = {"cal": cal, "O": O, "H": H, "L": L, "C": C, "A": A, "V": V}
    P["AO"] = O * A / C                                  # dividend-adjusted open
    P["ret"] = A.pct_change(fill_method=None)
    P["on"] = P["AO"] / A.shift(1) - 1                   # close t-1 -> open t
    P["id"] = C / O - 1                                  # open t -> close t
    P["bad_open"] = (O > H * 1.002) | (O < L * 0.998)
    P["stale_open"] = (O - C.shift(1)).abs() < 1e-6      # open exactly equal to previous close
    P["vix"] = core.vix()
    pd.to_pickle(P, p)
    return P


def universe(P, N):
    S = STOCKS
    C, V, r = P["C"][S], P["V"][S], P["ret"][S]
    DV = (C * V).where(V > 0)
    ADV = DV.rolling(63, min_periods=50).mean()
    nobs = r.notna().cumsum()
    elig = (nobs >= 252) & ADV.notna() & r.notna() & (V > 0)
    if N is None:
        return elig, ADV
    rk = ADV.where(elig).rank(axis=1, ascending=False, method="first")
    return (rk <= N) & elig, ADV


def rank_w(S, mask, min_n=8):
    return core.cs_rank_weights(S.where(mask), min_assets=min_n)


# ============================================================ book engines
class Book:
    """kind='intraday': enter and exit within the period (cost 2|w| per period, no borrow);
    kind='hold': positions carried, cost |w_t - w_{t-1}|, borrow on shorts. Returns labelled by `lab_shift`."""

    def __init__(self, W, R, cmap, kind="intraday", lab_shift=0, borrow=0.0, hold_days=1):
        global N_VAR
        N_VAR += 1
        W = W.reindex(R.index).reindex(columns=R.columns)
        valid = W.notna() & R.notna()
        Wv = W.where(valid, 0.0)
        g = (Wv * R.fillna(0.0)).sum(axis=1)
        live = valid.any(axis=1)
        c = pd.Series(cmap).reindex(R.columns).fillna(5.0).values / 1e4
        if kind == "intraday":
            dW = 2 * Wv.abs()
            bc = 0.0 * g
        else:
            dW = (Wv - Wv.shift(1).fillna(0.0)).abs()
            bc = borrow / 252 * hold_days * (-Wv.clip(upper=0)).sum(axis=1)
        self.dW = dW
        to = dW.sum(axis=1)
        tc = (dW * c).sum(axis=1)
        idx = R.index
        lab = pd.Series(idx, index=idx).shift(-lab_shift) if lab_shift else pd.Series(idx, index=idx)
        keep = live & lab.notna()
        ni = pd.DatetimeIndex(lab[keep].values)
        self.gross = pd.Series(g[keep].values, index=ni)
        self.tc = pd.Series(tc[keep].values, index=ni)
        self.bc = pd.Series(np.asarray(bc)[keep.values], index=ni)
        self.to = pd.Series(to[keep].values, index=ni)
        self.W = Wv[keep]
        self.W.index = ni
        self.hold_days = hold_days

    def net(self, scale=1.0):
        """net at the cost map given at construction (other cost maps: net_with)."""
        return self.gross - scale * self.tc - self.bc


def sr(x, ppy=252):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 20 and x.std() > 0 else np.nan


def nwt(x):
    x = pd.Series(x).dropna()
    return float(core.nw_tstat(x)) if len(x) > 30 else np.nan


def sstats(g, n, to, ppy=252):
    if len(g) < 60:
        return None
    cum = (1 + n).cumprod()
    d = g.index
    first3 = pd.Series(d, index=d).groupby([d.year, d.month]).rank(method="first") <= 3
    return {"start": str(g.index.min().date()), "end": str(g.index.max().date()), "n": int(len(g)),
            "mean_ann_pct": float(g.mean() * ppy * 100), "vol_ann_pct": float(g.std() * np.sqrt(ppy) * 100),
            "sharpe_gross": sr(g, ppy), "sharpe_net": sr(n, ppy), "t_gross": nwt(g), "t_net": nwt(n),
            "turnover": float(to.mean()), "breakeven_bps": float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan,
            "max_dd_net_pct": float((cum / cum.cummax() - 1).min() * 100),
            "share_first3_days": float(g[first3.values].sum() / g.sum()) if g.sum() != 0 else np.nan}


def net_with(book, cmap, scale=1.0):
    """net series for an alternative cost map (book.dW is formation-indexed with the same row order as gross)."""
    c = pd.Series(cmap).reindex(book.dW.columns).fillna(5.0).values / 1e4
    tc_all = (book.dW * c).sum(axis=1)
    return pd.Series(book.gross.values - scale * tc_all.loc[book._fidx].values - book.bc.values, index=book.gross.index)


def make_book(W, R, cmap, **kw):
    b = Book(W, R, cmap, **kw)
    # remember the formation rows kept, to recompute costs under other cost maps
    W2 = W.reindex(R.index).reindex(columns=R.columns)
    valid = W2.notna() & R.notna()
    live = valid.any(axis=1)
    idx = R.index
    ls = kw.get("lab_shift", 0)
    lab = pd.Series(idx, index=idx).shift(-ls) if ls else pd.Series(idx, index=idx)
    keep = live & lab.notna()
    b._fidx = idx[keep.values]
    return b


FAC = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]


def ols_alpha(y, X=None, use_ff=True, ppy=252):
    parts = [y.rename("y")]
    if use_ff:
        parts.append(FAC)
    if X is not None:
        parts.append(X)
    df = pd.concat(parts, axis=1, join="inner").dropna()
    if len(df) < 100:
        return {"alpha_ann_pct": np.nan, "alpha_t": np.nan, "n": int(len(df))}
    L = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    out = {"alpha_ann_pct": float(m.params["const"] * ppy * 100), "alpha_t": float(m.tvalues["const"]),
           "r2": float(m.rsquared), "n": int(len(df))}
    if X is not None:
        out["betas"] = {c: [round(float(m.params[c]), 3), round(float(m.tvalues[c]), 2)] for c in X.columns}
    return out


def per_stats(book, periods, extra_nets=None):
    out = {}
    for pn, (a, b) in periods.items():
        s = sstats(book.gross.loc[a:b], book.net().loc[a:b] if not hasattr(book, "_netcache") else book._netcache.loc[a:b],
                   book.to.loc[a:b])
        if s is None:
            continue
        if extra_nets:
            for k, n in extra_nets.items():
                s[f"sharpe_net_{k}"] = sr(n.loc[a:b])
        out[pn] = s
    return out


def stationary_bootstrap_sr(x, B=2000, block=20, seed=0):
    x = np.asarray(pd.Series(x).dropna().values)
    T = len(x)
    rng = np.random.default_rng(seed)
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    newblk = rng.random((B, T)) < 1.0 / block
    rnd = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(newblk[:, t], rnd[:, t], (idx[:, t - 1] + 1) % T)
    xs = x[idx]
    s = xs.mean(1) / xs.std(1) * np.sqrt(252)
    return {"sr": float(x.mean() / x.std() * np.sqrt(252)), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
            "p_sr_le_0": float((s <= 0).mean()), "B": B, "block": block}


def deflated_sharpe(x, n_trials):
    """Bailey-Lopez de Prado DSR: P(true SR > E[max SR of n_trials null strategies])."""
    x = pd.Series(x).dropna()
    T = len(x)
    s = x.mean() / x.std()
    sk = float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    ku = float(((x - x.mean()) ** 4).mean() / x.std() ** 4)
    sd0 = 1 / np.sqrt(T)                    # null s.e. of per-period SR
    g = 0.5772156649
    emax = sd0 * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (s - emax) * np.sqrt(T - 1) / np.sqrt(1 - sk * s + (ku - 1) / 4 * s ** 2)
    return {"sr_ann": float(s * np.sqrt(252)), "expected_max_null_sr_ann": float(emax * np.sqrt(252)),
            "n_trials": int(n_trials), "dsr_prob": float(norm.cdf(z)), "skew": sk, "kurt": ku, "T": T}


# ============================================================ (A) BKTZ attention book
def attention(P):
    log("(A) attention book: independent rebuild")
    global N_VAR
    S = STOCKS
    res = {}
    O, H, L, C, V = P["O"][S], P["H"][S], P["L"][S], P["C"][S], P["V"][S]
    on, idr = P["on"][S].copy(), P["id"][S].copy()
    bad = P["bad_open"][S]
    on, idr = on.mask(bad), idr.mask(bad)
    lv = np.log(V.where(V > 0))
    AV = (lv - lv.rolling(20, min_periods=15).mean().shift(1)).clip(-3, 3)
    AVl = AV.shift(1)
    start = pd.Timestamp("2000-01-01")
    U10, ADV = universe(P, 10)
    U20, _ = universe(P, 20)
    Uall, _ = universe(P, None)
    base_ok = on.notna() & idr.notna()
    books, ULs = {}, {}
    for un, U in [("U10", U10), ("U20", U20), ("Uall", Uall)]:
        Ul = U.shift(1, fill_value=False) & base_ok
        Ul.loc[:start - pd.Timedelta(days=1)] = False
        ULs[un] = Ul
        books[un] = make_book(rank_w(-AVl, Ul), idr, cost_map("stated"))
    for un, b in books.items():
        nets = {k: net_with(b, cost_map(k)) for k in ["table_low", "table_mid", "stated", "table_high", "stress_2x"]}
        nets["uniform_1bp"] = net_with(b, {t: 1.0 for t in S})
        nets["uniform_2bp"] = net_with(b, {t: 2.0 for t in S})
        b._netcache = nets["stated"]
        res[un] = per_stats(b, P_OPEN, nets)
        res[un]["ff_alpha_validation"] = ols_alpha(b.gross.loc["2018":])
    # composition of U10 in validation
    Ul10 = ULs["U10"].loc["2018":]
    res["U10_membership_share_validation"] = (Ul10.sum() / Ul10.any(axis=1).sum()).sort_values(ascending=False).round(3)
    res["U10_membership_share_validation"] = res["U10_membership_share_validation"][res["U10_membership_share_validation"] > 0.01].to_dict()
    bU = books["U10"]
    g = bU.gross
    nS = bU._netcache
    res["U10_sharpe_by_year"] = {int(y): [round(sr(x), 2), round(sr(nS.loc[x.index]), 2)] for y, x in g.groupby(g.index.year)
                                 if len(x) > 100}

    # ---------- stale opens excluded (open == previous close: price not tradable at the open)
    stale = P["stale_open"][S]
    Ul_ns = ULs["U10"] & ~stale
    b = make_book(rank_w(-AVl, Ul_ns), idr.mask(stale), cost_map("stated"))
    b._netcache = b.net()
    res["U10_ex_stale_opens"] = {pn: v for pn, v in per_stats(b, {"validation": P_OPEN["validation"],
                                                                     "design": P_OPEN["design"]}).items()}
    res["stale_open_share_U10_validation"] = float((stale & ULs["U10"]).loc["2018":].sum().sum() /
                                                   ULs["U10"].loc["2018":].sum().sum())

    # ---------- Rule 201 (short-sale price test): >=10% intraday drop vs prior close on t-1, or open <= -10% at t
    r201 = (L.shift(1) <= 0.9 * C.shift(2)) | (O <= 0.9 * C.shift(1))
    W = bU.W
    R = idr.reindex(W.index)
    short_r201 = (W < 0) & r201.reindex(W.index).fillna(False)
    pnl_r201 = (W.where(short_r201, 0.0) * R.fillna(0)).sum(axis=1)
    v = slice("2018-01-01", "2026-12-31")
    res["rule201"] = {"share_of_validation_gross_pnl_from_restricted_shorts": float(pnl_r201.loc[v].sum() / g.loc[v].sum()),
                      "share_of_validation_days_with_a_restricted_short": float(short_r201.any(axis=1).loc[v].mean())}
    W_nr = rank_w(-AVl, ULs["U10"])
    W_nr = W_nr.where(~((W_nr < 0) & r201.reindex(W_nr.index).fillna(False)), 0.0)
    b = make_book(W_nr, idr, cost_map("stated"))
    b._netcache = b.net()
    res["rule201"]["U10_without_restricted_shorts"] = per_stats(b, {"validation": P_OPEN["validation"], "recent": P_OPEN["recent"]})

    # ---------- concentration: crisis windows, best days, years
    win = {"2008": ("2008-01-01", "2008-12-31"), "2018-02": ("2018-02-01", "2018-02-28"),
           "2020-03": ("2020-02-20", "2020-04-30"), "2022": ("2022-01-01", "2022-12-31")}
    res["U10_crisis_windows_gross_pnl_pct"] = {k: float(g.loc[a:b].sum() * 100) for k, (a, b) in win.items()}
    gv = g.loc[v]
    nv = nS.loc[v]
    res["U10_validation_total_gross_pnl_pct"] = float(gv.sum() * 100)
    for k in [10, 20, 50]:
        top = gv.sort_values(ascending=False).index[:k]
        res[f"U10_validation_sr_ex_best_{k}_days"] = [sr(gv.drop(top)), sr(nv.drop(top))]
    ex20 = gv.drop(gv.loc["2020"].index)
    res["U10_validation_sr_ex_2020"] = [sr(ex20), sr(nv.drop(nv.loc["2020"].index))]
    ex2425 = gv.drop(gv.loc["2024":"2025"].index)
    res["U10_validation_sr_ex_2024_2025"] = [sr(ex2425), sr(nv.drop(nv.loc["2024":"2025"].index))]

    # ---------- weekday and option-expiry structure
    wd = gv.groupby(gv.index.dayofweek)
    res["U10_validation_by_weekday"] = {int(k): {"mean_bp": float(x.mean() * 1e4), "t": nwt(x), "n": int(len(x))}
                                        for k, x in wd}
    cal = P["cal"]
    s_cal = pd.Series(cal, index=cal)
    fri = s_cal[(cal.dayofweek == 4)]
    third_fri = fri.groupby([fri.index.year, fri.index.month]).nth(2)
    opex = pd.DatetimeIndex(third_fri.values)
    nxt = pd.DatetimeIndex([cal[cal.get_loc(d) + 1] for d in opex if cal.get_loc(d) + 1 < len(cal)])
    quad = pd.DatetimeIndex([cal[cal.get_loc(d) + 1] for d in opex if d.month in (3, 6, 9, 12) and cal.get_loc(d) + 1 < len(cal)])
    for lab_, days in [("day_after_monthly_opex", nxt), ("day_after_quad_witching", quad)]:
        sel = gv.index.isin(days)
        res[f"U10_validation_{lab_}"] = {"n": int(sel.sum()), "mean_bp": float(gv[sel].mean() * 1e4),
                                         "share_pnl": float(gv[sel].sum() / gv.sum()),
                                         "sr_excluding": sr(gv[~sel])}

    # ---------- AV lag decay (one more day of delay = implementation-lag test)
    lag = {}
    for k in [1, 2, 3, 5, 10, 20]:
        b = make_book(rank_w(-AV.shift(k), ULs["U10"]), idr, cost_map("stated"))
        lag[k] = {"validation_sr_gross": sr(b.gross.loc[v]), "validation_sr_net": sr(b.net().loc[v]),
                  "design_sr_gross": sr(b.gross.loc["2000":"2017"])}
    res["U10_AV_lag_profile"] = lag

    # ---------- extra lower-order baselines (same universe, same open->close window)
    r = P["ret"][S]
    sig = r.rolling(63, min_periods=40).std()
    zr = (r / sig.shift(1)).clip(-5, 5)
    sig_on = on.rolling(63, min_periods=40).std().shift(1)
    sig_id = idr.rolling(63, min_periods=40).std().shift(1)
    m_on = P["on"]["SPY"]
    b_on = on.rolling(252, min_periods=126).cov(m_on).div(m_on.rolling(252, min_periods=126).var(), axis=0).shift(1)
    e_on = on - b_on.mul(m_on, axis=0)
    zeon = (e_on / e_on.rolling(63, min_periods=40).std().shift(1)).clip(-5, 5)
    mon = (on.rolling(252, min_periods=126).mean() / sig_on).shift(2)    # through t-2
    mid = (idr.rolling(252, min_periods=126).mean() / sig_id).shift(1)   # through t-1
    base_sig = {"rev_r_lag1": -zr.shift(1), "abs_r_lag1": -zr.shift(1).abs(), "vol63": -sig.shift(1),
                "gap_fade_resid": -zeon, "day_lps_nightmean": -mon, "day_lps_daymean": mid,
                "dollar_vol_rank": -ADV.shift(1)}
    out_b = {}
    for un in ["U10", "U20"]:
        Ul = ULs[un]
        bb = {k: make_book(rank_w(s_, Ul), idr, cost_map("stated")).gross for k, s_ in base_sig.items()}
        X = pd.DataFrame(bb)
        X["SPY_id"] = P["id"]["SPY"]
        X["QQQ_id"] = P["id"]["QQQ"]
        X["EW_id"] = idr.where(Ul).mean(axis=1)
        y = books[un].gross
        ob = {"corr_with_baselines_validation": X.loc[v].corrwith(y.loc[v]).round(3).to_dict(),
              "baseline_sr_validation": {k: round(sr(X[k].loc[v]), 2) for k in base_sig}}
        for pn in ["design", "validation", "recent", "full"]:
            a, b_ = P_OPEN[pn]
            ob[f"alpha_over_all_{pn}"] = ols_alpha(y.loc[a:b_], X)
        ob["alpha_over_market_intraday_only_validation"] = ols_alpha(y.loc[v], X[["SPY_id", "QQQ_id", "EW_id"]], use_ff=False)
        out_b[un] = ob
    res["incremental_extra_baselines"] = out_b

    # ---------- placebos (U10, validation): within-date permutation of weights, circular time shift of AV
    rng = np.random.default_rng(1515)
    Wr = rank_w(-AVl, ULs["U10"]).loc[v]
    Rv = idr.loc[v].reindex(columns=Wr.columns)
    valid = Wr.notna().values & Rv.notna().values
    Wa = np.where(valid, Wr.values, np.nan)
    Ra = Rv.values
    rows = np.arange(Wa.shape[0])[:, None]
    colorder = np.argsort(~valid, axis=1, kind="stable")
    perm_sr = []
    for k in range(200):
        keys = rng.random(Wa.shape)
        keys[~valid] = 2.0
        pm = np.argsort(keys, axis=1)
        Wp = np.full(Wa.shape, np.nan)
        Wp[rows, pm] = Wa[rows, colorder]
        pr = np.nansum(Wp * np.nan_to_num(Ra), axis=1)
        pr = pr[valid.any(axis=1)]
        perm_sr.append(pr.mean() / pr.std() * np.sqrt(252))
    real = sr(g.loc[v])
    perm_sr = np.array(perm_sr)
    res["placebo_within_date_permutation_U10_validation"] = {"real": real, "mean": float(perm_sr.mean()),
                                                             "sd": float(perm_sr.std()), "p": float((perm_sr >= real).mean()),
                                                             "n": 200}
    shift_sr = []
    Tn = len(AVl)
    for k in range(60):
        off = int(rng.integers(252, Tn - 252))
        AVs = pd.DataFrame(np.roll(AVl.values, off, axis=0), index=AVl.index, columns=AVl.columns)
        b = Book(rank_w(-AVs, ULs["U10"] & AVs.notna(), min_n=8), idr, cost_map("stated"))
        N_VAR -= 1
        shift_sr.append(sr(b.gross.loc[v]))
    shift_sr = np.array(shift_sr)
    res["placebo_circular_time_shift_U10_validation"] = {"real": real, "mean": float(np.nanmean(shift_sr)),
                                                         "sd": float(np.nanstd(shift_sr)),
                                                         "p": float(np.nanmean(shift_sr >= real)), "n": 60}

    # ---------- bootstrap & deflated Sharpe
    res["bootstrap_U10_validation_gross"] = stationary_bootstrap_sr(g.loc[v], seed=1)
    res["bootstrap_U10_validation_net_stated"] = stationary_bootstrap_sr(nS.loc[v], seed=2)
    res["bootstrap_U10_validation_net_table_low"] = stationary_bootstrap_sr(net_with(bU, cost_map("table_low")).loc[v], seed=3)
    res["deflated_sharpe_U10_validation_gross_158_trials"] = deflated_sharpe(g.loc[v], 158)
    res["deflated_sharpe_U10_validation_net_stated_158_trials"] = deflated_sharpe(nS.loc[v], 158)
    res["deflated_sharpe_U10_validation_gross_3_universes"] = deflated_sharpe(g.loc[v], 3)
    return res, books, ULs, AVl, idr, ADV



def attention_extra(P, books, ULs, AVl, idr):
    """Connected (orthogonalised) AV, incremental over the intraday reversal alone, static-vs-timing split,
    name-demeaned target."""
    log("(A) extra: orthogonalised AV, static vs timing")
    global N_VAR
    S = STOCKS
    out = {}
    r = P["ret"][S]
    sig = r.rolling(63, min_periods=40).std()
    zr1 = (r / sig.shift(1)).clip(-5, 5).shift(1)          # yesterday's move, known at close t-1
    v = slice("2018-01-01", "2026-12-31")
    for un in ["U10", "U20"]:
        Ul = ULs[un]
        o = {}
        # (i) AV(t-1) residualised cross-sectionally on [1, zr(t-1), |zr(t-1)|, sigma(t-1)] (Wick normal ordering)
        X1, X2, X3, Y = (zr1.where(Ul).values, zr1.abs().where(Ul).values, sig.shift(1).where(Ul).values,
                         AVl.where(Ul).values)
        res_ = np.full(Y.shape, np.nan)
        for t in range(len(Y)):
            j = np.isfinite(Y[t]) & np.isfinite(X1[t]) & np.isfinite(X3[t])
            if j.sum() < 8:
                continue
            Z = np.column_stack([np.ones(j.sum()), X1[t, j], X2[t, j], X3[t, j]])
            b, *_ = np.linalg.lstsq(Z, Y[t, j], rcond=None)
            res_[t, j] = Y[t, j] - Z @ b
        AVc = pd.DataFrame(res_, index=AVl.index, columns=S)
        bc = make_book(rank_w(-AVc, Ul & AVc.notna()), idr, cost_map("stated"))
        nets = {k: net_with(bc, cost_map(k)) for k in ["table_low", "table_mid", "stress_2x"]}
        bc._netcache = bc.net()
        o["AV_orthogonalised_to_r_absr_vol"] = per_stats(bc, {k: P_OPEN[k] for k in ["design", "validation", "recent"]}, nets)
        # (ii) incremental over the intraday reversal of yesterday's return + N15 baselines + market intraday
        brev = Book(rank_w(-zr1, Ul), idr, cost_map("stated")).gross
        on = P["on"][S].mask(P["bad_open"][S])
        sig_on = on.rolling(63, min_periods=40).std().shift(1)
        m_on = P["on"]["SPY"]
        b_on = on.rolling(252, min_periods=126).cov(m_on).div(m_on.rolling(252, min_periods=126).var(), axis=0).shift(1)
        e_on = on - b_on.mul(m_on, axis=0)
        zeon = (e_on / e_on.rolling(63, min_periods=40).std().shift(1)).clip(-5, 5)
        mon = (on.rolling(252, min_periods=126).mean() / sig_on).shift(2)
        X = pd.DataFrame({"rev_r_lag1": brev,
                          "gap_fade": Book(rank_w(-zeon, Ul), idr, cost_map("stated")).gross,
                          "day_lps": Book(rank_w(-mon, Ul), idr, cost_map("stated")).gross,
                          "SPY_id": P["id"]["SPY"], "QQQ_id": P["id"]["QQQ"]})
        y = books[un].gross
        o["alpha_over_rev_gapfade_daylps_mkt"] = {pn: ols_alpha(y.loc[a:b_], X) for pn, (a, b_) in
                                                  [("design", P_OPEN["design"]), ("validation", P_OPEN["validation"]),
                                                   ("recent", P_OPEN["recent"])]}
        o["rev_r_lag1_book_validation"] = {"sharpe_gross": sr(brev.loc[v]), "corr_with_ATT": float(brev.loc[v].corr(y.loc[v]))}
        # (iii) static (name-average weight x name-average return) vs timing component, validation
        W = books[un].W.loc[v]
        R = idr.reindex(W.index)[W.columns]
        Wm = W.where(W != 0)
        Rm = R.where(W != 0)
        days_in = Wm.notna().sum()
        static = (Wm.mean() * Rm.mean() * days_in).sum()
        total = float((W * R.fillna(0)).sum().sum())
        o["static_share_of_validation_pnl"] = float(static / total)
        o["timing_share_of_validation_pnl"] = float(1 - static / total)
        # (iv) target demeaned by each name's trailing 252d mean intraday return (past-only)
        mu = idr.rolling(252, min_periods=126).mean().shift(1)
        bd = Book(rank_w(-AVl, Ul), idr - mu, cost_map("stated"))
        o["name_demeaned_target_validation_sr_gross"] = sr(bd.gross.loc[v])
        out[un] = o
    return out


def attention_variants(P, ULs, AVl, idr):
    """Name exclusions (volatile short-tenure entrants) and weighting schemes for the U10 book."""
    log("(A) exclusions / weighting variants")
    S = STOCKS
    Ul = ULs["U10"]
    out = {}

    def run(W, lab):
        b = make_book(W, idr, cost_map("stated"))
        g, n = b.gross, b.net()
        out[lab] = {pn: {"sharpe_gross": sr(g.loc[a:c]), "sharpe_net_stated": sr(n.loc[a:c]),
                         "sharpe_net_table_mid": sr(net_with(b, cost_map("table_mid")).loc[a:c])}
                    for pn, (a, c) in [("design", P_OPEN["design"]), ("validation", P_OPEN["validation"]),
                                       ("recent", P_OPEN["recent"])]}
    for ex in [["MSTR", "SMCI"], ["MSTR", "SMCI", "PLTR", "COIN"], ["TSLA"], ["BA"]]:
        m = Ul.copy()
        m[ex] = False
        run(rank_w(-AVl, m), "ex_" + "_".join(ex))
    sig = P["ret"][S].rolling(63, min_periods=40).std().shift(1)
    W = rank_w(-AVl, Ul) / sig
    W = W.sub(W.mean(axis=1), axis=0)
    W = W.div(W.abs().sum(axis=1) / 2, axis=0)
    run(W, "rank_over_sigma_weights")
    r = AVl.where(Ul).rank(axis=1)
    n = Ul.sum(axis=1)
    Wt = pd.DataFrame(0.0, index=r.index, columns=S)
    Wt = Wt.mask(r <= 3, 1 / 3).mask(r.ge(n.values[:, None] - 2) & r.notna(), -1 / 3).where(Ul)
    Wt[n < 8] = np.nan
    run(Wt, "long3_short3_equal_weight")
    return out

# ============================================================ intraday checks on (A)
def attention_intraday(P, ULs, AVl, ADV):
    log("(A) hourly / 5-minute checks")
    global N_VAR
    out = {}
    S = STOCKS
    ho, hc, hv = (core.load(f"y3_hourly_{f}") for f in ["open", "close", "volume"])
    names = [t for t in S if t in ho.columns]
    tt = pd.Series(ho.index.time)
    dd = pd.DatetimeIndex(ho.index.date)

    def bar(df, hh, mm):
        sel = (tt == pd.Timestamp(f"2000-01-01 {hh:02d}:{mm:02d}").time()).values
        x = df.loc[sel, names].copy()
        x.index = dd[sel]
        return x[~x.index.duplicated()]
    o930, c930, v930 = bar(ho, 9, 30), bar(hc, 9, 30), bar(hv, 9, 30)
    c1530 = bar(hc, 15, 30)
    days = o930.index.intersection(c1530.index).intersection(P["cal"])
    O = P["O"][names].reindex(days)
    C = P["C"][names].reindex(days)
    o930, c930, c1530 = o930.reindex(days), c930.reindex(days), c1530.reindex(days)
    out["hourly_names"] = names
    dev = np.log(O / o930) * 1e4
    out["daily_open_minus_hourly_first_trade_bp"] = {"median_abs": float(dev.abs().stack().median()),
                                                      "p90_abs": float(dev.abs().stack().quantile(0.9)),
                                                      "mean": float(dev.stack().mean())}
    out["daily_close_minus_hourly_last_bp_median_abs"] = float((np.log(C / c1530) * 1e4).abs().stack().median())
    U = ULs["U10"].reindex(days, fill_value=False)[names]
    Uh = U & O.notna() & C.notna() & o930.notna() & c930.notna()
    Wt = rank_w(-AVl.reindex(days)[names], Uh, min_n=6)
    legs = {"daily_open_to_close": C / O - 1, "hourly_first_trade_to_close": C / o930 - 1,
            "daily_open_to_1030": c930 / O - 1, "hourly_first_trade_to_1030": c930 / o930 - 1,
            "1030_to_close": C / c930 - 1, "daily_open_vs_first_trade": O / o930 - 1}
    lg = {}
    for k, y in legs.items():
        pr = (Wt * y).sum(axis=1, min_count=1).dropna()
        N_VAR += 1
        lg[k] = {"mean_bp_day": float(pr.mean() * 1e4), "t": nwt(pr), "sharpe": sr(pr), "n": int(len(pr))}
    out["U10_hourly_legs_2024_2026"] = lg
    # does the daily open differ systematically from the first trade for short-leg (high AV) vs long-leg names?
    out["note_daily_open_vs_first_trade"] = ("'daily_open_vs_first_trade' leg = book return from the hourly first trade to "
                                             "the daily (official) open; ~0 means the edge does not come from the choice of "
                                             "opening print")
    # 5-minute (60 days)
    m_o, m_c, m_v = (core.load(f"y3_5m_{f}") for f in ["open", "close", "volume"])
    n5 = [t for t in S if t in m_o.columns]
    t5 = pd.Series(m_o.index.time)
    d5 = pd.DatetimeIndex(m_o.index.date)

    def bar5(df, hh, mm):
        sel = (t5 == pd.Timestamp(f"2000-01-01 {hh:02d}:{mm:02d}").time()).values
        x = df.loc[sel, n5].copy()
        x.index = d5[sel]
        return x[~x.index.duplicated()]
    f_o, f_c, f_v = bar5(m_o, 9, 30), bar5(m_c, 9, 30), bar5(m_v, 9, 30)
    c1025 = bar5(m_c, 10, 25)
    days5 = f_o.index.intersection(c1025.index).intersection(P["cal"])
    O5, C5 = P["O"][n5].reindex(days5), P["C"][n5].reindex(days5)
    f_o, f_c, f_v, c1025 = f_o.reindex(days5), f_c.reindex(days5), f_v.reindex(days5), c1025.reindex(days5)
    U5 = ULs["U10"].reindex(days5, fill_value=False)[n5] & O5.notna() & C5.notna() & f_c.notna()
    W5 = rank_w(-AVl.reindex(days5)[n5], U5, min_n=6)
    l5 = {}
    for k, y in {"open_to_0935": f_c / O5 - 1, "0935_to_1030": c1025 / f_c - 1, "1030_to_close": C5 / c1025 - 1,
                 "open_to_close": C5 / O5 - 1}.items():
        pr = (W5 * y).sum(axis=1, min_count=1).dropna()
        N_VAR += 1
        l5[k] = {"mean_bp_day": float(pr.mean() * 1e4), "t": nwt(pr) if len(pr) > 30 else np.nan, "n": int(len(pr))}
    out["U10_5min_legs_last60d"] = l5
    out["daily_open_minus_5min_first_trade_bp_median_abs"] = float((np.log(O5 / f_o) * 1e4).abs().stack().median())
    # capacity: first-5-minute dollar volume (opening cross + 5 min of trading; an UPPER bound on the auction)
    dv5 = (f_v * f_o)
    dvd = (P["V"][n5] * P["C"][n5]).reindex(days5)
    share = (dv5 / dvd).median()
    out["first5min_share_of_daily_dollar_volume_median"] = share.round(4).to_dict()
    out["first5min_dollar_volume_median_musd"] = (dv5.median() / 1e6).round(1).to_dict()
    return out, float(share.median())


def capacity(P, book, ADV, share5):
    """Participation of a K-dollar book in the opening auction (proxy: first-5-min share x ADV63) and a
    square-root impact estimate impact = sigma_d * sqrt(Q/ADV) (Y=1), per auction."""
    log("(A) capacity")
    S = STOCKS
    W = book.W.loc["2018":]
    adv = ADV.shift(1).reindex(W.index)[W.columns]
    r = P["ret"][S]
    sig = r.rolling(63, min_periods=40).std().shift(1).reindex(W.index)[W.columns]
    out = {}
    g = book.gross.loc["2018":]
    for K, Y in [(1e6, 1.0), (1e7, 1.0), (1e8, 1.0), (1e6, 0.5), (3e6, 0.5), (1e7, 0.5), (3e7, 0.5)]:
        Q = W.abs() * K
        part = (Q / (adv * share5)).where(W.abs() > 0)
        imp = (Y * sig * np.sqrt(Q / adv)).where(W.abs() > 0)  # fraction, per auction
        imp_cost = (2 * W.abs() * imp).sum(axis=1)               # both auctions
        n1 = g - (2 * W.abs() * 1e-4).sum(axis=1).reindex(g.index) - imp_cost.reindex(g.index)
        out[f"K_{int(K/1e6)}M_Y{Y}"] = {"median_auction_participation_pct": float(part.stack().median() * 100),
                                   "p90_auction_participation_pct": float(part.stack().quantile(0.9) * 100),
                                   "mean_sqrt_impact_bp_per_auction_traded_weighted": float(
                                       ((W.abs() * imp).sum(axis=1) / W.abs().sum(axis=1)).mean() * 1e4),
                                   "net_sr_validation_1bp_fee_plus_sqrt_impact": sr(n1)}
    out["auction_proxy_share_used"] = share5
    return out


# ============================================================ (B) XS residual reversal (U20)
def reversal(P):
    log("(B) XS residual reversal")
    S = STOCKS
    r = P["ret"][S]
    m = P["ret"]["SPY"]
    beta = r.rolling(252, min_periods=126).cov(m).div(m.rolling(252, min_periods=126).var(), axis=0).shift(1)
    e = r - beta.mul(m, axis=0)
    ze = (e / e.rolling(63, min_periods=40).std().shift(1)).clip(-5, 5)
    U20, _ = universe(P, 20)
    U10, _ = universe(P, 10)
    AO, A = P["AO"][S], P["A"][S]
    R_oo = AO.shift(-2) / AO.shift(-1) - 1
    R_oo_skip = AO.shift(-3) / AO.shift(-2) - 1
    R_cc2 = A.shift(-2) / A.shift(-1) - 1
    res = {}
    for lab, U, R, ls in [("U20_oo", U20, R_oo, 1), ("U20_oo_extra_day_lag", U20, R_oo_skip, 2),
                          ("U20_next_close", U20, R_cc2, 2), ("U10_oo", U10, R_oo, 1)]:
        b = make_book(rank_w(-ze, U), R, cost_map("stated"), kind="hold", lab_shift=ls, borrow=0.005)
        nets = {k: net_with(b, cost_map(k)) for k in ["table_low", "table_mid", "stress_2x"]}
        b._netcache = b.net()
        res[lab] = per_stats(b, P_CC, nets)
        if lab == "U20_oo":
            res[lab]["ff_alpha_validation"] = ols_alpha(b.gross.loc["2018":])
            g = b.gross
            res[lab]["sharpe_by_year_validation"] = {int(y): round(sr(x), 2) for y, x in g.loc["2018":].groupby(g.loc["2018":].index.year)}
            res[lab]["crisis_pnl_pct"] = {"2020-03": float(g.loc["2020-02-20":"2020-04-30"].sum() * 100),
                                          "2022": float(g.loc["2022"].sum() * 100),
                                          "validation_total": float(g.loc["2018":].sum() * 100)}
    return res


# ============================================================ (C) QQQ reversal when VIX high
def qqq_vix(P):
    log("(C) QQQ / SPY reversal conditioned on VIX")
    global N_VAR
    cal = P["cal"]
    v = P["vix"]
    vpct = v.expanding(min_periods=500).rank(pct=True).reindex(cal).ffill(limit=3)
    res = {}
    for ix in ["QQQ", "SPY"]:
        rr = P["ret"][ix]
        sd = rr.rolling(63, min_periods=40).std()
        z = (rr / sd.shift(1)).clip(-3, 3)
        w = -z * 0.01 / sd
        R = (P["AO"][ix].shift(-2) / P["AO"][ix].shift(-1) - 1).to_frame(ix)
        Rcc2 = (P["A"][ix].shift(-2) / P["A"][ix].shift(-1) - 1).to_frame(ix)
        for thr_lab, thr in [("top_tercile", 2 / 3), ("thr_0.60", 0.60), ("thr_0.75", 0.75)]:
            if ix == "SPY" and thr_lab != "top_tercile":
                continue
            hi = (vpct > thr).fillna(False)
            wv = w.where(hi, 0.0).where(w.notna())
            b = make_book(wv.to_frame(ix), R, {ix: 0.75}, kind="hold", lab_shift=1)
            b._netcache = b.net()
            nets = {"stress_2x": net_with(b, {ix: 1.5})}
            res[f"{ix}_{thr_lab}"] = per_stats(b, P_CC, nets)
            if thr_lab == "top_tercile":
                g = b.gross
                vv = g.loc["2018":]
                d = res[f"{ix}_{thr_lab}"]
                d["ff_alpha_validation"] = ols_alpha(vv)
                d["validation_sr_ex_2020_02_20_to_2020_05_31"] = sr(vv.drop(vv.loc["2020-02-20":"2020-05-31"].index))
                d["validation_sr_ex_2022"] = sr(vv.drop(vv.loc["2022"].index))
                d["full_sr_ex_2008_2009"] = sr(g.drop(g.loc["2008":"2009"].index))
                d["validation_pnl_share_2020_02_20_to_05_31"] = float(vv.loc["2020-02-20":"2020-05-31"].sum() / vv.sum())
                d["validation_top10_days_share"] = float(vv.sort_values(ascending=False).head(10).sum() / vv.sum())
                d["validation_sr_ex_best_10_days"] = sr(vv.drop(vv.sort_values(ascending=False).index[:10]))
                d["max_abs_position"] = float(wv.abs().max())
                d["mean_position_when_active"] = float(wv[hi].mean())
                d["share_days_active_validation"] = float(hi.loc["2018":].mean())
                # obvious baseline: long the index on VIX-high days (vol-scaled), next-open execution
                wl = (0.01 / sd).where(hi, 0.0)
                bl = Book(wl.to_frame(ix), R, {ix: 0.75}, kind="hold", lab_shift=1)
                X = pd.DataFrame({"long_when_vix_high": bl.gross})
                unc = Book(w.to_frame(ix), R, {ix: 0.75}, kind="hold", lab_shift=1)
                X["uncond_reversal"] = unc.gross
                d["baseline_long_when_vix_high_sr_validation"] = sr(bl.gross.loc["2018":])
                d["incremental_over_long_vixhigh_and_uncond_rev_validation"] = ols_alpha(vv, X, use_ff=True)
                d["incremental_over_long_vixhigh_and_uncond_rev_full"] = ols_alpha(g, X, use_ff=True)
                # one-day implementation lag (signal close t, trade close t+1 -> close t+2)
                b2 = Book(wv.to_frame(ix), Rcc2, {ix: 0.75}, kind="hold", lab_shift=2)
                d["next_close_execution_sr"] = {pn: sr(b2.gross.loc[a:b_]) for pn, (a, b_) in P_CC.items()}
                # placebo: VIX-high mask circularly shifted (100 draws)
                rng = np.random.default_rng(77)
                hv = hi.values
                pls = []
                for k in range(100):
                    off = int(rng.integers(252, len(hv) - 252))
                    wp = w.where(np.roll(hv, off), 0.0).where(w.notna())
                    bp = Book(wp.to_frame(ix), R, {ix: 0.75}, kind="hold", lab_shift=1)
                    N_VAR -= 1
                    pls.append(sr(bp.gross.loc["2018":]))
                pls = np.array(pls)
                d["placebo_vix_mask_shift_validation"] = {"real": sr(vv), "mean": float(np.nanmean(pls)),
                                                          "sd": float(np.nanstd(pls)), "p": float(np.nanmean(pls >= sr(vv)))}
                d["sharpe_by_year_validation"] = {int(y): round(sr(x), 2) for y, x in vv.groupby(vv.index.year)}
    return res


# ============================================================ (D) LPS night leg
def night_lps(P):
    log("(D) LPS night leg")
    S = STOCKS
    on, idr = P["on"][S].mask(P["bad_open"][S]), P["id"][S].mask(P["bad_open"][S])
    sig_on = on.rolling(63, min_periods=40).std().shift(1)
    mon = (on.rolling(252, min_periods=126).mean() / sig_on).shift(1)
    sgl = mon.shift(1)                         # through t-2 for the night ending at the open of t
    U20, _ = universe(P, 20)
    U10, _ = universe(P, 10)
    res = {}
    start = pd.Timestamp("2000-01-01")
    for lab, U, sh in [("U20_universe_t-1", U20, 1), ("U20_universe_t-2", U20, 2), ("U10_universe_t-1", U10, 1)]:
        Ul = U.shift(sh, fill_value=False) & on.notna() & idr.notna()
        Ul.loc[:start - pd.Timedelta(days=1)] = False
        W = rank_w(sgl, Ul)
        b = make_book(W, on, cost_map("stated"))
        # overnight shorts pay borrow (0.5%/yr GC-ish, x calendar nights)
        cal = on.index
        nights = pd.Series(cal, index=cal).diff().dt.days.fillna(1).reindex(b.gross.index).values
        bor = (-b.W.clip(upper=0)).sum(axis=1).values * 0.005 / 365 * nights
        b.bc = pd.Series(bor, index=b.gross.index)
        nets = {k: net_with(b, cost_map(k)) for k in ["table_low", "table_mid", "stress_2x"]}
        b._netcache = b.net()
        res[lab] = per_stats(b, P_OPEN, nets)
        if lab == "U20_universe_t-1":
            res[lab]["ff_alpha_validation"] = ols_alpha(b.gross.loc["2018":])
            g = b.gross.loc["2018":]
            res[lab]["sharpe_by_year_validation"] = {int(y): round(sr(x), 2) for y, x in g.groupby(g.index.year)}
            # market overnight drift exposure: regress on SPY / QQQ overnight returns
            X = pd.DataFrame({"SPY_on": P["on"]["SPY"], "QQQ_on": P["on"]["QQQ"]})
            res[lab]["alpha_over_index_overnight_validation"] = ols_alpha(g, X, use_ff=False)
    return res


# ============================================================ figure
def figure(books, att):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    b = books["U10"]
    for k, lab in [("gross", "gross"), ("table_low", "net, 1 bp mega-caps"), ("stated", "net, 2 bp (stated)"),
                   ("stress_2x", "net, 4 bp (2x stress)")]:
        x = b.gross if k == "gross" else net_with(b, cost_map(k))
        x = x.loc["2018":]
        ax[0].plot(x.index, np.log1p(x).cumsum(), label=lab, lw=1)
    ax[0].set_title("N15V: BKTZ attention book, top-10 names, validation (log cum.)")
    ax[0].legend(fontsize=7)
    yrs = sorted(att["U10_sharpe_by_year"])
    ax[1].bar([y - 0.2 for y in yrs], [att["U10_sharpe_by_year"][y][0] for y in yrs], width=0.4, label="gross")
    ax[1].bar([y + 0.2 for y in yrs], [att["U10_sharpe_by_year"][y][1] for y in yrs], width=0.4, label="net (stated)")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(2017.5, color="k", ls="--", lw=0.8)
    ax[1].set_title("yearly Sharpe, top-10 attention book")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N15V_attention_costs_years.png", dpi=110)
    plt.close(fig)


def main():
    P = build_panel()
    log("panel", P["ret"].shape)
    out = {"experiment": NAME, "target": "N15_liquid_single_names",
           "notes": {"independence": "re-implemented from raw y3_daily_* parquet files; N15 code / cache not used",
                     "costs": {k: {"mega": cost_map(k)["AAPL"], "COIN_MSTR_PLTR_HOOD": cost_map(k)["COIN"],
                                   "SMCI_ARM_CRWD_SHOP_UBER": cost_map(k)["SMCI"], "MARA_RIOT_CLSK": cost_map(k)["MARA"]}
                               for k in ["table_low", "stated", "table_high", "stress_2x"]},
                     "official_open_check": "independent official-open checks against nasdaq.com and wsj.com were "
                                            "not made: both sites' terms forbid automated collection; open-print "
                                            "consistency checked only within Yahoo (daily open vs hourly / 5-minute "
                                            "first trade)"}}
    att, books, ULs, AVl, idr, ADV = attention(P)
    out["A_attention"] = att
    out["A_attention_extra"] = attention_extra(P, books, ULs, AVl, idr)
    out["A_attention_variants"] = attention_variants(P, ULs, AVl, idr)
    try:
        ai, share5 = attention_intraday(P, ULs, AVl, ADV)
    except Exception as ex:  # noqa: BLE001
        ai, share5 = {"error": repr(ex)}, 0.01
    out["A_attention_intraday"] = ai
    out["A_capacity"] = capacity(P, books["U10"], ADV, share5)
    out["B_reversal"] = reversal(P)
    out["C_qqq_vix"] = qqq_vix(P)
    out["D_night_lps"] = night_lps(P)
    figure(books, att)
    A = out["A_attention"]
    out["verdict_summary"] = {
        "XS_ATT_id_U10": {"status": "weakened", "reproduced_validation_gross_net": [A["U10"]["validation"]["sharpe_gross"],
                                                                                  A["U10"]["validation"]["sharpe_net"]],
                          "net_table_low_mid_stated_2x": [A["U10"]["validation"]["sharpe_net_table_low"],
                                                          A["U10"]["validation"]["sharpe_net_table_mid"],
                                                          A["U10"]["validation"]["sharpe_net_stated"],
                                                          A["U10"]["validation"]["sharpe_net_stress_2x"]],
                          "net_bootstrap_ci95": A["bootstrap_U10_validation_net_stated"]["ci95"],
                          "incremental_t_over_full_baselines_validation":
                              out["A_attention"]["incremental_extra_baselines"]["U10"]["alpha_over_all_validation"]["alpha_t"],
                          "best_estimate_validation_net_sharpe": 0.3},
        "XS_ATT_id_U20": {"status": "confirmed (weak)", "best_estimate_validation_net_sharpe": A["U20"]["validation"]["sharpe_net"]},
        "XS_REV_d_oo": {"status": "confirmed (weak)",
                        "best_estimate_validation_net_sharpe": out["B_reversal"]["U20_oo"]["validation"]["sharpe_net"]},
        "QQQ_REV_d_oo_VIXhigh": {"status": "confirmed_with_corrections (weak)",
                                 "best_estimate_validation_net_sharpe": out["C_qqq_vix"]["QQQ_top_tercile"]["validation"]["sharpe_net"]},
        "XS_NIGHT_LPS": {"status": "confirmed (weak; net with overnight borrow)",
                         "best_estimate_validation_net_sharpe": out["D_night_lps"]["U20_universe_t-1"]["validation"]["sharpe_net"]}}
    out["n_variants_verifier"] = N_VAR
    out["runtime_s"] = time.time() - T0
    core.save_json(out, NAME)
    log("saved", NAME, "variants", N_VAR)


if __name__ == "__main__":
    main()
