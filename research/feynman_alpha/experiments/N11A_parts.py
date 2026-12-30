"""N11A helper parts: leave-one-out, matched pseudo-launch placebo, mechanics of the four observables, bad opens,
tradability.  Called from N11A_audit.py (python N11A_audit.py <part>)."""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd

import N11A_audit as A
from N11A_audit import CACHE, CLEAN, core, log, n11, rr

PRE = ("2019-01-01", "2022-06-30")
POST = ("2024-02-01", "2026-12-29")


# ============================================================================ (b) leave-one-out
def part_loo():
    Dc = A.corrected_D()
    Pc = A.panel(Dc)
    Qc = pd.read_pickle(CACHE / "quarter_outcomes_corrected.pkl")
    out = {}

    def summ(d, key="t_date"):
        c = {k: v["coef"] for k, v in d.items()}
        t = {k: v[key] for k, v in d.items()}
        kmin = min(t, key=lambda k: abs(t[k]))
        return {"min_coef": min(c.values()), "max_coef": max(c.values()), "min_abs_t": t[kmin], "at": kmin,
                "n_sign_flips": int(sum(np.sign(v) != np.sign(np.median(list(c.values()))) for v in c.values())),
                "n_abs_t_below_2": int(sum(abs(v) < 2 for v in t.values())), "by": d}

    pq = Pc.date.dt.to_period("Q").astype(str)
    for I in ["I_dv", "I_gam"]:
        lono = {s: rr(n11.run_reg(Pc[Pc.stock != s], "y_on", "x", A.spec(I))["IX"]) for s in n11.ALL}
        A.count("loo_daily", len(lono))
        loqo = {q: rr(n11.run_reg(Pc[pq != q], "y_on", "x", A.spec(I))["IX"]) for q in sorted(pq.unique())}
        A.count("loo_daily", len(loqo))
        out[f"daily_y_on|{I}|LONO"] = summ(lono)
        out[f"daily_y_on|{I}|LOQO"] = summ(loqo)
        log(I, "LONO", {k: v for k, v in out[f"daily_y_on|{I}|LONO"].items() if k != "by"})
        log(I, "LOQO", {k: v for k, v in out[f"daily_y_on|{I}|LOQO"].items() if k != "by"})
    # sequentially drop the highest-intensity names (by post-2024 mean I_dv)
    post_I = Pc[Pc.date >= "2024-02-01"].groupby("stock").I_dv.mean().sort_values(ascending=False)
    seq = {}
    for k in range(1, 9):
        drop = list(post_I.index[:k])
        r = n11.run_reg(Pc[~Pc.stock.isin(drop)], "y_on", "x", A.spec("I_dv"))["IX"]
        seq[f"drop_top{k}"] = {"dropped": drop, **rr(r)}
        A.count("loo_daily")
    out["daily_y_on|I_dv|drop_top_k_intensity"] = seq
    # single-year and drop-year estimates (where does identification come from?)
    yr = Pc.date.dt.year
    for I in ["I_dv", "I_gam"]:
        single, dropy = {}, {}
        for y in range(2022, 2027):
            single[str(y)] = rr(n11.run_reg(Pc[yr == y], "y_on", "x", A.spec(I))["IX"], ("coef", "t_date", "t_stock", "se_date"))
            dropy[str(y)] = rr(n11.run_reg(Pc[yr != y], "y_on", "x", A.spec(I))["IX"])
        for lab, msk in [("2025-2026", yr >= 2025), ("2016-2023", yr <= 2023), ("2016-2024", yr <= 2024),
                         ("2024-08_2026-12", Pc.date >= "2024-08-01")]:
            single[lab] = rr(n11.run_reg(Pc[msk], "y_on", "x", A.spec(I))["IX"], ("coef", "t_date", "t_stock", "se_date"))
        for yn in ["y_cc", "y_id"]:
            single[f"2025-2026|{yn}"] = rr(n11.run_reg(Pc[yr >= 2025], yn, "x", A.spec(I))["IX"], ("coef", "t_date", "t_stock", "se_date"))
            single[f"2024|{yn}"] = rr(n11.run_reg(Pc[yr == 2024], yn, "x", A.spec(I))["IX"], ("coef", "t_date", "t_stock", "se_date"))
        A.count("loo_years", 5 + 5 + 4 + 4)
        out[f"daily_y_on|{I}|single_year"] = single
        out[f"daily_y_on|{I}|drop_year"] = dropy
        log(I, "single year", {k: (v["coef"], v["t_date"]) for k, v in single.items()})
        log(I, "drop year", {k: (v["coef"], v["t_date"]) for k, v in dropy.items()})
    log("seq", {k: (v["coef"], v["t_date"]) for k, v in seq.items()})
    for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        for I in ["I_dv", "I_gam"]:
            lono = {s: rr(n11.twfe(Qc[Qc.stock != s], y, [I])[I], ("coef", "t_stock", "t_quarter")) for s in n11.ALL}
            loqo = {q: rr(n11.twfe(Qc[Qc.q != q], y, [I])[I], ("coef", "t_stock", "t_quarter")) for q in sorted(Qc.q.unique())}
            A.count("loo_quarter", len(lono) + len(loqo))
            out[f"quarter_{y}|{I}|LONO"] = summ(lono, "t_stock")
            out[f"quarter_{y}|{I}|LOQO"] = summ(loqo, "t_stock")
        log(y, "LONO I_gam", {k: v for k, v in out[f"quarter_{y}|I_gam|LONO"].items() if k != "by"})
    A.save_part("loo", out)
    return out


# ============================================================================ (c) matched pseudo-launch placebo
def _wide_sp1500():
    sl = slice("2015-06-01", "2026-12-29")
    O = core.load("yahoo_open").loc[sl]
    C = core.load("yahoo_close").loc[sl]
    Aj = core.load("yahoo_adjclose").loc[sl]
    V = core.load("yahoo_volume").loc[sl]
    return O, C, Aj, V


def _features(O, C, Aj, V, denom):
    """Matching features per column: pre log-vol level, post-minus-pre log-vol change, post-minus-pre log dollar-volume
    share change, pre overnight variance share.  Pre = 2019-01..2022-06 (fallback: first 250 days before 2024-02)."""
    feats = {}
    for tk in C.columns:
        c = C[tk].dropna()
        if len(c) < 300:
            continue
        a = Aj[tk].reindex(c.index)
        o = O[tk].reindex(c.index)
        v = V[tk].reindex(c.index)
        r = a.pct_change()
        r = r.where(r.abs() < 0.6)
        lv = np.log(r.rolling(60, min_periods=40).std().replace(0, np.nan))
        f = a / c
        ron = o * f / a.shift(1) - 1
        rid = c / o - 1
        sh = (c * v) / denom.reindex(c.index)
        pre = (c.index >= PRE[0]) & (c.index <= PRE[1])
        if lv[pre].notna().sum() < 250:
            first = lv.dropna().index
            pre = (c.index >= (first[0] if len(first) else c.index[-1])) & (c.index < "2024-02-01")
            pre &= np.arange(len(c)) < (np.argmax(pre) + 250 if pre.any() else 0)
        post = (c.index >= POST[0]) & (c.index <= POST[1])
        if lv[pre].notna().sum() < 120 or lv[post].notna().sum() < 250:
            continue
        on2, id2 = (ron[pre] ** 2).sum(), (rid[pre] ** 2).sum()
        feats[tk] = {"f_lvol_pre": float(lv[pre].mean()), "f_dlvol": float(lv[post].mean() - lv[pre].mean()),
                     "f_ddvsh": float(np.log(sh[post].mean()) - np.log(sh[pre].mean())),
                     "f_gapsh_pre": float(on2 / (on2 + id2)) if (on2 + id2) > 0 else np.nan,
                     "cov_2019_2026": float(c.loc["2019-01-01":"2026-12-29"].notna().sum() / 2000.0)}
    return pd.DataFrame(feats).T


LETF_PAT = re.compile(r"(2X|1\.5X|1\.75X|1\.25X|3X|BULL|BEAR|DAILY|LEVERAG|INVERSE|SHORT)", re.I)


def _letf_hits(tk, name, cache):
    if tk in cache:
        return cache[tk]
    import yfinance as yf
    out = set()
    first = (name or tk).split()[0].lower().strip(",.")
    for q in [f"2X Long {tk}", f"{tk} 2X", f"{name} 2X"]:
        for attempt in range(2):
            try:
                s = yf.Search(q, max_results=15, news_count=0)
                for x in s.quotes:
                    ln = (x.get("longname") or x.get("shortname") or "")
                    if x.get("quoteType") == "ETF" and LETF_PAT.search(ln) and (
                            re.search(r"\b" + re.escape(tk) + r"\b", ln, re.I) or (len(first) > 3 and first in ln.lower())):
                        out.add(f"{x.get('symbol')}|{ln}")
                break
            except Exception:  # noqa: BLE001
                time.sleep(3)
        time.sleep(0.5)
    cache[tk] = sorted(out)
    return cache[tk]


def part_matchsel():
    """Feature matching (k nearest never-LETF S&P1500 names per LETF stock) + Yahoo search screen for LETFs."""
    O, C, Aj, V = _wide_sp1500()
    denom = (C * V).sum(axis=1)
    uni = pd.read_csv(CLEAN / "universe_sp1500.csv")
    names = dict(zip(uni.yticker, uni.name))
    Fc = _features(O, C, Aj, V, denom)
    # treated features from y3 data, same formulas/denominator
    yO, yC, yA, yV = (core.load(f"y3_daily_{f}")[n11.ALL].loc["2015-06-01":"2026-12-29"] for f in ["open", "close", "adjclose", "volume"])
    Ft = _features(yO, yC, yA, yV, denom)
    letf_stocks = [s for s in n11.ALL if A.corrected_D()["stocks"][s].I_dv_raw.sum() > 0]
    pool = Fc[(~Fc.index.isin(n11.ALL)) & (Fc.cov_2019_2026 > 0.95)].dropna()
    cols = ["f_lvol_pre", "f_dlvol", "f_ddvsh", "f_gapsh_pre"]
    mu, sd = pool[cols].mean(), pool[cols].std()
    Zp = (pool[cols] - mu) / sd
    Zt = (Ft.reindex(letf_stocks)[cols] - mu) / sd
    cache_p = CACHE / "letf_search.json"
    scache = json.load(open(cache_p)) if cache_p.exists() else {}
    sel, screened = {}, {}
    for s in letf_stocks:
        if s not in Zt.index or Zt.loc[s].isna().any():
            continue
        d = np.sqrt(((Zp - Zt.loc[s]) ** 2).sum(axis=1)).sort_values()
        keep = []
        for tk in d.index[:14]:
            hits = _letf_hits(tk, names.get(tk, tk), scache)
            screened[tk] = hits
            if not hits:
                keep.append((tk, round(float(d[tk]), 3)))
            if len(keep) >= 6:
                break
        sel[s] = keep
        json.dump(scache, open(cache_p, "w"))
        log(s, keep[:6])
    out = {"pool_size": int(len(pool)), "features": cols, "treated_features": Ft.reindex(letf_stocks)[cols].round(3).to_dict("index"),
           "matches": sel, "screen_letf_hits": {k: v for k, v in screened.items() if v},
           "n_screened": len(screened), "pool_feature_means": mu.round(3).to_dict()}
    json.dump(out, open(CACHE / "matches.json", "w"), indent=1)
    A.count("matched_selection")
    A.save_part("matchsel", out)
    return out


def _control_rows(tk, O, C, Aj, V, idx, mkt):
    c = C[tk].dropna()
    a, o, v = Aj[tk].reindex(c.index), O[tk].reindex(c.index), V[tk].reindex(c.index)
    f = a / c
    df = pd.DataFrame({"r_cc": a.pct_change(), "r_on": o * f / a.shift(1) - 1, "r_id": c / o - 1}, index=c.index)
    ao = o * f
    df["r_oo"] = ao / ao.shift(1) - 1
    df = df.reindex(idx)
    for col in ["r_cc", "r_on", "r_id", "r_oo"]:
        df[col] = df[col].where(df[col].abs() < 0.6)
    df["sig"] = df.r_cc.rolling(60, min_periods=40).std().shift(1)
    x = pd.DataFrame(index=idx)
    x["x"] = (df.r_cc / df.sig).clip(-5, 5)
    x["y_on"] = (df.r_on.shift(-1) / df.sig).clip(-5, 5)
    x["y_cc"] = (df.r_cc.shift(-1) / df.sig).clip(-5, 5)
    x["m"] = (mkt.spy / mkt.spy_sig).clip(-5, 5)
    # quarter outcomes (same formulas as N11 quarter_outcomes)
    d = df.copy()
    d["lcc"], d["loo"] = np.log1p(d.r_cc), np.log1p(d.r_oo)
    d["ron1"] = d.r_on.shift(-1)
    d["l5"] = d.lcc.rolling(5).sum()
    q = []
    for qq, g in d.groupby(d.index.to_period("Q")):
        g = g.dropna(subset=["lcc", "loo"])
        if len(g) < 40:
            continue
        v1 = g.lcc.var()
        gg = g.dropna(subset=["ron1"])
        q.append({"q": str(qq), "lvr_cc_oo": np.log(v1 / g.loo.var()), "ac1": g.lcc.autocorr(1),
                  "vr5": g.l5.dropna().var() / (5 * v1) if g.l5.notna().sum() > 30 else np.nan,
                  "slope_on": np.cov(gg.ron1, gg.r_cc)[0, 1] / gg.r_cc.var() if len(gg) > 30 else np.nan})
    x = x.reset_index()
    x = x.rename(columns={x.columns[0]: "date"})
    return x, pd.DataFrame(q)


def part_matched():
    m = json.load(open(CACHE / "matches.json"))
    matches = {s: [t for t, _ in v] for s, v in m["matches"].items() if len(v) >= 3}
    Dc = A.corrected_D()
    idx = Dc["stocks"][n11.ALL[0]].index
    mkt = Dc["mkt"]
    O, C, Aj, V = _wide_sp1500()
    need = sorted({t for v in matches.values() for t in v})
    base, qbase = {}, {}
    for tk in need:
        base[tk], qbase[tk] = _control_rows(tk, O, C, Aj, V, idx, mkt)
    log("control rows built", len(base))
    # real panel pieces for zero-intensity names kept as they are
    Preal = A.panel(Dc)
    zero_names = [s for s in n11.ALL if s not in matches]
    Qreal = pd.read_pickle(CACHE / "quarter_outcomes_corrected.pkl")
    Ival = {s: Dc["stocks"][s][["I_dv", "I_gam"]] for s in n11.ALL}
    Iq = {s: Dc["stocks"][s].groupby(Dc["stocks"][s].index.to_period("Q"))[["I_dv_raw", "I_gam_raw"]].mean() for s in n11.ALL}
    rng = np.random.default_rng(7)
    B = 100
    draws = []
    treated = list(matches)
    for b in range(B):
        used, mp = set(), {}
        for s in rng.permutation(treated):
            cands = [t for t in matches[s] if t not in used]
            t = cands[rng.integers(len(cands))] if cands else matches[s][rng.integers(len(matches[s]))]
            used.add(t)
            mp[s] = t
        rows, qrows = [], []
        for s, t in mp.items():
            x = base[t].copy()
            x["stock"] = f"{t}~{s}"
            x["I_dv"] = Ival[s].I_dv.reindex(x.date).values
            x["I_gam"] = Ival[s].I_gam.reindex(x.date).values
            rows.append(x)
            qq = qbase[t].copy()
            qq["stock"] = f"{t}~{s}"
            qi = Iq[s].copy()
            qi.index = qi.index.astype(str)
            qq["I_dv"] = qq.q.map(qi.I_dv_raw).fillna(0.0).values
            qq["I_gam"] = qq.q.map(qi.I_gam_raw).fillna(0.0).values
            qrows.append(qq)
        Pb = pd.concat(rows + [Preal[Preal.stock.isin(zero_names)][["date", "x", "y_on", "y_cc", "m", "stock", "I_dv", "I_gam"]]],
                       ignore_index=True)
        Pb = Pb[(Pb.date >= "2016-03-01") & (Pb.date <= n11.END)].dropna(subset=["x", "m"])
        Pb["half"] = Pb.date.dt.year.astype(str) + "H" + np.where(Pb.date.dt.month <= 6, "1", "2")
        Qb = pd.concat(qrows + [Qreal[Qreal.stock.isin(zero_names)][["stock", "q", "lvr_cc_oo", "ac1", "vr5", "slope_on", "I_dv", "I_gam"]]],
                       ignore_index=True)
        Qb = Qb[(Qb.q >= "2016Q2") & (Qb.q <= "2026Q4")]
        rec = {"draw": b}
        for I in ["I_dv", "I_gam"]:
            for yn in ["y_on", "y_cc"]:
                r = n11.run_reg(Pb, yn, "x", A.spec(I))["IX"]
                rec[f"{yn}|{I}"] = r["coef"]
                rec[f"{yn}|{I}|t"] = r["t_date"]
            for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
                t = n11.twfe(Qb, y, [I])[I]
                rec[f"Q_{y}|{I}"] = t["coef"]
                rec[f"Q_{y}|{I}|t"] = t["t_stock"]
        draws.append(rec)
        A.count("matched_draw")
        if b % 10 == 0:
            log("draw", b, {k: round(v, 3) for k, v in rec.items() if k.endswith("I_dv") or k.endswith("I_gam")})
    Dd = pd.DataFrame(draws)
    Dd.to_csv(CACHE / "matched_draws.csv", index=False)
    prim = A.load_part("primary")
    real = {"y_on|I_dv": prim["daily_pooled"]["y_on|I_dv"]["reproduced"]["coef"],
            "y_cc|I_dv": prim["daily_pooled"]["y_cc|I_dv"]["reproduced"]["coef"],
            "y_on|I_gam": prim["daily_pooled"]["y_on|I_gam"]["corrected"]["coef"],
            "y_cc|I_gam": prim["daily_pooled"]["y_cc|I_gam"]["corrected"]["coef"]}
    for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        real[f"Q_{y}|I_dv"] = prim["quarter_twfe"][y]["I_dv"]["reproduced"]["coef"]
        real[f"Q_{y}|I_gam"] = prim["quarter_twfe"][y]["I_gam"]["corrected"]["coef"]
    summ = {}
    for k, v in real.items():
        x = Dd[k]
        summ[k] = {"real": v, "placebo_mean": float(x.mean()), "placebo_sd": float(x.std()),
                   "z_real_vs_placebo": float((v - x.mean()) / x.std()),
                   "share_placebo_as_extreme": float(((x <= v) if v < 0 else (x >= v)).mean()),
                   "placebo_mean_t": float(Dd[k + "|t"].mean()), "share_placebo_|t|>2_same_sign": float(
                       ((np.sign(Dd[k]) == np.sign(v)) & (Dd[k + "|t"].abs() > 2)).mean())}
    out = {"design": "every stock with a LETF is replaced by one of its 6 nearest never-LETF S&P1500 matches (pre log-vol, "
                     "post-minus-pre log-vol change, post-minus-pre log dollar-volume share change, pre overnight variance "
                     "share), which inherits that stock's corrected intensity path and launch date; WMT/COST/JPM kept; "
                     f"{B} random assignments; N11's primary daily regression and quarter TWFE rerun on each",
           "n_draws": B, "treated_matched": len(matches), "summary": summ}
    # universe-wide cross-section: change in overnight slope (z units) vs intensity, with vol/volume-trend controls
    out["cross_section"] = _cross_section(O, C, Aj, V, Dc)
    A.save_part("matched", out)
    return out


def _slope_z(r_cc, r_on, lo, hi):
    sig = r_cc.rolling(60, min_periods=40).std().shift(1)
    x = (r_cc / sig).clip(-5, 5)
    y = (r_on.shift(-1) / sig).clip(-5, 5)
    yc = (r_cc.shift(-1) / sig).clip(-5, 5)
    msk = (x.index >= lo) & (x.index <= hi)
    d = pd.DataFrame({"x": x[msk], "y": y[msk], "yc": yc[msk]}).dropna()
    if len(d) < 150:
        return np.nan, np.nan
    return float(np.cov(d.y, d.x)[0, 1] / d.x.var()), float(np.cov(d.yc, d.x)[0, 1] / d.x.var())


def _cross_section(O, C, Aj, V, Dc):
    import statsmodels.api as sm
    rows = []
    denom = (C * V).sum(axis=1)
    POST2 = ("2024-08-01", "2026-12-29")

    def one(tk, o, c, a, v, Ipost):
        c = c.dropna()
        a, o, v = a.reindex(c.index), o.reindex(c.index), v.reindex(c.index)
        f = a / c
        rcc = a.pct_change()
        rcc = rcc.where(rcc.abs() < 0.6)
        ron = (o * f / a.shift(1) - 1)
        ron = ron.where(ron.abs() < 0.6)
        s_pre, c_pre = _slope_z(rcc, ron, *PRE)
        s_post, c_post = _slope_z(rcc, ron, *POST2)
        lv = np.log(rcc.rolling(60, min_periods=40).std().replace(0, np.nan))
        sh = (c * v) / denom.reindex(c.index)
        pre = (c.index >= PRE[0]) & (c.index <= PRE[1])
        post = (c.index >= POST2[0]) & (c.index <= POST2[1])
        if not np.isfinite(s_pre) or not np.isfinite(s_post) or pre.sum() < 500:
            return None
        return {"tk": tk, "d_slope_on": s_post - s_pre, "d_ac1": c_post - c_pre, "slope_pre": s_pre,
                "d_lvol": float(lv[post].mean() - lv[pre].mean()), "lvol_pre": float(lv[pre].mean()),
                "d_ldvsh": float(np.log(sh[post].mean()) - np.log(sh[pre].mean())), "I_post": Ipost}

    for tk in C.columns:
        if tk in n11.ALL:
            continue
        r = one(tk, O[tk], C[tk], Aj[tk], V[tk], 0.0)
        if r:
            r["letf"] = 0
            rows.append(r)
    yO, yC, yA, yV = (core.load(f"y3_daily_{f}")[n11.ALL].loc["2015-06-01":"2026-12-29"] for f in ["open", "close", "adjclose", "volume"])
    for s in n11.ALL:
        Ip = float(Dc["stocks"][s].I_dv_raw.loc[POST2[0]:POST2[1]].mean())
        r = one(s, yO[s], yC[s], yA[s], yV[s], Ip)
        if r:
            r["letf"] = 1
            rows.append(r)
    X = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna()
    out = {"n_stocks": int(len(X)), "n_letf_stocks": int(X.letf.sum()),
           "pre": PRE, "post": POST2}
    for yv in ["d_slope_on", "d_ac1"]:
        for lab, cols in [("I_only", ["I_post"]), ("+vol_volume_trends", ["I_post", "d_lvol", "d_ldvsh", "lvol_pre"]),
                          ("+trends+pre_level", ["I_post", "d_lvol", "d_ldvsh", "lvol_pre"] + (["slope_pre"] if yv == "d_slope_on" else []))]:
            mm = sm.OLS(X[yv], sm.add_constant(X[cols])).fit(cov_type="HC1")
            out[f"{yv}|{lab}"] = {c: [round(float(mm.params[c]), 4), round(float(mm.tvalues[c]), 2)] for c in cols}
            A.count("matched_cross_section")
    # how unusual are the high-intensity names' slope changes among never-LETF names with similar vol trends?
    ctrl = X[X.letf == 0]
    mm = sm.OLS(ctrl.d_slope_on, sm.add_constant(ctrl[["d_lvol", "d_ldvsh", "lvol_pre", "slope_pre"]])).fit()
    res_sd = float(np.sqrt(mm.scale))
    pred = mm.predict(sm.add_constant(X[X.letf == 1][["d_lvol", "d_ldvsh", "lvol_pre", "slope_pre"]], has_constant="add"))
    z = ((X[X.letf == 1].d_slope_on - pred) / res_sd)
    out["letf_names_residual_z_vs_controls_model"] = {t: [round(float(zz), 2), round(float(i), 3)] for t, zz, i in
                                                      zip(X[X.letf == 1].tk, z, X[X.letf == 1].I_post)}
    out["control_d_slope_on_mean_sd"] = [round(float(ctrl.d_slope_on.mean()), 4), round(float(ctrl.d_slope_on.std()), 4)]
    hi = X[(X.letf == 1) & (X.I_post > 0.04)]
    out["high_intensity_names_d_slope_on"] = dict(zip(hi.tk, hi.d_slope_on.round(4)))
    top_vol = ctrl[ctrl.d_lvol > ctrl.d_lvol.quantile(0.9)]
    out["never_letf_top_decile_vol_increase_d_slope_on_mean"] = [round(float(top_vol.d_slope_on.mean()), 4), int(len(top_vol))]
    return out


# ============================================================================ (d) mechanics of the four observables
def _q_stats(o, i, k_lags=True):
    """o, i: arrays of overnight and intraday log returns for one quarter (c = o + i)."""
    c = o + i
    oo = np.r_[np.nan, i[:-1] + o[1:]]           # open-to-open: i_{t-1} + o_t
    vc = np.var(c, ddof=1)
    voo = np.nanvar(oo, ddof=1)
    def cv(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return np.cov(a[m], b[m])[0, 1]
    ac1 = cv(c[1:], c[:-1]) / vc
    slope = cv(o[1:], c[:-1]) / vc
    l5 = pd.Series(c).rolling(5).sum().values
    vr5 = np.nanvar(l5, ddof=1) / (5 * vc)
    return {"slope_on": slope, "ac1": ac1, "lvr_cc_oo": np.log(vc / voo), "vr5": vr5,
            "K_o1_i": cv(o[1:], i[:-1]) / vc, "K_o1_o": cv(o[1:], o[:-1]) / vc,
            "K_i1_o": cv(i[1:], o[:-1]) / vc, "K_i1_i": cv(i[1:], i[:-1]) / vc, "K_o_i_same": cv(o, i) / vc}


def _simulate(model, n_q=3000, T=63, seed=0, k=0.10, son2=0.3):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_q):
        sig = np.ones(T + 6)
        if model.startswith("garch"):
            h = np.empty(T + 6)
            h[0] = 1.0
            z = rng.standard_t(5, T + 6) / np.sqrt(5 / 3)
            for t in range(1, T + 6):
                h[t] = 0.05 + 0.10 * (z[t - 1] ** 2) * h[t - 1] + 0.85 * h[t - 1]
            sig = np.sqrt(h) * (np.linspace(1, 2, T + 6) if model == "garch_trend" else 1.0)
        s_on, s_id = np.sqrt(son2), np.sqrt(1 - son2)
        if model == "vol_regime_overnight_share":
            s_on, s_id = np.sqrt(0.5), np.sqrt(0.5)
        if model == "vol_regime_double":
            sig = sig * 2.0
        e_on = rng.standard_normal(T + 6) * s_on * sig
        e_id = rng.standard_normal(T + 6) * s_id * sig
        e = e_on + e_id
        o, i = e_on.copy(), e_id.copy()
        if model == "close_push_MA1":                 # eta_t = k * (day's efficient return), reverts at next open
            eta = k * e
            i = e_id + eta
            o = e_on - np.r_[0.0, eta[:-1]]
        elif model == "close_push_intraday_only":      # eta_t = k * intraday move
            eta = k * e_id
            i = e_id + eta
            o = e_on - np.r_[0.0, eta[:-1]]
        elif model == "iid_close_noise":               # closing-auction / bounce noise of variance k*sigma^2 ... (a^2 = k)
            eta = rng.standard_normal(T + 6) * np.sqrt(k) * sig
            i = e_id + eta
            o = e_on - np.r_[0.0, eta[:-1]]
        elif model == "open_noise":                    # bad / stale opens
            u = rng.standard_normal(T + 6) * np.sqrt(k) * sig
            o = e_on + u
            i = e_id - u
        elif model == "open_displacement":             # open displaced against the previous day's move, undone next day
            c_prev = np.r_[0.0, e[:-1]]
            o = e_on - k * c_prev
            i = e_id + k * c_prev
        res.append(_q_stats(o[6:], i[6:]))
    return pd.DataFrame(res)


def part_mech():
    out = {}
    # ---- analytic identities (exact for stationary moments)
    out["identities"] = {
        "Var(cc)-Var(oo)": "2[cov(o_t,i_t) - cov(i_{t-1},o_t)]  (cc_t = o_t + i_t, oo_t = i_{t-1} + o_t)",
        "cov(cc_{t+1},cc_t)": "cov(o_{t+1},o_t) + cov(o_{t+1},i_t) + cov(i_{t+1},o_t) + cov(i_{t+1},i_t)",
        "cov(o_{t+1},cc_t)": "cov(o_{t+1},o_t) + cov(o_{t+1},i_t)",
        "VR(5)-1": "1.6 rho1 + 1.2 rho2 + 0.8 rho3 + 0.4 rho4",
        "consequence": "a change d in K = cov(o_{t+1}, i_t)/Var(cc) alone moves slope by d, AC1 by d, lvr by -2d (x Var(cc)/Var(oo)) "
                       "and VR5 by 1.6d: N11's 1 : 1 : 2 : 1.6 'kappa' ratios hold for ANY mechanism that changes K"}
    # ---- empirical decomposition on the stock-quarter panel (corrected I_gam)
    Dc = A.corrected_D()
    rows = []
    for s in n11.ALL:
        df = Dc["stocks"][s]
        d = pd.DataFrame({"o": np.log1p(df.r_on), "i": np.log1p(df.r_id), "Ig": df.I_gam_raw, "Id": df.I_dv_raw}).loc["2016-04-01":n11.END]
        for q, g in d.groupby(d.index.to_period("Q")):
            g = g.dropna(subset=["o", "i"])
            if len(g) < 40:
                continue
            st = _q_stats(g.o.values, g.i.values)
            st.update({"stock": s, "q": str(q), "I_gam": g.Ig.mean(), "I_dv": g.Id.mean()})
            rows.append(st)
    Q = pd.DataFrame(rows)
    dec = {}
    for lab, sub in [("full", Q), ("2024Q1_on", Q[Q.q >= "2024Q1"]), ("pre_2024", Q[Q.q < "2024Q1"])]:
        dd = {}
        for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5", "K_o1_i", "K_o1_o", "K_i1_o", "K_i1_i", "K_o_i_same"]:
            t = n11.twfe(sub, y, ["I_gam"])["I_gam"]
            dd[y] = rr(t, ("coef", "t_stock", "t_quarter"))
            A.count("mech_decomp")
        # implied: slope ~ K_o1_i + K_o1_o ; ac1 ~ sum K ; lvr ~ 2(K_o_i_same - K_o1_i)
        dd["implied_from_components"] = {
            "slope_on": round(dd["K_o1_i"]["coef"] + dd["K_o1_o"]["coef"], 4),
            "ac1": round(sum(dd[k]["coef"] for k in ["K_o1_i", "K_o1_o", "K_i1_o", "K_i1_i"]), 4),
            "lvr_cc_oo_approx": round(2 * (dd["K_o_i_same"]["coef"] - dd["K_o1_i"]["coef"]), 4)}
        dec[lab] = dd
        log("decomp", lab, {k: v["coef"] for k, v in dd.items() if isinstance(v, dict) and "coef" in v})
    out["empirical_decomposition_on_I_gam_corrected"] = dec
    # empirical correlation of the four statistics across stock-quarters (after two-way demeaning)
    Z = Q[["slope_on", "ac1", "lvr_cc_oo", "vr5"]].copy()
    for _ in range(50):
        Z = Z - Z.groupby(Q.stock.values).transform("mean")
        Z = Z - Z.groupby(Q.q.values).transform("mean")
    out["empirical_corr_of_four_stats_two_way_demeaned"] = Z.corr().round(3).to_dict()
    # ---- simulations
    sims = {}
    base = _simulate("none", seed=1)
    bstat = base.mean()
    for model in ["close_push_MA1", "close_push_intraday_only", "iid_close_noise", "open_displacement", "open_noise",
                  "vol_regime_double", "vol_regime_overnight_share", "garch", "garch_trend"]:
        sm_ = _simulate(model, seed=2)
        dm = sm_.mean() - bstat
        se = np.sqrt(sm_.var() / len(sm_) + base.var() / len(base))
        imp = {"slope_on": -dm["slope_on"], "ac1": -dm["ac1"], "lvr_cc_oo": dm["lvr_cc_oo"] / 2, "vr5": -dm["vr5"] / 1.6}
        sims[model] = {"delta": {k: round(float(dm[k]), 4) for k in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]},
                       "delta_se": {k: round(float(se[k]), 4) for k in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]},
                       "implied_kappa_g": {k: round(float(v), 4) for k, v in imp.items()},
                       "N11_joint_pattern(slope<0,ac1<0,lvr>0,vr5<1)": bool(dm["slope_on"] < -2 * se["slope_on"] and dm["ac1"] < -2 * se["ac1"]
                                                                           and dm["lvr_cc_oo"] > 2 * se["lvr_cc_oo"] and dm["vr5"] < -2 * se["vr5"])}
        A.count("mech_sim")
        log("sim", model, sims[model]["delta"], sims[model]["N11_joint_pattern(slope<0,ac1<0,lvr>0,vr5<1)"])
    sims["_setup"] = "3000 quarters x 63 days per model; unit daily variance, overnight share 0.3; k = 0.10 (push / displacement " \
                     "coefficient, or noise variance as a share of daily variance); 'none' baseline"
    out["simulations"] = sims
    out["simulated_corr_of_four_stats_close_push"] = _simulate("close_push_MA1", seed=3)[["slope_on", "ac1", "lvr_cc_oo", "vr5"]].corr().round(3).to_dict()
    A.save_part("mech", out)
    return out


# ============================================================================ (e) bad opens
def part_opens():
    O = core.load("y3_daily_open")
    H = core.load("y3_daily_high")
    L = core.load("y3_daily_low")
    C = core.load("y3_daily_close")
    Dc = A.corrected_D()
    idx = Dc["stocks"][n11.ALL[0]].index
    flags = {}
    summ = {}
    for s in n11.ALL:
        o, h, l, c = (X[s].reindex(idx) for X in (O, H, L, C))
        cp = c.shift(1)
        rcc = Dc["stocks"][s].r_cc
        big = rcc.abs() > 0.01
        f1 = (o == c) & big                                   # open == same-day close on a >1% day
        f2 = (o == cp) & big                                  # open == previous close (stale) on a >1% day
        f3 = (o > h * 1.0005) | (o < l * 0.9995)              # open outside the day's range
        f4 = (h == l) & c.notna()
        fl = (f1 | f2 | f3 | f4).fillna(False)
        flags[s] = fl
        per = lambda m: {"2016-2023": int(m.loc["2016-03-01":"2023-12-31"].sum()), "2024-2026": int(m.loc["2024-01-01":].sum())}  # noqa: E731
        summ[s] = {"open_eq_close_big": per(f1.fillna(False)), "open_eq_prevclose_big": per(f2.fillna(False)),
                   "open_outside_range": per(f3.fillna(False)), "high_eq_low": per(f4.fillna(False))}
    tot = {k: {p: sum(summ[s][k][p] for s in n11.ALL) for p in ["2016-2023", "2024-2026"]} for k in summ[n11.ALL[0]]}
    out = {"flag_counts_total": tot, "flag_counts_high4": {s: summ[s] for s in n11.HIGH},
           "flag_counts_all": summ}
    # hourly cross-check: daily open vs first 09:30 hourly bar open (2024-02..)
    Hh = core.load("y3_hourly_open")
    raw = pd.read_pickle(n11.CACHE / "hourly_controls_raw.pkl")["Open"]
    raw.index = pd.DatetimeIndex(raw.index).tz_convert("America/New_York")
    hx = {}
    dev_flags = {}
    for s in n11.ALL:
        if s in Hh.columns:
            ser = Hh[s].dropna()
        elif s in raw.columns:
            ser = raw[s].dropna()
        else:
            continue
        ser = ser[ser.index.strftime("%H:%M") == "09:30"]
        ser.index = ser.index.tz_localize(None).normalize()
        ser = ser.groupby(level=0).first()
        do = O[s].reindex(ser.index)
        dev = (do / ser - 1).abs()
        hx[s] = {"n": int(dev.notna().sum()), "median_abs_dev_bp": round(float(dev.median() * 1e4), 2),
                 "n_dev_gt_50bp": int((dev > 0.005).sum()), "n_dev_gt_200bp": int((dev > 0.02).sum())}
        dev_flags[s] = (dev > 0.005)
    out["daily_open_vs_hourly_0930_open"] = hx
    # rerun primary excluding flagged stock-days (flag at t or t+1) and hourly-open deviations
    Pc = A.panel(Dc)
    fl_long = pd.concat([pd.DataFrame({"date": idx, "stock": s, "fl": flags[s].values}) for s in n11.ALL])
    dv_long = pd.concat([pd.DataFrame({"date": v.index, "stock": s, "dev": v.values}) for s, v in dev_flags.items()])
    P = Pc.merge(fl_long, on=["date", "stock"], how="left")
    # flag on next day (y uses open of t+1)
    nxt = fl_long.copy()
    nxt["date"] = nxt.groupby("stock").date.shift(1)
    nxt = nxt.dropna().rename(columns={"fl": "fl_next"})
    P = P.merge(nxt, on=["date", "stock"], how="left")
    P = P.merge(dv_long, on=["date", "stock"], how="left")
    nd = dv_long.copy()
    nd["date"] = nd.groupby("stock").date.shift(1)
    nd = nd.dropna().rename(columns={"dev": "dev_next"})
    P = P.merge(nd, on=["date", "stock"], how="left")
    keep = ~(P.fl.fillna(False).astype(bool) | P.fl_next.fillna(False).astype(bool))
    keep2 = keep & ~(P.dev.fillna(False).astype(bool) | P.dev_next.fillna(False).astype(bool))
    res = {}
    for lab, Q in [("all", P), ("ex_flagged", P[keep]), ("ex_flagged_and_hourly_dev", P[keep2])]:
        for I in ["I_dv", "I_gam"]:
            res[f"{lab}|{I}"] = {**rr(n11.run_reg(Q, "y_on", "x", A.spec(I))["IX"]), "n": int(len(Q))}
            A.count("opens")
    out["primary_excluding_flags"] = res
    # overnight return rebuilt from the hourly 09:30 bar open (2024-02..2026-12), stocks with hourly data
    rows = []
    for s, _ in dev_flags.items():
        if s in Hh.columns:
            ser = Hh[s].dropna()
        else:
            ser = raw[s].dropna()
        ser = ser[ser.index.strftime("%H:%M") == "09:30"]
        ser.index = ser.index.tz_localize(None).normalize()
        ser = ser.groupby(level=0).first()
        df = Dc["stocks"][s]
        adjf = df.adjf
        prevA = (df.close * adjf).shift(1)
        r_on_h = (ser.reindex(idx) * adjf / prevA - 1)
        rows.append(pd.DataFrame({"date": idx, "stock": s, "r_on_h": r_on_h.values, "sig": df.sig.values}))
    Hr = pd.concat(rows)
    Hr["y_on_h"] = Hr.groupby("stock").r_on_h.shift(-1) / Hr.sig
    Hr["y_on_h"] = Hr.y_on_h.clip(-5, 5)
    P2 = Pc.merge(Hr[["date", "stock", "y_on_h"]], on=["date", "stock"], how="inner")
    P2 = P2[P2.date >= "2024-02-05"].dropna(subset=["y_on_h"])
    for I in ["I_dv", "I_gam"]:
        res[f"2024-02on_hourly_stocks|y_on_daily_open|{I}"] = rr(n11.run_reg(P2, "y_on", "x", A.spec(I))["IX"])
        res[f"2024-02on_hourly_stocks|y_on_from_0930_bar_open|{I}"] = rr(n11.run_reg(P2, "y_on_h", "x", A.spec(I))["IX"])
        A.count("opens", 2)
    res["n_hourly_stocks"] = int(P2.stock.nunique())
    out["primary_excluding_flags"] = res
    log("opens", res)
    A.save_part("opens", out)
    return out


# ============================================================================ tradability re-check
def part_trade():
    Dc = A.corrected_D()
    Hs = pd.read_pickle(n11.CACHE / "hourly_snap.pkl")
    Hs = Hs[Hs.date <= n11.END].copy()
    # attach corrected I_gam
    ig = pd.concat([pd.DataFrame({"date": Dc["stocks"][s].index, "stock": s, "I_gam_c": Dc["stocks"][s].I_gam.values}) for s in n11.ALL])
    Hs = Hs.merge(ig, on=["date", "stock"], how="left")
    Hs["z_pre"] = (Hs.r_pre / Hs.sig).clip(-3, 3)
    wide = lambda col: Hs.pivot_table(index="date", columns="stock", values=col)  # noqa: E731
    zpre, Iw, Igw = wide("z_pre"), wide("I_dv"), wide("I_gam_c")
    Ron, Rentry = wide("r_on1"), wide("r_entry")

    def unit(raw, neutral=False):
        if neutral:
            raw = raw.sub(raw.mean(axis=1), axis=0)
        return raw.div(raw.abs().sum(axis=1).replace(0, np.nan), axis=0)

    out = {}
    for lab, sgn, R, nxt in [("fade_MOC_to_open", -1, Ron, True), ("frontrun_1530_to_close", +1, Rentry, False)]:
        for vn, W in {"I_dv_weighted(N11)": unit(sgn * Iw * zpre), "I_gam_corrected_weighted": unit(sgn * Igw * zpre),
                      "I_gam_corrected_dollar_neutral": unit(sgn * Igw * zpre, neutral=True),
                      "high_intensity_only(I_dv>0.05)": unit(sgn * (Iw.where(Iw > 0.05)) * zpre)}.items():
            r = n11.eval_strategy(W, R, f"{lab} {vn}", realize_next=nxt)
            out[f"{lab}|{vn}"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                  if k in ("n", "sharpe_gross", "t_gross", "sharpe_net", "breakeven_bps", "mean_ann_gross", "max_dd_gross")}
            A.count("trade")
    # daily-data version over the long sample (peeks at the official close: upper bound), I_gam corrected weights
    Zcc = pd.DataFrame({s: (Dc["stocks"][s].r_cc / Dc["stocks"][s].sig).clip(-3, 3) for s in n11.ALL}).loc["2016-03-01":n11.END]
    Igd = pd.DataFrame({s: Dc["stocks"][s].I_gam for s in n11.ALL}).loc["2016-03-01":n11.END]
    Ron_d = pd.DataFrame({s: Dc["stocks"][s].r_on.shift(-1) for s in n11.ALL}).loc["2016-03-01":n11.END]
    for a_, b_ in [("2022-07-14", n11.END), ("2024-08-15", n11.END)]:
        W = unit(-(Igd * Zcc))
        r = n11.eval_strategy(W.loc[a_:b_], Ron_d.loc[a_:b_], "daily I_gam_c fade (peeks)", realize_next=True)
        out[f"daily_fade_I_gam_corrected_PEEKS_{a_[:7]}"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                                             if k in ("n", "sharpe_gross", "t_gross", "sharpe_net", "breakeven_bps")}
        A.count("trade")
    orig = json.load(open(A.RES / "N11_letf_launch_perturbation.json"))["trading"]
    out["N11_original_reported"] = {k: {kk: orig[k].get(kk) for kk in ("sharpe_gross", "sharpe_net", "breakeven_bps")}
                                    for k in ["fade_MOC_to_open_Iweighted", "frontrun_1530_to_close_Iweighted",
                                              "fade_MOC_to_open_Iweighted_dollar_neutral", "frontrun_1530_to_close_Iweighted_dollar_neutral"]}
    out["best_net_sharpe_in_this_part"] = max(v.get("sharpe_net", -9) or -9 for v in out.values() if isinstance(v, dict) and "sharpe_net" in v)
    log("trade", out)
    A.save_part("trade", out)
    return out


# ============================================================================ dose bins (is the response monotone in intensity?)
def part_bins():
    Dc = A.corrected_D()
    Pc = A.panel(Dc)
    out = {}
    for I, edges in [("I_dv", [0.0, 0.005, 0.02, 0.05, 0.10, 10.0]), ("I_gam", [0.0, 0.01, 0.04, 0.10, 0.25, 10.0])]:
        sp = {}
        labs = []
        for a, b in zip(edges[:-1], edges[1:]):
            lab = f"bin_{a}_{b}"
            labs.append(lab)
            sp[lab] = (lambda q, aa=a, bb=b, ii=I: ((q[ii] > aa) & (q[ii] <= bb)).astype(float) * q.x)
            sp[lab + "_L"] = (lambda q, aa=a, bb=b, ii=I: ((q[ii] > aa) & (q[ii] <= bb)).astype(float))
        r = n11.run_reg(Pc, "y_on", "x", sp)
        out[I] = {lab: {**rr(r[lab]), "n_obs": int(((Pc[I] > float(lab.split("_")[1])) & (Pc[I] <= float(lab.split("_")[2]))).sum()),
                        "stocks_with_>=60_obs": sorted(Pc[(Pc[I] > float(lab.split("_")[1])) & (Pc[I] <= float(lab.split("_")[2]))]
                                                         .groupby("stock").size().loc[lambda z: z >= 60].index.tolist())}
                  for lab in labs}
        A.count("bins")
        # same bins but excluding MSTR
        r2 = n11.run_reg(Pc[Pc.stock != "MSTR"], "y_on", "x", sp)
        out[I + "|ex_MSTR"] = {lab: rr(r2[lab]) for lab in labs}
        A.count("bins")
        log(I, {k: (v["coef"], v["t_date"], v["n_obs"]) for k, v in out[I].items()})
        log(I, "exMSTR", {k: (v["coef"], v["t_date"]) for k, v in out[I + "|ex_MSTR"].items()})
    A.save_part("bins", out)
    return out


# ============================================================================ final assembly
def part_final():
    parts = {k: A.load_part(k) for k in ["leverage", "primary", "confounds", "loo", "matchsel", "matched", "mech", "opens",
                                         "trade", "bins", "fetch", "hourly", "missed"]}
    nvar = {k: (v or {}).get("_n_variants", 0) for k, v in parts.items()}
    pr, cf, lo, mt, me, op, tr, bi = (parts[k] or {} for k in ["primary", "confounds", "loo", "matched", "mech", "opens", "trade", "bins"])
    dp = pr.get("daily_pooled", {})
    qt = pr.get("quarter_twfe", {})
    summary = {
        "leverage_fix": {
            "y3_funds_with_wrong_constant_leverage": [x["ticker"] for x in parts["leverage"]["y3_funds_where_N11_constant_leverage_was_wrong"]],
            "extra_funds_regime_changes_found": {x["ticker"]: [(r["start"], r["leverage"]) for r in x["regimes"]]
                                                 for x in parts["leverage"]["extra_funds_regime_or_level_changes_vs_N11"]},
            "changepoint_validation_on_30_y3_funds": {k: v for k, v in parts["leverage"]["validation_on_y3_funds"].items() if k != "detail"},
            "corr_smoothed_I_gam_orig_vs_corr": pr.get("corr_smoothed_I", {}).get("I_gam", {}).get("I_gam_orig")},
        "original_vs_corrected": {
            "daily_y_on|I_dv": dp.get("y_on|I_dv"), "daily_y_on|I_gam": dp.get("y_on|I_gam"),
            "daily_y_cc|I_gam": dp.get("y_cc|I_gam"),
            "quarter_I_gam": {y: qt.get(y, {}).get("I_gam") for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]},
            "kappa": {k: {kk: vv for kk, vv in pr.get("kappa_per_unit_I_gam", {}).get(k, {}).items()} for k in ["original", "corrected"]},
            "DiD_daily": dp.get("DiD_split"),
            "DiD_quarter_high": {y: qt.get(y, {}).get("DiD") for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]}},
        "within_era_quarter_I_gam_corr_2024Q1_on": {y: qt.get(y, {}).get("I_gam_corr_2024Q1_on_only") for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]},
        "pre_2024_quarter_I_gam_corr": {y: qt.get(y, {}).get("I_gam_corr_pre_2024_quarters_only") for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]},
    }
    out = {"experiment": "N11A_audit", "audits": "N11_letf_launch_perturbation",
           "n_variants_tried": int(sum(nvar.values())), "variants_by_part": nvar,
           "summary": summary, "parts": parts}
    with open(A.RES / "N11A_audit.json", "w") as f:
        json.dump(A.jsonable(out), f, indent=1)
    log("saved", A.RES / "N11A_audit.json", "n_variants", out["n_variants_tried"])
    return out


# ============================================================================ hourly closing push (reproduce; corrected I_gam)
def part_hourly():
    Dc = A.corrected_D()
    Hs = pd.read_pickle(n11.CACHE / "hourly_snap.pkl")
    Hs = Hs[Hs.date <= n11.END].copy()
    ig = pd.concat([pd.DataFrame({"date": Dc["stocks"][s].index, "stock": s, "I_gam_c": Dc["stocks"][s].I_gam.values}) for s in n11.ALL])
    Hs = Hs.merge(ig, on=["date", "stock"], how="left")
    orig = json.load(open(A.RES / "N11_letf_launch_perturbation.json"))["hourly"]
    out = {}
    for yname, xname in [("r_last", "r_pre"), ("r_auc", "r_pre"), ("r_on1", "r_pre"), ("r_id1", "r_pre")]:
        r = n11.hourly_reg(Hs, yname, xname, "I_dv")
        rg = n11.hourly_reg(Hs, yname, xname, "I_gam_c")
        o = orig.get(f"{yname}~{xname}|I_dv", {})
        out[f"{yname}~{xname}"] = {"original_I_dv": {"coef": o.get("coef_IX"), "t_date": o.get("t_date")},
                                   "reproduced_I_dv": {"coef": round(r["coef_IX"], 4), "t_date": round(r["t_date"], 2)},
                                   "corrected_I_gam": {"coef": round(rg["coef_IX"], 4), "t_date": round(rg["t_date"], 2)}}
        A.count("hourly", 2)
    log("hourly", out)
    A.save_part("hourly", out)
    return out


# ============================================================================ single-stock LETFs on the 38 names missing from N11's map
def part_missed():
    p = CACHE / "letf_search_38.json"
    if p.exists():
        found = json.load(open(p))["not_in_N11_map"]
    else:
        uni = pd.read_csv(CLEAN / "universe_sp1500.csv")
        names = dict(zip(uni.yticker, uni.name))
        known = set(A.corrected_D()["map"].index)
        cache, found = {}, {}
        for s in n11.ALL:
            hits = _letf_hits(s, names.get(s, s), cache)
            new = [h for h in hits if h.split("|")[0] not in known and "." not in h.split("|")[0]]
            if new:
                found[s] = new
        json.dump({"hits": cache, "not_in_N11_map": found}, open(p, "w"), indent=1)
    tick = {h.split("|")[0]: s for s, v in found.items() for h in v if "." not in h.split("|")[0]}
    rp = CACHE / "missed_raw" / "missed_letf_raw.pkl"
    if rp.exists():
        raw = pd.read_pickle(rp)
    else:
        import yfinance as yf
        rp.parent.mkdir(exist_ok=True)
        raw = yf.download(list(tick), start="2022-01-01", end="2026-12-30", auto_adjust=False, progress=False, threads=False)
        raw.to_pickle(rp)
    Dc = A.corrected_D()
    out = {}
    for t, s in tick.items():
        c = raw["Close"][t].dropna()
        if not len(c):
            continue
        dv = c * raw["Volume"][t].reindex(c.index)
        ratio = (dv / Dc["stocks"][s].dv.reindex(dv.index)).dropna()
        out[t] = {"stock": s, "first": str(c.index.min().date()), "mean_dv_musd": round(float(dv.mean() / 1e6), 2),
                  "added_I_dv_mean": round(float(ratio.mean()), 5),
                  "existing_I_dv_mean_same_period": round(float(Dc["stocks"][s].I_dv_raw.reindex(ratio.index).mean()), 5)}
    A.count("missed_funds")
    A.save_part("missed", {"n_missed_funds": len(out), "funds": out,
                           "max_added_I_dv": max(v["added_I_dv_mean"] for v in out.values())})
