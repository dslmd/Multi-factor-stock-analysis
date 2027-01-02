"""Quick pilot checks used to calibrate the synthesis ranking (NOT part of the project pipeline).

P1  KMP principal portfolios (PP/PEP/PAP) on FF25 and FF49, extended to 2026 (post-publication test)
P2  Daniel-Moskowitz bear x variance vertex on UMD, in-sample (<=2013-03) vs post-sample
P3  Nagel-style VIX x reversal vertex for FF49 weekly reversal (1-day gap) and the STR factor
P4  Cubic (Hermite He3) relative-trend vertex for FF49 monthly, by epoch (running couplings)
P5  Alignment of the empirical antisymmetric lag-1 matrix of FF49 with the BEA IO antisymmetric matrix
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
import numpy as np
import pandas as pd
import scipy.linalg as sla
import statsmodels.api as sm
import core

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)


def nw_t(x, lags=None):
    x = pd.Series(x).dropna()
    if len(x) < 10:
        return np.nan
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags or int(4 * (len(x) / 100) ** (2 / 9))})
    return float(m.tvalues[0])


def ols_hac(y, X, lags=3):
    X = sm.add_constant(X)
    m = sm.OLS(y, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


# ------------------------------------------------------------------ P1 KMP
def schur_pairs(Pa, tol=1e-12):
    T, Z = sla.schur(Pa, output="real")
    pairs, i, N = [], 0, Pa.shape[0]
    while i < N:
        if i < N - 1 and abs(T[i + 1, i]) > tol:
            b = 0.5 * (T[i, i + 1] - T[i + 1, i])
            pairs.append((abs(b), np.sign(b), Z[:, i].copy(), Z[:, i + 1].copy()))
            i += 2
        else:
            i += 1
    pairs.sort(key=lambda p: -p[0])
    return pairs


def kmp(Rd, start, L=20, gap=1, win=120, ktop=3, label=""):
    Rd = Rd.loc[start:].dropna(axis=0, how="any")
    F = core.factors("d").reindex(Rd.index)
    logR = np.log1p(Rd.values)
    logF = np.log1p(F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]].values)
    P = L + gap
    nper = len(Rd) // P
    R = np.array([np.expm1(logR[p * P:p * P + L].sum(0)) for p in range(nper)])
    FF = np.array([np.expm1(logF[p * P:p * P + L].sum(0)) for p in range(nper)])
    dates = pd.DatetimeIndex([Rd.index[p * P + L - 1] for p in range(nper)])
    N = R.shape[1]
    rk = pd.DataFrame(R).rank(axis=1).values / N
    S = rk - rk.mean(1, keepdims=True)
    Rt = R - R.mean(1, keepdims=True)
    rows = []
    for t in range(win, nper - 1):
        Pi = Rt[t - win + 1:t + 1].T @ S[t - win:t] / win  # Pi[i,j] = E[R_i,tau+1 S_j,tau]
        s, r = S[t], Rt[t + 1]
        fac = s @ r
        U, sv, Vt = np.linalg.svd(Pi)
        pp = np.mean([(Vt[k] @ s) * (U[:, k] @ r) for k in range(ktop)])
        Ps = 0.5 * (Pi + Pi.T)
        ev, EV = np.linalg.eigh(Ps)
        order = np.argsort(-ev)
        pep = np.mean([(EV[:, k] @ s) * (EV[:, k] @ r) for k in order[:ktop]])
        pairs = schur_pairs(0.5 * (Pi - Pi.T))
        paps = []
        for (lam, sg, x, y) in pairs[:ktop]:
            # L = sg (x y' - y x'); return = s' L' r = sg((y's)(x'r) - (x's)(y'r))
            paps.append(sg * ((y @ s) * (x @ r) - (x @ s) * (y @ r)))
        pap = np.mean(paps)
        pap1 = paps[0]
        nuc_a = 2 * sum(p[0] for p in pairs)  # nuclear norm of Pi_a
        rows.append(dict(date=dates[t + 1], fac=fac, pp=pp, pep=pep, pap=pap, pap1=pap1, nuc_a=nuc_a,
                         **{f"f_{c}": FF[t + 1, j] for j, c in enumerate(["MKT", "SMB", "HML", "RMW", "CMA", "UMD"])}))
    D = pd.DataFrame(rows).set_index("date")
    ppy = 252 / P
    per = [("1973", "1989"), ("1990", "2004"), ("2005", "2019"), ("2020", "2026"), ("1973", "2019"), ("1973", "2026")]
    print(f"\n[P1] KMP {label}: N={N}, periods={len(D)} ({D.index[0].date()}..{D.index[-1].date()})")
    for col in ["fac", "pp", "pep", "pap", "pap1"]:
        out = []
        for a, b in per:
            x = D.loc[a:b, col]
            sr = x.mean() / x.std() * np.sqrt(ppy)
            Xf = D.loc[a:b, ["f_MKT", "f_SMB", "f_HML", "f_RMW", "f_CMA", "f_UMD"]].copy()
            Xf["fac"] = D.loc[a:b, "fac"]
            if col == "fac":
                Xf = Xf.drop(columns="fac")
            m = ols_hac(x, Xf, lags=3)
            out.append(f"{a}-{b}: SR {sr:5.2f} t {nw_t(x, 3):5.2f} a_t {m.tvalues['const']:5.2f}")
        print(f"   {col:5s} | " + " | ".join(out))
    return D


# ------------------------------------------------------------------ P2 Daniel-Moskowitz
def p2():
    fm = core.factors("m")
    fd = core.factors("d")
    mk = fm["MKT"] + fm["RF"]
    cum24 = (1 + mk).rolling(24).apply(np.prod, raw=True) - 1
    IB = (cum24.shift(1) < 0).astype(float)
    var126 = fd["MKT"].rolling(126).var() * 252
    v = var126.resample("ME").last().shift(1)  # ex-ante: variance over 126 days before month t
    v.index = v.index.to_period("M")
    df = pd.DataFrame({"UMD": fm["UMD"], "IB": IB})
    df.index = df.index.to_period("M")
    df["V"] = v
    df["IBV"] = df["IB"] * df["V"]
    df = df.dropna()
    print("\n[P2] Daniel-Moskowitz: UMD_t on IB (24m mkt<0), V (126d var, ann.), IB*V   [HAC t]")
    for a, b in [("1927-01", "2013-03"), ("2013-04", "2026-10"), ("2000-01", "2026-10"), ("1927-01", "2026-10")]:
        x = df.loc[a:b]
        m3 = ols_hac(x["UMD"], x[["IBV"]], lags=3)
        m4 = ols_hac(x["UMD"], x[["IB", "V", "IBV"]], lags=3)
        sr = x["UMD"].mean() / x["UMD"].std() * np.sqrt(12)
        print(f"   {a}..{b}: n={len(x)} IB-months={int(x['IB'].sum())} UMD SR {sr:5.2f} | IBV-only b={m3.params['IBV']:7.3f} t={m3.tvalues['IBV']:5.2f}"
              f" | joint: IB t={m4.tvalues['IB']:5.2f} V t={m4.tvalues['V']:5.2f} IBV t={m4.tvalues['IBV']:5.2f}")
    # V alone in recent sample (more power): vol-managed regression
    for a, b in [("1927-01", "2013-03"), ("2013-04", "2026-10")]:
        x = df.loc[a:b]
        m = ols_hac(x["UMD"], x[["V"]], lags=3)
        print(f"   {a}..{b}: V-only b={m.params['V']:7.3f} t={m.tvalues['V']:5.2f}")


# ------------------------------------------------------------------ P3 VIX x reversal
def p3():
    R = core.industries(49, "vw", "d").loc["1989-06":]
    R = R.dropna(axis=1, how="any")
    lr = np.log1p(R)
    v = core.vix().reindex(R.index).ffill()
    idx = R.index
    rows = []
    for t in range(5, len(idx) - 7, 5):
        s = -lr.iloc[t - 4:t + 1].sum()
        w = s.rank()
        w = w - w.mean()
        w = w / (w.abs().sum() / 2)
        tgt = np.expm1(lr.iloc[t + 2:t + 7].sum())
        rows.append((idx[t + 6], float(w @ tgt), v.iloc[t]))
    D = pd.DataFrame(rows, columns=["date", "y", "vix"]).set_index("date").dropna()
    print("\n[P3] FF49 weekly reversal (1-day gap): payoff on lagged VIX")
    for a, b in [("1990", "2012"), ("2013", "2026"), ("1990", "2026")]:
        x = D.loc[a:b]
        m = ols_hac(x["y"], (x[["vix"]] - x["vix"].mean()) / x["vix"].std(), lags=4)
        hi = x[x["vix"] >= x["vix"].quantile(0.8)]["y"]
        lo = x[x["vix"] < x["vix"].quantile(0.8)]["y"]
        sr = x["y"].mean() / x["y"].std() * np.sqrt(52)
        print(f"   {a}-{b}: n={len(x)} SR {sr:5.2f} mean {x['y'].mean()*1e4:5.1f}bp/wk | slope per 1sd VIX {m.params.iloc[1]*1e4:5.1f}bp t={m.tvalues.iloc[1]:5.2f}"
              f" | top-quintile VIX mean {hi.mean()*1e4:5.1f}bp vs rest {lo.mean()*1e4:5.1f}bp")
    fm = core.factors("m")
    vm = core.vix().resample("ME").last()
    df = pd.DataFrame({"STR": fm["STR"], "vix": vm.shift(1)}).dropna()
    print("    STR factor (monthly, stock-level) on prior month-end VIX:")
    for a, b in [("1990", "2012"), ("2013", "2026")]:
        x = df.loc[a:b]
        m = ols_hac(x["STR"], (x[["vix"]] - x["vix"].mean()) / x["vix"].std(), lags=3)
        print(f"   {a}-{b}: n={len(x)} STR SR {x['STR'].mean()/x['STR'].std()*np.sqrt(12):5.2f} | slope per 1sd VIX {m.params.iloc[1]*100:5.2f}%/mo t={m.tvalues.iloc[1]:5.2f}")


# ------------------------------------------------------------------ P4 cubic relative-trend vertex
def fm_slopes(Y, Xs):
    """Cross-sectional OLS each date; returns DataFrame of slopes."""
    out = []
    for d in Y.index:
        y = Y.loc[d]
        X = pd.concat([x.loc[d].rename(k) for k, x in Xs.items()], axis=1)
        ok = y.notna() & X.notna().all(1)
        if ok.sum() < 15:
            continue
        b = np.linalg.lstsq(np.c_[np.ones(ok.sum()), X[ok].values], y[ok].values, rcond=None)[0]
        out.append(pd.Series(b[1:], index=list(Xs.keys()), name=d))
    return pd.DataFrame(out)


def p4():
    R = core.industries(49, "vw", "m")
    res = {}
    for name, lo, hi in [("phi12", 0, 12), ("phiL", 12, 48)]:
        m = R.shift(lo).rolling(hi - lo, min_periods=hi - lo).mean()
        s = R.shift(lo).rolling(hi - lo, min_periods=hi - lo).std()
        phi = m / (s / np.sqrt(hi - lo))
        z = phi.sub(phi.mean(1), axis=0).div(phi.std(1), axis=0)
        he3 = z ** 3 - 3 * z
        # Wick: residualize He3 on [1, z] each date
        he3r = he3.copy()
        for d in z.index:
            ok = z.loc[d].notna() & he3.loc[d].notna()
            if ok.sum() < 15:
                he3r.loc[d] = np.nan
                continue
            X = np.c_[np.ones(ok.sum()), z.loc[d][ok].values]
            b = np.linalg.lstsq(X, he3.loc[d][ok].values, rcond=None)[0]
            e = he3.loc[d][ok].values - X @ b
            he3r.loc[d, ok[ok].index] = e / e.std()
        Y = R.shift(-1)
        Y = Y.sub(Y.mean(1), axis=0)
        sl = fm_slopes(Y, {"z": z, "he3": he3r})
        sl.index = pd.DatetimeIndex(sl.index) + pd.offsets.MonthEnd(1)  # label by realisation month
        res[name] = sl
        print(f"\n[P4] FF49 monthly relative-trend vertex {name} (window months t-{hi-1}..t-{lo}); slopes in %/mo per 1sd [NW t]")
        for a, b in [("1927", "1962"), ("1963", "1989"), ("1990", "2004"), ("2005", "2014"), ("2015", "2026"), ("1990", "2026")]:
            x = sl.loc[a:b]
            print(f"   {a}-{b}: n={len(x)} b_lin={x['z'].mean()*100:6.3f} (t {nw_t(x['z']):5.2f}) | c_He3={x['he3'].mean()*100:6.3f} (t {nw_t(x['he3']):5.2f})")
    return res


# ------------------------------------------------------------------ P5 IO alignment of antisymmetric part
def p5():
    z = np.load(Path(__file__).resolve().parents[2] / "data" / "clean" / "io_ff49_flows.npz", allow_pickle=True)
    inds = list(z["industries"])
    Fm = np.mean([z[k] for k in z.keys() if k.startswith("y")], axis=0)
    Fm = Fm.copy()
    np.fill_diagonal(Fm, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cust = np.nan_to_num(Fm / Fm.sum(1, keepdims=True))        # cust[a,b] = share of a's sales to b
        supp = np.nan_to_num(Fm.T / Fm.T.sum(1, keepdims=True))    # supp[b,a] = share of b's purchases from a
    A_c = 0.5 * (cust - cust.T)
    A_s = 0.5 * (supp - supp.T)
    size = (core.load("ind49_size_m") * core.load("ind49_nfirms_m"))[inds]
    iu = np.triu_indices(49, 1)

    def resid(v, c):
        X = np.c_[np.ones(len(c)), c]
        return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]

    for freq in ["w", "m"]:
        R = core.industries(49, "vw", freq)[inds]
        print(f"\n[P5] alignment of empirical antisymmetric lag-1 corr (cs-demeaned FF49, freq={freq}) with IO antisymmetric parts")
        print("      cos(A_emp,A_cust) [perm z]  cos(A_emp,A_supp) [perm z] | partial corr given size-lead A_size")
        for a, b in [("1970", "1989"), ("1990", "2004"), ("2005", "2014"), ("2015", "2026")]:
            X = R.loc[a:b].dropna(axis=0, how="any")
            X = X.sub(X.mean(1), axis=0)
            Zs = (X - X.mean()) / X.std()
            K = Zs.values[1:].T @ Zs.values[:-1] / (len(Zs) - 1)  # K[i,j] = corr(r_i,t+1, r_j,t)
            Ae = 0.5 * (K - K.T)
            capv = np.log(size.loc[a:b].mean().values)
            As = 0.5 * (capv[None, :] - capv[:, None])  # j big leads i small -> positive K[i,j]
            out = []
            for Aio in [A_c, A_s]:
                e, io, sz = Ae[iu], Aio[iu], As[iu]
                cosv = e @ io / np.linalg.norm(e) / np.linalg.norm(io)
                pc = np.corrcoef(resid(e, sz), resid(io, sz))[0, 1]
                perm_cos, perm_pc = [], []
                for _ in range(1000):
                    p = rng.permutation(49)
                    iop = Aio[np.ix_(p, p)][iu]
                    perm_cos.append(e @ iop / np.linalg.norm(e) / np.linalg.norm(iop))
                    perm_pc.append(np.corrcoef(resid(e, sz), resid(iop, sz))[0, 1])
                zc = (cosv - np.mean(perm_cos)) / np.std(perm_cos)
                zp = (pc - np.mean(perm_pc)) / np.std(perm_pc)
                out.append((cosv, zc, pc, zp))
            sizecos = np.corrcoef(Ae[iu], As[iu])[0, 1]
            print(f"   {a}-{b}: cust {out[0][0]:6.3f} [z {out[0][1]:5.2f}]  supp {out[1][0]:6.3f} [z {out[1][1]:5.2f}] |"
                  f" pc_cust {out[0][2]:6.3f} [z {out[0][3]:5.2f}] pc_supp {out[1][2]:6.3f} [z {out[1][3]:5.2f}] | corr(A_emp,A_size) {sizecos:5.2f}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["p1", "p2", "p3", "p4", "p5"]
    if "p1" in which:
        kmp(core.load("sbm25_vw_d"), "1963-07-01", label="FF25 size-BM VW, 20d mom signal")
        kmp(core.load("ind49_vw_d"), "1969-07-01", label="FF49 VW industries, 20d mom signal")
    if "p2" in which:
        p2()
    if "p3" in which:
        p3()
    if "p4" in which:
        p4()
    if "p5" in which:
        p5()
