"""Pilot: running coupling of the antisymmetric (PAP) and symmetric (PEP) principal portfolios
across horizon L (days) and cross-sectional aggregation (size deciles, FF25, ind12/17/30/49).
KMP construction (rank signal = own past L-day return, cs-demeaned targets, 1-day buffer, rolling window
spanning ~2520 trading days). Pilot only; prints a compact table."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
import numpy as np
import pandas as pd
import statsmodels.api as sm
import core
from synth_pilots import schur_pairs, ols_hac


def kmp_core(Rd, start, L, gap=1, span=2520, ktop=3):
    Rd = Rd.loc[start:].dropna(axis=0, how="any")
    F = core.factors("d").reindex(Rd.index)
    logR = np.log1p(Rd.values)
    logF = np.log1p(F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]].values)
    P = L + gap
    nper = len(Rd) // P
    win = max(int(span // P), 30)
    csum = np.vstack([np.zeros((1, logR.shape[1])), np.cumsum(logR, 0)])
    fsum = np.vstack([np.zeros((1, logF.shape[1])), np.cumsum(logF, 0)])
    st = np.arange(nper) * P
    R = np.expm1(csum[st + L] - csum[st])
    FF = np.expm1(fsum[st + L] - fsum[st])
    dates = pd.DatetimeIndex(Rd.index[st + L - 1])
    N = R.shape[1]
    rk = pd.DataFrame(R).rank(axis=1).values / N
    S = rk - rk.mean(1, keepdims=True)
    Rt = R - R.mean(1, keepdims=True)
    rows = []
    for t in range(win, nper - 1):
        Pi = Rt[t - win + 1:t + 1].T @ S[t - win:t] / win
        s, r = S[t], Rt[t + 1]
        fac = s @ r
        Ps = 0.5 * (Pi + Pi.T)
        ev, EV = np.linalg.eigh(Ps)
        order = np.argsort(-ev)
        pep = np.mean([(EV[:, k] @ s) * (EV[:, k] @ r) for k in order[:ktop]])
        pairs = schur_pairs(0.5 * (Pi - Pi.T))
        pap = np.mean([sg * ((y @ s) * (x @ r) - (x @ s) * (y @ r)) for (lam, sg, x, y) in pairs[:ktop]])
        rows.append((dates[t + 1], fac, pep, pap, *FF[t + 1]))
    D = pd.DataFrame(rows, columns=["date", "fac", "pep", "pap", "MKT", "SMB", "HML", "RMW", "CMA", "UMD"]).set_index("date")
    return D, 252 / P, win


def summarize(D, ppy, col):
    res = []
    for a, b in [("1900", "1989"), ("1990", "2004"), ("2005", "2019"), ("2020", "2026")]:
        x = D.loc[a:b, col]
        res.append(x.mean() / x.std() * np.sqrt(ppy) if len(x) > 10 else np.nan)
    x = D.loc["1990":"2026"]
    X = x[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "fac"]] if col != "fac" else x[["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]]
    m = ols_hac(x[col], X, lags=3)
    return res, float(m.tvalues["const"])


if __name__ == "__main__":
    me = core.load("me_vw_d")[["Lo 10", "Dec 2", "Dec 3", "Dec 4", "Dec 5", "Dec 6", "Dec 7", "Dec 8", "Dec 9", "Hi 10"]]
    univ = [("size10", me, "1963-07-01"), ("FF25", core.load("sbm25_vw_d"), "1963-07-01"),
            ("ind12", core.load("ind12_vw_d"), "1963-07-01"), ("ind17", core.load("ind17_vw_d"), "1963-07-01"),
            ("ind30", core.load("ind30_vw_d"), "1963-07-01"), ("ind49", core.load("ind49_vw_d"), "1969-07-01")]
    print("Sharpe of top-3 PAP / PEP / simple factor by period [<=1989 | 90-04 | 05-19 | 20-26] ; alpha t (1990-2026) vs FF5+UMD(+fac)")
    for name, Rd, start in univ:
        for L in [5, 10, 20, 60]:
            D, ppy, win = kmp_core(Rd, start, L)
            line = f"{name:6s} L={L:2d} win={win:3d} |"
            for col in ["pap", "pep", "fac"]:
                sr, at = summarize(D, ppy, col)
                line += f" {col.upper()} " + " ".join(f"{v:5.2f}" for v in sr) + f" (a_t {at:5.2f}) |"
            print(line, flush=True)
