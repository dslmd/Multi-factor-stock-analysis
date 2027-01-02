"""Pilot: turnover-gated cross-propagator on the Yahoo S&P1500 panel (SURVIVORSHIP-BIASED, exploratory).

Weekly-ish: formation every 5 trading days at day t, signal window (t-4..t], holding window t+2..t+6 (1-day skip).
Fields per stock: r (5d return), AV = log(mean $vol over window / mean $vol over previous 60 days), peers =
GICS sub-industry ex-self (>=3 valid peers).
Lower-order terms: r, AV, :r AV: (own vertex), P (peer mean r), AVp (peer mean AV).
Cross vertex: Vx = peer mean of the per-stock normal-ordered product :r_j AV_j:, then residualised on
[1, r, AV, :rAV:, P, AVp] each date (Wick ordering against every lower-order term).
Also an 'information/liquidity split' of the peer return: P_hi (peers with AV above cs median) vs P_lo.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
import numpy as np
import pandas as pd
import statsmodels.api as sm
import core

r = core.load("stk_ret_d")
dv = core.load("stk_dollarvol_d").reindex_like(r)
u = pd.read_csv(core.CLEAN / "stk_universe.csv").set_index("Ticker").reindex(r.columns)
grp = pd.factorize(u["subindustry"].fillna("NA"))[0]
G = np.zeros((r.shape[1], grp.max() + 1))
G[np.arange(r.shape[1]), grp] = 1.0
R = r.values
DV = dv.values
lr = np.log1p(np.where(np.isfinite(R), R, np.nan))
idx = r.index
csum = np.nancumsum(np.nan_to_num(lr), 0)
cnt = np.cumsum(np.isfinite(lr), 0)
ldv = np.where((DV > 0) & np.isfinite(DV), DV, np.nan)
dsum = np.nancumsum(np.nan_to_num(ldv), 0)
dcnt = np.cumsum(np.isfinite(ldv), 0)


def wsum(cs, c, a, b):  # sum over rows (a, b]
    return cs[b] - cs[a], c[b] - c[a]


def zs(x, ok):
    y = np.where(ok, x, np.nan)
    m, s = np.nanmean(y), np.nanstd(y)
    return (y - m) / s


def resid(y, Xs, ok):
    X = np.column_stack([np.ones(ok.sum())] + [x[ok] for x in Xs])
    b = np.linalg.lstsq(X, y[ok], rcond=None)[0]
    out = np.full_like(y, np.nan)
    out[ok] = y[ok] - X @ b
    return out


def peer_mean(x, ok):
    v = np.where(ok, x, 0.0)
    n = ok.astype(float)
    gs, gn = v @ G, n @ G
    tot, totn = G @ gs, G @ gn
    pm = (tot - v) / (totn - n)
    pn = totn - n
    return np.where(pn >= 3, pm, np.nan)


rows, slopes, port = [], [], []
names = ["r", "AV", "rAV", "P", "AVp", "Vx"]
for t in range(300, len(idx) - 23, 21):
    s, c = wsum(csum, cnt, t - 21, t)
    rr = np.where(c >= 20, np.expm1(s), np.nan)
    a1, n1 = wsum(dsum, dcnt, t - 21, t)
    a0, n0 = wsum(dsum, dcnt, t - 273, t - 21)
    AV = np.log((a1 / np.maximum(n1, 1)) / (a0 / np.maximum(n0, 1)))
    AV = np.where((n1 >= 18) & (n0 >= 200), AV, np.nan)
    st, ct = wsum(csum, cnt, t + 1, t + 22)
    y = np.where(ct >= 20, np.expm1(st), np.nan)
    liq = a0 / np.maximum(n0, 1)
    ok = np.isfinite(rr) & np.isfinite(AV) & np.isfinite(liq)
    if ok.sum() < 200:
        continue
    ok &= liq >= np.nanpercentile(np.where(ok, liq, np.nan), 10)
    zr, zAV = zs(rr, ok), zs(AV, ok)
    rAV = resid(zr * zAV, [zr, zAV], ok)
    P = peer_mean(zr, ok)
    AVp = peer_mean(zAV, ok)
    Vraw = peer_mean(np.where(ok, rAV, np.nan), ok & np.isfinite(rAV))
    hi = ok & (zAV > np.nanmedian(zAV[ok]))
    Phi = peer_mean(zr, hi)
    Plo = peer_mean(zr, ok & ~hi)
    ok2 = ok & np.isfinite(P) & np.isfinite(AVp) & np.isfinite(Vraw) & np.isfinite(y) & np.isfinite(rAV)
    if ok2.sum() < 200:
        continue
    zP, zAVp = zs(P, ok2), zs(AVp, ok2)
    Vx = resid(zs(Vraw, ok2), [zr, zAV, rAV, zP, zAVp], ok2)
    Vx = Vx / np.nanstd(Vx[ok2])
    yy = y - np.nanmean(y[ok2])
    lo, hi_ = np.nanpercentile(yy[ok2], [1, 99])
    yy = np.clip(yy, lo, hi_)
    X = np.column_stack([np.ones(ok2.sum()), zr[ok2], zAV[ok2], rAV[ok2] / np.nanstd(rAV[ok2]), zP[ok2], zAVp[ok2], Vx[ok2]])
    b = np.linalg.lstsq(X, yy[ok2], rcond=None)[0]
    # split peer return regression: r, AV, rAV, Phi, Plo
    ok3 = ok2 & np.isfinite(Phi) & np.isfinite(Plo)
    if ok3.sum() > 200:
        X3 = np.column_stack([np.ones(ok3.sum()), zr[ok3], zAV[ok3], rAV[ok3] / np.nanstd(rAV[ok3]), zs(Phi, ok3)[ok3], zs(Plo, ok3)[ok3]])
        b3 = np.linalg.lstsq(X3, yy[ok3], rcond=None)[0]
    else:
        b3 = np.full(6, np.nan)
    # portfolio on the connected cross vertex alone (linear weights, $1/$1)
    w = np.where(ok2, Vx, 0.0)
    w = w - w[ok2].mean() * ok2
    w = w / (np.abs(w).sum() / 2)
    pr = np.nansum(w * np.where(ok2, y, 0.0))
    d = idx[t + 22]
    slopes.append(pd.Series(list(b[1:]) + [b3[4], b3[5]], index=names + ["Phi", "Plo"], name=d))
    port.append((d, pr, ok2.sum()))

S = pd.DataFrame(slopes)
Pt = pd.DataFrame(port, columns=["date", "pr", "n"]).set_index("date")


def nwt(x):
    x = x.dropna()
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return m.params[0], m.tvalues[0]


print("FM slopes (bp per 1sd per 5-day hold) [NW t]; 1-day skip; Yahoo S&P1500 survivorship-biased")
for a, b in [("2000", "2007"), ("2008", "2026"), ("2015", "2026")]:
    x = S.loc[a:b]
    print(f"  {a}-{b} n={len(x)}: " + " | ".join(f"{k} {nwt(x[k])[0]*1e4:6.1f} ({nwt(x[k])[1]:5.2f})" for k in S.columns))
    p = Pt.loc[a:b, "pr"]
    print(f"     Vx-only portfolio: SR {p.mean()/p.std()*np.sqrt(12):5.2f}, mean {p.mean()*1e4:5.1f}bp/21d, avg names {Pt.loc[a:b,'n'].mean():.0f}")
