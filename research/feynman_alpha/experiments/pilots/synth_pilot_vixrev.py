"""Pilot: VIX-modulated within-sub-industry (amputated) weekly reversal, Yahoo S&P1500 (survivorship-biased).
signal at t = -(own 5d return - sub-industry ex-self mean 5d return); hold t+2..t+6 (1-day skip); rank weights $1/$1."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
import numpy as np, pandas as pd, statsmodels.api as sm, core
r = core.load("stk_ret_d"); dv = core.load("stk_dollarvol_d").reindex_like(r)
u = pd.read_csv(core.CLEAN / "stk_universe.csv").set_index("Ticker").reindex(r.columns)
grp = pd.factorize(u["subindustry"].fillna("NA"))[0]
G = np.zeros((r.shape[1], grp.max() + 1)); G[np.arange(r.shape[1]), grp] = 1.0
lr = np.log1p(r.values); csum = np.nancumsum(np.nan_to_num(lr), 0); cnt = np.cumsum(np.isfinite(lr), 0)
DV = np.where(dv.values > 0, dv.values, np.nan); dsum = np.nancumsum(np.nan_to_num(DV), 0); dcnt = np.cumsum(np.isfinite(DV), 0)
vix = core.vix().reindex(r.index).ffill().values
rows = []
prev_w = None
for t in range(70, len(r) - 7, 5):
    s5 = csum[t] - csum[t - 5]; c5 = cnt[t] - cnt[t - 5]
    rr = np.where(c5 == 5, np.expm1(s5), np.nan)
    st = csum[t + 6] - csum[t + 1]; ct = cnt[t + 6] - cnt[t + 1]
    y = np.where(ct == 5, np.expm1(st), np.nan)
    liq = (dsum[t - 5] - dsum[t - 65]) / np.maximum(dcnt[t - 5] - dcnt[t - 65], 1)
    ok = np.isfinite(rr) & np.isfinite(y) & (liq > 0)
    ok &= liq >= np.nanpercentile(np.where(ok, liq, np.nan), 10)
    v = np.where(ok, rr, 0.0); n = ok.astype(float)
    tot, totn = G @ (v @ G), G @ (n @ G)
    pm = np.where(totn - n >= 3, (tot - v) / np.maximum(totn - n, 1), np.nan)
    ok &= np.isfinite(pm)
    sig = np.where(ok, -(rr - pm), np.nan)
    rk = pd.Series(sig).rank().values
    w = np.where(ok, rk - np.nanmean(rk[ok]), 0.0); w = w / (np.abs(w).sum() / 2)
    pr = float(np.sum(w * np.where(ok, y, 0.0)))
    to = np.nan if prev_w is None else float(np.abs(w - prev_w).sum())
    prev_w = w
    rows.append((r.index[t + 6], pr, vix[t], to))
D = pd.DataFrame(rows, columns=["date", "y", "vix", "to"]).set_index("date").dropna()
print("within-sub-industry weekly reversal (1-day skip) on lagged VIX; mean turnover/rebalance %.2f" % D["to"].mean())
for a, b in [("2000", "2007"), ("2008", "2012"), ("2013", "2026"), ("2015", "2026")]:
    x = D.loc[a:b]
    zv = (x["vix"] - x["vix"].mean()) / x["vix"].std()
    m = sm.OLS(x["y"], sm.add_constant(zv)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    # past-only gate: VIX above its trailing 3-year median
    gate = D["vix"] > D["vix"].rolling(156, min_periods=52).median().shift(1)
    g = gate.loc[a:b]
    on, off = x["y"][g], x["y"][~g]
    to = x["to"].mean()
    def net(z, bp):  # cost bp one-way per unit turnover; cost scaled by VIX/20 (spreads widen with VIX)
        return z - bp * 1e-4 * to * (x.loc[z.index, "vix"] / 20.0)
    sr = lambda z: z.mean() / z.std() * np.sqrt(52)
    print(f"  {a}-{b}: n={len(x)} SR {sr(x['y']):5.2f} mean {x['y'].mean()*1e4:5.1f}bp | slope/1sd VIX {m.params.iloc[1]*1e4:5.1f}bp t={m.tvalues.iloc[1]:5.2f} |"
          f" gate-on mean {on.mean()*1e4:5.1f}bp (n {len(on)}) off {off.mean()*1e4:5.1f}bp | net5bp(VIX-scaled): all SR {sr(net(x['y'],5)):5.2f}, gate-on-only SR {sr(pd.concat([net(on,5), off*0])):5.2f}")
