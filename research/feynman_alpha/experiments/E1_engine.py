"""E1 helper: one-pass rolling propagator engine producing many diagram variants at once.

For each refit date i (every `refit` periods) the engine uses the trailing window of pairs
(x_s, r_{s+lag}) with s+lag <= i-1 (strictly past) and produces forecasts f_t for t in [i, i+refit):

  basic parts (identical to diagrams.rolling_propagator_forecast):
      'full','diag','offdiag','sym','anti'    f = (part(G) z_t) * sd_y
  low-rank 'principal portfolio' propagators:
      'lr{k}'   truncated SVD of the standardized G to rank k
      'ap{p}'   leading p eigen-pairs (+/- i sigma) of the antisymmetric part = rank-2p SVD of A
  RG coarse-graining (Ward clustering of the trailing correlation matrix into K blocks):
      'blk{K}'        K x K ridge propagator on equal-weighted block returns; f_i = forecast of block c(i)
      'iruv{K}_{lu}'  blk{K} + offdiag fine-scale ridge correction fitted to the in-window residuals
                      of the block model with (heavier) ridge lam_uv = lu
      'pir{K}'        IR projection of the *same* full G:  Pi G Pi  (Pi = block-averaging projector)
      'puv{K}'        UV remainder G - Pi G Pi
All forecasts are in return units except blk/iruv (block-return units; members of a block tie).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

BASIC = ("full", "diag", "offdiag", "sym", "anti")


def all_variant_names(Ks=(4, 8, 16), ks=(1, 3, 5, 10), pairs=(1, 3, 5), lam_uvs=(10, 100)):
    names = list(BASIC)
    names += [f"lr{k}" for k in ks] + [f"ap{p}" for p in pairs]
    for K in Ks:
        names += [f"blk{K}", f"pir{K}", f"puv{K}"] + [f"iruv{K}_{lu}" for lu in lam_uvs]
    return names


def ward_linkage(Zx: np.ndarray):
    """Ward linkage of columns using the correlation distance sqrt(2(1-rho)) (= Euclidean distance of the
    normalised series, so Ward is legitimate)."""
    C = Zx.T @ Zx / Zx.shape[0]
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    rho = C / np.outer(d, d)
    D = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, None))
    np.fill_diagonal(D, 0.0)
    return linkage(squareform(D, checks=False), method="ward")


def cut_labels(L, K: int) -> np.ndarray:
    lab = fcluster(L, K, criterion="maxclust") - 1
    _, lab = np.unique(lab, return_inverse=True)     # relabel to 0..K'-1
    return lab


def ward_labels(Zx: np.ndarray, K: int) -> np.ndarray:
    return cut_labels(ward_linkage(Zx), K)


def _block_avg(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    fin = np.isfinite(M)
    num = np.nan_to_num(M) @ P
    den = fin.astype(float) @ P
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def _std(M):
    mu = np.nanmean(M, 0)
    sd = np.nanstd(M, 0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def run_engine(R: pd.DataFrame, window: int, refit: int, lam, lag: int = 1, want=None,
               Ks=(4, 8, 16), ks=(1, 3, 5, 10), pairs=(1, 3, 5), lam_uvs=(10, 100), min_obs: int | None = None,
               keep_G: bool = False, G_every: int = 1):
    """Return dict name -> float32 (T x N) forecast array (NaN where unavailable).
    `lam` may be a scalar (keys = variant names) or a list (keys = (lam, variant name)); everything that does
    not depend on lam (standardisation, clustering, block averages) is shared across the list.
    If keep_G (scalar lam only): also returns list of (index position, ok-mask, G, labels-dict)."""
    multi = not np.isscalar(lam)
    lams = list(lam) if multi else [float(lam)]
    if want is None:
        want = all_variant_names(Ks, ks, pairs, lam_uvs)
    want = list(want)
    Ks_needed = sorted({int(''.join(ch for ch in w.split('_')[0] if ch.isdigit()))
                        for w in want if w.startswith(("blk", "pir", "puv", "iruv"))})
    lus_needed = sorted({int(w.split('_')[1]) for w in want if w.startswith("iruv")})
    ks_needed = sorted({int(w[2:]) for w in want if w.startswith("lr")})
    ps_needed = sorted({int(w[2:]) for w in want if w.startswith("ap")})
    Rv = R.values.astype(np.float64)
    T, N = Rv.shape
    if min_obs is None:
        min_obs = window - lag
    keyf = (lambda l, w: (l, w)) if multi else (lambda l, w: w)
    outs = {keyf(l, w): np.full((T, N), np.nan, dtype=np.float32) for l in lams for w in want}
    wantset = set(want)
    Gstore = []
    nref = 0
    for i in range(max(min_obs + lag, 1), T, refit):
        lo = max(0, i - window)
        Xw = Rv[lo:i - lag]
        Yw = Rv[lo + lag:i]
        ok = (np.isfinite(Xw).mean(0) > 0.9) & (np.isfinite(Yw).mean(0) > 0.9)
        if ok.sum() < 5 or Xw.shape[0] < min_obs:
            continue
        Xw = Xw[:, ok]
        Yw = Yw[:, ok]
        n = int(ok.sum())
        mu_x, sd_x = np.nanmean(Xw, 0), np.nanstd(Xw, 0)
        mu_y, sd_y = np.nanmean(Yw, 0), np.nanstd(Yw, 0)
        Zx = np.nan_to_num((Xw - mu_x) / sd_x)
        Zy = np.nan_to_num((Yw - mu_y) / sd_y)
        Tw = Zx.shape[0]
        XtX = Zx.T @ Zx / Tw
        XtY = Zx.T @ Zy / Tw
        trn = np.trace(XtX) / n
        I = np.eye(n)
        j = min(T, i + refit)
        Xa = np.nan_to_num((Rv[i:j][:, ok] - mu_x) / sd_x)
        nanmask = ~np.isfinite(Rv[i:j])

        def put(key, F):
            blk = np.full((j - i, N), np.nan)
            blk[:, ok] = F
            blk[nanmask] = np.nan
            outs[key][i:j] = blk

        # ---- lam-independent RG ingredients
        rg = {}
        Lk = ward_linkage(Zx) if any(K < n for K in Ks_needed) else None
        for K in Ks_needed:
            if K >= n:
                continue
            lab = cut_labels(Lk, K)
            Kp = lab.max() + 1
            P = np.zeros((n, Kp))
            P[np.arange(n), lab] = 1.0
            d = {"lab": lab, "Kp": Kp, "P": P}
            if f"pir{K}" in wantset or f"puv{K}" in wantset:
                d["Pi"] = (P / P.sum(0)) @ P.T
            if (f"blk{K}" in wantset) or any(f"iruv{K}_{lu}" in wantset for lu in lus_needed):
                Bx = _block_avg(Xw, P)
                By = _block_avg(Yw, P)
                mbx, sbx = _std(Bx)
                mby, sby = _std(By)
                d["ZBx"] = np.nan_to_num((Bx - mbx) / sbx)
                ZBy = np.nan_to_num((By - mby) / sby)
                d["BtB"] = d["ZBx"].T @ d["ZBx"] / Tw
                d["BtY"] = d["ZBx"].T @ ZBy / Tw
                d["sby"] = sby
                d["Ba"] = np.nan_to_num((_block_avg(Rv[i:j][:, ok], P) - mbx) / sbx)
            rg[K] = d
        labs = {K: rg[K]["lab"] for K in rg}

        for l in lams:
            G = np.linalg.solve(XtX + l * trn * I, XtY).T
            if "full" in wantset:
                put(keyf(l, "full"), (Xa @ G.T) * sd_y)
            if "diag" in wantset:
                put(keyf(l, "diag"), (Xa * np.diag(G)) * sd_y)
            if "offdiag" in wantset:
                Go = G - np.diag(np.diag(G))
                put(keyf(l, "offdiag"), (Xa @ Go.T) * sd_y)
            if "sym" in wantset:
                put(keyf(l, "sym"), (Xa @ (0.5 * (G + G.T)).T) * sd_y)
            A = 0.5 * (G - G.T)
            if "anti" in wantset:
                put(keyf(l, "anti"), (Xa @ A.T) * sd_y)
            if ks_needed:
                U, S, Vt = np.linalg.svd(G)
                for k in ks_needed:
                    kk = min(k, n)
                    Gk = (U[:, :kk] * S[:kk]) @ Vt[:kk]
                    put(keyf(l, f"lr{k}"), (Xa @ Gk.T) * sd_y)
            if ps_needed:
                Ua, Sa, Vta = np.linalg.svd(A)
                for p in ps_needed:
                    r = min(2 * p, n)
                    Ap = (Ua[:, :r] * Sa[:r]) @ Vta[:r]
                    put(keyf(l, f"ap{p}"), (Xa @ Ap.T) * sd_y)
            for K, d in rg.items():
                if "Pi" in d:
                    GIR = d["Pi"] @ G @ d["Pi"]
                    if f"pir{K}" in wantset:
                        put(keyf(l, f"pir{K}"), (Xa @ GIR.T) * sd_y)
                    if f"puv{K}" in wantset:
                        put(keyf(l, f"puv{K}"), (Xa @ (G - GIR).T) * sd_y)
                if "ZBx" in d:
                    Kp = d["Kp"]
                    GB = np.linalg.solve(d["BtB"] + l * (np.trace(d["BtB"]) / Kp) * np.eye(Kp), d["BtY"]).T
                    Fblk = ((d["Ba"] @ GB.T) * d["sby"])[:, d["lab"]]
                    if f"blk{K}" in wantset:
                        put(keyf(l, f"blk{K}"), Fblk)
                    lus_K = [lu for lu in lus_needed if f"iruv{K}_{lu}" in wantset]
                    if lus_K:
                        FBin = (d["ZBx"] @ GB.T) * d["sby"]     # in-window fitted block forecasts (x-rows)
                        E = Yw - FBin[:, d["lab"]]              # residual targets (NaN where Yw NaN)
                        me, se = _std(E)
                        Ze = np.nan_to_num((E - me) / se)
                        XtE = Zx.T @ Ze / Tw
                        for lu in lus_K:
                            Guv = np.linalg.solve(XtX + lu * trn * I, XtE).T
                            Guv = Guv - np.diag(np.diag(Guv))
                            put(keyf(l, f"iruv{K}_{lu}"), Fblk + (Xa @ Guv.T) * se)
            if keep_G and not multi and nref % G_every == 0:
                Gstore.append((i, ok.copy(), G.copy(), labs))
        nref += 1
    if keep_G:
        return outs, Gstore
    return outs
