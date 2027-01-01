"""Monte-Carlo check of the identity SR*_anti = ||A||_F = sqrt(EP/2) and SR*_full = ||K||_F for a whitened VAR(1)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from diagrams import gaussian_entropy_production
rng = np.random.default_rng(1)
N, T = 20, 400_000
for scale_s, scale_a in [(0.0, 0.03), (0.03, 0.0), (0.02, 0.02), (0.01, 0.04)]:
    S = rng.standard_normal((N, N)); S = (S + S.T) / 2; S *= scale_s / np.sqrt(N) * np.sqrt(2)
    A = rng.standard_normal((N, N)); A = (A - A.T) / 2; A *= scale_a / np.sqrt(N) * np.sqrt(2)
    K = S + A
    # stationary cov I requires noise cov Q = I - K K^T (VAR(1) with C1 = K C0 = K)
    Q = np.eye(N) - K @ K.T
    L = np.linalg.cholesky(Q)
    z = np.zeros((T, N)); e = rng.standard_normal((T, N)) @ L.T
    for t in range(1, T):
        z[t] = K @ z[t - 1] + e[t]
    z = z[1000:]
    ra = np.einsum("ti,ij,tj->t", z[1:], A, z[:-1])     # w_t = A z_t (anti strategy)
    rk = np.einsum("ti,ij,tj->t", z[1:], K, z[:-1])     # w_t = K z_t (full)
    ep = gaussian_entropy_production(z)
    print(f"||A||={np.linalg.norm(A):.4f} SR_anti={ra.mean()/ra.std():.4f} | ||K||={np.linalg.norm(K):.4f} SR_full={rk.mean()/rk.std():.4f} | "
          f"sqrt(EP/2): plugin={np.sqrt(max(ep['kl_plugin'],0)/2):.4f} xfit={np.sqrt(max(ep['anti_fro2_xfit'],0)):.4f}  (EP true≈2||A||^2={2*np.linalg.norm(A)**2:.5f}, plugin={ep['kl_plugin']:.5f})")
