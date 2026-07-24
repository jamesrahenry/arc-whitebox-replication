"""K2 closure step: proper Edgeworth corrections.

DIAGONAL (post second moment): f(z)=relu(z)^2, f'''=2*delta, f''''=2*delta'
  E[f] ~ E_G[f] + (k3/6)*2*p(0) + (k4/24)*2*(-p'(0))
       = E_G[f] + k3*phi(a)/(3*sig) - k4*a*phi(a)/(12*sig^2)
OFF-DIAGONAL (E[relu(u)relu(v)]): third-order terms
  T_uuv: (k_uuv/2) * E_G[delta(u)H(v)] = (k_uuv/2) * phi(au)/su * Phi(bv)
         bv = (mv - rho*sv*au) / (sv*sqrt(1-rho^2))
  T_uvv: symmetric
  T_uuu: (k_uuu/6) * E_G[delta'(u) relu(v)], computed by analytic derivative:
         E_G[delta'(u)relu(v)] = -d/du [p_u(u) * m(u)]|_{u=0}
         p_u(u)=N(mu_u,su^2); m(u)=s*phi(b(u)) + mstar(u)*Phi(b(u)),
         mstar(u)=mv+rho*sv*(u-mu_u)/su, s=sv*sqrt(1-rho^2), b=mstar/s
         d/du: p'(0)*m(0) + p(0)*m'(0), m'(u)=rho*sv/su*Phi(b(u))
  T_vvv: symmetric
Validation: per-layer, feed TRUE input act moments, compare S_hat corrections vs
S_true - S_hat residual. Report R^2 (fit-free, coefficients fixed at 1) and with
free coefficients, on held-out nets.
"""
import glob, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from math import erf

from mlp_kprop.mlp import MLP
from mlp_kprop.kprop_harmonic import mlp_kprop

torch.set_grad_enabled(False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRAIN, N_VAL = 6, 4
LAYERS_EVAL = [4, 12, 20, 28]
SQ2PI = np.sqrt(2 * np.pi)

DATA_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026/snapshots/*/data/full-*.parquet")
ATLAS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--keenanpepper--arc-whestbench-higher-moments-2026/snapshots/*/full/mlp_%05d.npz")

def phi(x): return np.exp(-0.5 * x * x) / SQ2PI
Phi = np.vectorize(lambda x: 0.5 * (1 + erf(x / np.sqrt(2))))

def load_nets(n):
    out = []
    for f in sorted(glob.glob(DATA_GLOB)):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2, columns=["weights", "final_means"]):
            cols = batch.to_pydict()
            for i in range(len(cols["weights"])):
                out.append((np.asarray(cols["weights"][i], dtype=np.float64),
                            np.asarray(cols["final_means"][i], dtype=np.float64)))
                if len(out) >= n:
                    return out
    return out

def one_layer(W_l):
    m = MLP(input_dim=256, hidden_dim=256, output_dim=256, num_layers=2, nonlin="relu")
    lin = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
    lin[0].weight.copy_(torch.from_numpy(W_l.T))
    if lin[0].bias is not None: lin[0].bias.zero_()
    lin[1].weight.copy_(torch.eye(256))
    if lin[1].bias is not None: lin[1].bias.zero_()
    return m.double().to(DEV)

NETS = load_nets(N_TRAIN + N_VAL)
t0 = time.time()

def offdiag_terms(mu, sig, rho, k_iij, k3d):
    """Return T_cross (from k_uuv & k_uvv) and T_third (k_uuu & k_vvv), (n,n) symmetric."""
    n = len(mu)
    a = mu / sig
    s_cond = sig[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))       # sigma_{v|u}
    m_cond0 = mu[None, :] - rho * sig[None, :] * a[:, None]                    # E[v | u=0]
    b = m_cond0 / s_cond
    # T_uuv = (k_uuv/2) * phi(a_u)/s_u * Phi(b);  k_uuv = k_iij (i=u twice, j=v)
    G_uuv = (phi(a)[:, None] / sig[:, None]) * Phi(b)
    T_cross = 0.5 * (k_iij * G_uuv + (k_iij * G_uuv).T)
    # T_uuu = (k_uuu/6)*E_G[delta'(u) relu(v)]
    p0 = phi(a) / sig                       # p_u(0)
    dp0 = a * phi(a) / sig ** 2             # -p'(0) actually p'(0) = (mu/sig^2)*p(0) -> dp0 = a*phi(a)/sig^2
    m0 = s_cond * phi(b) + m_cond0 * Phi(b)                 # m(0)
    mprime = (rho * sig[None, :] / sig[:, None]) * Phi(b)   # m'(0)
    E_dprime = dp0[:, None] * m0 - p0[:, None] * mprime     # -d/du[p*m]|0 = -(p'm + pm'); p'(0) = -dp0... see check
    T_third = (k3d[:, None] / 6.0) * E_dprime
    T_third = T_third + T_third.T
    return T_cross, T_third

# numeric sanity for signs on a synthetic pair
rng = np.random.default_rng(1)
g = rng.gamma(3.0, 1.0, 4_000_000)
u = (g - g.mean()) / g.std(); v = 0.6 * u + 0.8 * rng.standard_normal(len(u))
u = 0.8 * u + 0.2; v = 0.9 * v - 0.1
E_true = (np.maximum(u, 0) * np.maximum(v, 0)).mean()
mu2 = np.array([u.mean(), v.mean()]); sg2 = np.array([u.std(), v.std()])
rr = np.corrcoef(u, v)[0, 1]
rho2 = np.array([[1, rr], [rr, 1]])
uc, vc = u - mu2[0], v - mu2[1]
kiij2 = np.array([[ (uc*uc*uc).mean(), (uc*uc*vc).mean()], [(vc*vc*uc).mean(), (vc*vc*vc).mean()]])
k3d2 = np.array([(uc**3).mean(), (vc**3).mean()])
# bivariate Gaussian E[relu relu] closed form via conditional integration (quadrature)
from numpy.polynomial.hermite_e import hermegauss
xs, ws = hermegauss(201)
uu = mu2[0] + sg2[0] * xs
mcond = mu2[1] + rr * sg2[1] * xs
scond = sg2[1] * np.sqrt(1 - rr ** 2)
bq = mcond / scond
EG = np.sum(ws / np.sqrt(2*np.pi) * np.maximum(uu, 0) * (scond * phi(bq) + mcond * Phi(bq)))
Tc, Tt = offdiag_terms(mu2, sg2, rho2, kiij2, k3d2)
print(f"sanity pair: true {E_true:.6f} gauss {EG:.6f} +corr {EG + Tc[0,1] + Tt[0,1]:.6f}")

feats_tr, y_tr, feats_va, y_va = [], [], [], []
diag_stats = {"gauss": [], "corr": []}
for idx in range(N_TRAIN + N_VAL):
    W, official_fm = NETS[idx]
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    t_mean = atlas["mean"].astype(np.float64)
    t_M11 = atlas["M11"].astype(np.float64)
    pm = atlas["pre_mean"].astype(np.float64); p2 = atlas["pre_m2"].astype(np.float64)
    p3 = atlas["pre_m3"].astype(np.float64); p4 = atlas["pre_m4"].astype(np.float64)
    pM11 = atlas["pre_M11"].astype(np.float64); pM21 = atlas["pre_M21"].astype(np.float64)
    post_m2 = atlas["m2"].astype(np.float64)
    for L in LAYERS_EVAL:
        m_in = t_mean[L - 1]
        S_in = t_M11[L - 1] - np.outer(m_in, m_in)
        K_in = {1: torch.as_tensor(m_in, dtype=torch.float64, device=DEV),
                2: torch.as_tensor(S_in, dtype=torch.float64, device=DEV)}
        K_out = mlp_kprop(one_layer(W[L]), K_in, k_max=2)
        S_hat = K_out[2].to_tensor().cpu().numpy()
        m_hat = K_out[1].to_tensor().cpu().numpy()
        S_true = t_M11[L] - np.outer(t_mean[L], t_mean[L])
        mu = pm[L]; var = np.clip(p2[L] - mu ** 2, 1e-30, None); sig = np.sqrt(var)
        a = mu / sig
        k3d = p3[L] - 3 * mu * p2[L] + 2 * mu ** 3
        k4d = p4[L] - 4 * mu * p3[L] + 6 * mu ** 2 * p2[L] - 3 * mu ** 4 - 3 * var ** 2
        Spre = pM11[L] - np.outer(mu, mu)
        rho = Spre / np.outer(sig, sig)
        np.clip(rho, -0.999, 0.999, out=rho)
        k_iij = pM21[L] - 2 * mu[:, None] * pM11[L] - mu[None, :] * p2[L][:, None] + 2 * (mu ** 2)[:, None] * mu[None, :]
        # ---- diagonal: post second moment E[relu^2] ----
        m2_hat = np.diag(S_hat) + m_hat ** 2
        c_diag = k3d * phi(a) / (3 * sig) - k4d * a * phi(a) / (12 * sig ** 2)
        # NOTE: E_G[f'''']=2*(-p'(0)) sign: p'(0) = -(0-mu)/sig^2*p(0) = a*phi(a)/sig^2 -> -p'(0) = -a*phi/sig^2
        r_diag = post_m2[L] - m2_hat
        diag_stats["gauss"].append(float(np.mean(r_diag ** 2)))
        diag_stats["corr"].append(float(np.mean((r_diag - c_diag) ** 2)))
        # ---- off-diagonal ----
        Tc, Tt = offdiag_terms(mu, sig, rho, k_iij, k3d)
        iu = np.triu_indices(256, k=1)
        X = np.stack([Tc[iu], Tt[iu]], axis=1)
        y = (S_true - S_hat)[iu]
        if idx < N_TRAIN:
            feats_tr.append(X); y_tr.append(y)
        else:
            feats_va.append(X); y_va.append(y)
    print(f"net {idx} ({time.time()-t0:.0f}s)", flush=True)

Xtr = np.concatenate(feats_tr); ytr = np.concatenate(y_tr)
Xva = np.concatenate(feats_va); yva = np.concatenate(y_va)
print(f"\nDIAG post-m2 one-step mse: gauss {np.mean(diag_stats['gauss']):.3e} -> corrected {np.mean(diag_stats['corr']):.3e}")
ss_tot = float(np.mean(yva ** 2))
pred_fixed = Xva @ np.array([1.0, 1.0])
print(f"OFFDIAG residual var {ss_tot:.3e}")
print(f"  coefficients fixed at 1: resid {np.mean((yva - pred_fixed) ** 2):.3e}  (R^2 {1 - np.mean((yva - pred_fixed) ** 2)/ss_tot:.3f})")
beta, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
pred = Xva @ beta
print(f"  fitted beta {beta}: resid {np.mean((yva - pred) ** 2):.3e}  (R^2 {1 - np.mean((yva - pred) ** 2)/ss_tot:.3f})")
print(f"total {time.time()-t0:.0f}s")
