"""Fully corrected chain v2: kprop k=2 + Edgeworth corrections to
(1) post mean [k3,k4], (2) post variance / E[relu^2] [k3,k4], (3) post covariance
off-diagonals [cross-cumulant k_iij via T_cross]. Cumulants from atlas (ceiling)
or an N-probe MC forward (deployable).

Arms: none | mc | true. Final metric: layer-32 post-mean MSE vs atlas truth.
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
N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
N_PROBE = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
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

def probe_cumulants(W, n_probe, seed):
    """Per-layer per-neuron k3,k4 and per-pair k_iij of PRE-activations from small MC."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, 256))
    k3s, k4s, kiijs = [], [], []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0); zc = z - mu
        s2 = (zc ** 2).mean(0)
        k3s.append((zc ** 3).mean(0))
        k4s.append((zc ** 4).mean(0) - 3 * s2 ** 2)
        kiijs.append((zc ** 2).T @ zc / n_probe)       # E[zc_i^2 zc_j], (n,n)
        x = np.maximum(z, 0.0)
    return k3s, k4s, kiijs

def true_cumulants(atlas):
    pm = atlas["pre_mean"].astype(np.float64); p2 = atlas["pre_m2"].astype(np.float64)
    p3 = atlas["pre_m3"].astype(np.float64); p4 = atlas["pre_m4"].astype(np.float64)
    pM11 = atlas["pre_M11"].astype(np.float64); pM21 = atlas["pre_M21"].astype(np.float64)
    var = p2 - pm ** 2
    k3s, k4s, kiijs = [], [], []
    for l in range(32):
        mu = pm[l]
        k3s.append(p3[l] - 3 * mu * p2[l] + 2 * mu ** 3)
        k4s.append(p4[l] - 4 * mu * p3[l] + 6 * mu ** 2 * p2[l] - 3 * mu ** 4 - 3 * var[l] ** 2)
        kiijs.append(pM21[l] - 2 * mu[:, None] * pM11[l] - mu[None, :] * p2[l][:, None]
                     + 2 * (mu ** 2)[:, None] * mu[None, :])
    return k3s, k4s, kiijs

def run_chain(W, layers, corr, k3s=None, k4s=None, kiijs=None):
    K1, K2 = np.zeros(256), np.eye(256)
    for l in range(32):
        Wl = W[l]
        mu_pre = K1 @ Wl
        Spre = Wl.T @ K2 @ Wl
        sig_pre = np.sqrt(np.clip(np.diag(Spre), 1e-30, None))
        K_in = {1: torch.as_tensor(K1, dtype=torch.float64, device=DEV),
                2: torch.as_tensor(K2, dtype=torch.float64, device=DEV)}
        K_out = mlp_kprop(layers[l], K_in, k_max=2)
        K1 = K_out[1].to_tensor().cpu().numpy()
        K2 = K_out[2].to_tensor().cpu().numpy()
        if corr:
            a = mu_pre / sig_pre
            k3, k4, kiij = k3s[l], k4s[l], kiijs[l]
            # (1) mean
            c_mean = -(k3 / 6.0) * (a * phi(a) / sig_pre ** 2) \
                     + (k4 / 24.0) * (phi(a) * (a * a - 1) / sig_pre ** 3)
            # (2) second moment diag -> variance correction (mean corr affects var too)
            c_m2 = k3 * phi(a) / (3 * sig_pre) - k4 * a * phi(a) / (12 * sig_pre ** 2)
            # (3) off-diag covariance: T_cross
            rho = Spre / np.outer(sig_pre, sig_pre)
            np.clip(rho, -0.999, 0.999, out=rho)
            s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
            m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
            b = m_cond0 / s_cond
            G_uuv = (phi(a)[:, None] / sig_pre[:, None]) * Phi(b)
            Tc = 0.5 * (kiij * G_uuv + (kiij * G_uuv).T)
            m_old = K1.copy()
            K1 = K1 + c_mean
            # covariance = E[xy] - mx my; correct E[relu^2] on diag, E[relu relu] off-diag,
            # then re-center with corrected means
            M11_hat = K2 + np.outer(m_old, m_old)
            M11_hat = M11_hat + Tc
            np.fill_diagonal(M11_hat, np.diag(K2) + m_old ** 2 + c_m2)
            K2 = M11_hat - np.outer(K1, K1)
    return K1

nets = load_nets(N_NETS)
print(f"{len(nets)} nets on {DEV}, probe N={N_PROBE}", flush=True)
t0 = time.time()
finals = {"none": [], "mc": [], "true": []}
for idx, (W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    truth = atlas["mean"][31].astype(np.float64)
    k3_t, k4_t, kiij_t = true_cumulants(atlas)
    k3_m, k4_m, kiij_m = probe_cumulants(W, N_PROBE, seed=1000 + idx)
    layers = [one_layer(W[l]) for l in range(32)]
    finals["none"].append(float(np.mean((run_chain(W, layers, False) - truth) ** 2)))
    finals["mc"].append(float(np.mean((run_chain(W, layers, True, k3_m, k4_m, kiij_m) - truth) ** 2)))
    finals["true"].append(float(np.mean((run_chain(W, layers, True, k3_t, k4_t, kiij_t) - truth) ** 2)))
    print(f"net {idx}: none={finals['none'][-1]:.2e}  mc={finals['mc'][-1]:.2e}  true={finals['true'][-1]:.2e}  ({time.time()-t0:.0f}s)", flush=True)

print("\n=== chain v2 final-layer mean MSE ===")
for k, v in finals.items():
    a = np.array(v)
    print(f"{k:5s}: mean {a.mean():.3e}   med {np.median(a):.3e}")
print("targets: sampling exp 1.61e-6 | keenan raw 1.47e-6 | mean-corr+trueK2 arm 1.85e-7")
print(f"total {time.time()-t0:.0f}s")
