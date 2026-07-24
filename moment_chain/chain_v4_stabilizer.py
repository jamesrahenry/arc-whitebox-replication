"""Chain v3: learned per-layer stabilizer fitted on the chain's OWN trajectories.

Sequential (DAgger-style) fitting: for l = 0..31, roll all TRAIN nets forward with
corrections 0..l-1 applied, then fit layer-l correction coefficients on the pooled
(state, residual) data at layer l. Corrections:

  mean:   dm_i  = A_l . fm(state_i)            (per-neuron features)
  diagK2: dv_i  = B_l . fv(state_i)
  offdiag: dS_ij = c_l * Tcross_ij(probe)      (single scalar per layer)

Feature sets (all available in deployment):
  fm = [c3_term(probe), c4_term(probe), phi(a)*sig, mu*Phi(a) ...small basis]
  fv = [c_m2_term(probe), sig^2*basis(a)]
Training target: residual vs atlas truth at that layer (post-act mean / M11).

Validation: nets TRAIN_N..TRAIN_N+VAL_N-1, full corrected chain, final mean MSE.
"""
import glob, sys, time, json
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
TRAIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
VAL_N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
N_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
USE_TRUE = len(sys.argv) > 4 and sys.argv[4] == "true"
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

import base64 as _b64, struct as _struct, re as _re
_EST_SRC = (Path.home() / "Source/Rosetta_Program/arc-whitebox-canary/starterkit/estimator.py").read_text()
_SV = np.array(_struct.unpack("<%dI" % (256 * 14), _b64.b64decode(_re.search(r'_SV_B64 = "([^"]+)"', _EST_SRC).group(1))), dtype=np.uint64).reshape(256, 14)
_SCALE = 2.0 ** 30

def _sobol_gauss(n, seed):
    rng = np.random.default_rng(seed)
    cur = rng.integers(0, 2 ** 30, 256).astype(np.uint64)
    out = np.empty((n, 256))
    out[0] = cur / _SCALE
    for i in range(1, n):
        cur = cur ^ _SV[:, ((i & -i).bit_length()) - 1]
        out[i] = cur / _SCALE
    from scipy.special import ndtri
    return ndtri(np.clip(out, 1e-12, 1 - 1e-12))

USE_SOBOL_PROBE = len(sys.argv) > 4 and sys.argv[4] == "sobol"

def probe_cumulants(W, n_probe, seed):
    if USE_SOBOL_PROBE:
        x = _sobol_gauss(n_probe, seed)
    else:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n_probe, 256))
    k3s, k4s, kiijs = [], [], []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0); zc = z - mu
        s2 = (zc ** 2).mean(0)
        k3s.append((zc ** 3).mean(0))
        k4s.append((zc ** 4).mean(0) - 3 * s2 ** 2)
        kiijs.append((zc ** 2).T @ zc / n_probe)
        x = np.maximum(z, 0.0)
    return k3s, k4s, kiijs

def kprop_step(layer, K1, K2):
    K_in = {1: torch.as_tensor(K1, dtype=torch.float64, device=DEV),
            2: torch.as_tensor(K2, dtype=torch.float64, device=DEV)}
    K_out = mlp_kprop(layer, K_in, k_max=2)
    return K_out[1].to_tensor().cpu().numpy(), K_out[2].to_tensor().cpu().numpy()

def mean_features(a, sig, k3, k4):
    c3 = -(k3 / 6.0) * (a * phi(a) / sig ** 2)
    c4 = (k4 / 24.0) * (phi(a) * (a * a - 1) / sig ** 3)
    pa = phi(a)
    return np.stack([c3, c4, pa * sig, a * pa * sig, a * a * pa * sig,
                     c3 * a, c4 * a, (k3 / sig ** 2) * pa], axis=1)

def var_features(a, sig, k3, k4):
    cm2 = k3 * phi(a) / (3 * sig) - k4 * a * phi(a) / (12 * sig ** 2)
    pa = phi(a)
    return np.stack([cm2, sig ** 2 * pa, sig ** 2 * a * pa, sig ** 2 * a * a * pa,
                     k3 * pa / sig, k4 * pa / sig ** 2], axis=1)

def tcross(mu_pre, sig_pre, Spre, kiij):
    a = mu_pre / sig_pre
    rho = Spre / np.outer(sig_pre, sig_pre)
    np.clip(rho, -0.999, 0.999, out=rho)
    s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
    m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
    G = (phi(a)[:, None] / sig_pre[:, None]) * Phi(m_cond0 / s_cond)
    T1 = 0.5 * (kiij * G + (kiij * G).T)
    T2 = T1 * rho
    return T1, T2

# ---------- load ----------
nets = load_nets(TRAIN_N + VAL_N)
atl, prb, lyr = [], [], []
for idx, (W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    atl.append({"mean": atlas["mean"].astype(np.float64), "M11": atlas["M11"].astype(np.float64),
                "m2": atlas["m2"].astype(np.float64)})
    if USE_TRUE:
        pm = atlas["pre_mean"].astype(np.float64); p2 = atlas["pre_m2"].astype(np.float64)
        p3 = atlas["pre_m3"].astype(np.float64); p4 = atlas["pre_m4"].astype(np.float64)
        pM11 = atlas["pre_M11"].astype(np.float64); pM21 = atlas["pre_M21"].astype(np.float64)
        var = p2 - pm ** 2
        k3L, k4L, kiL = [], [], []
        for l in range(32):
            mu = pm[l]
            k3L.append(p3[l] - 3 * mu * p2[l] + 2 * mu ** 3)
            k4L.append(p4[l] - 4 * mu * p3[l] + 6 * mu ** 2 * p2[l] - 3 * mu ** 4 - 3 * var[l] ** 2)
            kiL.append(pM21[l] - 2 * mu[:, None] * pM11[l] - mu[None, :] * p2[l][:, None]
                       + 2 * (mu ** 2)[:, None] * mu[None, :])
        prb.append((k3L, k4L, kiL))
    else:
        prb.append(probe_cumulants(W, N_PROBE, seed=1000 + idx))
    lyr.append([one_layer(W[l]) for l in range(32)])
print(f"loaded {len(nets)} nets, probes, layers", flush=True)

# ---------- sequential fit on train ----------
t0 = time.time()
states = [(np.zeros(256), np.eye(256)) for _ in range(TRAIN_N)]
coefs = []
for l in range(32):
    Xm_all, ym_all, Xv_all, yv_all, xo_all, yo_all = [], [], [], [], [], []
    step_cache = []
    for t in range(TRAIN_N):
        W = nets[t][0]
        K1, K2 = states[t]
        mu_pre = K1 @ W[l]
        Spre = W[l].T @ K2 @ W[l]
        sig_pre = np.sqrt(np.clip(np.diag(Spre), 1e-30, None))
        a = mu_pre / sig_pre
        m_hat, S_hat = kprop_step(lyr[t][l], K1, K2)
        k3, k4, kiij = prb[t][0][l], prb[t][1][l], prb[t][2][l]
        T1, T2 = tcross(mu_pre, sig_pre, Spre, kiij)
        step_cache.append((m_hat, S_hat, a, sig_pre, k3, k4, T1, T2))
        tm = atl[t]["mean"][l]
        tS = atl[t]["M11"][l] - np.outer(tm, tm)
        Xm_all.append(mean_features(a, sig_pre, k3, k4)); ym_all.append(tm - m_hat)
        Xv_all.append(var_features(a, sig_pre, k3, k4)); yv_all.append(np.diag(tS) - np.diag(S_hat))
        iu = np.triu_indices(256, k=1)
        xo_all.append(np.stack([T1[iu], T2[iu]], axis=1)); yo_all.append((tS - S_hat)[iu])
    Am, *_ = np.linalg.lstsq(np.concatenate(Xm_all), np.concatenate(ym_all), rcond=None)
    Av, *_ = np.linalg.lstsq(np.concatenate(Xv_all), np.concatenate(yv_all), rcond=None)
    xo = np.concatenate(xo_all); yo = np.concatenate(yo_all)
    c_off, *_ = np.linalg.lstsq(xo, yo, rcond=None)
    coefs.append((Am, Av, c_off))
    # roll train states forward WITH the just-fitted correction
    for t in range(TRAIN_N):
        m_hat, S_hat, a, sig_pre, k3, k4, T1, T2 = step_cache[t]
        dm = mean_features(a, sig_pre, k3, k4) @ Am
        dv = var_features(a, sig_pre, k3, k4) @ Av
        K1n = m_hat + dm
        K2n = S_hat + c_off[0] * T1 + c_off[1] * T2
        K2n[np.diag_indices(256)] = np.diag(S_hat) + dv
        states[t] = (K1n, K2n)
    if l % 8 == 0 or l == 31:
        r = np.mean([np.mean((states[t][0] - atl[t]['mean'][l]) ** 2) for t in range(TRAIN_N)])
        print(f"layer {l+1}: train mean-mse after corr {r:.3e}  ({time.time()-t0:.0f}s)", flush=True)

# ---------- validate ----------
def run_corrected(W, layers, probe):
    K1, K2 = np.zeros(256), np.eye(256)
    for l in range(32):
        mu_pre = K1 @ W[l]
        Spre = W[l].T @ K2 @ W[l]
        sig_pre = np.sqrt(np.clip(np.diag(Spre), 1e-30, None))
        a = mu_pre / sig_pre
        m_hat, S_hat = kprop_step(layers[l], K1, K2)
        k3, k4, kiij = probe[0][l], probe[1][l], probe[2][l]
        Am, Av, c_off = coefs[l]
        K1 = m_hat + mean_features(a, sig_pre, k3, k4) @ Am
        T1, T2 = tcross(mu_pre, sig_pre, Spre, kiij)
        K2n = S_hat + c_off[0] * T1 + c_off[1] * T2
        K2n[np.diag_indices(256)] = np.diag(S_hat) + var_features(a, sig_pre, k3, k4) @ Av
        K2 = K2n
    return K1

val_mses, val_plain = [], []
for v in range(TRAIN_N, TRAIN_N + VAL_N):
    W = nets[v][0]
    truth = atl[v]["mean"][31]
    est = run_corrected(W, lyr[v], prb[v])
    val_mses.append(float(np.mean((est - truth) ** 2)))
    K1, K2 = np.zeros(256), np.eye(256)
    for l in range(32):
        K1, K2 = kprop_step(lyr[v][l], K1, K2)
    val_plain.append(float(np.mean((K1 - truth) ** 2)))
    print(f"val net {v}: stabilized {val_mses[-1]:.3e}   plain {val_plain[-1]:.3e}", flush=True)

print(f"\n=== VALIDATION (held-out {VAL_N} nets) ===")
print(f"plain kprop: {np.mean(val_plain):.3e}")
print(f"stabilized:  {np.mean(val_mses):.3e}")
print("targets: sampling exp 1.61e-6 | keenan raw 1.47e-6")
np.save(Path(__file__).with_name("stabilizer_coefs_v4.npy"), np.array(coefs, dtype=object), allow_pickle=True)
print(f"total {time.time()-t0:.0f}s")
