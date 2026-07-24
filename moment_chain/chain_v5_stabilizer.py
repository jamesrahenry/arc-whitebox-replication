"""Chain v5: bundled structural cycle.
 - probe N=8192 (vs 4096)
 - feature families extended: mean 10 features, var 8, off-diag 5 (T1, T1*rho, T1*rho^2,
   T31 from k_ijjj-style cross, T22 from E[zc_i^2 zc_j^2] excess)
 - two sequential DAgger passes (pass 2 fits additive residual corrections on re-rolled states)
Usage: uv run python chain_v5_stabilizer.py [TRAIN_N] [VAL_N] [N_PROBE] [PASSES]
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
TRAIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
VAL_N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
N_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
PASSES = int(sys.argv[4]) if len(sys.argv) > 4 else 2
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
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, 256))
    out = []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0); zc = z - mu
        s2 = (zc ** 2).mean(0)
        k3 = (zc ** 3).mean(0)
        k4 = (zc ** 4).mean(0) - 3 * s2 ** 2
        kiij = (zc ** 2).T @ zc / n_probe
        k31 = (zc ** 3).T @ zc / n_probe                     # E[zc_i^3 zc_j]
        k22 = (zc ** 2).T @ (zc ** 2) / n_probe              # E[zc_i^2 zc_j^2]
        out.append((k3, k4, kiij, k31, k22, s2))
        x = np.maximum(z, 0.0)
    return out

def kprop_step(layer, K1, K2):
    K_in = {1: torch.as_tensor(K1, dtype=torch.float64, device=DEV),
            2: torch.as_tensor(K2, dtype=torch.float64, device=DEV)}
    K_out = mlp_kprop(layer, K_in, k_max=2)
    return K_out[1].to_tensor().cpu().numpy(), K_out[2].to_tensor().cpu().numpy()

def mean_features(a, sig, cum):
    k3, k4, kiij, k31, k22, s2 = cum
    pa = phi(a)
    c3 = -(k3 / 6.0) * (a * pa / sig ** 2)
    c4 = (k4 / 24.0) * (pa * (a * a - 1) / sig ** 3)
    row_kiij = kiij.mean(axis=1)
    return np.stack([c3, c4, pa * sig, a * pa * sig, a * a * pa * sig,
                     c3 * a, c4 * a, (k3 / sig ** 2) * pa,
                     (row_kiij / sig ** 2) * pa, Phi(a) * sig], axis=1)

def var_features(a, sig, cum):
    k3, k4, kiij, k31, k22, s2 = cum
    pa = phi(a)
    cm2 = k3 * pa / (3 * sig) - k4 * a * pa / (12 * sig ** 2)
    d22 = np.diag(k22) - 3 * s2 ** 2   # excess of E[zc^4] variant (same as k4) — keep alt scale
    return np.stack([cm2, sig ** 2 * pa, sig ** 2 * a * pa, sig ** 2 * a * a * pa,
                     k3 * pa / sig, k4 * pa / sig ** 2, d22 * pa / sig ** 2,
                     (kiij.mean(axis=1) / sig) * pa], axis=1)

def offdiag_features(mu_pre, sig_pre, Spre, cum):
    k3, k4, kiij, k31, k22, s2 = cum
    a = mu_pre / sig_pre
    rho = Spre / np.outer(sig_pre, sig_pre)
    np.clip(rho, -0.999, 0.999, out=rho)
    s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
    m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
    G = (phi(a)[:, None] / sig_pre[:, None]) * Phi(m_cond0 / s_cond)
    T1 = 0.5 * (kiij * G + (kiij * G).T)
    ex22 = k22 - (np.outer(s2, s2) + 2 * (Spre ** 2))    # 4th-cross excess vs Gaussian
    T22 = ex22 * (phi(a)[:, None] * phi(a)[None, :]) / np.outer(sig_pre, sig_pre)
    G31 = (phi(a) * (a * a - 1) / sig_pre ** 2)[:, None] * Phi(a)[None, :]
    T31 = (k31 * G31 + (k31 * G31).T) / 12.0
    return [T1, T1 * rho, T1 * rho ** 2, T22, T31]

N_MF, N_VF, N_OF = 10, 8, 5

nets = load_nets(TRAIN_N + VAL_N)
atl, prb, lyr = [], [], []
for idx, (W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    atl.append({"mean": atlas["mean"].astype(np.float64), "M11": atlas["M11"].astype(np.float64)})
    prb.append(probe_cumulants(W, N_PROBE, seed=1000 + idx))
    lyr.append([one_layer(W[l]) for l in range(32)])
print(f"loaded {len(nets)} nets on {DEV}, probe {N_PROBE}, passes {PASSES}", flush=True)

t0 = time.time()
coefs = [[None] * 32 for _ in range(PASSES)]   # each entry: (Am, Av, Ao)

def apply_step(t_or_state, l, net_idx, upto_pass):
    """One chain step with corrections from fitted passes (< upto_pass fully, or all fitted)."""
    K1, K2 = t_or_state
    W = nets[net_idx][0]
    mu_pre = K1 @ W[l]
    Spre = W[l].T @ K2 @ W[l]
    sig_pre = np.sqrt(np.clip(np.diag(Spre), 1e-30, None))
    a = mu_pre / sig_pre
    m_hat, S_hat = kprop_step(lyr[net_idx][l], K1, K2)
    cum = prb[net_idx][l]
    Fm = mean_features(a, sig_pre, cum)
    Fv = var_features(a, sig_pre, cum)
    Fo = offdiag_features(mu_pre, sig_pre, Spre, cum)
    K1n, K2n = m_hat.copy(), S_hat.copy()
    dv_total = np.diag(S_hat).copy()
    for p in range(upto_pass):
        if coefs[p][l] is None:
            break
        Am, Av, Ao = coefs[p][l]
        K1n = K1n + Fm @ Am
        for f, c in zip(Fo, Ao):
            K2n = K2n + c * f
        dv_total = dv_total + Fv @ Av
    K2n[np.diag_indices(256)] = dv_total
    return (K1n, K2n), (m_hat, S_hat, Fm, Fv, Fo)

for p in range(PASSES):
    states = [(np.zeros(256), np.eye(256)) for _ in range(TRAIN_N)]
    for l in range(32):
        Xm, ym, Xv, yv, Xo, yo = [], [], [], [], [], []
        cache = []
        for t in range(TRAIN_N):
            (K1n, K2n), (m_hat, S_hat, Fm, Fv, Fo) = apply_step(states[t], l, t, upto_pass=p)
            cache.append((K1n, K2n, Fm, Fv, Fo))
            tm = atl[t]["mean"][l]
            tS = atl[t]["M11"][l] - np.outer(tm, tm)
            Xm.append(Fm); ym.append(tm - K1n)
            Xv.append(Fv); yv.append(np.diag(tS) - np.diag(K2n))
            iu = np.triu_indices(256, k=1)
            Xo.append(np.stack([f[iu] for f in Fo], axis=1)); yo.append((tS - K2n)[iu])
        Am, *_ = np.linalg.lstsq(np.concatenate(Xm), np.concatenate(ym), rcond=None)
        Av, *_ = np.linalg.lstsq(np.concatenate(Xv), np.concatenate(yv), rcond=None)
        Ao, *_ = np.linalg.lstsq(np.concatenate(Xo), np.concatenate(yo), rcond=None)
        coefs[p][l] = (Am, Av, Ao)
        for t in range(TRAIN_N):
            K1n, K2n, Fm, Fv, Fo = cache[t]
            K1f = K1n + Fm @ Am
            K2f = K2n.copy()
            for f, c in zip(Fo, Ao):
                K2f = K2f + c * f
            K2f[np.diag_indices(256)] = np.diag(K2n) + Fv @ Av
            states[t] = (K1f, K2f)
        if l in (0, 15, 31):
            r = np.mean([np.mean((states[t][0] - atl[t]['mean'][l]) ** 2) for t in range(TRAIN_N)])
            print(f"pass {p} layer {l+1}: train mean-mse {r:.3e} ({time.time()-t0:.0f}s)", flush=True)

# validation
val_mses = []
for v in range(TRAIN_N, TRAIN_N + VAL_N):
    state = (np.zeros(256), np.eye(256))
    for l in range(32):
        state, _ = apply_step(state, l, v, upto_pass=PASSES)
    truth = atl[v]["mean"][31]
    val_mses.append(float(np.mean((state[0] - truth) ** 2)))
    print(f"val net {v}: {val_mses[-1]:.3e}", flush=True)
print(f"\n=== v5 VALIDATION ({VAL_N} held-out): {np.mean(val_mses):.3e}  med {np.median(val_mses):.3e} ===")
print("refs: v4 probe 6.52e-6 | v4 true-cumulant 4.36e-6 | targets 2.4e-6 (submit) / 1.5e-6 (#1)")
np.save(Path(__file__).with_name("stabilizer_coefs_v5.npy"), np.array(coefs, dtype=object), allow_pickle=True)
print(f"total {time.time()-t0:.0f}s")
