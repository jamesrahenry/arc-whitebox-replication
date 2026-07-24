"""Chain v6: nonlinear (quadratic) correction heads + more training data.

Tests the two reopen axes from the v5 plateau:
 (a) capacity: quadratic expansion of mean/var features (with ridge), vs linear
 (b) data: TRAIN_N up to 140 atlas nets (vs 40)
Usage: uv run python chain_v6_nonlinear.py [TRAIN_N] [VAL_N] [N_PROBE] [MODE=lin|quad] [RIDGE]
Validation nets are always the LAST VAL_N indices loaded (held out from training).
"""
import glob, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from math import erf

TRAIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 140
VAL_N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
N_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
MODE = sys.argv[4] if len(sys.argv) > 4 else "quad"
RIDGE = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-10
SQ2PI = np.sqrt(2 * np.pi)

DATA_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026/snapshots/*/data/full-*.parquet")
ATLAS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--keenanpepper--arc-whestbench-higher-moments-2026/snapshots/*/full/mlp_%05d.npz")

def phi(x): return np.exp(-0.5 * x * x) / SQ2PI

def Phi(x):
    z = x / np.sqrt(2.0)
    s = np.sign(z); az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-az * az)
    return 0.5 * (1.0 + s * e)

def hermite_coeffs(a, K=10):
    out = [phi(a) + a * Phi(a), Phi(a)]
    He_prev = np.ones_like(a); He_cur = -a; fact = 2.0
    out.append(He_prev * phi(a) / fact)
    for k in range(3, K + 1):
        fact *= k
        out.append(He_cur * phi(a) / fact)
        He_prev, He_cur = He_cur, (-a) * He_cur - (k - 2) * He_prev
    return out

def step_np(m_act, S_act, W, K=10):
    mu = m_act @ W
    Spre = W.T @ S_act @ W
    var = np.clip(np.diag(Spre), 1e-30, None)
    sig = np.sqrt(var)
    a = mu / sig
    rho = np.clip(Spre / np.outer(sig, sig), -0.9999, 0.9999)
    coeffs = hermite_coeffs(a, K)
    m_post = sig * coeffs[0]
    S_post = np.zeros_like(Spre)
    rk = rho.copy()
    for k in range(1, K + 1):
        ck = coeffs[k]
        S_post = S_post + np.outer(ck, ck) * rk
        rk = rk * rho
    S_post = S_post * np.outer(sig, sig)
    d = np.clip(var * ((1 + a * a) * Phi(a) + a * phi(a)) - m_post ** 2, 1e-30, None)
    S_post[np.diag_indices(len(mu))] = d
    return m_post, S_post, mu, sig, Spre, a

def probe_cumulants(W, n_probe, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, 256))
    out = []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0); zc = z - mu
        s2 = (zc ** 2).mean(0)
        out.append(((zc ** 3).mean(0).astype(np.float32),
                    ((zc ** 4).mean(0) - 3 * s2 ** 2).astype(np.float32),
                    ((zc ** 2).T @ zc / n_probe).astype(np.float32)))
        x = np.maximum(z, 0.0)
    return out

def base_mean_features(a, sig, k3, k4):
    pa = phi(a)
    c3 = -(k3 / 6.0) * (a * pa / sig ** 2)
    c4 = (k4 / 24.0) * (pa * (a * a - 1) / sig ** 3)
    return np.stack([c3, c4, pa * sig, a * pa * sig, a * a * pa * sig,
                     c3 * a, c4 * a, (k3 / sig ** 2) * pa], axis=1)

def base_var_features(a, sig, k3, k4):
    pa = phi(a)
    cm2 = k3 * pa / (3 * sig) - k4 * a * pa / (12 * sig ** 2)
    return np.stack([cm2, sig ** 2 * pa, sig ** 2 * a * pa, sig ** 2 * a * a * pa,
                     k3 * pa / sig, k4 * pa / sig ** 2], axis=1)

def expand(F):
    """Quadratic expansion: [F, F_i*F_j upper triangle]."""
    if MODE == "lin":
        return F
    n, d = F.shape
    iu = np.triu_indices(d)
    quad = F[:, iu[0]] * F[:, iu[1]]
    return np.concatenate([F, quad], axis=1)

def tcross_feats(mu_pre, sig_pre, Spre, kiij, a):
    rho = np.clip(Spre / np.outer(sig_pre, sig_pre), -0.999, 0.999)
    s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
    m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
    G = (phi(a)[:, None] / sig_pre[:, None]) * Phi(m_cond0 / s_cond)
    T1 = 0.5 * (kiij * G + (kiij * G).T)
    return [T1, T1 * rho]

def ridge_fit(X, y, lam):
    d = X.shape[1]
    A = X.T @ X + lam * np.trace(X.T @ X) / d * np.eye(d)
    return np.linalg.solve(A, X.T @ y)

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

t0 = time.time()
TOTAL = TRAIN_N + VAL_N
nets = load_nets(TOTAL)
atl, prb = [], []
for idx, (W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    atl.append({"mean": atlas["mean"].astype(np.float32), "M11_31": (atlas["M11"].astype(np.float32)),})
    prb.append(probe_cumulants(W, N_PROBE, seed=1000 + idx))
    if (idx + 1) % 25 == 0:
        print(f"  loaded {idx+1}/{TOTAL} ({time.time()-t0:.0f}s)", flush=True)
print(f"loaded {len(nets)} nets, mode {MODE}, ridge {RIDGE}", flush=True)

states = [(np.zeros(256), np.eye(256)) for _ in range(TRAIN_N)]
coefs = []
for l in range(32):
    Xm, ym, Xv, yv, Xo, yo, cache = [], [], [], [], [], [], []
    for t in range(TRAIN_N):
        W = nets[t][0]
        m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(*states[t], W[l])
        k3, k4, kiij = [np.asarray(v, dtype=np.float64) for v in prb[t][l]]
        Fm = expand(base_mean_features(a, sig_pre, k3, k4))
        Fv = expand(base_var_features(a, sig_pre, k3, k4))
        Fo = tcross_feats(mu_pre, sig_pre, Spre, kiij, a)
        cache.append((m_hat, S_hat, Fm, Fv, Fo))
        tm = atl[t]["mean"][l].astype(np.float64)
        tS = atl[t]["M11_31"][l].astype(np.float64) - np.outer(tm, tm)
        Xm.append(Fm); ym.append(tm - m_hat)
        Xv.append(Fv); yv.append(np.diag(tS) - np.diag(S_hat))
        iu = np.triu_indices(256, k=1)
        Xo.append(np.stack([f[iu] for f in Fo], axis=1)); yo.append((tS - S_hat)[iu])
    Am = ridge_fit(np.concatenate(Xm), np.concatenate(ym), RIDGE)
    Av = ridge_fit(np.concatenate(Xv), np.concatenate(yv), RIDGE)
    Ao, *_ = np.linalg.lstsq(np.concatenate(Xo), np.concatenate(yo), rcond=None)
    coefs.append((Am, Av, Ao))
    for t in range(TRAIN_N):
        m_hat, S_hat, Fm, Fv, Fo = cache[t]
        K1 = m_hat + Fm @ Am
        K2 = S_hat + Ao[0] * Fo[0] + Ao[1] * Fo[1]
        K2[np.diag_indices(256)] = np.diag(S_hat) + Fv @ Av
        states[t] = (K1, K2)
    if l in (0, 15, 31):
        r = np.mean([np.mean((states[t][0] - atl[t]['mean'][l].astype(np.float64)) ** 2) for t in range(TRAIN_N)])
        print(f"layer {l+1}: train mean-mse {r:.3e} ({time.time()-t0:.0f}s)", flush=True)

val = []
for v in range(TRAIN_N, TOTAL):
    W = nets[v][0]
    m, S = np.zeros(256), np.eye(256)
    for l in range(32):
        m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(m, S, W[l])
        k3, k4, kiij = [np.asarray(x, dtype=np.float64) for x in prb[v][l]]
        Am, Av, Ao = coefs[l]
        Fo = tcross_feats(mu_pre, sig_pre, Spre, kiij, a)
        m = m_hat + expand(base_mean_features(a, sig_pre, k3, k4)) @ Am
        S = S_hat + Ao[0] * Fo[0] + Ao[1] * Fo[1]
        S[np.diag_indices(256)] = np.diag(S_hat) + expand(base_var_features(a, sig_pre, k3, k4)) @ Av
    truth = atl[v]["mean"][31].astype(np.float64)
    val.append(float(np.mean((np.maximum(m, 0) - truth) ** 2)))
    print(f"val net {v}: {val[-1]:.3e}", flush=True)
print(f"\n=== v6 {MODE} TRAIN_N={TRAIN_N}: val {np.mean(val):.3e} med {np.median(val):.3e} ===")
print("refs: linear 40-net (v5-port): 5.21e-6")
print(f"total {time.time()-t0:.0f}s")
