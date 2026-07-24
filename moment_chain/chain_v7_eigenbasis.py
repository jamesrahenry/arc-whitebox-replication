"""Test the untested lever flagged in WRITEUP.md sec3/6: covariance-eigenbasis-parameterized
corrections. The v4-v6 stabilizer's off-diagonal correction (Fo/Ao in chain_port_refit.py) is
two hand-derived global features (T1, T1*rho) built from the theoretical cross-cumulant term.
The rocks-in-the-river diagnostic (FINDINGS.md) found the true residual third-cumulant mass is
concentrated in the TOP eigendirections of the analytic pre-activation covariance (k=32: 72%,
k=64: 88%) -- but that diagnostic never fed a correction back into the chain. This script adds
two ADDITIONAL off-diagonal correction features built by reconstructing a rank-K_EIG covariance
term from the probe's own projected 3rd/4th cumulants in that eigenbasis, alongside (not instead
of) the existing T1/T1*rho features, and fits/evaluates on the exact same net split and probe
budget as chain_port_refit.py for an apples-to-apples comparison against its 5.2e-6 held-out
number.

Usage: uv run python chain_v7_eigenbasis.py [TRAIN_N] [VAL_N] [N_PROBE] [K_HERMITE] [K_EIG]
"""
import glob, sys, time, base64, struct
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

TRAIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
VAL_N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
N_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
K_H = int(sys.argv[4]) if len(sys.argv) > 4 else 10
K_EIG = int(sys.argv[5]) if len(sys.argv) > 5 else 32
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


def hermite_coeffs(a, K):
    out = [phi(a) + a * Phi(a), Phi(a)]
    He_prev = np.ones_like(a); He_cur = -a; fact = 2.0
    out.append(He_prev * phi(a) / fact)
    for k in range(3, K + 1):
        fact *= k
        out.append(He_cur * phi(a) / fact)
        He_prev, He_cur = He_cur, (-a) * He_cur - (k - 2) * He_prev
    return out


def step_np(m_act, S_act, W, K=K_H):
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
    d = var * ((1 + a * a) * Phi(a) + a * phi(a)) - m_post ** 2
    S_post[np.diag_indices(len(mu))] = np.clip(d, 1e-30, None)
    return m_post, S_post, mu, sig, Spre, a


def probe_raw(W, n_probe, seed):
    """Like chain_port_refit.probe_cumulants but ALSO keeps centered pre-relu samples
    per layer (needed to project onto the per-layer analytic eigenbasis at fit time)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, 256))
    out = []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0); zc = (z - mu).astype(np.float32)
        s2 = (zc.astype(np.float64) ** 2).mean(0)
        k3 = (zc.astype(np.float64) ** 3).mean(0)
        k4 = (zc.astype(np.float64) ** 4).mean(0) - 3 * s2 ** 2
        kiij = zc.astype(np.float64).T @ zc.astype(np.float64) / n_probe  # E[zc_i zc_j] actually 2nd; kept for parity
        kiij3 = (zc.astype(np.float64) ** 2).T @ zc.astype(np.float64) / n_probe  # E[zc_i^2 zc_j]
        out.append((k3, k4, kiij3, zc))
        x = np.maximum(z, 0.0)
    return out


def mean_features(a, sig, k3, k4):
    pa = phi(a)
    c3 = -(k3 / 6.0) * (a * pa / sig ** 2)
    c4 = (k4 / 24.0) * (pa * (a * a - 1) / sig ** 3)
    return np.stack([c3, c4, pa * sig, a * pa * sig, a * a * pa * sig,
                     c3 * a, c4 * a, (k3 / sig ** 2) * pa], axis=1)


def var_features(a, sig, k3, k4):
    pa = phi(a)
    cm2 = k3 * pa / (3 * sig) - k4 * a * pa / (12 * sig ** 2)
    return np.stack([cm2, sig ** 2 * pa, sig ** 2 * a * pa, sig ** 2 * a * a * pa,
                     k3 * pa / sig, k4 * pa / sig ** 2], axis=1)


def tcross_feats(mu_pre, sig_pre, Spre, kiij, a):
    rho = np.clip(Spre / np.outer(sig_pre, sig_pre), -0.999, 0.999)
    s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
    m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
    G = (phi(a)[:, None] / sig_pre[:, None]) * Phi(m_cond0 / s_cond)
    T1 = 0.5 * (kiij * G + (kiij * G).T)
    return [T1, T1 * rho]


def eig_feats(Spre, zc, k_eig):
    """Rank-k_eig reconstruction of a covariance term from the probe's OWN 3rd/4th
    cumulants projected onto the top-k eigenbasis of the analytic pre-activation
    covariance -- the lever WRITEUP.md sec3 flags as untested. Returns two 256x256
    matrices (Fe3, Fe4), analogous in role to tcross_feats' (T1, T1*rho): fixed
    per-(net,layer) feature matrices, fit with a single scalar coefficient per layer
    via the same lstsq call as the existing off-diagonal features."""
    evals, V = np.linalg.eigh(Spre)          # ascending
    evals, V = evals[::-1], V[:, ::-1]
    Vk = V[:, :k_eig]
    p = zc.astype(np.float64) @ Vk            # (n_probe, k_eig) projected samples
    k3p = (p ** 3).mean(0)                     # (k_eig,)
    v2p = (p ** 2).mean(0)
    k4p = (p ** 4).mean(0) - 3 * v2p ** 2
    Fe3 = (Vk * k3p[None, :]) @ Vk.T            # sum_i v_i v_i^T * kappa3_proj[i]
    Fe4 = (Vk * k4p[None, :]) @ Vk.T
    return [Fe3, Fe4]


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


def main():
    nets = load_nets(TRAIN_N + VAL_N)
    atl, prb = [], []
    t0 = time.time()
    for idx, (W, official_fm) in enumerate(nets):
        atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
        assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
        atl.append({"mean": atlas["mean"].astype(np.float64), "M11": atlas["M11"].astype(np.float64)})
        prb.append(probe_raw(W, N_PROBE, seed=1000 + idx))
    print(f"loaded {len(nets)} nets, probe {N_PROBE}, K_H {K_H}, K_EIG {K_EIG} ({time.time()-t0:.0f}s)", flush=True)

    def build_fo(mode, mu_pre, sig_pre, Spre, kiij, a, zc):
        base = tcross_feats(mu_pre, sig_pre, Spre, kiij, a)
        eig = eig_feats(Spre, zc, K_EIG)
        if mode == "base":
            return base
        if mode == "eig_add":
            return base + eig
        if mode == "eig_only":
            return eig
        raise ValueError(mode)

    def fit(mode):
        states = [(np.zeros(256), np.eye(256)) for _ in range(TRAIN_N)]
        coefs = []
        for l in range(32):
            Xm, ym, Xv, yv, Xo, yo, cache = [], [], [], [], [], [], []
            for t in range(TRAIN_N):
                W = nets[t][0]
                m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(*states[t], W[l])
                k3, k4, kiij, zc = prb[t][l]
                Fm = mean_features(a, sig_pre, k3, k4)
                Fv = var_features(a, sig_pre, k3, k4)
                Fo = build_fo(mode, mu_pre, sig_pre, Spre, kiij, a, zc)
                cache.append((m_hat, S_hat, Fm, Fv, Fo))
                tm = atl[t]["mean"][l]
                tS = atl[t]["M11"][l] - np.outer(tm, tm)
                Xm.append(Fm); ym.append(tm - m_hat)
                Xv.append(Fv); yv.append(np.diag(tS) - np.diag(S_hat))
                iu = np.triu_indices(256, k=1)
                Xo.append(np.stack([f[iu] for f in Fo], axis=1)); yo.append((tS - S_hat)[iu])
            Am, *_ = np.linalg.lstsq(np.concatenate(Xm), np.concatenate(ym), rcond=None)
            Av, *_ = np.linalg.lstsq(np.concatenate(Xv), np.concatenate(yv), rcond=None)
            Ao, *_ = np.linalg.lstsq(np.concatenate(Xo), np.concatenate(yo), rcond=None)
            coefs.append((Am, Av, Ao))
            for t in range(TRAIN_N):
                m_hat, S_hat, Fm, Fv, Fo = cache[t]
                K1 = m_hat + Fm @ Am
                K2 = S_hat + sum(Ao[i] * Fo[i] for i in range(len(Fo)))
                K2[np.diag_indices(256)] = np.diag(S_hat) + Fv @ Av
                states[t] = (K1, K2)
            if l in (0, 15, 31):
                r = np.mean([np.mean((states[t][0] - atl[t]['mean'][l]) ** 2) for t in range(TRAIN_N)])
                print(f"  [{mode}] layer {l+1}: train mean-mse {r:.3e} ({time.time()-t0:.0f}s)", flush=True)
        return coefs

    def run_corrected(coefs, mode, W, probe):
        m, S = np.zeros(256), np.eye(256)
        for l in range(32):
            m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(m, S, W[l])
            k3, k4, kiij, zc = probe[l]
            Am, Av, Ao = coefs[l]
            Fo = build_fo(mode, mu_pre, sig_pre, Spre, kiij, a, zc)
            m = m_hat + mean_features(a, sig_pre, k3, k4) @ Am
            S = S_hat + sum(Ao[i] * Fo[i] for i in range(len(Fo)))
            S[np.diag_indices(256)] = np.diag(S_hat) + var_features(a, sig_pre, k3, k4) @ Av
        return m

    results = {}
    for mode in ("base", "eig_add", "eig_only"):
        label = {"base": "baseline (T1, T1*rho only)",
                  "eig_add": "WITH eigenbasis features added",
                  "eig_only": "eigenbasis features ONLY (drop T1, T1*rho)"}[mode]
        print(f"\n=== fitting: {label} ===", flush=True)
        coefs = fit(mode)
        val = []
        for v in range(TRAIN_N, TRAIN_N + VAL_N):
            est = run_corrected(coefs, mode, nets[v][0], prb[v])
            val.append(float(np.mean((est - atl[v]["mean"][31]) ** 2)))
        val = np.array(val)
        results[mode] = val
        print(f"=== {label}: val mean {val.mean():.3e} median {np.median(val):.3e} "
              f"std {val.std():.3e} sem {val.std()/np.sqrt(len(val)):.2e} ({time.time()-t0:.0f}s) ===")

    base_val = results["base"]
    for mode in ("eig_add", "eig_only"):
        diff = base_val - results[mode]
        print(f"\npaired improvement (base - {mode}), n={len(diff)}: mean {diff.mean():.3e} "
              f"sem {diff.std()/np.sqrt(len(diff)):.2e}")


if __name__ == "__main__":
    main()
