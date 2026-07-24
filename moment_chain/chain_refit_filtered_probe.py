"""Refit the stabilizer with a Wiener-filtered probe: does filter+refit beat raw?

research/arc established: 58% of estimator_chain.py's final raw MSE is probe
noise; a coherent denoise ceiling of 0.58x exists; but shrinkage filtering
with FROZEN coefficients doubles the MSE (bias compounds through the
recursion, and the fitted stack is calibrated to an unbiased input). The one
remaining exploitation path is refitting the coefficients jointly with the
filtered probe. This script runs that experiment under the exact protocol of
`chain_port_refit.py` (same portable step, same 40-train/10-val split, same
atlas targets, same probe seeds -- paired comparison):

  control    raw probe features, refit          (reproduces the deployed fit)
  filtered   Wiener-filtered probe substituted  (coefficients adapt to bias)
  augmented  raw + filtered features together   (per-layer lstsq picks blend)

The filter is the self-calibrating split-probe design from
`research/arc/probe_wiener_filter.py` (cross-checked against it bit-for-bit
on one net before fitting). Filter gains come from the probe itself; all
coefficient fitting uses train nets 0-39 only. Val nets 40-49 are the same
ten used for the published 5.2e-6 reference.

Step/feature/fit functions are copied verbatim from chain_port_refit.py
(which executes its fit at import time and therefore cannot be imported).
"""

import glob
import json
import sys
import time
from math import erf  # noqa: F401 - parity with chain_port_refit.py imports
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TRAIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
VAL_N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
N_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
K_H = int(sys.argv[4]) if len(sys.argv) > 4 else 10
N_BINS = 24
SQ2PI = np.sqrt(2 * np.pi)

DATA_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026/snapshots/*/data/full-*.parquet")
ATLAS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--keenanpepper--arc-whestbench-higher-moments-2026/snapshots/*/full/mlp_%05d.npz")


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def Phi(x):
    z = x / np.sqrt(2.0)
    s = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-az * az)
    return 0.5 * (1.0 + s * e)


def hermite_coeffs(a, K):
    out = [phi(a) + a * Phi(a), Phi(a)]
    He_prev = np.ones_like(a)
    He_cur = -a
    fact = 2.0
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
    rho = Spre / np.outer(sig, sig)
    rho = np.clip(rho, -0.9999, 0.9999)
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


def probe_raw_and_filtered(W, n_probe, seed):
    """One probe pass (same draws as chain_port_refit.probe_cumulants), raw + filtered fields."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, 256))
    half = n_probe // 2
    raw, filt = [], []
    for l in range(32):
        z = x @ W[l]
        mu = z.mean(0)
        zc = z - mu
        zc2 = zc ** 2
        s2 = zc2.mean(0)
        k3 = (zc ** 3).mean(0)
        k4 = (zc ** 4).mean(0) - 3 * s2 ** 2
        kiij = zc2.T @ zc / n_probe
        raw.append((k3, k4, kiij))

        sig = np.sqrt(np.clip(s2, 1e-30, None))
        rho = np.clip((zc.T @ zc / n_probe) / np.outer(sig, sig), -1.0, 1.0)
        M_A = zc2[:half].T @ zc[:half] / half
        M_B = zc2[half:].T @ zc[half:] / half
        M = 0.5 * (M_A + M_B)
        scale = np.outer(s2, sig)
        A = M_A / scale
        B = M_B / scale
        bins = np.clip(((rho + 1.0) * 0.5 * N_BINS).astype(np.int64), 0, N_BINS - 1)
        flat_bins = bins.ravel()
        sig_bin = np.bincount(flat_bins, weights=(A * B).ravel(), minlength=N_BINS)
        self_bin = np.bincount(flat_bins, weights=(A * A).ravel(), minlength=N_BINS)
        count = np.clip(np.bincount(flat_bins, minlength=N_BINS).astype(np.float64), 1.0, None)
        signal = np.clip(sig_bin / count, 0.0, None)
        noise_half = np.clip(self_bin / count - signal, 1e-30, None)
        gain_bin = signal / (signal + 0.5 * noise_half)
        diag_A = np.diagonal(M_A) / np.diagonal(scale)
        diag_B = np.diagonal(M_B) / np.diagonal(scale)
        d_signal = max(float(np.mean(diag_A * diag_B)), 0.0)
        d_noise_half = max(float(np.mean(diag_A * diag_A)) - d_signal, 1e-30)
        d_gain = d_signal / (d_signal + 0.5 * d_noise_half)
        gain = gain_bin[bins]
        np.fill_diagonal(gain, d_gain)
        M_filt = M * gain

        k4_A = (zc2[:half] ** 2).mean(0) - 3 * (zc2[:half].mean(0)) ** 2
        k4_B = (zc2[half:] ** 2).mean(0) - 3 * (zc2[half:].mean(0)) ** 2
        k4_sig = max(float(np.mean(k4_A * k4_B)), 0.0)
        k4_noise_half = max(float(np.mean(k4_A * k4_A)) - k4_sig, 1e-30)
        k4_gain = k4_sig / (k4_sig + 0.5 * k4_noise_half)

        filt.append((np.diagonal(M_filt).copy(), k4 * k4_gain, M_filt))
        x = np.maximum(z, 0.0)
    return raw, filt


def mean_features(a, sig, k3, k4):
    pa = phi(a)
    c3 = -(k3 / 6.0) * (a * pa / sig ** 2)
    c4 = (k4 / 24.0) * (pa * (a * a - 1) / sig ** 3)
    return np.stack([c3, c4, pa * sig, a * pa * sig, a * a * pa * sig,
                     c3 * a, c4 * a, (k3 / sig ** 2) * pa], axis=1)


def mean_features_cumulant_only(a, sig, k3, k4):
    """The 5 cumulant-dependent mean features (for the augmented variant's twins)."""
    pa = phi(a)
    c3 = -(k3 / 6.0) * (a * pa / sig ** 2)
    c4 = (k4 / 24.0) * (pa * (a * a - 1) / sig ** 3)
    return np.stack([c3, c4, c3 * a, c4 * a, (k3 / sig ** 2) * pa], axis=1)


def var_features(a, sig, k3, k4):
    pa = phi(a)
    cm2 = k3 * pa / (3 * sig) - k4 * a * pa / (12 * sig ** 2)
    return np.stack([cm2, sig ** 2 * pa, sig ** 2 * a * pa, sig ** 2 * a * a * pa,
                     k3 * pa / sig, k4 * pa / sig ** 2], axis=1)


def var_features_cumulant_only(a, sig, k3, k4):
    """The 3 cumulant-dependent var features (for the augmented variant's twins)."""
    pa = phi(a)
    cm2 = k3 * pa / (3 * sig) - k4 * a * pa / (12 * sig ** 2)
    return np.stack([cm2, k3 * pa / sig, k4 * pa / sig ** 2], axis=1)


def tcross_feats(mu_pre, sig_pre, Spre, kiij, a):
    rho = np.clip(Spre / np.outer(sig_pre, sig_pre), -0.999, 0.999)
    s_cond = sig_pre[None, :] * np.sqrt(np.clip(1 - rho ** 2, 1e-12, None))
    m_cond0 = mu_pre[None, :] - rho * sig_pre[None, :] * a[:, None]
    G = (phi(a)[:, None] / sig_pre[:, None]) * Phi(m_cond0 / s_cond)
    T1 = 0.5 * (kiij * G + (kiij * G).T)
    return [T1, T1 * rho]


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


def build_features(variant, a, sig_pre, mu_pre, Spre, raw_l, filt_l):
    """Per-variant feature blocks for one layer of one net."""
    k3, k4, kiij = raw_l
    fk3, fk4, fkiij = filt_l
    if variant == "control":
        Fm = mean_features(a, sig_pre, k3, k4)
        Fv = var_features(a, sig_pre, k3, k4)
        Fo = tcross_feats(mu_pre, sig_pre, Spre, kiij, a)
    elif variant == "filtered":
        Fm = mean_features(a, sig_pre, fk3, fk4)
        Fv = var_features(a, sig_pre, fk3, fk4)
        Fo = tcross_feats(mu_pre, sig_pre, Spre, fkiij, a)
    elif variant == "augmented":
        Fm = np.concatenate(
            [mean_features(a, sig_pre, k3, k4), mean_features_cumulant_only(a, sig_pre, fk3, fk4)], axis=1
        )
        Fv = np.concatenate(
            [var_features(a, sig_pre, k3, k4), var_features_cumulant_only(a, sig_pre, fk3, fk4)], axis=1
        )
        Fo = tcross_feats(mu_pre, sig_pre, Spre, kiij, a) + tcross_feats(mu_pre, sig_pre, Spre, fkiij, a)
    else:
        raise ValueError(variant)
    return Fm, Fv, Fo


def fit_variant(variant, nets, atl, probes_raw, probes_filt):
    states = [(np.zeros(256), np.eye(256)) for _ in range(TRAIN_N)]
    coefs = []
    for l in range(32):
        Xm, ym, Xv, yv, Xo, yo, cache = [], [], [], [], [], [], []
        for t in range(TRAIN_N):
            W = nets[t][0]
            m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(*states[t], W[l])
            Fm, Fv, Fo = build_features(variant, a, sig_pre, mu_pre, Spre, probes_raw[t][l], probes_filt[t][l])
            cache.append((m_hat, S_hat, Fm, Fv, Fo))
            tm = atl[t]["mean"][l]
            tS = atl[t]["M11"][l] - np.outer(tm, tm)
            Xm.append(Fm)
            ym.append(tm - m_hat)
            Xv.append(Fv)
            yv.append(np.diag(tS) - np.diag(S_hat))
            iu = np.triu_indices(256, k=1)
            Xo.append(np.stack([f[iu] for f in Fo], axis=1))
            yo.append((tS - S_hat)[iu])
        Am, *_ = np.linalg.lstsq(np.concatenate(Xm), np.concatenate(ym), rcond=None)
        Av, *_ = np.linalg.lstsq(np.concatenate(Xv), np.concatenate(yv), rcond=None)
        Ao, *_ = np.linalg.lstsq(np.concatenate(Xo), np.concatenate(yo), rcond=None)
        coefs.append((Am, Av, Ao))
        for t in range(TRAIN_N):
            m_hat, S_hat, Fm, Fv, Fo = cache[t]
            K1 = m_hat + Fm @ Am
            K2 = S_hat + sum(c * f for c, f in zip(Ao, Fo))
            K2[np.diag_indices(256)] = np.diag(S_hat) + Fv @ Av
            states[t] = (K1, K2)
    return coefs


def run_corrected(variant, coefs, W, probe_raw, probe_filt):
    m, S = np.zeros(256), np.eye(256)
    for l in range(32):
        m_hat, S_hat, mu_pre, sig_pre, Spre, a = step_np(m, S, W[l])
        Fm, Fv, Fo = build_features(variant, a, sig_pre, mu_pre, Spre, probe_raw[l], probe_filt[l])
        Am, Av, Ao = coefs[l]
        m = m_hat + Fm @ Am
        S = S_hat + sum(c * f for c, f in zip(Ao, Fo))
        S[np.diag_indices(256)] = np.diag(S_hat) + Fv @ Av
    return m


def main() -> None:
    nets = load_nets(TRAIN_N + VAL_N)
    atl, probes_raw, probes_filt = [], [], []
    t0 = time.time()
    for idx, (W, official_fm) in enumerate(nets):
        atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
        assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
        atl.append({"mean": atlas["mean"].astype(np.float64), "M11": atlas["M11"].astype(np.float64)})
        raw, filt = probe_raw_and_filtered(W, N_PROBE, seed=1000 + idx)
        probes_raw.append(raw)
        probes_filt.append(filt)
    print(f"loaded {len(nets)} nets + atlas + raw/filtered probes ({time.time()-t0:.0f}s)", flush=True)

    # cross-check the inline filter against the committed research implementation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "arc"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from probe_wiener_filter import probe_filtered_cumulants

    ref_k3, ref_k4, ref_kiij = probe_filtered_cumulants(nets[0][0], 1000)
    for l in (0, 8, 31):
        assert np.array_equal(ref_k3[l], probes_filt[0][l][0]), f"filter drift at layer {l} (k3)"
        assert np.array_equal(ref_kiij[l], probes_filt[0][l][2]), f"filter drift at layer {l} (kiij)"
    print("inline filter cross-checked bit-exact against research/arc/probe_wiener_filter.py", flush=True)

    results = {"train_n": TRAIN_N, "val_n": VAL_N, "n_probe": N_PROBE, "k_h": K_H, "variants": {}}
    for variant in ("control", "filtered", "augmented"):
        t1 = time.time()
        coefs = fit_variant(variant, nets, atl, probes_raw, probes_filt)
        val = []
        for v in range(TRAIN_N, TRAIN_N + VAL_N):
            est = run_corrected(variant, coefs, nets[v][0], probes_raw[v], probes_filt[v])
            val.append(float(np.mean((est - atl[v]["mean"][31]) ** 2)))
        results["variants"][variant] = {
            "val_mse_mean": float(np.mean(val)),
            "val_mse_median": float(np.median(val)),
            "per_net": val,
            "fit_seconds": time.time() - t1,
        }
        print(
            f"{variant}: val mean {np.mean(val):.3e} med {np.median(val):.3e} ({time.time()-t1:.0f}s)",
            flush=True,
        )

    # probe-noise share on val nets for control vs the best filtered variant
    best = min(("filtered", "augmented"), key=lambda k: results["variants"][k]["val_mse_mean"])
    for variant in ("control", best):
        coefs = fit_variant(variant, nets, atl, probes_raw, probes_filt)
        noise_vars, totals = [], []
        for v in range(TRAIN_N, TRAIN_N + VAL_N):
            finals, mses = [], []
            for k in range(4):
                raw, filt = probe_raw_and_filtered(nets[v][0], N_PROBE, seed=60_000 + 23 * k + v)
                est = run_corrected(variant, coefs, nets[v][0], raw, filt)
                finals.append(est)
                mses.append(float(np.mean((est - atl[v]["mean"][31]) ** 2)))
            noise_vars.append(float(np.mean(np.stack(finals).var(axis=0, ddof=1))))
            totals.append(float(np.mean(mses)))
        results["variants"][variant]["noise_variance"] = float(np.mean(noise_vars))
        results["variants"][variant]["noise_share"] = float(np.mean(noise_vars) / np.mean(totals))
        results["variants"][variant]["val_mse_fresh_seeds"] = float(np.mean(totals))
        print(
            f"{variant} noise check: total {np.mean(totals):.3e} noise {np.mean(noise_vars):.3e} "
            f"share {np.mean(noise_vars)/np.mean(totals):.1%}",
            flush=True,
        )

    out = Path(__file__).with_name("chain_refit_filtered_probe_results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out} (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
