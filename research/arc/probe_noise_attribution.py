"""Which probed cumulant (k3, k4, kiij) drives estimator_chain's 58% noise share?

probe_noise_share.py established that 58% of the deployed estimator's final raw
MSE is MC-probe sampling noise. The estimator probes three cumulant fields per
layer -- k3 (W,), k4 (W,), and kiij (W, W) -- and a noise-reduction effort
should target whichever one dominates the final variance.

Method: a faithful replica of Estimator.predict() that takes the probed
cumulants as arguments instead of computing them inline (verified BIT-EXACT
against the real predict() before any attribution runs -- the replica is
rejected outright if it drifts). Then, per net, vary ONE cumulant source
across probe seeds while holding the other two fixed at a common seed, and
measure the across-seed variance of the final prediction. Repeat per source.
The all-varying variance is also reported; sources need not sum exactly to it
(interactions), but the main effects tell us where to aim.

Local full-split nets only; no locked IDs, no fitting, no submission artifact.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "moment_chain"))

from estimator_baseline_gate import _install_estimator_chain_stubs

_install_estimator_chain_stubs()
import estimator_chain  # noqa: E402

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)
_N_PROBE = estimator_chain._N_PROBE
_K_H = estimator_chain._K_H
_SQ2PI = estimator_chain._SQ2PI
_LC = estimator_chain._LC
_phi = estimator_chain._phi
_Phi = estimator_chain._Phi


def probe_cumulants(weights: np.ndarray, seed: int) -> tuple[list, list, list]:
    """Bit-exact replica of Estimator.predict()'s probe loop."""
    w = weights.shape[1]
    rng = np.random.default_rng(int(seed) or 0)
    x = rng.standard_normal((_N_PROBE, w))
    k3s, k4s, kiijs = [], [], []
    for l in range(weights.shape[0]):
        z = x @ weights[l]
        mu = np.sum(z, axis=0) / _N_PROBE
        zc = z - mu
        zc2 = zc * zc
        s2 = np.sum(zc2, axis=0) / _N_PROBE
        k3s.append(np.sum(zc2 * zc, axis=0) / _N_PROBE)
        k4s.append(np.sum(zc2 * zc2, axis=0) / _N_PROBE - 3.0 * s2 * s2)
        kiijs.append(np.transpose(zc2) @ zc / _N_PROBE)
        x = np.maximum(z, 0.0)
    return k3s, k4s, kiijs


def chain_with_cumulants(weights: np.ndarray, k3s: list, k4s: list, kiijs: list) -> np.ndarray:
    """Bit-exact replica of Estimator.predict()'s chain, with injected cumulants."""
    w = weights.shape[1]
    depth = weights.shape[0]
    eye = np.eye(w)
    m = np.zeros(w)
    S = np.eye(w)
    layer_means = []
    for l in range(depth):
        W = weights[l]
        mu = m @ W
        Spre = np.transpose(W) @ S @ W
        var = np.clip(np.sum(Spre * eye, axis=0), 1e-30, None)
        sig = np.sqrt(var)
        a = mu / sig
        pa = _phi(a)
        Pa = _Phi(a)
        rho = np.clip(Spre / np.outer(sig, sig), -0.9999, 0.9999)
        c0 = pa + a * Pa
        m_hat = sig * c0
        coeffs = [c0, Pa, pa / 2.0]
        He_prev = np.ones(w)
        He_cur = -a
        fact = 2.0
        for k in range(3, _K_H + 1):
            fact *= k
            coeffs.append(He_cur * pa / fact)
            He_prev, He_cur = He_cur, (-a) * He_cur - (k - 2) * He_prev
        S_hat = np.zeros((w, w))
        rk = rho
        for k in range(1, _K_H + 1):
            ck = coeffs[k]
            S_hat = S_hat + np.outer(ck, ck) * rk
            rk = rk * rho
        S_hat = S_hat * np.outer(sig, sig)
        d_exact = np.clip(var * ((1.0 + a * a) * Pa + a * pa) - m_hat * m_hat, 1e-30, None)
        k3, k4, kiij = k3s[l], k4s[l], kiijs[l]
        cm3 = -(k3 / 6.0) * (a * pa / var)
        cm4 = (k4 / 24.0) * (pa * (a * a - 1.0) / (sig * var))
        fm = (cm3, cm4, pa * sig, a * pa * sig, a * a * pa * sig,
              cm3 * a, cm4 * a, (k3 / var) * pa)
        cv0 = k3 * pa / (3.0 * sig) - k4 * a * pa / (12.0 * var)
        fv = (cv0, var * pa, var * a * pa, var * a * a * pa,
              k3 * pa / sig, k4 * pa / var)
        s_cond = np.clip(np.outer(np.ones(w), sig) * np.sqrt(np.clip(1.0 - rho * rho, 1e-12, None)), 1e-30, None)
        m_cond0 = np.outer(np.ones(w), mu) - rho * np.outer(a, sig)
        G = np.outer(pa / sig, np.ones(w)) * _Phi(m_cond0 / s_cond)
        KG = kiij * G
        T1 = 0.5 * (KG + np.transpose(KG))
        Am, Av, Ao = _LC[l] if l < 32 else _LC[-1]
        dm = np.zeros(w)
        for c, f in zip(Am, fm):
            dm = dm + c * f
        dv = np.zeros(w)
        for c, f in zip(Av, fv):
            dv = dv + c * f
        m = m_hat + dm
        S = S_hat + Ao[0] * T1 + Ao[1] * (T1 * rho)
        dnew = d_exact + dv
        S = S * (1.0 - eye) + eye * np.clip(dnew, 1e-30, None)
        layer_means.append(np.maximum(m, 0.0))
    return np.stack(layer_means, axis=0)


class _LocalMLP:
    def __init__(self, weights: np.ndarray, seed: int):
        self.weights = weights
        self.width = weights.shape[1]
        self.depth = weights.shape[0]
        self.seed = seed


def verify_replica(weights: np.ndarray, seed: int) -> None:
    """Replica must be bit-exact against the real predict(); abort otherwise."""
    real = np.asarray(estimator_chain.Estimator().predict(_LocalMLP(weights, seed), budget=0))
    k3s, k4s, kiijs = probe_cumulants(weights, seed)
    ours = chain_with_cumulants(weights, k3s, k4s, kiijs)
    worst = float(np.max(np.abs(real - ours)))
    if worst != 0.0:
        raise AssertionError(f"replica is not bit-exact: max abs diff {worst:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=10)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("research/arc/probe_noise_attribution_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.n_nets + 10) if not 800 <= i <= 809][: args.n_nets]
    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "weights"], filter=pc.field("mlp_id").isin(net_ids)
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    first_weights = np.asarray(table.column("weights")[rows[net_ids[0]]].as_py(), dtype=np.float64)
    verify_replica(first_weights, seed=12345)
    print("replica verified bit-exact against Estimator.predict()", flush=True)

    sources = ("k3", "k4", "kiij")
    per_net = []
    for mlp_id in net_ids:
        weights = np.asarray(table.column("weights")[rows[mlp_id]].as_py(), dtype=np.float64)
        seeds = [50_000 + 31 * k + mlp_id for k in range(args.n_seeds)]
        probes = {s: probe_cumulants(weights, s) for s in seeds}
        base = probes[seeds[0]]

        variances = {}
        for src_idx, src in enumerate(sources):
            finals = []
            for s in seeds:
                injected = [base[0], base[1], base[2]]
                injected[src_idx] = probes[s][src_idx]
                finals.append(chain_with_cumulants(weights, *injected)[-1])
            finals = np.stack(finals)
            variances[src] = float(np.mean(finals.var(axis=0, ddof=1)))

        finals_all = np.stack([chain_with_cumulants(weights, *probes[s])[-1] for s in seeds])
        variances["all"] = float(np.mean(finals_all.var(axis=0, ddof=1)))

        per_net.append({"mlp_id": mlp_id, **variances})
        shares = {s: variances[s] / max(variances["all"], 1e-30) for s in sources}
        print(
            f"net {mlp_id}: all={variances['all']:.3e} | "
            + " ".join(f"{s}={variances[s]:.3e} ({shares[s]:.0%})" for s in sources),
            flush=True,
        )

    summary = {"n_nets": len(per_net), "n_seeds": args.n_seeds}
    for key in (*sources, "all"):
        summary[f"mean_variance_{key}"] = float(np.mean([r[key] for r in per_net]))
    for src in sources:
        summary[f"share_{src}"] = summary[f"mean_variance_{src}"] / summary["mean_variance_all"]
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
