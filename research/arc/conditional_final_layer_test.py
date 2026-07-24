"""Conditional (Rao-Blackwellized) final layer for the graded QMC sampler.

radiant-allomancer's Phase-1 write-up (submission 317660, forum topic 18085)
closes the final layer analytically -- E[ReLU(z)] = mu*Phi(alpha) + sigma*phi(alpha)
from the layer-31 sample moments, plus sample-cumulant Edgeworth terms -- instead
of averaging relu(z) samples. Our graded-best sampler (#314550,
`starterkit/estimator_n8192.py`) takes the plain sample mean. This tests whether
the conditional close helps OUR estimator, using its exact Sobol stream and
forward pass (module imported unmodified with fnp stubbed to numpy), on local
full-split nets against ground-truth final_means.

Estimators compared from ONE shared forward pass per net (paired, same samples):
  sample_mean   mean(relu(z))                        [deployed #314550]
  rg            rectified-Gaussian from (mu, sigma) of z
  rg_k3         + third-cumulant Edgeworth mean term
  rg_k3k4       + fourth-cumulant term
Note our own prior finding: QMC point sets estimate higher central moments
WORSE than iid MC (Sobol-probe negative, FINDINGS.md) -- so the k3/k4 variants
may hurt even if `rg` helps. All variants share FLOPs to leading order (the
final matmul dominates; moment computation is elementwise).

Local science only; no submission artifact. No locked IDs.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "moment_chain"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "starterkit"))

from estimator_baseline_gate import _install_estimator_chain_stubs

_install_estimator_chain_stubs()
import estimator_n8192 as qmc  # noqa: E402 - the deployed module, unmodified

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)
SQ2PI = np.sqrt(2.0 * np.pi)


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def Phi(x):
    from math import erf

    return 0.5 * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=100)
    parser.add_argument("--first-id", type=int, default=100, help="Skip 0-49 (fit/val history) by default")
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=Path("research/arc/conditional_final_layer_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.first_id, args.first_id + args.n_nets + 10) if not 800 <= i <= 809]
    net_ids = net_ids[: args.n_nets]
    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "weights", "final_means"], filter=pc.field("mlp_id").isin(net_ids)
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    # The deployed estimator's own Sobol uniforms and ppf, verbatim.
    width = 256
    uniforms = qmc._build_uniforms(width, args.n)
    x0 = qmc._ppf_fnp(np.asarray(uniforms))

    variants = ("sample_mean", "rg", "rg_k3", "rg_k3k4")
    per_net = []
    t0 = time.time()
    for mlp_id in net_ids:
        i = rows[mlp_id]
        weights = np.asarray(table.column("weights")[i].as_py(), dtype=np.float64)
        truth = np.asarray(table.column("final_means")[i].as_py(), dtype=np.float64)

        x = x0
        for l in range(weights.shape[0] - 1):
            x = np.maximum(x @ weights[l], 0.0)
        z = x @ weights[-1]

        mu = z.mean(axis=0)
        zc = z - mu
        s2 = (zc * zc).mean(axis=0)
        sig = np.sqrt(np.clip(s2, 1e-30, None))
        k3 = (zc**3).mean(axis=0)
        k4 = (zc**4).mean(axis=0) - 3.0 * s2 * s2
        a = mu / sig
        pa = phi(a)
        Pa = Phi(a)

        estimates = {
            "sample_mean": np.maximum(z, 0.0).mean(axis=0),
            "rg": sig * pa + mu * Pa,
        }
        cm3 = -(k3 / 6.0) * (a * pa / s2)
        cm4 = (k4 / 24.0) * (pa * (a * a - 1.0) / (sig * s2))
        estimates["rg_k3"] = estimates["rg"] + cm3
        estimates["rg_k3k4"] = estimates["rg_k3"] + cm4

        record = {"mlp_id": mlp_id}
        for name in variants:
            record[name] = float(np.mean((estimates[name] - truth) ** 2))
        per_net.append(record)
        if len(per_net) % 20 == 0:
            done = len(per_net)
            print(
                f"{done} nets ({time.time()-t0:.0f}s): "
                + " ".join(f"{v}={np.mean([r[v] for r in per_net]):.3e}" for v in variants),
                flush=True,
            )

    summary = {"n_nets": len(per_net), "n_samples": args.n, "first_id": args.first_id}
    base = np.array([r["sample_mean"] for r in per_net])
    for name in variants:
        vals = np.array([r[name] for r in per_net])
        deltas = vals - base
        summary[f"mean_mse_{name}"] = float(vals.mean())
        summary[f"ratio_{name}"] = float(vals.mean() / base.mean())
        if name != "sample_mean":
            summary[f"paired_delta_{name}"] = float(deltas.mean())
            summary[f"paired_delta_sem_{name}"] = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
            summary[f"wins_{name}"] = int((vals < base).sum())
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"wrote {args.output} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
