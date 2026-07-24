"""Probe-noise share of estimator_chain.py's final raw MSE.

The K3 substitution test (moment_chain/estimator_k3_substitution_test.py)
showed a ~3.4x one-step headroom if the estimator's MC-probed k3 were
noise-free. This diagnostic asks whether that headroom transfers to the
graded score at all: run the REAL submitted estimator (imported unmodified,
grader deps stubbed) on local full-split nets with several probe seeds per
net, and decompose the final-layer MSE into

  total   = bias^2 (mean-over-seeds prediction vs truth)  +  probe variance

If the variance share is small, probe noise is not what's holding the score
at raw ~5.9e-6 and the probe-noise-reduction avenue is dead. No locked IDs,
no fitting, no submission artifact.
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

from estimator_baseline_gate import _install_estimator_chain_stubs

_install_estimator_chain_stubs()
import estimator_chain  # noqa: E402

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)


class LocalMLP:
    def __init__(self, weights: np.ndarray, seed: int):
        self.weights = weights
        self.width = weights.shape[1]
        self.depth = weights.shape[0]
        self.seed = seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=6)
    parser.add_argument("--first-id", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("research/arc/probe_noise_share_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.first_id, args.first_id + args.n_nets + 10) if not 800 <= i <= 809]
    net_ids = net_ids[: args.n_nets]

    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "mlp_seed", "weights", "final_means"],
        filter=pc.field("mlp_id").isin(net_ids),
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    per_net = []
    t_start = time.time()
    for mlp_id in net_ids:
        i = rows[mlp_id]
        weights = np.asarray(table.column("weights")[i].as_py(), dtype=np.float64)
        truth = np.asarray(table.column("final_means")[i].as_py(), dtype=np.float64)
        grader_seed = int(table.column("mlp_seed")[i].as_py())

        predictions = []
        grader_mse = None
        for k in range(args.n_seeds):
            seed = grader_seed if k == 0 else 100_000 + 7919 * k + mlp_id
            est = estimator_chain.Estimator()
            pred = np.asarray(est.predict(LocalMLP(weights, seed), budget=0))[-1]
            predictions.append(pred)
            if k == 0:
                grader_mse = float(np.mean((pred - truth) ** 2))
        preds = np.stack(predictions)

        mean_pred = preds.mean(axis=0)
        bias_sq = float(np.mean((mean_pred - truth) ** 2))
        # unbiased per-neuron variance across seeds, averaged over neurons
        noise_var = float(np.mean(preds.var(axis=0, ddof=1)))
        per_seed_mse = [float(np.mean((p - truth) ** 2)) for p in preds]

        per_net.append(
            {
                "mlp_id": mlp_id,
                "grader_seed_mse": grader_mse,
                "mean_per_seed_mse": float(np.mean(per_seed_mse)),
                "bias_sq": bias_sq,
                "probe_noise_variance": noise_var,
                "noise_share_of_total": noise_var / max(np.mean(per_seed_mse), 1e-30),
            }
        )
        print(
            f"net {mlp_id}: total={np.mean(per_seed_mse):.3e} bias^2={bias_sq:.3e} "
            f"noise={noise_var:.3e} share={noise_var / np.mean(per_seed_mse):.1%}",
            flush=True,
        )

    totals = np.array([r["mean_per_seed_mse"] for r in per_net])
    biases = np.array([r["bias_sq"] for r in per_net])
    noises = np.array([r["probe_noise_variance"] for r in per_net])
    # The K-seed mean prediction still carries noise/K, so the raw bias_sq
    # overestimates the true systematic floor by noise/K. Corrected, the
    # decomposition closes exactly: bias_true + noise = total.
    bias_true = biases.mean() - noises.mean() / args.n_seeds
    summary = {
        "n_nets": len(per_net),
        "n_seeds": args.n_seeds,
        "mean_total_mse": float(totals.mean()),
        "mean_bias_sq_raw": float(biases.mean()),
        "mean_bias_sq_corrected": float(bias_true),
        "mean_probe_noise_variance": float(noises.mean()),
        "aggregate_noise_share": float(noises.mean() / totals.mean()),
        "best_case_mse_if_noise_free": float(bias_true),
        "wall_seconds": time.time() - t_start,
    }
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
