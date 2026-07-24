"""Locked no-fit gate for the analytic CP (1,1,2) K3 source.

Asks whether the Gaussian Hermite source retained by the old v5 CP chain aligns
with true next-preactivation K3 transport, feeding it the true PRE-ReLU input to
the ReLU it is meant to model. It does not fit or export coefficients.

`data["mu"][layer]` / `data["Sig"][layer]` in the k3-tensor npz are layer
`layer`'s own POST-ReLU statistics (this is confirmed by `closure_metrics` in
`full_k3_carrier_eval.py`, which maps them *forward* through `weights[layer+1]`
to get pre-ReLU-(layer+1) stats). The Hermite source for the ReLU that
*generates* `k3t[layer]` needs that ReLU's own PRE-ReLU input, i.e. layer
`layer - 1`'s post-ReLU stats mapped through `weights[layer]` -- not
`data["mu"][layer]`/`data["Sig"][layer]` directly, which is what an earlier
version of this script used by mistake.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from full_k3_carrier_eval import contract_output_block, download_pair, load_mlp, relative_cross_error


SQ2PI = np.sqrt(2.0 * np.pi)


def phi(value: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * value * value) / SQ2PI


def Phi(value: np.ndarray) -> np.ndarray:
    import math

    return 0.5 * (1.0 + np.vectorize(math.erf)(value / np.sqrt(2.0)))


def cp_source_transport(mean: np.ndarray, covariance: np.ndarray, weights: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Transport the separable (1,1,2) Hermite source through the next weights.

    This is the first CP term from `research/arc/v5_chain.py`: one curvature leg
    (2*a2) and two linear-correlation legs (a1*rho), symmetrized over all legs.
    It intentionally excludes pair-plane and transmitted-origin terms.
    """
    std = np.sqrt(np.clip(np.diag(covariance), 1e-30, None))
    alpha = mean / std
    a1 = std * Phi(alpha)
    a2 = std * phi(alpha) / 2.0
    rho = covariance / np.outer(std, std)
    linear = a1[:, None] * rho
    selected = weights[:, columns]
    hub = selected.T * (2.0 * a2)[None, :]
    legs = selected.T @ linear
    return (
        np.einsum("is,js,ks->ijk", hub, legs, legs, optimize=True)
        + np.einsum("is,js,ks->ijk", legs, hub, legs, optimize=True)
        + np.einsum("is,js,ks->ijk", legs, legs, hub, optimize=True)
    )


def pre_relu_stats(data: np.lib.npyio.NpzFile, weights: np.ndarray, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """True pre-ReLU-`layer` (mean, covariance): layer-1's post-ReLU stats mapped through weights[layer]."""
    mu_prev = data["mu"][layer - 1]
    Sig_prev = data["Sig"][layer - 1]
    Wn = weights[layer]
    return mu_prev @ Wn, Wn.T @ Sig_prev @ Wn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800")
    parser.add_argument("--layers", default="8")
    parser.add_argument("--output-width", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-source-cache"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/analytic_k3_source_gate.json"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    ids = [int(value) for value in args.ids.split(",")]
    layers = [int(value) for value in args.layers.split(",")]
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("Only the locked published IDs 800-809 are permitted")
    if any(layer < 1 or layer >= 31 for layer in layers):
        raise ValueError("Layers must be in [1, 30]: layer 0 has no published pre-ReLU-0 source in this dataset")

    columns = np.linspace(0, 255, args.output_width, dtype=np.int64)
    report: dict[str, object] = {
        "policy": "locked IDs only; no fitting or estimator export",
        "ids": ids,
        "layers": layers,
        "results": {},
    }
    for mlp_id in ids:
        weights, _ = load_mlp(mlp_id)
        path_a, path_b = download_pair(mlp_id, args.cache_dir)
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            per_layer = {}
            for layer in layers:
                truth_a = contract_output_block(data_a["k3t"][layer], weights[layer + 1], columns)
                truth_b = contract_output_block(data_b["k3t"][layer], weights[layer + 1], columns)
                pre_mu, pre_Sig = pre_relu_stats(data_a, weights, layer)
                source = cp_source_transport(pre_mu, pre_Sig, weights[layer + 1], columns)
                scale = float(np.dot(source.ravel(), truth_b.ravel()) / max(np.dot(source.ravel(), source.ravel()), 1e-30))
                per_layer[str(layer)] = {
                    "source_to_truth_cosine": float(
                        np.dot(source.ravel(), truth_b.ravel())
                        / np.sqrt(np.dot(source.ravel(), source.ravel()) * np.dot(truth_b.ravel(), truth_b.ravel()))
                    ),
                    "source_optimal_scale": scale,
                    "source_cross_relative_error": relative_cross_error(scale * source, truth_b),
                    "truth_a_b_relative_error": relative_cross_error(truth_a, truth_b),
                }
        report["results"][str(mlp_id)] = per_layer
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"checkpointed ID {mlp_id}", flush=True)
        if args.cleanup:
            shutil.rmtree(args.cache_dir / "k3t", ignore_errors=True)


if __name__ == "__main__":
    main()
