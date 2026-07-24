"""Criterion 3: does the combined carrier survive self-propagated (non-oracle) stats?

`full_k3_combined_source_gate.py` feeds the origin construction the locked
IDs' own published exact pre-ReLU mean/covariance (`pre_relu_stats`) -- fine
under the leakage policy (nothing is fit), but not something a real submission
has for an arbitrary challenge net. A real estimator only has the true weights
and must propagate (mu, Sig) itself, layer by layer, accumulating whatever
closure error that produces.

This script replaces the oracle `pre_relu_stats` with a plain, no-feedback
Gaussian-closure self-propagation (mean via `relu_gaussian_mean`, covariance
via a Mehler series through the same N_HERM=6 Hermite coefficients already
used elsewhere in this line of work) starting from a standard-normal input at
layer 0, run forward through the true weights only -- then feeds THAT into the
same origin/combined-carrier machinery and compares against the locked truth
tensor, to see how much the self-propagation's own closure error erodes the
carrier's advantage. No fitting; the propagation has no free parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from full_k3_carrier_eval import contract_output_block, download_pair, load_mlp, relative_cross_error, relu_gaussian_mean
from full_k3_combined_source_gate import (
    FACT,
    N_HERM,
    build_combined_source_from_stats,
    relu_layer_quantities,
)


def mehler_covariance(a: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Post-ReLU covariance via the Mehler series, matching v4_hermite_prototype.mehler_cov."""
    C = np.zeros_like(rho)
    rp = rho.copy()
    for n in range(1, N_HERM + 1):
        C += FACT[n] * np.outer(a[n], a[n]) * rp
        rp = rp * rho
    return C


def self_propagate(weights: np.ndarray, up_to_layer: int, width: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """No-feedback Gaussian-closure chain from a standard-normal input through the true weights.

    Returns {li: (pre_mu, pre_Sig)} for li in [0, up_to_layer], all self-consistent
    (no oracle stats, no gamma/skewness feedback -- the simplest baseline a real
    submission could compute with nothing but the weights).
    """
    pre_mu = np.zeros(width)
    pre_Sig = weights[0].T @ weights[0]
    stats = {}
    for li in range(up_to_layer + 1):
        stats[li] = (pre_mu, pre_Sig)
        std = np.sqrt(np.clip(np.diag(pre_Sig), 1e-30, None))
        rho = np.clip(pre_Sig / np.outer(std, std), -0.999999, 0.999999)
        q = relu_layer_quantities(pre_mu, std)
        post_mu = relu_gaussian_mean(pre_mu, std)
        post_Sig = mehler_covariance(q["a"], rho)
        Wn = weights[li + 1]
        pre_mu = post_mu @ Wn
        pre_Sig = Wn.T @ post_Sig @ Wn
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800")
    parser.add_argument("--layers", default="8")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--output-width", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-selfprop-cache"))
    parser.add_argument("--output", type=Path, default=Path("moment_chain/combined_carrier_selfprop_results.json"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    ids = [int(v) for v in args.ids.split(",")]
    layers = [int(v) for v in args.layers.split(",")]
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("Only the locked published IDs 800-809 are permitted")

    columns = np.linspace(0, 255, args.output_width, dtype=np.int64)
    report: dict[str, object] = {
        "policy": "locked IDs only; no fitting or estimator export",
        "note": "self-propagated (no-feedback Gaussian closure) pre-ReLU stats, not oracle-published",
        "ids": ids,
        "layers": layers,
        "window": args.window,
        "results": {},
    }
    if args.output.exists():
        prior = json.loads(args.output.read_text())
        if prior.get("policy") != report["policy"]:
            raise ValueError(f"Refusing to mix an incompatible report: {args.output}")
        report["results"] = prior.get("results", {})

    for mlp_id in ids:
        if str(mlp_id) in report["results"]:
            print(f"skipping ID {mlp_id}: already checkpointed", flush=True)
            continue
        weights, official_means = load_mlp(mlp_id)
        width = weights.shape[1]
        path_a, path_b = download_pair(mlp_id, args.cache_dir)
        per_layer: dict[str, object] = {}
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            for layer in layers:
                stats = self_propagate(weights, layer, width)
                mu_by_layer = {li: mu for li, (mu, _sig) in stats.items()}
                sig_by_layer = {}
                rho_by_layer = {}
                for li, (_mu, Sig) in stats.items():
                    std = np.sqrt(np.clip(np.diag(Sig), 1e-30, None))
                    sig_by_layer[li] = std
                    rho_by_layer[li] = np.clip(Sig / np.outer(std, std), -0.999999, 0.999999)

                combined, local_only = build_combined_source_from_stats(
                    mu_by_layer, sig_by_layer, rho_by_layer, weights, layer, args.window, columns
                )
                truth_b = contract_output_block(data_b["k3t"][layer], weights[layer + 1], columns)

                # How far off is the self-propagation's own pre-ReLU-layer state,
                # relative to the true published pre-ReLU state at this layer? Context
                # for interpreting any cosine drop below, not a claim on its own.
                true_pre_mu = data_a["mu"][layer - 1] @ weights[layer]
                self_pre_mu = mu_by_layer[layer]
                mean_prop_relerr = relative_cross_error(self_pre_mu, true_pre_mu)

                def cosine(pred: np.ndarray, truth: np.ndarray) -> float:
                    denom = np.sqrt(np.dot(pred.ravel(), pred.ravel()) * np.dot(truth.ravel(), truth.ravel()))
                    return float(np.dot(pred.ravel(), truth.ravel()) / denom) if denom > 0 else float("nan")

                per_layer[str(layer)] = {
                    "selfprop_combined_cosine": cosine(combined, truth_b),
                    "selfprop_local_cosine": cosine(local_only, truth_b),
                    "pre_relu_mean_propagation_relative_error": mean_prop_relerr,
                }
                print(f"  ID {mlp_id}, layer {layer}: complete", flush=True)

        report["results"][str(mlp_id)] = per_layer
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"checkpointed ID {mlp_id}", flush=True)
        if args.cleanup:
            import shutil

            shutil.rmtree(args.cache_dir / "k3t", ignore_errors=True)

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
