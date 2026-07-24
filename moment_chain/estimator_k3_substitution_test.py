"""Does a less-noisy k3 help estimator_chain.py's EXISTING mean formula?

`estimator_chain.py`'s mean correction (`dm`) already includes a K3-based
Edgeworth term (`cm3 = -(k3/6)*(a*pa/var)`, identical in form to
`relu_k3_edgeworth_correction`), blended with a k4 term and several other
features via 512 already-fitted (`Am`) coefficients. It is not "missing K3" --
it uses an MC-probed (N=4096) estimate of the marginal (diagonal) third
cumulant, which is finite-sample noisy but NOT truncated to any window (the
probe is a true forward simulation through all preceding layers, unlike this
repo's window-3 analytic carrier).

This script asks the narrower, cleaner question first: holding `Am`/`Av`/`Ao`
fixed (no refitting -- the leakage policy's "no fitting" applies here too),
does substituting a less-noisy `k3` into the *existing* formula improve the
one-step mean MSE? Three variants of `k3` feed the same `fm`/`dm` computation:

1. `probed`   -- estimator_chain.py's own MC probe, exactly as deployed.
2. `oracle`   -- the true diagonal K3 read directly from the locked tensor
                 (`diagonal_k3_transport`), a best-case upper bound on "what if
                 k3 had zero noise" (not available for a real challenge net;
                 this isolates whether noise is the bottleneck at all).
3. `combined` -- this line of work's own analytic window-3 carrier
                 (`full_k3_combined_source_gate.build_combined_source_from_stats`),
                 which IS something a real submission could compute (no locked-
                 tensor access), to see whether it can stand in for the probe.

`k4` and every other feature stay MC-probed and unchanged across all three, so
any MSE difference isolates the effect of k3's source.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analytic_k3_source_gate import pre_relu_stats
from estimator_baseline_gate import estimator_one_step_mean, probe_k3_k4
from full_k3_carrier_eval import diagonal_k3_transport, download_pair, load_mlp, relu_gaussian_mean
from full_k3_combined_source_gate import build_combined_source_from_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800")
    parser.add_argument("--layers", default="8", help="Predicts post-ReLU-(layer+1)'s mean")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--n-probe", type=int, default=4096)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-substitution-cache"))
    parser.add_argument("--output", type=Path, default=Path("moment_chain/estimator_k3_substitution_results.json"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    ids = [int(v) for v in args.ids.split(",")]
    layers = [int(v) for v in args.layers.split(",")]
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("Only the locked published IDs 800-809 are permitted")
    if any(layer < args.window or layer >= 31 for layer in layers):
        raise ValueError("Layers must be >= window and <= 30")

    report: dict[str, object] = {
        "policy": "locked IDs only; no fitting -- Am/Av/Ao held fixed at estimator_chain.py's values",
        "ids": ids,
        "layers": layers,
        "window": args.window,
        "results": {},
    }
    if args.output.exists():
        prior = json.loads(args.output.read_text())
        if prior.get("policy") != report["policy"] or prior.get("window") != args.window:
            raise ValueError(f"Refusing to mix an incompatible report: {args.output}")
        report["results"] = prior.get("results", {})

    for mlp_id in ids:
        if str(mlp_id) in report["results"]:
            print(f"skipping ID {mlp_id}: already checkpointed", flush=True)
            continue
        weights, official_means = load_mlp(mlp_id)
        width = weights.shape[1]
        columns = np.arange(width)
        path_a, path_b = download_pair(mlp_id, args.cache_dir)
        per_layer: dict[str, object] = {}
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            for layer in layers:
                pre_mean_next = data_a["mu"][layer] @ weights[layer + 1]
                pre_Sig_next = weights[layer + 1].T @ data_a["Sig"][layer] @ weights[layer + 1]
                pre_std_next = np.sqrt(np.clip(np.diag(pre_Sig_next), 1e-30, None))
                target_next = official_means[layer + 1]

                k3_probed, k4_probed = probe_k3_k4(weights, layer + 1, width, args.n_probe, seed=mlp_id)
                k3_oracle = diagonal_k3_transport(data_a["k3t"][layer], weights[layer + 1], columns)

                min_needed = max(1, layer - args.window + 1)
                mu_by_layer, sig_by_layer, rho_by_layer = {}, {}, {}
                for li in range(min_needed, layer + 1):
                    pre_mu, pre_Sig = pre_relu_stats(data_a, weights, li)
                    std = np.sqrt(np.clip(np.diag(pre_Sig), 1e-30, None))
                    mu_by_layer[li] = pre_mu
                    sig_by_layer[li] = std
                    rho_by_layer[li] = np.clip(pre_Sig / np.outer(std, std), -0.999999, 0.999999)
                combined_block, _local_block = build_combined_source_from_stats(
                    mu_by_layer, sig_by_layer, rho_by_layer, weights, layer, args.window, columns
                )
                k3_combined = np.array([combined_block[i, i, i] for i in range(width)])

                probe_noise_relerr = float(
                    np.mean((k3_probed - k3_oracle) ** 2) / max(np.mean(k3_oracle ** 2), 1e-30)
                )
                combined_vs_oracle_relerr = float(
                    np.mean((k3_combined - k3_oracle) ** 2) / max(np.mean(k3_oracle ** 2), 1e-30)
                )

                gaussian_next = relu_gaussian_mean(pre_mean_next, pre_std_next)
                gaussian_mse = float(np.mean((gaussian_next - target_next) ** 2))

                mean_probed = estimator_one_step_mean(pre_mean_next, pre_Sig_next, k3_probed, k4_probed, layer + 1)
                mean_oracle = estimator_one_step_mean(pre_mean_next, pre_Sig_next, k3_oracle, k4_probed, layer + 1)
                mean_combined = estimator_one_step_mean(pre_mean_next, pre_Sig_next, k3_combined, k4_probed, layer + 1)

                per_layer[str(layer)] = {
                    "gaussian_mse": gaussian_mse,
                    "estimator_mse_probed_k3": float(np.mean((mean_probed - target_next) ** 2)),
                    "estimator_mse_oracle_k3": float(np.mean((mean_oracle - target_next) ** 2)),
                    "estimator_mse_combined_carrier_k3": float(np.mean((mean_combined - target_next) ** 2)),
                    "probed_k3_vs_oracle_relative_error": probe_noise_relerr,
                    "combined_carrier_k3_vs_oracle_relative_error": combined_vs_oracle_relerr,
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
