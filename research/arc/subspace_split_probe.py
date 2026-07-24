"""Feasibility probe for the subspace-split hybrid (the rank-contraction method).

The final-layer covariance of challenge nets is effectively rank ~5 of 256
(`covariance_pr_depth.py`, participation ratio 128 -> 5.2). The organizers'
town-hall hypothesis is that this low rank could let a white-box method
recover the deficit against sampling. The concrete candidate architecture is
a subspace split: use one estimator in the top-r eigenspace of the analytic
final-layer covariance and the other in the 256-r complement.

Whether any split wins is an empirical question about where each estimator's
error lives. Sampling noise along eigendirection i scales as lambda_i / N, so
the sampler's error should itself concentrate in the top subspace; the
analytic chain's bias profile is unknown. This probe measures both error
fields in the same eigenbasis on fresh nets and evaluates the oracle hybrid
in both orientations, at every rank. If no split beats pure sampling, the
architecture is closed at this depth/width and the top-of-board scores are
unlikely to come from it.

Estimators:
  m_s   deployed Sobol QMC sampler, N=8192 (`starterkit/estimator_n8192.py`,
        module imported unmodified)
  m_a   deployed stabilized chain (bit-exact replica of #314695's
        `predict()`, probe seeded from the net's own mlp_seed, as graded)
  m_k2  plain k=2 analytic chain, no stabilizer, no probe (deterministic,
        near-free; `chain_refit_filtered_probe.step_np`)

Basis: eigenvectors of the k2 chain's analytic final-layer post-ReLU
covariance (descending eigenvalue), computed per net from weights alone.

Local science only; fresh nets (IDs >= 100); no fitting; no submission
artifact.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "moment_chain"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "starterkit"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from estimator_baseline_gate import _install_estimator_chain_stubs

_install_estimator_chain_stubs()
import estimator_n8192 as qmc  # noqa: E402

sys.argv = [sys.argv[0]]
from chain_refit_filtered_probe import step_np  # noqa: E402
from probe_noise_attribution import chain_with_cumulants, probe_cumulants  # noqa: E402

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)
RANKS = [1, 2, 4, 8, 16, 32, 64]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=50)
    parser.add_argument("--first-id", type=int, default=100)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=Path("research/arc/subspace_split_probe_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.first_id, args.first_id + args.n_nets + 10) if not 800 <= i <= 809]
    net_ids = net_ids[: args.n_nets]
    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "mlp_seed", "weights", "final_means"],
        filter=pc.field("mlp_id").isin(net_ids),
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    width = 256
    uniforms = qmc._build_uniforms(width, args.n)
    x0 = qmc._ppf_fnp(np.asarray(uniforms))

    per_net = []
    profile_s = np.zeros(width)   # mean squared error component per eigen-rank
    profile_a = np.zeros(width)
    profile_k2 = np.zeros(width)
    profile_theory = np.zeros(width)  # lambda_i / N (sampling-noise theory)
    for mlp_id in net_ids:
        i = rows[mlp_id]
        weights = np.asarray(table.column("weights")[i].as_py(), dtype=np.float64)
        truth = np.asarray(table.column("final_means")[i].as_py(), dtype=np.float64)
        mlp_seed = int(table.column("mlp_seed")[i].as_py())

        # sampler (deployed): forward the shared Sobol points, final-layer mean
        x = x0
        for l in range(weights.shape[0]):
            x = np.maximum(x @ weights[l], 0.0)
        m_s = x.mean(axis=0)

        # deployed stabilized chain (as graded: probe from mlp_seed)
        k3s, k4s, kiijs = probe_cumulants(weights, mlp_seed)
        m_a = chain_with_cumulants(weights, k3s, k4s, kiijs)[-1]

        # plain k2 chain + analytic final post-ReLU covariance for the basis
        m, S = np.zeros(width), np.eye(width)
        for l in range(weights.shape[0]):
            m, S, *_ = step_np(m, S, weights[l])
        m_k2 = m
        lam, V = np.linalg.eigh(S)
        order = np.argsort(lam)[::-1]
        lam = np.clip(lam[order], 0, None)
        V = V[:, order]

        e_s = V.T @ (m_s - truth)
        e_a = V.T @ (m_a - truth)
        e_k2 = V.T @ (m_k2 - truth)
        profile_s += e_s**2
        profile_a += e_a**2
        profile_k2 += e_k2**2
        profile_theory += lam / args.n

        record = {
            "mlp_id": mlp_id,
            "mse_sampling": float(np.mean(e_s**2)),
            "mse_chain": float(np.mean(e_a**2)),
            "mse_k2": float(np.mean(e_k2**2)),
            "hybrids": {},
        }
        for r in RANKS:
            top_s, tail_s = float(np.sum(e_s[:r] ** 2)), float(np.sum(e_s[r:] ** 2))
            top_a, tail_a = float(np.sum(e_a[:r] ** 2)), float(np.sum(e_a[r:] ** 2))
            top_k2, tail_k2 = float(np.sum(e_k2[:r] ** 2)), float(np.sum(e_k2[r:] ** 2))
            record["hybrids"][str(r)] = {
                "sample_top_chain_tail": (top_s + tail_a) / width,
                "chain_top_sample_tail": (top_a + tail_s) / width,
                "sample_top_k2_tail": (top_s + tail_k2) / width,
                "k2_top_sample_tail": (top_k2 + tail_s) / width,
                "sampling_error_share_in_top": top_s / max(top_s + tail_s, 1e-30),
            }
        per_net.append(record)
        if len(per_net) % 10 == 0:
            print(f"{len(per_net)} nets done", flush=True)

    n_nets = len(per_net)
    summary = {
        "n_nets": n_nets, "n_samples": args.n, "first_id": args.first_id,
        "mse_sampling": float(np.mean([r["mse_sampling"] for r in per_net])),
        "mse_chain": float(np.mean([r["mse_chain"] for r in per_net])),
        "mse_k2": float(np.mean([r["mse_k2"] for r in per_net])),
        "per_rank": {},
        "error_profile_per_rank_index": {
            "sampling": [float(v) for v in (profile_s / n_nets)[:64]],
            "sampling_tail_sum_64plus": float(np.sum(profile_s[64:]) / n_nets),
            "theory_lambda_over_N": [float(v) for v in (profile_theory / n_nets)[:64]],
            "chain": [float(v) for v in (profile_a / n_nets)[:64]],
            "chain_tail_sum_64plus": float(np.sum(profile_a[64:]) / n_nets),
            "k2": [float(v) for v in (profile_k2 / n_nets)[:64]],
            "k2_tail_sum_64plus": float(np.sum(profile_k2[64:]) / n_nets),
        },
    }
    base = summary["mse_sampling"]
    for r in RANKS:
        entry = {}
        for key in ("sample_top_chain_tail", "chain_top_sample_tail",
                    "sample_top_k2_tail", "k2_top_sample_tail"):
            vals = [rec["hybrids"][str(r)][key] for rec in per_net]
            entry[key] = float(np.mean(vals))
            entry[f"{key}_ratio_vs_sampling"] = float(np.mean(vals) / base)
        entry["sampling_error_share_in_top"] = float(
            np.mean([rec["hybrids"][str(r)]["sampling_error_share_in_top"] for rec in per_net])
        )
        summary["per_rank"][str(r)] = entry

    print("\n=== summary ===")
    print(f"pure sampling MSE: {summary['mse_sampling']:.3e}")
    print(f"deployed chain MSE: {summary['mse_chain']:.3e}")
    print(f"plain k2 chain MSE: {summary['mse_k2']:.3e}")
    print(f"\n{'r':>3} {'smp err in top':>14} {'smpTop+chainTail':>17} {'chainTop+smpTail':>17} {'smpTop+k2Tail':>14}")
    for r in RANKS:
        e = summary["per_rank"][str(r)]
        print(f"{r:>3} {e['sampling_error_share_in_top']:>13.1%} "
              f"{e['sample_top_chain_tail_ratio_vs_sampling']:>16.3f}x "
              f"{e['chain_top_sample_tail_ratio_vs_sampling']:>16.3f}x "
              f"{e['sample_top_k2_tail_ratio_vs_sampling']:>13.3f}x")
    print("\nerror profile (mean squared component at eigen-rank i; theory = lambda_i/N):")
    p = summary["error_profile_per_rank_index"]
    for i in (0, 1, 2, 4, 8, 16, 32, 63):
        print(f"  i={i:>2}: sampling {p['sampling'][i]:.3e}  theory {p['theory_lambda_over_N'][i]:.3e}  "
              f"chain {p['chain'][i]:.3e}  k2 {p['k2'][i]:.3e}")
    print(f"  tail>63: sampling {p['sampling_tail_sum_64plus']:.3e}  "
          f"chain {p['chain_tail_sum_64plus']:.3e}  k2 {p['k2_tail_sum_64plus']:.3e}")

    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
