"""Ceiling test: what does (near-)perfect cumulant denoising buy end-to-end?

probe_noise_attribution.py showed kiij dominates the probe-noise share
(~112% main effect), k3 second (~47%), with NEGATIVE interaction between them
(kiij's diagonal IS k3 -- same draws, partially canceling noise paths). So a
filter for one field alone could backfire. Before building any filter, bound
the prize: swap each cumulant field (alone and in combination) for a 16x
larger reference probe (N=65536, noise variance /16) and measure the real
final MSE against ground truth on local full-split nets.

Variants per net (probe seeds vary across runs; reference probe fixed):
  baseline    -- all three fields probed at N=4096 (as deployed)
  L0_zero     -- baseline, but layer-0 k3/k4/kiij = 0 exactly (they ARE zero
                 analytically: layer-0 pre-activations are Gaussian; free fix)
  kiij_ref    -- kiij from reference; k3/k4 probed
  k3_ref      -- k3 from reference; k4/kiij probed
  k3kiij_ref  -- k3+kiij from reference; k4 probed (coherent denoise of the
                 correlated pair)
  all_ref     -- everything from reference (near-noise-free: systematic floor)

No locked IDs, no fitting, no submission artifact.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_noise_attribution import chain_with_cumulants, probe_cumulants, verify_replica

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)


def probe_cumulants_n(weights: np.ndarray, seed: int, n: int) -> tuple[list, list, list]:
    """probe_cumulants at an arbitrary sample count (reference probes)."""
    w = weights.shape[1]
    rng = np.random.default_rng(int(seed) or 0)
    x = rng.standard_normal((n, w))
    k3s, k4s, kiijs = [], [], []
    for l in range(weights.shape[0]):
        z = x @ weights[l]
        mu = np.sum(z, axis=0) / n
        zc = z - mu
        zc2 = zc * zc
        s2 = np.sum(zc2, axis=0) / n
        k3s.append(np.sum(zc2 * zc, axis=0) / n)
        k4s.append(np.sum(zc2 * zc2, axis=0) / n - 3.0 * s2 * s2)
        kiijs.append(np.transpose(zc2) @ zc / n)
        x = np.maximum(z, 0.0)
    return k3s, k4s, kiijs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=10)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--n-ref", type=int, default=65536)
    parser.add_argument("--output", type=Path, default=Path("research/arc/probe_denoise_ceiling_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.n_nets + 10) if not 800 <= i <= 809][: args.n_nets]
    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "weights", "final_means"], filter=pc.field("mlp_id").isin(net_ids)
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    first = np.asarray(table.column("weights")[rows[net_ids[0]]].as_py(), dtype=np.float64)
    verify_replica(first, seed=54321)
    print("replica verified bit-exact", flush=True)

    variant_names = ("baseline", "L0_zero", "kiij_ref", "k3_ref", "k3kiij_ref", "all_ref")
    per_net = []
    for mlp_id in net_ids:
        i = rows[mlp_id]
        weights = np.asarray(table.column("weights")[i].as_py(), dtype=np.float64)
        truth = np.asarray(table.column("final_means")[i].as_py(), dtype=np.float64)
        width = weights.shape[1]

        ref = probe_cumulants_n(weights, 900_000 + mlp_id, args.n_ref)
        seeds = [70_000 + 17 * k + mlp_id for k in range(args.n_seeds)]
        record = {"mlp_id": mlp_id}
        for name in variant_names:
            mses = []
            for s in seeds:
                k3s, k4s, kiijs = probe_cumulants(weights, s)
                if name == "L0_zero":
                    k3s = [np.zeros(width)] + k3s[1:]
                    k4s = [np.zeros(width)] + k4s[1:]
                    kiijs = [np.zeros((width, width))] + kiijs[1:]
                elif name == "kiij_ref":
                    kiijs = ref[2]
                elif name == "k3_ref":
                    k3s = ref[0]
                elif name == "k3kiij_ref":
                    k3s, kiijs = ref[0], ref[2]
                elif name == "all_ref":
                    k3s, k4s, kiijs = ref
                pred = chain_with_cumulants(weights, k3s, k4s, kiijs)[-1]
                mses.append(float(np.mean((pred - truth) ** 2)))
                if name == "all_ref":
                    break  # deterministic given the fixed reference; one run suffices
            record[name] = float(np.mean(mses))
        per_net.append(record)
        print(
            f"net {mlp_id}: " + " ".join(f"{n}={record[n]:.3e}" for n in variant_names),
            flush=True,
        )

    summary = {"n_nets": len(per_net), "n_seeds": args.n_seeds, "n_ref": args.n_ref}
    base = float(np.mean([r["baseline"] for r in per_net]))
    for name in variant_names:
        mean = float(np.mean([r[name] for r in per_net]))
        summary[f"mean_mse_{name}"] = mean
        summary[f"ratio_{name}_vs_baseline"] = mean / base
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
