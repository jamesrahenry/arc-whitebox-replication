"""Self-calibrating split-probe Wiener filter for the third-moment field.

probe_denoise_ceiling.py bounded the prize: coherently denoising the
third-moment field M[i,j] = E[zc_i^2 zc_j] (whose diagonal IS k3) cuts the
final MSE to 0.58x; adding k4 reaches 0.48x. This implements a practical,
fully self-calibrating filter:

- Split the N=4096 probe into two independent halves (2048 each). Computing
  the two half-fields costs the same total matmul FLOPs as one full-sample
  field, so the filter adds no probe cost.
- Per layer, standardize entries by s_i^2 * s_j and bin them by the probed
  pre-activation correlation rho_ij. Per (layer, bin):
      signal ~= mean(M_A * M_B)            (cross-half product, unbiased)
      noise  ~= mean(M_A^2) - signal       (per-half excess, HALF-sample
                                            noise: full-sample noise is /2)
      gain   = signal / (signal + noise/2) (Wiener gain for the full-sample
                                            average field)
- Apply the gain to the full-sample field M = (M_A + M_B)/2; return
  kiij = filtered field, k3 = its diagonal (coherence preserved by
  construction). k4 gets the same treatment as a per-layer 1-bin field.

No fitted constants; everything is estimated from the probe itself, per net.
Validation: (a) field error vs a 16x reference probe, (b) end-to-end final
MSE on local full-split nets, both against the deployed baseline.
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

from probe_denoise_ceiling import probe_cumulants_n
from probe_noise_attribution import chain_with_cumulants, probe_cumulants, verify_replica

WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)
N_PROBE = 4096
N_BINS = 24


def probe_filtered_cumulants(weights: np.ndarray, seed: int) -> tuple[list, list, list]:
    """Probe once (same draws as deployed), filter the third-moment field, return cumulants."""
    w = weights.shape[1]
    rng = np.random.default_rng(int(seed) or 0)
    x = rng.standard_normal((N_PROBE, w))
    half = N_PROBE // 2
    k3s, k4s, kiijs = [], [], []
    for l in range(weights.shape[0]):
        z = x @ weights[l]
        mu = np.sum(z, axis=0) / N_PROBE
        zc = z - mu
        zc2 = zc * zc
        s2 = np.sum(zc2, axis=0) / N_PROBE
        sig = np.sqrt(np.clip(s2, 1e-30, None))
        rho = np.clip((np.transpose(zc) @ zc / N_PROBE) / np.outer(sig, sig), -1.0, 1.0)

        # two independent half-sample third-moment fields (same draws, split)
        M_A = np.transpose(zc2[:half]) @ zc[:half] / half
        M_B = np.transpose(zc2[half:]) @ zc[half:] / half
        M = 0.5 * (M_A + M_B)

        # standardize so signal strength is comparable within a rho-bin
        scale = np.outer(s2, sig)
        A = M_A / scale
        B = M_B / scale

        bins = np.clip(((rho + 1.0) * 0.5 * N_BINS).astype(np.int64), 0, N_BINS - 1)
        flat_bins = bins.ravel()
        prod = (A * B).ravel()
        selfp = (A * A).ravel()
        sig_bin = np.bincount(flat_bins, weights=prod, minlength=N_BINS)
        self_bin = np.bincount(flat_bins, weights=selfp, minlength=N_BINS)
        count = np.bincount(flat_bins, minlength=N_BINS).astype(np.float64)
        count = np.clip(count, 1.0, None)
        signal = sig_bin / count
        noise_half = np.clip(self_bin / count - signal, 1e-30, None)
        signal = np.clip(signal, 0.0, None)
        gain_bin = signal / (signal + 0.5 * noise_half)

        # diagonal entries live in the rho=1 bin together with near-collinear
        # off-diagonal entries; give the diagonal its own gain instead
        diag_A = np.diagonal(M_A) / np.diagonal(scale)
        diag_B = np.diagonal(M_B) / np.diagonal(scale)
        d_signal = max(float(np.mean(diag_A * diag_B)), 0.0)
        d_noise_half = max(float(np.mean(diag_A * diag_A)) - d_signal, 1e-30)
        d_gain = d_signal / (d_signal + 0.5 * d_noise_half)

        gain = gain_bin[bins]
        np.fill_diagonal(gain, d_gain)
        M_filt = M * gain

        k4 = np.sum(zc2 * zc2, axis=0) / N_PROBE - 3.0 * s2 * s2
        k4_A = np.sum((zc2[:half]) ** 2, axis=0) / half - 3.0 * (np.sum(zc2[:half], axis=0) / half) ** 2
        k4_B = np.sum((zc2[half:]) ** 2, axis=0) / half - 3.0 * (np.sum(zc2[half:], axis=0) / half) ** 2
        k4_sig = max(float(np.mean(k4_A * k4_B)), 0.0)
        k4_noise_half = max(float(np.mean(k4_A * k4_A)) - k4_sig, 1e-30)
        k4_gain = k4_sig / (k4_sig + 0.5 * k4_noise_half)

        kiijs.append(M_filt)
        k3s.append(np.diagonal(M_filt).copy())
        k4s.append(k4 * k4_gain)
        x = np.maximum(z, 0.0)
    return k3s, k4s, kiijs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-nets", type=int, default=10)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--n-ref", type=int, default=65536)
    parser.add_argument("--output", type=Path, default=Path("research/arc/probe_wiener_filter_results.json"))
    args = parser.parse_args()

    net_ids = [i for i in range(args.n_nets + 10) if not 800 <= i <= 809][: args.n_nets]
    dataset = ds.dataset(glob.glob(WEIGHTS_GLOB), format="parquet")
    table = dataset.to_table(
        columns=["mlp_id", "weights", "final_means"], filter=pc.field("mlp_id").isin(net_ids)
    )
    rows = {int(table.column("mlp_id")[i].as_py()): i for i in range(table.num_rows)}

    first = np.asarray(table.column("weights")[rows[net_ids[0]]].as_py(), dtype=np.float64)
    verify_replica(first, seed=98765)
    print("replica verified bit-exact", flush=True)

    per_net = []
    for mlp_id in net_ids:
        i = rows[mlp_id]
        weights = np.asarray(table.column("weights")[i].as_py(), dtype=np.float64)
        truth = np.asarray(table.column("final_means")[i].as_py(), dtype=np.float64)

        ref_k3, _ref_k4, ref_kiij = probe_cumulants_n(weights, 910_000 + mlp_id, args.n_ref)

        base_mses, filt_mses = [], []
        field_raw_err, field_filt_err = [], []
        base_finals, filt_finals = [], []
        seeds = [80_000 + 13 * k + mlp_id for k in range(args.n_seeds)]
        for s in seeds:
            k3s, k4s, kiijs = probe_cumulants(weights, s)
            f_k3s, f_k4s, f_kiijs = probe_filtered_cumulants(weights, s)

            raw_err = filt_err = ref_energy = 0.0
            for l in range(4, 32):
                raw_err += float(np.sum((kiijs[l] - ref_kiij[l]) ** 2))
                filt_err += float(np.sum((f_kiijs[l] - ref_kiij[l]) ** 2))
                ref_energy += float(np.sum(ref_kiij[l] ** 2))
            field_raw_err.append(raw_err / ref_energy)
            field_filt_err.append(filt_err / ref_energy)

            pred_base = chain_with_cumulants(weights, k3s, k4s, kiijs)[-1]
            pred_filt = chain_with_cumulants(weights, f_k3s, f_k4s, f_kiijs)[-1]
            base_finals.append(pred_base)
            filt_finals.append(pred_filt)
            base_mses.append(float(np.mean((pred_base - truth) ** 2)))
            filt_mses.append(float(np.mean((pred_filt - truth) ** 2)))

        record = {
            "mlp_id": mlp_id,
            "baseline_mse": float(np.mean(base_mses)),
            "filtered_mse": float(np.mean(filt_mses)),
            "baseline_noise_var": float(np.mean(np.stack(base_finals).var(axis=0, ddof=1))),
            "filtered_noise_var": float(np.mean(np.stack(filt_finals).var(axis=0, ddof=1))),
            "field_rel_err_raw": float(np.mean(field_raw_err)),
            "field_rel_err_filtered": float(np.mean(field_filt_err)),
        }
        per_net.append(record)
        print(
            f"net {mlp_id}: mse {record['baseline_mse']:.3e} -> {record['filtered_mse']:.3e} | "
            f"noise {record['baseline_noise_var']:.3e} -> {record['filtered_noise_var']:.3e} | "
            f"field err {record['field_rel_err_raw']:.3f} -> {record['field_rel_err_filtered']:.3f}",
            flush=True,
        )

    summary = {"n_nets": len(per_net), "n_seeds": args.n_seeds, "n_ref": args.n_ref, "n_bins": N_BINS}
    for key in ("baseline_mse", "filtered_mse", "baseline_noise_var", "filtered_noise_var",
                "field_rel_err_raw", "field_rel_err_filtered"):
        summary[f"mean_{key}"] = float(np.mean([r[key] for r in per_net]))
    summary["mse_ratio"] = summary["mean_filtered_mse"] / summary["mean_baseline_mse"]
    summary["noise_ratio"] = summary["mean_filtered_noise_var"] / summary["mean_baseline_noise_var"]
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    args.output.write_text(json.dumps({"summary": summary, "per_net": per_net}, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
