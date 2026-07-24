"""Offline, leakage-safe K3 carrier evaluation on keenanpepper's locked IDs 800-809.

This script intentionally has no fitting or estimator-export path. See
FULL_K3_FOLLOWUP.md for the provenance and leakage policy.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import shutil
import time
from typing import Iterable

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
from huggingface_hub import hf_hub_download


DATASET = "keenanpepper/whest-k3-tensors-2026"
K3_FILENAME = "k3t/k3t_mlp{id:05d}_{stream}.npz"
WEIGHTS_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026"
    / "snapshots/*/data/full-*.parquet"
)


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part]


def dot(left: np.ndarray, right: np.ndarray) -> float:
    """Accumulate in float64 without an unnecessary float64 tensor copy."""
    return float(np.einsum("...,...->", left, right, dtype=np.float64, optimize=True))


def load_mlp(mlp_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Load one official challenge MLP's weights and exact public post-ReLU means."""
    paths = glob.glob(WEIGHTS_GLOB)
    if not paths:
        raise FileNotFoundError(
            "Official full split is not cached; download the public challenge dataset first."
        )

    # Predicate pushdown prevents decoding every 8 MB weight tensor while locating one ID.
    dataset = ds.dataset(paths, format="parquet")
    table = dataset.to_table(
        columns=["weights", "all_layer_means"], filter=pc.field("mlp_id") == mlp_id
    )
    if table.num_rows != 1:
        raise KeyError(f"MLP ID {mlp_id} is absent from the cached official full split")
    return (
        np.asarray(table.column("weights")[0].as_py(), dtype=np.float64),
        np.asarray(table.column("all_layer_means")[0].as_py(), dtype=np.float64),
    )


def download_pair(mlp_id: int, cache_dir: Path) -> tuple[Path, Path]:
    """Fetch one independent A/B pair into a caller-controlled temporary directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stream in ("A", "B"):
        filename = K3_FILENAME.format(id=mlp_id, stream=stream)
        for attempt in range(3):
            try:
                paths.append(
                    Path(
                        hf_hub_download(
                            DATASET,
                            filename,
                            repo_type="dataset",
                            local_dir=cache_dir,
                        )
                    )
                )
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                delay_seconds = 15 * (attempt + 1)
                print(
                    f"retrying {filename} after transient download failure "
                    f"({delay_seconds}s)",
                    flush=True,
                )
                time.sleep(delay_seconds)
    return paths[0], paths[1]


def top_covariance_basis(covariance: np.ndarray, rank: int) -> np.ndarray:
    """Return a deterministic descending-eigenvalue covariance basis."""
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return vectors[:, order[:rank]]


def project_tensor(tensor: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project all three K3 legs without materializing a reconstructed 256^3 tensor."""
    rank = basis.shape[1]
    first = basis.T @ tensor.reshape(256, -1)
    second = np.moveaxis(first.reshape(rank, 256, 256), 1, 0)
    second = basis.T @ second.reshape(256, -1)
    third = np.moveaxis(second.reshape(rank, rank, 256), 2, 0)
    core_kji = (basis.T @ third.reshape(256, -1)).reshape(rank, rank, rank)
    return np.transpose(core_kji, (2, 1, 0))


def contract_output_block(tensor: np.ndarray, weights: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Exact K3 transport for a small deterministic next-layer output block."""
    selected = weights[:, columns]
    return np.einsum(
        "abc,ai,bj,ck->ijk", tensor, selected, selected, selected, optimize=True
    )


def contract_projected_core(core: np.ndarray, basis: np.ndarray, weights: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Transport the compact carrier through the same next-layer output block."""
    projected_weights = basis.T @ weights[:, columns]
    return np.einsum(
        "abc,ai,bj,ck->ijk", core, projected_weights, projected_weights, projected_weights,
        optimize=True,
    )


def relative_cross_error(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = dot(target, target)
    if denominator <= 0.0:
        return float("nan")
    return dot(prediction - target, prediction - target) / denominator


def normal_pdf(value: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * value * value) / np.sqrt(2.0 * np.pi)


def normal_cdf(value: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(value / np.sqrt(2.0)))


def relu_gaussian_mean(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    alpha = mean / std
    return std * normal_pdf(alpha) + mean * normal_cdf(alpha)


def relu_k3_edgeworth_correction(mean: np.ndarray, std: np.ndarray, k3: np.ndarray) -> np.ndarray:
    """First K3 correction used by the existing moment-chain marginal feature family."""
    alpha = mean / std
    return -(k3 / 6.0) * (alpha * normal_pdf(alpha) / (std * std))


def diagonal_k3_transport(tensor: np.ndarray, weights: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Compute only the diagonal of W^T K3 W^3 for the fixed output block."""
    selected = weights[:, columns]
    return np.einsum("abc,ai,bi,ci->i", tensor, selected, selected, selected, optimize=True)


def pair_plane_k3_transport(tensor: np.ndarray, weights: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """K3 transport using only iij/iii planes available from the original moment atlas.

    The three equal-index planes are identical by tensor symmetry. Their union is
    3 * sum_ij K[i,i,j] w[i]^2 w[j] - 2 * sum_i K[i,i,i] w[i]^3.
    """
    selected = weights[:, columns]
    plane = np.einsum("aab,ai,bi->i", tensor, selected * selected, selected, optimize=True)
    diagonal = np.einsum("aaa,ai->i", tensor, selected * selected * selected, optimize=True)
    return 3.0 * plane - 2.0 * diagonal


def closure_metrics(
    tensor_a: np.ndarray,
    tensor_b: np.ndarray,
    covariance: np.ndarray,
    mean: np.ndarray,
    next_weights: np.ndarray,
    true_next_mean: np.ndarray,
    ranks: Iterable[int],
    columns: np.ndarray,
) -> dict[str, object]:
    """Locked local-closure gate: K3 corrections must beat Gaussian closure on real means."""
    pre_mean = mean @ next_weights
    pre_covariance = next_weights.T @ covariance @ next_weights
    pre_std = np.sqrt(np.clip(np.diag(pre_covariance), 1e-30, None))
    gaussian = relu_gaussian_mean(pre_mean[columns], pre_std[columns])
    target = true_next_mean[columns]
    full_a = relu_k3_edgeworth_correction(
        pre_mean[columns], pre_std[columns], diagonal_k3_transport(tensor_a, next_weights, columns)
    )
    full_b = relu_k3_edgeworth_correction(
        pre_mean[columns], pre_std[columns], diagonal_k3_transport(tensor_b, next_weights, columns)
    )
    plane_a = relu_k3_edgeworth_correction(
        pre_mean[columns], pre_std[columns], pair_plane_k3_transport(tensor_a, next_weights, columns)
    )
    plane_b = relu_k3_edgeworth_correction(
        pre_mean[columns], pre_std[columns], pair_plane_k3_transport(tensor_b, next_weights, columns)
    )
    result: dict[str, object] = {
        "gaussian_mse": float(np.mean((gaussian - target) ** 2)),
        "full_k3_a_mse": float(np.mean((gaussian + full_a - target) ** 2)),
        "full_k3_b_mse": float(np.mean((gaussian + full_b - target) ** 2)),
        "full_k3_correction_a_b_relative_error": relative_cross_error(full_a, full_b),
        "pair_plane_a_mse": float(np.mean((gaussian + plane_a - target) ** 2)),
        "pair_plane_b_mse": float(np.mean((gaussian + plane_b - target) ** 2)),
        "pair_plane_correction_a_b_relative_error": relative_cross_error(plane_a, plane_b),
        "pair_plane_vs_full_correction_relative_error": relative_cross_error(plane_a, full_b),
        "full_k3_optimal_scale_to_target": float(
            np.dot(full_a, target - gaussian) / max(np.dot(full_a, full_a), 1e-30)
        ),
        "ranks": [],
    }
    for rank in ranks:
        basis = top_covariance_basis(covariance, rank)
        core_a = project_tensor(tensor_a, basis)
        projected_weights = basis.T @ next_weights[:, columns]
        projected_k3 = np.einsum(
            "abc,ai,bi,ci->i", core_a, projected_weights, projected_weights, projected_weights,
            optimize=True,
        )
        correction = relu_k3_edgeworth_correction(pre_mean[columns], pre_std[columns], projected_k3)
        result["ranks"].append(
            {
                "rank": rank,
                "projected_k3_edgeworth_mse": float(np.mean((gaussian + correction - target) ** 2)),
                "projected_vs_full_correction_relative_error": relative_cross_error(correction, full_b),
                "optimal_scale_to_target": float(
                    np.dot(correction, target - gaussian) / max(np.dot(correction, correction), 1e-30)
                ),
            }
        )
    return result


def evaluate_layer(
    tensor_a: np.ndarray,
    tensor_b: np.ndarray,
    covariance: np.ndarray,
    next_weights: np.ndarray,
    true_next_mean: np.ndarray,
    post_mean: np.ndarray,
    ranks: Iterable[int],
    output_width: int,
) -> dict[str, object]:
    """Evaluate carrier retention and real next-weight K3 transport for one layer."""
    signal = dot(tensor_a, tensor_b)
    columns = np.linspace(0, 255, output_width, dtype=np.int64)
    downstream_a = contract_output_block(tensor_a, next_weights, columns)
    downstream_b = contract_output_block(tensor_b, next_weights, columns)
    downstream_signal = dot(downstream_a, downstream_b)
    rows: list[dict[str, float | int]] = []

    for rank in ranks:
        basis = top_covariance_basis(covariance, rank)
        core_a = project_tensor(tensor_a, basis)
        core_b = project_tensor(tensor_b, basis)
        retained = dot(core_a, core_b) / signal if signal != 0.0 else float("nan")
        predicted_downstream = contract_projected_core(core_a, basis, next_weights, columns)
        rows.append(
            {
                "rank": rank,
                "k3_signal_retained": retained,
                "downstream_signal_retained": (
                    dot(predicted_downstream, downstream_b) / downstream_signal
                    if downstream_signal != 0.0
                    else float("nan")
                ),
                "downstream_cross_relative_error": relative_cross_error(
                    predicted_downstream, downstream_b
                ),
                "downstream_a_b_relative_error": relative_cross_error(downstream_a, downstream_b),
            }
        )

    return {
        "k3_a_b_signal": signal,
        "downstream_a_b_signal": downstream_signal,
        "output_columns": columns.tolist(),
        "ranks": rows,
        "closure": closure_metrics(
            tensor_a,
            tensor_b,
            covariance,
            post_mean,
            next_weights,
            true_next_mean,
            ranks,
            columns,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800", help="Comma-separated locked IDs, default: 800")
    parser.add_argument("--layers", default="8", help="Comma-separated post-ReLU layers, 0-30")
    parser.add_argument("--ranks", default="8,16,32,64", help="Comma-separated covariance ranks")
    parser.add_argument("--output-width", type=int, default=8, help="Exact next-layer output block width")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-carrier-cache"))
    parser.add_argument("--output", type=Path, default=Path("moment_chain/full_k3_carrier_results.json"))
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete each downloaded local A/B pair after it has been evaluated.",
    )
    args = parser.parse_args()

    ids = parse_ints(args.ids)
    layers = parse_ints(args.layers)
    ranks = parse_ints(args.ranks)
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("This locked test only permits the published IDs 800-809")
    if any(layer < 0 or layer >= 31 for layer in layers):
        raise ValueError("Layers must be 0-30 because downstream contraction needs layer + 1")
    if any(rank < 1 or rank > 256 for rank in ranks):
        raise ValueError("Ranks must be in [1, 256]")
    if not 1 <= args.output_width <= 32:
        raise ValueError("output-width must be in [1, 32] to keep exact contractions tractable")

    report: dict[str, object] = {
        "dataset": DATASET,
        "policy": "locked IDs 800-809; no fitting, coefficient selection, or submission selection",
        "ids": ids,
        "layers": layers,
        "ranks": ranks,
        "output_width": args.output_width,
        "results": {},
    }
    if args.output.exists():
        prior = json.loads(args.output.read_text())
        if prior.get("dataset") != DATASET or prior.get("policy") != report["policy"]:
            raise ValueError(f"Refusing to mix an incompatible report: {args.output}")
        report["results"] = prior.get("results", {})

    for mlp_id in ids:
        if str(mlp_id) in report["results"]:
            print(f"skipping ID {mlp_id}: already checkpointed", flush=True)
            continue
        weights, official_means = load_mlp(mlp_id)
        path_a, path_b = download_pair(mlp_id, args.cache_dir)
        print(f"loaded ID {mlp_id}: {path_a.name}, {path_b.name}", flush=True)
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            if int(data_a["mlp_id"]) != mlp_id or int(data_b["mlp_id"]) != mlp_id:
                raise ValueError(f"Downloaded K3 file identity mismatch for ID {mlp_id}")
            per_layer: dict[str, object] = {}
            for layer in layers:
                tensor_a = data_a["k3t"][layer]
                tensor_b = data_b["k3t"][layer]
                covariance = data_a["Sig"][layer]
                per_layer[str(layer)] = evaluate_layer(
                    tensor_a,
                    tensor_b,
                    covariance,
                    weights[layer + 1],
                    official_means[layer + 1],
                    data_a["mu"][layer],
                    ranks,
                    args.output_width,
                )
                print(f"  ID {mlp_id}, layer {layer}: complete", flush=True)
            report["results"][str(mlp_id)] = per_layer

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"checkpointed ID {mlp_id} to {args.output}", flush=True)

        if args.cleanup:
            # local_dir has one independent tree per selected ID; preserve prior IDs' outputs only.
            shutil.rmtree(args.cache_dir / "k3t", ignore_errors=True)

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
