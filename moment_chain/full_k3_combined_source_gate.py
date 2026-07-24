"""Locked no-fit gate for the combined v5 CP carrier (H/G/P/Q + transmitted origins).

`analytic_k3_source_gate.py` tested only the bare local (1,1,2) Hermite source
generated at the immediately preceding ReLU. That is a small part of what the
v5 chain (`research/arc/v5_chain.py`) actually carries: it also keeps the exact
pair-plane / triple-diagonal correction (P, Q, m3) at the same origin, and
transmits a window of OLDER origins forward through subsequent gains and
weight maps rather than dropping them.

This script rebuilds that full per-origin state -- local (1,1,2) source, exact
pair planes, and transmitted older origins together -- using ONLY the true
PRE-ReLU input to each ReLU in the window (`analytic_k3_source_gate.pre_relu_stats`:
layer li-1's published post-ReLU stats mapped through `weights[li]`) and the
true challenge weights. Origin construction (`make_origin`) does not depend on
the chain's own gamma feedback (it only consumes `q["a"]`, `q["b"]`, `q["mu3"]`,
none of which are gamma-conditioned), so no recursive self-consistent
propagation is needed -- each origin is built directly from oracle per-layer
statistics, exactly like the existing single-origin gate.

No fitting or coefficient-selection path. Reports cosine/relative-error of the
combined transported K3 against the locked full tensors, alongside the
bare-local-only number for direct comparison, plus a Gaussian-closure-mean
sanity check (not a K3 test) confirming the pre/post-ReLU layer bookkeeping
lines up.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from analytic_k3_source_gate import pre_relu_stats
from full_k3_carrier_eval import (
    contract_output_block,
    download_pair,
    load_mlp,
    relative_cross_error,
    relu_gaussian_mean,
    relu_k3_edgeworth_correction,
)

N_HERM = 6
GH_NODES = 80
SQRT2PI = math.sqrt(2.0 * math.pi)

_x, _w = hermegauss(GH_NODES)
QX = _x
QW = _w / SQRT2PI

_HE = [np.ones_like(QX), QX.copy()]
for _n in range(2, N_HERM + 1):
    _HE.append(QX * _HE[_n - 1] - (_n - 1) * _HE[_n - 2])
HE = np.stack(_HE)  # (N_HERM + 1, K)

FACT = [math.factorial(n) for n in range(3 * N_HERM + 1)]


def normal_cdf(value: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(value / np.sqrt(2.0)))


def relu_layer_quantities(mu: np.ndarray, sig: np.ndarray) -> dict[str, np.ndarray]:
    """Gaussian-base Hermite coefficients of the ReLU and its square, plus gain.

    Matches `research/arc/v4_hermite_prototype.py::relu_layer_quantities`'s `a`,
    `b`, `mu3`, `gain` outputs exactly (the `a_edge`/`var`/`m` fields there are
    gamma-conditioned and unused by `make_origin`, so they are omitted here).
    """
    x = mu[:, None] + sig[:, None] * QX[None, :]
    relu = np.clip(x, 0.0, None)
    a = np.einsum("wk,nk,k->nw", relu, HE, QW, optimize=True)
    for n in range(N_HERM + 1):
        a[n] /= FACT[n]
    m_gauss = a[0]
    fluct = relu - m_gauss[:, None]
    sq = fluct * fluct
    b = np.einsum("wk,nk,k->nw", sq, HE, QW, optimize=True)
    for n in range(N_HERM + 1):
        b[n] /= FACT[n]
    mu3 = np.einsum("wk,k->w", fluct * fluct * fluct, QW, optimize=True)
    gain = normal_cdf(mu / sig)
    return dict(a=a, b=b, mu3=mu3, gain=gain)


def make_origin(q: dict[str, np.ndarray], rho: np.ndarray, Wn: np.ndarray) -> dict[str, np.ndarray]:
    """Numpy port of `v5_chain.make_origin`: CP factors mapped through Wn."""
    a1, a2 = q["a"][1], q["a"][2]
    b = q["b"]
    D2 = np.zeros_like(rho)
    rp = rho.copy()
    for n in range(1, N_HERM + 1):
        D2 += FACT[n] * np.outer(b[n], q["a"][n]) * rp
        rp = rp * rho
    term_plane = 4.0 * (a1 * a2)[:, None] * a1[None, :] * rho + 2.0 * (a1**2)[:, None] * a2[None, :] * rho**2
    D2c = D2 - term_plane
    d2c_ii = np.diagonal(D2c)
    m3_corr = q["mu3"] - 6.0 * a2 * a1**2 - 3.0 * d2c_ii

    M = a1[None, :].T * rho  # M_js = a1^j rho_js
    return dict(
        H=Wn * (2.0 * a2)[None, :],
        G=Wn @ M,
        P=Wn.copy(),
        Q=Wn @ D2c.T,
        m3=m3_corr.copy(),
    )


def transmit_origin(origin: dict[str, np.ndarray], gain: np.ndarray, Wn: np.ndarray) -> None:
    """One ReLU-gain + weight-map hop; m3 stays at its creation-layer index space."""
    for key in ("H", "G", "P", "Q"):
        origin[key] = Wn @ (gain[:, None] * origin[key])


def origin_full_block(origin: dict[str, np.ndarray], columns: np.ndarray) -> np.ndarray:
    """Full (i, j, k) output-block K3 contribution of one origin, all legs summed."""
    H, G, P, Q = origin["H"][columns], origin["G"][columns], origin["P"][columns], origin["Q"][columns]
    m3 = origin["m3"]
    hg = (
        np.einsum("is,js,ks->ijk", H, G, G, optimize=True)
        + np.einsum("is,js,ks->ijk", G, H, G, optimize=True)
        + np.einsum("is,js,ks->ijk", G, G, H, optimize=True)
    )
    pq = (
        np.einsum("is,js,ks->ijk", P, P, Q, optimize=True)
        + np.einsum("is,js,ks->ijk", P, Q, P, optimize=True)
        + np.einsum("is,js,ks->ijk", Q, P, P, optimize=True)
    )
    pm3 = np.einsum("is,js,ks,s->ijk", P, P, P, m3, optimize=True)
    return hg + pq + pm3


def build_combined_source_from_stats(
    mu_by_layer: dict[int, np.ndarray],
    sig_by_layer: dict[int, np.ndarray],
    rho_by_layer: dict[int, np.ndarray],
    weights: np.ndarray,
    target_layer: int,
    window: int,
    columns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Oracle-fed origin march to `target_layer`. Returns (combined_block, local_only_block)."""
    start = max(0, target_layer - window + 1)
    origins: list[dict[str, np.ndarray]] = []
    local_only_block: np.ndarray | None = None
    for li in range(start, target_layer + 1):
        q = relu_layer_quantities(mu_by_layer[li], sig_by_layer[li])
        # `weights` is (source, out) throughout this repo's locked-set scripts
        # (contract_output_block et al. select `weights[:, columns]`); make_origin
        # /transmit_origin were ported from v5_chain.py, which expects the
        # standard (out, in) orientation for `Wn @ vector` mapping.
        Wn = weights[li + 1].T
        gain = q["gain"]
        for origin in origins:
            transmit_origin(origin, gain, Wn)
        fresh = make_origin(q, rho_by_layer[li], Wn)
        origins.append(fresh)
        origins = origins[-window:]
        if li == target_layer:
            local_only_block = origin_full_block(fresh, columns)
    combined_block = sum((origin_full_block(o, columns) for o in origins), np.zeros_like(local_only_block))
    return combined_block, local_only_block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800")
    parser.add_argument("--layers", default="8")
    parser.add_argument("--window", type=int, default=3, help="Origin window, matches v5_chain default")
    parser.add_argument("--output-width", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-combined-source-cache"))
    parser.add_argument("--output", type=Path, default=Path("moment_chain/full_k3_combined_source_gate_results.json"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    ids = [int(v) for v in args.ids.split(",")]
    layers = [int(v) for v in args.layers.split(",")]
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("Only the locked published IDs 800-809 are permitted")
    if any(layer < args.window or layer >= 31 for layer in layers):
        raise ValueError(
            "Layers must be in [window, 30]: the origin window needs published "
            "pre-ReLU stats down to layer - window, and layer 0 has none"
        )

    columns = np.linspace(0, 255, args.output_width, dtype=np.int64)
    report: dict[str, object] = {
        "policy": "locked IDs only; no fitting or estimator export",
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
        path_a, path_b = download_pair(mlp_id, args.cache_dir)
        per_layer: dict[str, object] = {}
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            max_needed = max(layers)
            min_needed = max(1, min(layers) - args.window + 1)
            # Each origin at li is built from the true PRE-ReLU-li input, i.e.
            # layer li-1's post-ReLU stats mapped through weights[li] -- not
            # data_a["mu"][li]/Sig[li] directly, which are li's own post-ReLU
            # stats (see analytic_k3_source_gate.pre_relu_stats).
            mu_by_layer = {}
            sig_by_layer = {}
            rho_by_layer = {}
            for li in range(min_needed, max_needed + 1):
                pre_mu, pre_Sig = pre_relu_stats(data_a, weights, li)
                std = np.sqrt(np.clip(np.diag(pre_Sig), 1e-30, None))
                mu_by_layer[li] = pre_mu
                sig_by_layer[li] = std
                rho_by_layer[li] = np.clip(pre_Sig / np.outer(std, std), -0.999999, 0.999999)

            for layer in layers:
                combined, local_only = build_combined_source_from_stats(
                    mu_by_layer, sig_by_layer, rho_by_layer, weights, layer, args.window, columns
                )
                truth_a = contract_output_block(data_a["k3t"][layer], weights[layer + 1], columns)
                truth_b = contract_output_block(data_b["k3t"][layer], weights[layer + 1], columns)

                def cosine(pred: np.ndarray, truth: np.ndarray) -> float:
                    denom = np.sqrt(np.dot(pred.ravel(), pred.ravel()) * np.dot(truth.ravel(), truth.ravel()))
                    return float(np.dot(pred.ravel(), truth.ravel()) / denom) if denom > 0 else float("nan")

                def oracle_scale_error(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
                    denom = max(float(np.dot(pred.ravel(), pred.ravel())), 1e-30)
                    scale = float(np.dot(pred.ravel(), truth.ravel()) / denom)
                    return scale, relative_cross_error(scale * pred, truth)

                combined_scale, combined_err = oracle_scale_error(combined, truth_b)
                local_scale, local_err = oracle_scale_error(local_only, truth_b)

                # Correctness sanity check (not a K3 test): does a plain Gaussian-closure
                # ReLU mean, fed this same layer's pre-ReLU stats, land near the true
                # post-ReLU mean? Confirms the pre/post-ReLU layer bookkeeping is right;
                # a large miss here would mean mu_by_layer/rho_by_layer point at the
                # wrong layer, not that K3 closure is doing anything unexpected.
                pre_std = sig_by_layer[layer]
                gaussian_mean_check = relu_gaussian_mean(mu_by_layer[layer], pre_std)
                gaussian_mean_check_mse = float(np.mean((gaussian_mean_check - data_a["mu"][layer]) ** 2))

                # One-step downstream mean-correction MSE, in the same units/metric as
                # full_k3_carrier_eval.closure_metrics's gaussian/pair-plane/full-K3/rank-r
                # numbers, so the combined carrier is directly comparable to those and to
                # the actual submitted estimator's own correction (criterion 2).
                pre_mean_next = data_a["mu"][layer] @ weights[layer + 1]
                pre_Sig_next = weights[layer + 1].T @ data_a["Sig"][layer] @ weights[layer + 1]
                pre_std_next = np.sqrt(np.clip(np.diag(pre_Sig_next), 1e-30, None))
                gaussian_next = relu_gaussian_mean(pre_mean_next[columns], pre_std_next[columns])
                target_next = official_means[layer + 1][columns]
                diag_combined = np.array([combined[i, i, i] for i in range(len(columns))])
                diag_local = np.array([local_only[i, i, i] for i in range(len(columns))])
                combined_correction = relu_k3_edgeworth_correction(pre_mean_next[columns], pre_std_next[columns], diag_combined)
                local_correction = relu_k3_edgeworth_correction(pre_mean_next[columns], pre_std_next[columns], diag_local)
                gaussian_mse = float(np.mean((gaussian_next - target_next) ** 2))
                combined_mean_mse = float(np.mean((gaussian_next + combined_correction - target_next) ** 2))
                local_mean_mse = float(np.mean((gaussian_next + local_correction - target_next) ** 2))

                per_layer[str(layer)] = {
                    "combined_source_to_truth_cosine": cosine(combined, truth_b),
                    "combined_source_optimal_scale": combined_scale,
                    "combined_source_cross_relative_error": combined_err,
                    "local_source_to_truth_cosine": cosine(local_only, truth_b),
                    "local_source_optimal_scale": local_scale,
                    "local_source_cross_relative_error": local_err,
                    "truth_a_b_relative_error": relative_cross_error(truth_a, truth_b),
                    "gaussian_mean_closure_sanity_mse": gaussian_mean_check_mse,
                    "gaussian_only_one_step_mse": gaussian_mse,
                    "combined_carrier_one_step_mse": combined_mean_mse,
                    "local_source_one_step_mse": local_mean_mse,
                }
                print(f"  ID {mlp_id}, layer {layer}: complete", flush=True)

        report["results"][str(mlp_id)] = per_layer
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"checkpointed ID {mlp_id}", flush=True)
        if args.cleanup:
            shutil.rmtree(args.cache_dir / "k3t", ignore_errors=True)

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
