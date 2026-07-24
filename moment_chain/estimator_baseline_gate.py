"""Locked no-fit gate: the ACTUAL submitted estimator's own one-step correction.

`estimator_chain.py` (#314695, currently graded) is NOT the `v5_chain.py`
H/G/P/Q window carrier that `full_k3_combined_source_gate.py` tests -- it
MC-probes per-layer k3/k4/kiij cumulants (N=4096, from a standard-normal input
propagated through the true weights), applies a K_H=10 univariate Hermite ReLU
closure, and blends 8 engineered mean-correction features with 512 DAgger-fit
coefficients (`_LC`). This script reproduces its layer-9 mean-correction step
(predicting post-ReLU-9's mean from layer 8's true post-ReLU stats, matching
`full_k3_combined_source_gate.py`'s one-step convention exactly) so the two
carriers land in the same units on the same locked IDs -- the real "current
pairwise/probe baseline" for the promotion gate's criterion 2, not the old
atlas pair-plane.

`estimator_chain.py` imports the grader-only `flopscope`/`whestbench` packages,
which are not installed in this dev environment. Rather than hand-transcribe
its formulas (risking silent drift from what's actually submitted), this
script installs lightweight stand-ins for those two modules in `sys.modules`
before importing it, then reuses its real, unmodified `_LC`, `_phi`, `_Phi`
directly. No fitting or coefficient-selection path.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np


def _install_estimator_chain_stubs() -> None:
    if "flopscope" in sys.modules:
        return
    flopscope_stub = types.ModuleType("flopscope")
    flopscope_stub.configure = lambda **_kwargs: None
    flopscope_numpy_stub = types.ModuleType("flopscope.numpy")
    for name in dir(np):
        if not name.startswith("_"):
            setattr(flopscope_numpy_stub, name, getattr(np, name))
    flopscope_stub.numpy = flopscope_numpy_stub

    whestbench_stub = types.ModuleType("whestbench")

    class MLP:  # noqa: D101 - minimal stand-in, unused directly
        pass

    class BaseEstimator:  # noqa: D101
        pass

    whestbench_stub.MLP = MLP
    whestbench_stub.BaseEstimator = BaseEstimator

    sys.modules["flopscope"] = flopscope_stub
    sys.modules["flopscope.numpy"] = flopscope_numpy_stub
    sys.modules["whestbench"] = whestbench_stub


_install_estimator_chain_stubs()

import estimator_chain  # noqa: E402 - must follow stub installation

from full_k3_carrier_eval import download_pair, load_mlp, relu_gaussian_mean  # noqa: E402


def probe_k3_k4(weights: np.ndarray, up_to_layer: int, width: int, n_probe: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce estimator_chain.py's own MC probe of k3/k4 through the true weights.

    Independent of any oracle stats -- a real deployed estimator has exactly
    this and nothing more for higher-order corrections. Returns (k3, k4) at
    `up_to_layer` (pre-ReLU statistics of the layer the probe has just been
    mapped into, before that layer's own ReLU is applied).
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probe, width))
    for l in range(up_to_layer + 1):
        z = x @ weights[l]
        mu = np.sum(z, axis=0) / n_probe
        zc = z - mu
        zc2 = zc * zc
        s2 = np.sum(zc2, axis=0) / n_probe
        k3 = np.sum(zc2 * zc, axis=0) / n_probe
        k4 = np.sum(zc2 * zc2, axis=0) / n_probe - 3.0 * s2 * s2
        if l == up_to_layer:
            return k3, k4
        x = np.maximum(z, 0.0)
    raise RuntimeError("unreachable")


def estimator_one_step_mean(
    pre_mean: np.ndarray,
    pre_covariance: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    layer_index: int,
) -> np.ndarray:
    """estimator_chain.py's own layer-`layer_index` mean correction, oracle-fed.

    Mirrors `Estimator.predict`'s per-layer body exactly (the mean-path only:
    `m_hat`, `cm3`, `cm4`, `fm`, `Am`), substituting the true oracle pre-ReLU
    (pre_mean, pre_covariance) for the chain's own self-propagated (mu, Spre) --
    isolating this layer's correction quality from upstream propagation drift,
    matching full_k3_combined_source_gate.py's one-step convention.
    """
    var = np.clip(np.diag(pre_covariance), 1e-30, None)
    sig = np.sqrt(var)
    a = pre_mean / sig
    pa = estimator_chain._phi(a)
    Pa = estimator_chain._Phi(a)
    c0 = pa + a * Pa
    m_hat = sig * c0

    cm3 = -(k3 / 6.0) * (a * pa / var)
    cm4 = (k4 / 24.0) * (pa * (a * a - 1.0) / (sig * var))
    fm = (cm3, cm4, pa * sig, a * pa * sig, a * a * pa * sig, cm3 * a, cm4 * a, (k3 / var) * pa)

    Am, _Av, _Ao = estimator_chain._LC[layer_index]
    dm = np.zeros_like(pre_mean)
    for c, f in zip(Am, fm):
        dm = dm + c * f
    return m_hat + dm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="800")
    parser.add_argument("--layers", default="8", help="Predicts post-ReLU-(layer+1)'s mean from layer's true stats")
    parser.add_argument("--n-probe", type=int, default=4096, help="Matches estimator_chain.py's own _N_PROBE")
    parser.add_argument("--output-width", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/k3-estimator-baseline-cache"))
    parser.add_argument("--output", type=Path, default=Path("moment_chain/estimator_baseline_gate_results.json"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    ids = [int(v) for v in args.ids.split(",")]
    layers = [int(v) for v in args.layers.split(",")]
    if any(mlp_id < 800 or mlp_id > 809 for mlp_id in ids):
        raise ValueError("Only the locked published IDs 800-809 are permitted")
    if any(layer < 1 or layer >= 31 for layer in layers):
        raise ValueError("Layers must be in [1, 30]")

    columns = np.linspace(0, 255, args.output_width, dtype=np.int64)
    report: dict[str, object] = {
        "policy": "locked IDs only; no fitting or estimator export",
        "estimator": "estimator_chain.py #314695, mean-path only, oracle-fed one-step",
        "ids": ids,
        "layers": layers,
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
        path_a, _path_b = download_pair(mlp_id, args.cache_dir)
        per_layer: dict[str, object] = {}
        with np.load(path_a) as data_a:
            for layer in layers:
                pre_mean_next = data_a["mu"][layer] @ weights[layer + 1]
                pre_Sig_next = weights[layer + 1].T @ data_a["Sig"][layer] @ weights[layer + 1]
                pre_std_next = np.sqrt(np.clip(np.diag(pre_Sig_next), 1e-30, None))

                k3, k4 = probe_k3_k4(weights, layer + 1, width, args.n_probe, seed=mlp_id)
                estimator_mean = estimator_one_step_mean(pre_mean_next, pre_Sig_next, k3, k4, layer + 1)

                gaussian_next = relu_gaussian_mean(pre_mean_next[columns], pre_std_next[columns])
                target_next = official_means[layer + 1][columns]

                gaussian_mse = float(np.mean((gaussian_next - target_next) ** 2))
                estimator_mse = float(np.mean((estimator_mean[columns] - target_next) ** 2))

                per_layer[str(layer)] = {
                    "gaussian_only_one_step_mse": gaussian_mse,
                    "estimator_chain_one_step_mse": estimator_mse,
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
