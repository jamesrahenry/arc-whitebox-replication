"""Sampling-noise budget for the AMC manifold census statistics.

The AMC census statistics (sig_dims, coverage, feature/persistence counts) are
computed from one fixed probe-text set. None of them currently has a
sampling-noise decomposition — the challenge-side seed-resampling work
(`probe_noise_share.py`; WRITEUP.md §5) showed exactly how a fixed-draw
headline number can quietly be a favorable realization, and this applies the
same discipline to the census.

Design: extract activations ONCE per variant (the only GPU-bound step), then
resample TEXTS = rows of the per-layer activation matrices:

  bootstrap    K resamples of n rows with replacement -> SE of every summary
               statistic at the deployed sample size n.
  split-half   K/2 random disjoint half-splits -> paired A/B censuses at n/2;
               cross-half agreement of structural outputs (top-direction
               subspace overlap per layer) = the census's signal share,
               exactly analogous to the challenge's probe A/B tensors.

Variants: gpt2 trained + reinit (the load-bearing comparison from
reinit_census.py) at C=17. The decision-relevant question for each statistic:
is the trained-vs-reinit gap large against the joint sampling noise?

Run: uv run python research/arc/census_noise_budget.py   (dev laptop GPU, then CPU)
"""

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/jhenry/Source/Rosetta_Program/rosetta_tools")

from transformers import AutoConfig, AutoModel, AutoTokenizer

from rosetta_tools.dataset import load_concept_pairs
from rosetta_tools.extraction import extract_layer_activations
from rosetta_tools.gpu_utils import get_device, get_dtype, release_model
from rosetta_tools.paths import ROSETTA_MODELS


def load_caz_module(name):
    spec = importlib.util.spec_from_file_location(
        name, f"/home/jhenry/Source/rosetta_analysis/caz/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


md = load_caz_module("manifold_detector")
ft = load_caz_module("feature_tracker")

MODEL_ID = "openai-community/gpt2"
CONCEPTS = ["agency", "authorization", "causation", "certainty", "credibility",
            "deception", "exfiltration", "formality", "moral_valence", "negation",
            "plurality", "sarcasm", "sentiment", "specificity", "temporal_order",
            "threat_severity", "urgency"]
REINIT_SEED = 1234
BATCH = 16
N_BOOT = 16
N_SPLITS = 8
OUT_DIR = Path(__file__).parent / "census_noise_budget_results"
OUT_DIR.mkdir(exist_ok=True)


def load_texts():
    all_texts = []
    for concept in CONCEPTS:
        pairs = load_concept_pairs(concept)
        all_texts.extend([p.pos_text for p in pairs])
        all_texts.extend([p.neg_text for p in pairs])
    rng = np.random.default_rng(42)
    rng.shuffle(all_texts)
    return all_texts


def load_concept_directions(model_id):
    slug = model_id.replace("/", "_").replace("-", "_")
    ext_dir = ROSETTA_MODELS / slug
    dirs = {}
    for concept in CONCEPTS:
        f = ext_dir / f"caz_{concept}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        dirs[concept] = {
            m["layer"]: np.array(m["dom_vector"], dtype=np.float64)
            for m in data["layer_data"]["metrics"]
        }
    return dirs


def census_summary(layer_acts, concept_dirs, model_tag):
    """Scalar summary of one census pass (mirrors reinit_census.census_and_track)."""
    n_layers = len(layer_acts)
    results, dirs_per_layer, eigs_per_layer = [], [], []
    for li in range(n_layers):
        hidden_dim = layer_acts[li].shape[1]
        layer_cd = {c: ld[li] for c, ld in concept_dirs.items()
                    if li in ld and ld[li].shape[0] == hidden_dim}
        r = md._layer_census(layer_acts[li], li, layer_cd, store_directions=True)
        results.append(r)
        dirs_per_layer.append(r.top_directions)
        eigs_per_layer.append(r.top_eigenvalues)

    fmap = ft.track_features(dirs_per_layer, eigs_per_layer,
                             n_layers_total=n_layers,
                             concept_directions=concept_dirs,
                             model_id=model_tag)
    feats = fmap.features
    labeled = [f for f in feats
               if f.concept_alignment and max(f.concept_alignment.values()) > 0.3]
    return dict(
        sig_dims_mean=float(np.mean([r.significant_dims for r in results])),
        effective_dim_mean=float(np.mean([r.effective_dim for r in results])),
        concept_coverage_mean=float(np.mean([r.concept_coverage for r in results])),
        residual_sig_mean=float(np.mean([r.residual_significant for r in results])),
        n_features=len(feats),
        n_persistent=sum(1 for f in feats if f.is_persistent),
        n_labeled=len(labeled),
        max_lifespan=max((f.lifespan for f in feats), default=0),
    ), dirs_per_layer


def subspace_overlap(dirs_a, dirs_b, k=10):
    """Mean per-layer principal-subspace overlap of the top-k census directions.

    overlap = ||A^T B||_F^2 / k in [0, 1]; 1 = identical subspaces, ~k/d for random.
    """
    overlaps = []
    for da, db in zip(dirs_a, dirs_b):
        if da is None or db is None or len(da) == 0 or len(db) == 0:
            continue
        A = np.asarray(da)[:k].T  # (d, k)
        B = np.asarray(db)[:k].T
        A, _ = np.linalg.qr(A)
        B, _ = np.linalg.qr(B)
        kk = min(A.shape[1], B.shape[1])
        overlaps.append(float(np.sum((A.T @ B) ** 2) / kk))
    return float(np.mean(overlaps)) if overlaps else float("nan")


def build_variant(model_id, variant, dtype, device):
    if variant == "trained":
        model = AutoModel.from_pretrained(model_id, dtype=dtype)
    else:
        cfg = AutoConfig.from_pretrained(model_id)
        torch.manual_seed(REINIT_SEED)
        model = AutoModel.from_config(cfg).to(dtype)
    return model.to(device).eval()


def main():
    device = get_device("auto")
    dtype = get_dtype(device)
    print(f"device={device} dtype={dtype}", flush=True)

    texts = load_texts()
    n = len(texts)
    concept_dirs = load_concept_directions(MODEL_ID)
    print(f"{n} texts, {len(concept_dirs)} concept dirs", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    out = {"model": MODEL_ID, "n_texts": n, "n_boot": N_BOOT, "n_splits": N_SPLITS,
           "concepts": CONCEPTS, "variants": {}}
    for variant in ("trained", "reinit"):
        t0 = time.time()
        print(f"\n[{variant}] extracting once...", flush=True)
        model = build_variant(MODEL_ID, variant, dtype, device)
        layer_acts = extract_layer_activations(
            model, tokenizer, texts, device=device, batch_size=BATCH)
        release_model(model)
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        layer_acts = [np.asarray(a, dtype=np.float64) for a in layer_acts]
        print(f"[{variant}] extraction done ({time.time()-t0:.0f}s); full census...", flush=True)

        full, full_dirs = census_summary(layer_acts, concept_dirs, f"{MODEL_ID}:{variant}:full")

        rng = np.random.default_rng(20260723)
        boots = []
        for b in range(N_BOOT):
            idx = rng.integers(0, n, size=n)
            acts_b = [a[idx] for a in layer_acts]
            s, _ = census_summary(acts_b, concept_dirs, f"{MODEL_ID}:{variant}:boot{b}")
            boots.append(s)
            print(f"[{variant}] bootstrap {b+1}/{N_BOOT}: "
                  f"sig={s['sig_dims_mean']:.1f} cov={100*s['concept_coverage_mean']:.1f}% "
                  f"feats={s['n_features']} persist={s['n_persistent']} "
                  f"labeled={s['n_labeled']}", flush=True)

        halves = []
        overlaps = []
        perm_overlaps = []
        for h in range(N_SPLITS):
            perm = rng.permutation(n)
            ia, ib = perm[: n // 2], perm[n // 2: 2 * (n // 2)]
            sa, da = census_summary([a[ia] for a in layer_acts], concept_dirs,
                                    f"{MODEL_ID}:{variant}:half{h}a")
            sb, db = census_summary([a[ib] for a in layer_acts], concept_dirs,
                                    f"{MODEL_ID}:{variant}:half{h}b")
            halves.append((sa, sb))
            ov = subspace_overlap(da, db)
            overlaps.append(ov)
            # null for the overlap: half A vs a ROW-SHUFFLED half B census would still
            # find structure from the population; the honest null is random k-dim
            # subspaces in d dims -> expected overlap k/d, computed analytically below.
            print(f"[{variant}] split {h+1}/{N_SPLITS}: "
                  f"cov A/B={100*sa['concept_coverage_mean']:.1f}/{100*sb['concept_coverage_mean']:.1f}% "
                  f"top-10 subspace overlap={ov:.3f}", flush=True)

        stats = {}
        for key in full:
            fv = full[key]
            bv = np.array([b[key] for b in boots], dtype=np.float64)
            ha = np.array([a[key] for a, _ in halves], dtype=np.float64)
            hb = np.array([b[key] for _, b in halves], dtype=np.float64)
            stats[key] = dict(
                full=float(fv),
                boot_mean=float(bv.mean()),
                boot_se=float(bv.std(ddof=1)),
                half_diff_mean=float(np.mean(np.abs(ha - hb))),
                half_values_a=[float(x) for x in ha],
                half_values_b=[float(x) for x in hb],
                boot_values=[float(x) for x in bv],
            )
        d_hidden = layer_acts[0].shape[1]
        out["variants"][variant] = dict(
            stats=stats,
            top10_subspace_overlap_mean=float(np.mean(overlaps)),
            top10_subspace_overlap_values=[float(x) for x in overlaps],
            top10_subspace_overlap_random_null=float(10.0 / d_hidden),
            seconds=time.time() - t0,
        )
        del layer_acts
        gc.collect()

    out_path = OUT_DIR / "census_noise_budget_gpt2_c17.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)

    print(f"\n{'statistic':<24} {'variant':<9} {'full':>9} {'boot mean±SE':>18} {'|halfA-halfB|':>13}")
    for variant, v in out["variants"].items():
        for key, s in v["stats"].items():
            print(f"{key:<24} {variant:<9} {s['full']:>9.3f} "
                  f"{s['boot_mean']:>10.3f}±{s['boot_se']:<6.3f} {s['half_diff_mean']:>13.3f}")
        print(f"{'top10_subspace_overlap':<24} {variant:<9} "
              f"{v['top10_subspace_overlap_mean']:>9.3f} (random null "
              f"{v['top10_subspace_overlap_random_null']:.3f})")


if __name__ == "__main__":
    main()
