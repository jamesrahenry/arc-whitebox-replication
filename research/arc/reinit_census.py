"""Reinit-null manifold census — the load-bearing control for AMC's dark-matter count.

For gpt2 and pythia-160m, runs the exact AMC census + feature tracker on three
weight variants, with IDENTICAL input texts (all 7-concept contrastive pair texts,
labels stripped, seed-42 shuffle — mirroring detect_manifolds.load_diverse_texts):

  trained       — published weights (the AMC condition)
  reinit        — fresh random init from config (zero learning)
  reinit_embed  — random transformer, TRAINED embeddings (isolates input-statistics
                  structure entering through the embedding table)

Concept coverage for all variants is measured against the TRAINED model's per-layer
dom_vectors (local CAZ extraction), matching detect_manifolds.py conventions.

Run: .venv/bin/python reinit_census.py   (dev laptop, RTX 500 Ada 4 GiB)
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

MODELS = ["openai-community/gpt2", "EleutherAI/pythia-160m"]
CONCEPTS_7 = ["credibility", "negation", "sentiment", "causation",
              "certainty", "moral_valence", "temporal_order"]
CONCEPTS_17 = ["agency", "authorization", "causation", "certainty", "credibility",
               "deception", "exfiltration", "formality", "moral_valence", "negation",
               "plurality", "sarcasm", "sentiment", "specificity", "temporal_order",
               "threat_severity", "urgency"]
CONCEPTS = CONCEPTS_17 if "--concepts-17" in sys.argv else CONCEPTS_7
SET_TAG = f"c{len(CONCEPTS)}"
REINIT_SEED = 1234
BATCH = 16
OUT_DIR = Path(__file__).parent / "reinit_census_results"
OUT_DIR.mkdir(exist_ok=True)

# embedding-table state_dict key prefixes per architecture family
EMBED_PREFIXES = ("wte.", "wpe.", "embed_in.", "embed_tokens.", "embed_positions.")


def load_texts():
    """Mirror detect_manifolds.load_diverse_texts: all pair texts, labels stripped."""
    all_texts = []
    for concept in CONCEPTS:
        pairs = load_concept_pairs(concept)
        all_texts.extend([p.pos_text for p in pairs])
        all_texts.extend([p.neg_text for p in pairs])
    rng = np.random.default_rng(42)
    rng.shuffle(all_texts)
    return all_texts


def load_concept_directions(model_id):
    """Per-layer dom_vectors from the local CAZ extraction (ROSETTA_MODELS)."""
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


def build_variant(model_id, variant, dtype, device):
    if variant == "trained":
        model = AutoModel.from_pretrained(model_id, dtype=dtype)
    else:
        cfg = AutoConfig.from_pretrained(model_id)
        torch.manual_seed(REINIT_SEED)
        model = AutoModel.from_config(cfg).to(dtype)
        if variant == "reinit_embed":
            trained = AutoModel.from_pretrained(model_id, dtype=dtype)
            sd = trained.state_dict()
            emb = {k: v for k, v in sd.items() if k.startswith(EMBED_PREFIXES)}
            assert emb, f"no embedding keys matched for {model_id}"
            missing = model.load_state_dict(emb, strict=False)
            print(f"    copied trained embeddings: {sorted(emb)}", flush=True)
            del trained, sd
            gc.collect()
    return model.to(device).eval()


def census_and_track(layer_acts, concept_dirs, model_tag):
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
    persistent = [f for f in feats if f.is_persistent]
    labeled = [f for f in feats
               if f.concept_alignment and max(f.concept_alignment.values()) > 0.3]
    strongest = max(feats, key=lambda f: f.peak_eigenvalue) if feats else None

    summary = dict(
        n_layers=n_layers,
        n_samples=int(layer_acts[0].shape[0]),
        hidden_dim=int(layer_acts[0].shape[1]),
        sig_dims_mean=float(np.mean([r.significant_dims for r in results])),
        sig_dims_per_layer=[r.significant_dims for r in results],
        effective_dim_mean=float(np.mean([r.effective_dim for r in results])),
        concept_coverage_mean=float(np.mean([r.concept_coverage for r in results])),
        residual_sig_mean=float(np.mean([r.residual_significant for r in results])),
        n_features=len(feats),
        n_persistent=len(persistent),
        n_transient=sum(1 for f in feats if f.is_transient),
        n_labeled=len(labeled),
        max_lifespan=max((f.lifespan for f in feats), default=0),
        strongest_feature=dict(
            birth=strongest.birth_layer, death=strongest.death_layer,
            lifespan=strongest.lifespan,
            peak_eigenvalue=float(strongest.peak_eigenvalue),
        ) if strongest else None,
        per_layer=[dict(layer=r.layer, significant_dims=r.significant_dims,
                        effective_dim=round(r.effective_dim, 2),
                        concept_coverage=round(r.concept_coverage, 6),
                        residual_significant=r.residual_significant,
                        top_eigenvalues=[round(v, 6) for v in r.top_eigenvalues[:20]])
                   for r in results],
    )
    return summary


def main():
    device = get_device("auto")
    dtype = get_dtype(device)
    print(f"device={device} dtype={dtype}", flush=True)

    texts = load_texts()
    print(f"{len(texts)} texts (7 concepts, labels stripped, seed-42 shuffle)", flush=True)

    all_out = {}
    for model_id in MODELS:
        concept_dirs = load_concept_directions(model_id)
        print(f"\n=== {model_id} ({len(concept_dirs)} concept dirs loaded) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        all_out[model_id] = {}
        for variant in ["trained", "reinit", "reinit_embed"]:
            t0 = time.time()
            print(f"  [{variant}] loading...", flush=True)
            model = build_variant(model_id, variant, dtype, device)
            print(f"  [{variant}] extracting ({len(texts)} texts)...", flush=True)
            layer_acts = extract_layer_activations(
                model, tokenizer, texts, device=device, batch_size=BATCH)
            release_model(model)
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"  [{variant}] census + tracking...", flush=True)
            s = census_and_track(layer_acts, concept_dirs, f"{model_id}:{variant}")
            del layer_acts
            gc.collect()
            all_out[model_id][variant] = s
            print(f"  [{variant}] done in {time.time()-t0:.0f}s — "
                  f"sig_dims={s['sig_dims_mean']:.1f}  "
                  f"coverage={100*s['concept_coverage_mean']:.1f}%  "
                  f"features={s['n_features']} "
                  f"(persistent={s['n_persistent']}, labeled={s['n_labeled']}, "
                  f"max_lifespan={s['max_lifespan']})", flush=True)

    out_path = OUT_DIR / f"reinit_census_{SET_TAG}.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved {out_path}", flush=True)

    print(f"\n{'model':<28} {'variant':<13} {'sig_dims':>8} {'cov%':>6} "
          f"{'res_sig':>7} {'feats':>5} {'persist':>7} {'labeled':>7} {'maxlife':>7}")
    for mid, variants in all_out.items():
        for v, s in variants.items():
            print(f"{mid:<28} {v:<13} {s['sig_dims_mean']:>8.1f} "
                  f"{100*s['concept_coverage_mean']:>6.1f} {s['residual_sig_mean']:>7.1f} "
                  f"{s['n_features']:>5} {s['n_persistent']:>7} "
                  f"{s['n_labeled']:>7} {s['max_lifespan']:>7}")


if __name__ == "__main__":
    main()
