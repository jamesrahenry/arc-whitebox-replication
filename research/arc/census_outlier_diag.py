"""Diagnose the census regime-flipping: are a few high-leverage texts driving it?

census_noise_budget.py found the trained gpt2 C17 census is multi-modal under
resampling (sig_dims {17-20, 25, 46-47}; coverage 56/52/35%), with every
disjoint half-pair landing in OPPOSITE regimes -- the signature of a small set
of high-leverage rows. This: extracts once, ranks texts by peak per-layer
activation norm, then runs the census on (a) all rows, (b) top-K removed, for
K in {4, 16, 64}, plus 4 half-splits after top-16 removal to see whether the
bimodality collapses.
"""
import gc, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/home/jhenry/Source/Rosetta_Program/rosetta_tools")
from transformers import AutoModel, AutoTokenizer
from rosetta_tools.dataset import load_concept_pairs
from rosetta_tools.extraction import extract_layer_activations
from rosetta_tools.gpu_utils import get_device, get_dtype, release_model
from rosetta_tools.paths import ROSETTA_MODELS

sys.path.insert(0, str(Path(__file__).parent))
from census_noise_budget import CONCEPTS, MODEL_ID, census_summary, load_concept_directions, load_texts

device = get_device("auto"); dtype = get_dtype(device)
texts = load_texts()
concept_dirs = load_concept_directions(MODEL_ID)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
layer_acts = extract_layer_activations(model, tok, texts, device=device, batch_size=16)
release_model(model); gc.collect()
if device.startswith("cuda"): torch.cuda.empty_cache()
layer_acts = [np.asarray(a, dtype=np.float64) for a in layer_acts]
n = layer_acts[0].shape[0]

# leverage score: max over layers of per-row norm z-score
scores = np.zeros(n)
for a in layer_acts:
    norms = np.linalg.norm(a, axis=1)
    z = (norms - norms.mean()) / norms.std()
    scores = np.maximum(scores, z)
order = np.argsort(-scores)
print("top-10 leverage z-scores:", [round(scores[i],1) for i in order[:10]])
print("top-10 texts (truncated):")
for i in order[:10]:
    print(f"  z={scores[i]:5.1f}  {texts[i][:90]!r}")

full, _ = census_summary(layer_acts, concept_dirs, "diag:full")
print(f"\nfull:            sig={full['sig_dims_mean']:.1f} eff={full['effective_dim_mean']:.1f} cov={100*full['concept_coverage_mean']:.1f}%")
for K in (4, 16, 64):
    keep = np.setdiff1d(np.arange(n), order[:K])
    s, _ = census_summary([a[keep] for a in layer_acts], concept_dirs, f"diag:drop{K}")
    print(f"drop top-{K:<3}:     sig={s['sig_dims_mean']:.1f} eff={s['effective_dim_mean']:.1f} cov={100*s['concept_coverage_mean']:.1f}%")

rng = np.random.default_rng(7)
keep16 = np.setdiff1d(np.arange(n), order[:16])
m = len(keep16)
print("\nhalf-splits after top-16 removal (regime flip should collapse if outlier-driven):")
for h in range(4):
    perm = rng.permutation(keep16)
    ia, ib = perm[: m//2], perm[m//2: 2*(m//2)]
    sa, _ = census_summary([a[ia] for a in layer_acts], concept_dirs, f"diag:h{h}a")
    sb, _ = census_summary([a[ib] for a in layer_acts], concept_dirs, f"diag:h{h}b")
    print(f"  split {h}: sig A/B={sa['sig_dims_mean']:.1f}/{sb['sig_dims_mean']:.1f}  cov A/B={100*sa['concept_coverage_mean']:.1f}/{100*sb['concept_coverage_mean']:.1f}%")
