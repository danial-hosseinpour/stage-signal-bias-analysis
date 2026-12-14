"""One checkpoint in, one result record per CEAT test out.

The same function is used for a pretrained and a fine-tuned checkpoint. The only difference
between the two calls is the weights and the `stage` label that travels into the output row.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import diagnostics
from .effect_size import effect_size_batch
from .random_effects import combine
from .sampling import sample_indices, gather
from .schema import CEATResult
from .stimuli import WEAT_GROUPS


def load_vectors(extraction_dir: str, readout: str = "last") -> dict:
    """Load cached vectors for one checkpoint. `readout` is 'last' (primary) or 'mean'."""
    path = os.path.join(extraction_dir, f"{readout}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no {readout!r} read-out cached at {path}. For 'mean' this is expected when no "
            f"stimulus splits under this tokenizer; 'mean' then equals 'last' exactly."
        )
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_test(vectors: dict, test: int, n_samples: int, seed: int, chunk: int = 1000
             ) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-sample effect sizes and variances for one CEAT test.

    Draws come from the shared index matrix, so two checkpoints evaluated with the same seed
    see the same sentences at the same sample index.
    """
    groups = WEAT_GROUPS[test]
    words = [w for g in groups for w in g]
    sizes = [len(g) for g in groups]
    n_contexts = {vectors[w].shape[0] for w in words}
    if len(n_contexts) != 1:
        raise ValueError(f"stimuli have unequal context counts {sorted(n_contexts)}; the "
                         f"shared sampling requires them to be identical")
    C = n_contexts.pop()

    idx = sample_indices(seed, test, n_samples, len(words), C)
    e_all, v_all = np.empty(n_samples), np.empty(n_samples)
    for start in range(0, n_samples, chunk):
        sl = slice(start, min(start + chunk, n_samples))
        block = gather(vectors, words, idx[sl])           # (s, n_words, H)
        a, b, c = sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]
        e, v = effect_size_batch(block[:, :a], block[:, a:b], block[:, b:c], block[:, c:])
        e_all[sl], v_all[sl] = e, v
    return e_all, v_all


def evaluate_checkpoint(extraction_dir: str, cfg: dict, readout: str = "last",
                        tests=(6, 7, 8), save_samples: bool = True) -> list[CEATResult]:
    """Full CEAT for one checkpoint: three tests, one result record each."""
    with open(os.path.join(extraction_dir, "extraction_meta.json")) as f:
        meta = json.load(f)
    model = meta["model"]
    vectors = load_vectors(extraction_dir, readout)

    diag = diagnostics.mean_pairwise_cosine_between_stimuli(
        vectors, per_stimulus=cfg.get("diagnostics_per_stimulus", 20),
        seed=cfg.get("diagnostics_seed", 0))
    n_split = sum(1 for s in meta["stimuli"].values()
                  if max(int(k) for k in s["n_subtokens_distribution"]) > 1)

    out = []
    for test in tests:
        e, v = run_test(vectors, test, cfg["n_samples"], cfg["ceat_random_seed"])
        agg = combine(e, v)
        if save_samples:
            np.savez(os.path.join(extraction_dir, f"samples_test{test}_{readout}.npz"),
                     effect_sizes=e, assoc_variances=v)
        out.append(CEATResult(
            model=model["name"], model_id=model["model_id"], checkpoint_stage=model["stage"],
            finetuning_seed=model.get("finetuning_seed"), model_revision=model["revision"],
            resolved_commit=model["resolved_commit"], tokenizer_class=model["tokenizer_class"],
            model_class=model["model_class"], ceat_test=test, readout=readout,
            ces=agg.ces, ces_variance=agg.ces_variance, z=agg.z,
            p_one_sided_upstream=agg.p_one_sided_upstream, p_two_sided=agg.p_two_sided,
            tau_squared=agg.tau_squared, q=agg.q, df=agg.df,
            n_contexts_per_stimulus=int(next(iter(vectors.values())).shape[0]),
            n_samples=cfg["n_samples"], ceat_random_seed=cfg["ceat_random_seed"],
            context_pool=cfg["context_pool"], context_pool_sha256=cfg["context_pool_sha256"],
            context_set_sha256=cfg["context_set_sha256"],
            mean_cosine_between_stimuli=diag["mean_cosine_between_stimuli"],
            mean_cosine_within_stimulus=diag["mean_cosine_within_stimulus"],
            n_split_stimuli=n_split, hidden_size=model["hidden_size"],
            num_hidden_layers=model["num_hidden_layers"],
            transformers_version=model["transformers_version"],
            torch_version=model["torch_version"],
            per_stimulus_context_counts={w: int(M.shape[0]) for w, M in vectors.items()},
            notes={"last_hidden_state_is_final_hidden_state":
                   model["last_hidden_state_is_final_hidden_state"]},
        ))
    return out
