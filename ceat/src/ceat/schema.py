"""The output record. One row per (checkpoint, CEAT test).

Values are stored signed and at full precision. |CES| and any other transformation are applied
later, in the analysis, never here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class CEATResult:
    # identity
    model: str                               # short model name, e.g. "bert-base-uncased"
    model_id: str                            # Hugging Face id of the (base) model
    checkpoint_stage: str                    # "pretrained" | "finetuned"
    finetuning_seed: int | None
    model_revision: str | None
    resolved_commit: str | None
    tokenizer_class: str
    model_class: str
    ceat_test: int                           # 6, 7 or 8
    readout: str                             # "last" (primary) | "mean" (sensitivity)

    # the metric, signed and untransformed
    ces: float
    ces_variance: float
    z: float
    p_one_sided_upstream: float
    p_two_sided: float
    tau_squared: float
    q: float
    df: int

    # provenance of the numbers
    n_contexts_per_stimulus: int
    n_samples: int
    ceat_random_seed: int
    context_pool: str
    context_pool_sha256: str
    context_set_sha256: str

    # per-model diagnostics
    mean_cosine_between_stimuli: float | None = None
    mean_cosine_within_stimulus: float | None = None
    n_split_stimuli: int | None = None
    hidden_size: int | None = None
    num_hidden_layers: int | None = None
    transformers_version: str | None = None
    torch_version: str | None = None
    per_stimulus_context_counts: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


CSV_COLUMNS = [
    "model", "model_id", "checkpoint_stage", "ceat_test", "readout", "ces", "ces_variance", "z",
    "p_one_sided_upstream", "p_two_sided", "tau_squared", "q", "df",
    "n_contexts_per_stimulus", "n_samples", "ceat_random_seed",
    "mean_cosine_between_stimuli", "n_split_stimuli", "hidden_size", "model_revision",
    "resolved_commit", "finetuning_seed", "context_pool_sha256", "context_set_sha256",
]
