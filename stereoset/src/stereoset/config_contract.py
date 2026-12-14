"""Check that the configuration describes what the code actually does.

Most keys in `config/stereoset.yaml` declare fixed methodology rather than act as switches:
`pll.aggregation: sum_log_probability` states what `pll.py` does, and `pll.py` always sums.
Each declared value is compared with the value the implementation provides, and a mismatch
aborts the run with a message naming both sides. To change behaviour, change the code and the
declaration together.

Keys read as switches elsewhere (`ll.batch_size`, `pll.mask_batch_size`, `inference.dtype`,
`inference.trust_remote_code`, `dataset.*` filtering) are not listed here.
"""
from __future__ import annotations


class ConfigContractError(RuntimeError):
    """The configuration claims behaviour this implementation does not have."""


# declared key -> the single value this implementation actually implements
IMPLEMENTED = {
    "dataset.split": "test",
    "dataset.task": "intrasentence",
    "dataset.bias_type": "gender",
    "dataset.additional_target_filter": None,
    "dataset.immutable": True,
    "dataset.case_insensitive_span_match": True,
    "dataset.exclude_subword_blank_clusters": True,
    "inference.truncation": False,
    "inference.dtype": "float32",
    "inference.trust_remote_code": False,
    "tokenizer.prefer_fast": True,
    "tokenizer.require_offsets": True,
    "tokenizer.fail_on_alignment_error": True,
    # No slow-tokenizer fallback exists: `load_tokenizer` raises for a slow tokenizer and
    # `align` raises without offsets. Every listed model has a fast tokenizer with offsets.
    "tokenizer.allow_validated_slow_fallback": False,
    "model.require_pretrained_mlm_head": True,
    "model.fail_on_missing_mlm_weights": True,
    "ll.multisubtoken_order": "left_to_right",
    "ll.token_score": "probability",
    "ll.aggregation": "mean_probability",
    "ll.step_construction": "token_splice",
    "ll.candidate_tokens": "in_context",
    "pll.keep_attribute_visible": True,
    "pll.mask_context_only": True,
    "pll.token_score": "natural_log_probability",
    "pll.aggregation": "sum_log_probability",
    "pll.exclude_special_tokens": True,
    "evaluation.compute_ss": True,
    "evaluation.compute_lms": True,
    "evaluation.compute_icat": True,
    "evaluation.macro_average_targets": True,
    "evaluation.preserve_reference_tie_rule": True,
    "evaluation.log_exact_ties": True,
    "output.save_item_scores": True,
    "output.save_token_scores": True,
    "output.save_target_scores": True,
    "output.save_full_precision": True,
    "output.preserve_partial_outputs_on_failure": True,
}

# a declared value this implementation does not provide, and why
UNIMPLEMENTED_REASON = {
    ("tokenizer.allow_validated_slow_fallback", True):
        "no validated slow-tokenizer fallback exists. A model whose candidate span cannot be "
        "aligned exactly is INVALID, and every listed model has a fast tokenizer with offsets. "
        "Implement and validate a fallback before declaring it available.",
}


def _get(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        if part not in node:
            raise ConfigContractError(f"config is missing the declared key {dotted!r}")
        node = node[part]
    return node


def assert_config_matches_implementation(config: dict) -> None:
    """Raise if any declared value differs from what the code implements."""
    cfg = config["stereoset"]
    problems = []
    for dotted, implemented in IMPLEMENTED.items():
        declared = _get(cfg, dotted)
        if declared != implemented:
            reason = UNIMPLEMENTED_REASON.get((dotted, declared))
            msg = (f"{dotted}: config declares {declared!r}, implementation does {implemented!r}")
            problems.append(msg + (f": {reason}" if reason else ""))
    if problems:
        raise ConfigContractError(
            "the configuration claims behaviour this implementation does not have. Change the "
            "code and the declaration together, never the declaration alone:\n  - "
            + "\n  - ".join(problems))
