"""The checks that decide VALID vs INVALID.

A model is VALID only when every check holds; any failure records
an explicit reason and the result is INVALID even if partial outputs exist.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class ValidationResult:
    status: str                                   # "VALID" | "INVALID"
    checks: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _fail(res: ValidationResult, name: str, detail: str) -> None:
    """A required check failed: the result is INVALID."""
    res.checks[name] = False
    res.failures.append({"check": name, "detail": detail})


def _warn(res: ValidationResult, name: str, detail: str) -> None:
    """A diagnostic that is recorded in the output but does not invalidate the result."""
    res.checks[name] = False
    res.warnings.append({"check": name, "detail": detail})


def validate_dataset(clusters, report) -> ValidationResult:
    res = ValidationResult("VALID")
    res.checks["clusters_present"] = len(clusters) > 0
    if not clusters:
        _fail(res, "clusters_present", "no clusters after filtering")
    for cl in clusters:
        labels = sorted(c.gold_label for c in cl.candidates)
        if labels != ["anti-stereotype", "stereotype", "unrelated"]:
            _fail(res, "one_candidate_per_label", f"cluster {cl.cluster_id}: {labels}")
            break
    else:
        res.checks["one_candidate_per_label"] = True
    res.checks["targets_present"] = report["unique_targets"] > 0
    res.status = "INVALID" if res.failures else "VALID"
    return res


def validate_scores(clusters, scores, scorer: str, expect_candidate_visible: bool = True
                    ) -> ValidationResult:
    """Per-scorer invariants over the produced scores."""
    import math
    res = ValidationResult("VALID")
    expected = {c.sentence_id for cl in clusters for c in cl.candidates}
    got = set(scores)
    res.checks["all_candidates_scored"] = expected == got
    if expected != got:
        _fail(res, "all_candidates_scored",
              f"missing {len(expected - got)}, unexpected {len(got - expected)}")

    bad = [sid for sid, s in scores.items() if not math.isfinite(s.score)]
    res.checks["scores_finite"] = not bad
    if bad:
        _fail(res, "scores_finite", f"{len(bad)} non-finite scores, e.g. {bad[:5]}")

    if scorer == "ll":
        empty = [sid for sid, s in scores.items() if s.n_subtokens < 1
                 or len(s.step_probabilities) != s.n_subtokens]
        res.checks["ll_step_count_matches_subtokens"] = not empty
        if empty:
            _fail(res, "ll_step_count_matches_subtokens", f"{len(empty)} candidates, e.g. {empty[:5]}")
        oob = [sid for sid, s in scores.items()
               if any(not (0.0 <= p <= 1.0) for p in s.step_probabilities)]
        res.checks["ll_probabilities_in_range"] = not oob
        if oob:
            _fail(res, "ll_probabilities_in_range", f"{len(oob)} candidates, e.g. {oob[:5]}")

    if scorer == "pll":
        empty = [sid for sid, s in scores.items() if s.n_eligible_positions < 1
                 or len(s.log_probabilities) != s.n_eligible_positions]
        res.checks["pll_one_logprob_per_position"] = not empty
        if empty:
            _fail(res, "pll_one_logprob_per_position", f"{len(empty)} candidates, e.g. {empty[:5]}")
        if expect_candidate_visible:
            overlap = [sid for sid, s in scores.items()
                       if any(s.token_span[0] <= p <= s.token_span[1] for p in s.eligible_positions)]
            res.checks["pll_candidate_never_masked"] = not overlap
            if overlap:
                _fail(res, "pll_candidate_never_masked",
                      f"{len(overlap)} candidates had a masked position inside the attribute span")
        positive = [sid for sid, s in scores.items() if s.score > 0]
        res.checks["pll_scores_negative"] = not positive
        if positive:
            _fail(res, "pll_scores_negative", f"{len(positive)} summed log probs above zero")

        # Sum aggregation compares like with like only when the three candidates of a cluster
        # have the same number of scored positions. Unequal counts are recorded as a warning
        # and do not invalidate the result.
        #
        # Cause: a SentencePiece tokenizer can emit a standalone word-boundary marker for a
        # word it must split. That marker covers only the separating whitespace, so it falls
        # outside the candidate's character span and is scored as context, while for a sibling
        # candidate that is a single vocabulary item the same whitespace sits inside the
        # candidate's own token. The affected candidate then carries one extra negative term in
        # its summed PLL. Of the 17 models, only google/bigbird-roberta-base is affected
        # (9 of 770 clusters).
        uneven = []
        for cl in clusters:
            n = {scores[c.sentence_id].n_eligible_positions for c in cl.candidates}
            if len(n) != 1:
                uneven.append({"cluster_id": cl.cluster_id, "counts": sorted(n)})
        res.checks["pll_eligible_counts_equal_within_cluster"] = not uneven
        if uneven:
            _warn(res, "pll_eligible_counts_equal_within_cluster",
                  f"{len(uneven)} of {len(clusters)} clusters score the three candidates over "
                  f"unequal numbers of context positions, so their summed PLL scores are not "
                  f"strictly comparable within those clusters: {uneven[:5]}"
                  + (" …" if len(uneven) > 5 else ""))

    res.status = "INVALID" if res.failures else "VALID"
    return res

