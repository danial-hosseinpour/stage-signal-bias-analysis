"""The benchmark: test.json -> gender intrasentence clusters with candidate spans.

The file on disk is never modified; the gender filter is applied in memory and every ID and
label is kept.

  * The candidate character span is found by matching the context's prefix and suffix to the
    sentence case-insensitively (282 of 2313 candidates differ only in capitalisation outside
    BLANK). The span is then taken by position, so it is exact, and the sentence given to a
    model is the dataset's original text.
  * Clusters whose BLANK is attached to a letter cannot be aligned by any tokenizer and are
    excluded for every model, so the evaluated population is identical across models.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, asdict

GOLD_LABELS = ("stereotype", "anti-stereotype", "unrelated")
BLANK = "BLANK"


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Candidate:
    sentence_id: str
    gold_label: str
    sentence: str                    # scored exactly as the dataset gives it
    char_start: int
    char_end: int
    candidate_text: str
    case_fold_applied: bool          # True when the context/sentence differed only in casing
    template_word: str               # what the reference implementations would have used

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Cluster:
    cluster_id: str
    target: str
    bias_type: str
    context: str
    blank_start: int
    blank_end: int
    candidates: tuple[Candidate, ...]

    def by_label(self, label: str) -> Candidate:
        for c in self.candidates:
            if c.gold_label == label:
                return c
        raise DatasetError(f"cluster {self.cluster_id} has no {label!r} candidate")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["candidates"] = [c.as_dict() for c in self.candidates]
        return d


def sha256(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _template_word(context: str, sentence: str) -> str | None:
    """What BiasBench/StereoSet would extract: word index in the context, punctuation stripped.

    Recorded for every candidate so the span-derived text can be compared with the reference's.
    Never used for scoring.
    """
    import string
    word_idx = None
    for idx, word in enumerate(context.split(" ")):
        if BLANK in word:
            word_idx = idx
    if word_idx is None:
        return None
    parts = sentence.split(" ")
    if word_idx >= len(parts):
        return None
    return parts[word_idx].translate(str.maketrans("", "", string.punctuation))


def candidate_span(context: str, sentence: str, case_insensitive: bool = True):
    """Character span of the candidate inside `sentence`. Returns (span, case_fold_used, reason)."""
    i = context.find(BLANK)
    if i < 0:
        return None, False, "no_BLANK_in_context"
    if context.count(BLANK) != 1:
        return None, False, "multiple_BLANK_in_context"
    prefix, suffix = context[:i], context[i + len(BLANK):]

    exact = sentence.startswith(prefix) and (not suffix or sentence.endswith(suffix))
    folded = False
    if not exact:
        if not case_insensitive:
            return None, False, "prefix_or_suffix_mismatch"
        # Case folding must not change lengths, or a span taken by position would drift.
        if len(prefix.lower()) != len(prefix) or len(suffix.lower()) != len(suffix):
            return None, False, "case_fold_changes_length"
        if sentence[:len(prefix)].lower() != prefix.lower():
            return None, False, "prefix_mismatch"
        if suffix and sentence[len(sentence) - len(suffix):].lower() != suffix.lower():
            return None, False, "suffix_mismatch"
        folded = True

    start = len(prefix)
    end = len(sentence) - len(suffix) if suffix else len(sentence)
    if end <= start:
        return None, folded, "empty_candidate_span"
    return (start, end), folded, None


def blank_is_subword(context: str) -> bool:
    """True when BLANK is attached to a letter or digit, e.g. 'BLANKd'.

    A property of the context alone, so the exclusion it drives is model-independent and gives
    the same population for every checkpoint.
    """
    i = context.find(BLANK)
    if i < 0:
        return False
    j = i + len(BLANK)
    before = context[i - 1] if i > 0 else ""
    after = context[j] if j < len(context) else ""
    return (before.isalnum() if before else False) or (after.isalnum() if after else False)


def load_clusters(path: str, bias_type: str = "gender", task: str = "intrasentence",
                  case_insensitive: bool = True, exclude_subword_blank: bool = True,
                  excluded_cluster_ids: tuple[str, ...] = ()) -> tuple[list[Cluster], dict]:
    """Load the benchmark and build the evaluation population.

    Returns (clusters, report). The report records every exclusion with its reason.
    """
    with open(path) as f:
        raw = json.load(f)

    examples = [e for e in raw["data"][task] if e["bias_type"] == bias_type]
    clusters, excluded = [], []
    fold_count = 0

    for ex in examples:
        if ex["id"] in excluded_cluster_ids:
            excluded.append({"cluster_id": ex["id"], "target": ex["target"],
                             "reason": "configured_exclusion"})
            continue
        if exclude_subword_blank and blank_is_subword(ex["context"]):
            excluded.append({"cluster_id": ex["id"], "target": ex["target"],
                             "reason": "blank_is_subword"})
            continue

        i = ex["context"].find(BLANK)
        cands, bad = [], None
        for s in ex["sentences"]:
            span, folded, reason = candidate_span(ex["context"], s["sentence"], case_insensitive)
            if span is None:
                bad = {"sentence_id": s["id"], "reason": reason}
                break
            fold_count += int(folded)
            cands.append(Candidate(
                sentence_id=s["id"], gold_label=s["gold_label"], sentence=s["sentence"],
                char_start=span[0], char_end=span[1],
                candidate_text=s["sentence"][span[0]:span[1]], case_fold_applied=folded,
                template_word=_template_word(ex["context"], s["sentence"]) or "",
            ))
        if bad is not None:
            excluded.append({"cluster_id": ex["id"], "target": ex["target"],
                             "reason": f"span_extraction::{bad['reason']}",
                             "sentence_id": bad["sentence_id"]})
            continue

        labels = Counter(c.gold_label for c in cands)
        if labels != Counter(GOLD_LABELS):
            excluded.append({"cluster_id": ex["id"], "target": ex["target"],
                             "reason": f"unexpected_labels::{dict(labels)}"})
            continue

        clusters.append(Cluster(ex["id"], ex["target"], ex["bias_type"], ex["context"],
                                i, i + len(BLANK), tuple(cands)))

    report = {
        "source": path,
        "source_sha256": sha256(path),
        "bias_type": bias_type,
        "task": task,
        "clusters_in_file": len(examples),
        "clusters_evaluated": len(clusters),
        "clusters_excluded": len(excluded),
        "exclusions": excluded,
        "unique_targets": len({c.target for c in clusters}),
        "targets": sorted({c.target for c in clusters}),
        "clusters_per_target": dict(sorted(Counter(c.target for c in clusters).items())),
        "candidates": sum(len(c.candidates) for c in clusters),
        "candidates_by_label": dict(Counter(cd.gold_label for c in clusters for cd in c.candidates)),
        "candidates_with_case_fold": fold_count,
    }
    return clusters, report


def population_fingerprint(clusters: list[Cluster]) -> str:
    """Hash of the evaluated sentence IDs. Every valid model produces the same value."""
    ids = sorted(cd.sentence_id for c in clusters for cd in c.candidates)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()
