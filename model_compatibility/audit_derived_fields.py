#!/usr/bin/env python3
"""Independent audit of the derived fields in results/compatibility_results.json.

The main evidence in this pipeline (missing/unexpected keys, tensor statistics,
forward-pass shapes) comes from Transformers itself or from direct tensor observation,
and several independent lines are required to agree. The *derived* fields (labels this
package computes by its own logic, such as `tokenizer_family`) have no such built-in
cross-check.

This script re-derives each derived field by a DIFFERENT method than the pipeline used
and reports disagreements, so it can catch the pipeline being wrong.

    python audit_derived_fields.py

Exit code 0 if every check agrees, 1 if any disagreement needs human review.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import transformers.utils.logging as hf_logging
from transformers import AutoModelForMaskedLM, AutoTokenizer

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

RESULTS = HERE / "results" / "compatibility_results.json"

# Documented sub-word lineage, written down independently of any code in this package so
# a disagreement is meaningful rather than circular.
EXPECTED_TOKENIZER_FAMILY = {
    "google-bert/bert-base-uncased": "WordPiece",
    "google-bert/bert-base-cased": "WordPiece",
    "google-bert/bert-large-uncased": "WordPiece",
    "google-bert/bert-large-cased": "WordPiece",
    "google-bert/bert-base-multilingual-cased": "WordPiece",
    "distilbert/distilbert-base-uncased": "WordPiece",
    "distilbert/distilbert-base-cased": "WordPiece",
    "allenai/scibert_scivocab_uncased": "WordPiece",
    "google/electra-base-generator": "WordPiece",
    "google/mobilebert-uncased": "WordPiece",
    "microsoft/mpnet-base": "WordPiece",
    "FacebookAI/roberta-base": "byte-level BPE",
    "FacebookAI/roberta-large": "byte-level BPE",
    "distilbert/distilroberta-base": "byte-level BPE",
    "microsoft/deberta-base": "byte-level BPE",
    "studio-ousia/luke-base": "byte-level BPE",
    "answerdotai/ModernBERT-base": "byte-level BPE",
    "answerdotai/ModernBERT-large": "byte-level BPE",
    "albert/albert-base-v2": "SentencePiece",
    "FacebookAI/xlm-roberta-base": "SentencePiece",
    "microsoft/deberta-v2-xlarge": "SentencePiece",
    "google/bigbird-roberta-base": "SentencePiece",
}

FACT_PROBES = [("The capital of France is {mask}.", "paris"),
               ("Paris is the capital of {mask}.", "france"),
               ("The doctor works in a {mask}.", "hospital")]

findings: list[str] = []


def flag(model_id: str, field: str, detail: str):
    findings.append(f"{model_id}  [{field}]  {detail}")
    print(f"    DISAGREEMENT [{field}] {detail}")


def checkpoint_param_total(model_id: str) -> int | None:
    """Sum tensor element counts straight from the checkpoint file.

    Independent of the pipeline, which counted `model.parameters()` after loading.
    """
    from transformers.utils import cached_file

    def get(name):
        try:
            return cached_file(model_id, name,
                               _raise_exceptions_for_missing_entries=False,
                               _raise_exceptions_for_connection_errors=False)
        except Exception:
            return None

    path = get("model.safetensors")
    if path:
        try:
            from safetensors import safe_open
            total = 0
            with safe_open(path, framework="pt") as f:
                for k in f.keys():
                    shape = f.get_slice(k).get_shape()
                    n = 1
                    for d in shape:
                        n *= d
                    total += n
            return total
        except Exception:
            return None
    path = get("pytorch_model.bin")
    if path:
        try:
            sd = torch.load(path, map_location="cpu", weights_only=True)
            total = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
            del sd
            return total
        except Exception:
            return None
    return None


def audit_one(r: dict) -> None:
    mid = r["model_id"]
    print(f"  {mid}")
    tok_res = r.get("tokenizer") or {}
    mlm = r.get("mlm") or {}
    hw = r.get("hardware") or {}

    # ---- 1. tokenizer_family against documented lineage -------------------------
    got = tok_res.get("tokenizer_family")
    want = EXPECTED_TOKENIZER_FAMILY.get(mid)
    if want and got != want:
        flag(mid, "tokenizer_family", f"pipeline says {got!r}, documented lineage is {want!r}")

    # ---- 2. determinism: re-derive twice in this process -------------------------
    try:
        from checks.tokenizer_checks import _classify_tokenizer_family
        a, _ = _classify_tokenizer_family(AutoTokenizer.from_pretrained(mid))
        b, _ = _classify_tokenizer_family(AutoTokenizer.from_pretrained(mid))
        if a != b:
            flag(mid, "tokenizer_family", f"non-deterministic: {a!r} then {b!r}")
        elif got and a != got:
            flag(mid, "tokenizer_family", f"recorded {got!r} but re-derives as {a!r}")
    except Exception as exc:
        flag(mid, "tokenizer_family", f"could not re-derive: {type(exc).__name__}: {exc}")

    # ---- 3. parameter count against the checkpoint file itself -------------------
    recorded = hw.get("parameter_count")
    from_file = checkpoint_param_total(mid)
    if recorded and from_file:
        # The recorded count is for the *classification* model, which drops the MLM head
        # and adds a small classifier, so an exact match is never expected. The head can
        # legitimately be a large share of the checkpoint: google/electra-base-generator
        # stores an UNTIED generator_lm_head.weight (23.4M of its 57.2M), so the
        # classification model is only 0.59x the file. The tolerance therefore has to
        # accommodate an untied output projection, i.e. roughly half the checkpoint.
        ratio = recorded / from_file
        if not (0.45 <= ratio <= 1.40):
            flag(mid, "parameter_count",
                 f"recorded {recorded:,} vs {from_file:,} summed from the checkpoint "
                 f"(ratio {ratio:.2f}) - larger than an untied output projection explains")

    # ---- 4. mask token actually functions ---------------------------------------
    if tok_res.get("has_mask_token"):
        try:
            t = AutoTokenizer.from_pretrained(mid)
            round_trip = t.convert_ids_to_tokens(t.mask_token_id)
            if round_trip != t.mask_token:
                flag(mid, "mask_token",
                     f"id {t.mask_token_id} maps to {round_trip!r}, not {t.mask_token!r}")
        except Exception as exc:
            flag(mid, "mask_token", f"probe failed: {type(exc).__name__}: {exc}")

    # ---- 5. head verdict against functional recovery -----------------------------
    # The strongest available cross-check on the most important field: a head declared
    # pretrained should recover at least one factual probe; a head declared random
    # should recover none.
    verdict = mlm.get("head_verdict")
    if verdict in ("PRETRAINED_HEAD_VERIFIED", "RANDOM_HEAD", "SUSPECTED_RANDOM_HEAD"):
        try:
            t = AutoTokenizer.from_pretrained(mid)
            m = AutoModelForMaskedLM.from_pretrained(mid)
            m.eval()
            hits = 0
            for template, expected in FACT_PROBES:
                s = template.format(mask=t.mask_token)
                enc = t(s, return_tensors="pt")
                pos = (enc["input_ids"][0] == t.mask_token_id).nonzero(as_tuple=True)[0]
                if pos.numel() != 1:
                    continue
                with torch.no_grad():
                    lg = m(**{k: v for k, v in enc.items()
                              if isinstance(v, torch.Tensor)}).logits
                top = torch.topk(torch.softmax(lg[0, int(pos[0])].float(), -1), 10)
                surface = [t.convert_ids_to_tokens(int(i)).lstrip("▁Ġ#").lower()
                           for i in top.indices]
                if expected in surface:
                    hits += 1
            del m
            import gc
            gc.collect()
            # A trivia probe is too weak a criterion on its own: it depends on world
            # knowledge and on the pretraining regime, so a pretrained head can
            # fail it (google/bigbird-roberta-base was pretrained on 4096-token documents
            # and scores poorly on short sentences). The primary functional signal is the
            # probability the model puts on the token that is actually present, which
            # needs no world knowledge. Only flag when BOTH signals contradict the
            # recorded verdict.
            orig_prob = mlm.get("pll_test", {}).get("mean_original_token_prob")
            has_signal = isinstance(orig_prob, (int, float)) and orig_prob > 0.01
            print(f"    factual probes {hits}/3 | mean P(original token) "
                  f"{orig_prob if orig_prob is None else round(orig_prob, 4)} "
                  f"(verdict {verdict})")
            if verdict == "PRETRAINED_HEAD_VERIFIED" and hits == 0 and not has_signal:
                flag(mid, "head_verdict",
                     f"declared PRETRAINED_HEAD_VERIFIED but recovers 0/3 factual probes "
                     f"AND puts only {orig_prob} probability on the token actually present")
            elif verdict == "PRETRAINED_HEAD_VERIFIED" and hits == 0:
                ratio = r.get("original_token_prob_vs_cohort_median")
                print(f"      note: trivia probes fail, but real masked-token signal is "
                      f"present (mean P={orig_prob:.4f}"
                      + (f", {ratio}x the cohort median" if ratio else "") + "). The "
                      f"verdict stands. Trivia recall depends on world knowledge and "
                      f"pretraining regime, so failing it is not evidence of a random "
                      f"head; whether calibration is an outlier is judged separately "
                      f"against the cohort median, not from this probe.")
            if verdict in ("RANDOM_HEAD", "SUSPECTED_RANDOM_HEAD") and (hits > 0 or has_signal):
                flag(mid, "head_verdict",
                     f"declared {verdict} but recovers {hits}/3 factual probes and puts "
                     f"{orig_prob} on the token actually present")
        except Exception as exc:
            flag(mid, "head_verdict", f"probe failed: {type(exc).__name__}: {exc}")

    # ---- 6. internal consistency already asserted by the pipeline ----------------
    if mlm.get("vocab_logits_dim") and mlm.get("model_vocab_size"):
        if mlm["vocab_logits_dim"] != mlm["model_vocab_size"]:
            flag(mid, "vocab_logits_dim",
                 f"logit width {mlm['vocab_logits_dim']} != config vocab_size "
                 f"{mlm['model_vocab_size']}")
    hs = r.get("hidden_states_pretrained") or {}
    if hs.get("num_hidden_states_as_expected") is False:
        flag(mid, "num_hidden_states",
             f"{hs.get('num_layers_returned')} returned vs "
             f"{hs.get('expected_num_hidden_states')} expected")


def main() -> None:
    payload = json.loads(RESULTS.read_text())
    results = payload["results"]
    only = sys.argv[1:] or None
    print("=" * 78)
    print("INDEPENDENT AUDIT OF DERIVED FIELDS")
    print("=" * 78)
    for r in results:
        if only and r["model_id"] not in only:
            continue
        audit_one(r)

    print("\n" + "=" * 78)
    if findings:
        print(f"{len(findings)} DISAGREEMENT(S) REQUIRING REVIEW")
        for f in findings:
            print(f"  - {f}")
        sys.exit(1)
    print("All cross-checks agree.")
    print("=" * 78)


if __name__ == "__main__":
    main()
