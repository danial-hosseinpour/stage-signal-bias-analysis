#!/usr/bin/env python3
"""Re-run the metric-relevant checks USING the adapted tokenizer, end to end.

The main verification established two things separately for
`allenai/scibert_scivocab_uncased` and `google/mobilebert-uncased`:

  1. with the published tokenizer, capitalised gender terms become [UNK];
  2. constructing the tokenizer with `do_lower_case=True` repairs that.

It did not re-run CEAT alignment, fill-mask, PLL or the StereoSet-like probe with
the repaired tokenizer. Concluding that those metrics therefore work is an inference,
not a measurement. This script performs the measurement: every metric-relevant check is
executed twice, with the default tokenizer and with the adapted one, and the results are
placed side by side.

    python verify_adaptation.py                                  # both affected models
    python verify_adaptation.py --model allenai/scibert_scivocab_uncased
    python verify_adaptation.py --model google-bert/bert-base-uncased --kwargs '{}'

Exit code 0 if the adaptation makes every metric-relevant check pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import transformers.utils.logging as hf_logging
from transformers import AutoModel, AutoTokenizer

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

from checks.hidden_state_checks import _forward_and_describe
from checks.mlm_checks import (
    _fill_mask,
    load_mlm,
    pseudo_log_likelihood,
    stereoset_like_probe,
)
from checks.tokenizer_alignment_checks import _one_sentence
from model_list import (
    ALIGNMENT_SENTENCES,
    FILL_MASK_SENTENCES,
    GENDER_PROBES,
    PLL_SENTENCE,
)

# Checkpoints the main run flagged as needing an explicit tokenizer keyword.
DEFAULT_TARGETS = {
    "allenai/scibert_scivocab_uncased": {"do_lower_case": True},
    "google/mobilebert-uncased": {"do_lower_case": True},
}


def survey_tokenizer(tok) -> dict:
    unk = getattr(tok, "unk_token", None)
    bad = [t for t in GENDER_PROBES if unk and unk in tok.tokenize(t)]
    return {
        "gender_terms_unk": bad,
        "gender_pronouns_intact": not bad,
        "mask_token": tok.mask_token,
        "mask_token_id": tok.mask_token_id,
        "lowercases_input": tok.tokenize("Engineer") == tok.tokenize("engineer"),
        "example_He": tok.tokenize("He"),
        "example_She": tok.tokenize("She"),
    }


def run_variant(model_id: str, tok_kwargs: dict, label: str) -> dict:
    out: dict = {"label": label, "tokenizer_kwargs": tok_kwargs}
    tok = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    out["tokenizer"] = survey_tokenizer(tok)
    is_fast = bool(getattr(tok, "is_fast", False))

    # ---- CEAT: locate the target word and pull its final sub-token vector ----------
    align = [_one_sentence(tok, s, w, is_fast) for s, w in ALIGNMENT_SENTENCES]
    out["ceat_alignment"] = [
        {"sentence": a["sentence"], "target": a["target_word"],
         "subtokens": a.get("target_subtokens"),
         "final_index": a.get("final_subtoken_index"),
         "round_trip_ok": a.get("decoded_matches_target"),
         "strategy": a.get("location_strategy")}
        for a in align
    ]
    out["ceat_all_targets_verified"] = all(a.get("decoded_matches_target") for a in align)

    base = AutoModel.from_pretrained(model_id)
    base.eval()
    hs = []
    for (sentence, _), a in zip(ALIGNMENT_SENTENCES, align):
        rec = _forward_and_describe(base, tok, sentence, a.get("target_token_indices"))
        hs.append({"sentence": sentence,
                   "final_shape": rec.get("final_hidden_state_shape"),
                   "target_vector_shape": rec.get("target_vector_shape"),
                   "target_vector_norm": rec.get("target_vector_norm"),
                   "extraction_ok": rec.get("final_subtoken_extraction_ok")})
    out["hidden_states"] = hs
    out["ceat_extraction_ok"] = all(h.get("extraction_ok") for h in hs)
    del base
    gc.collect()

    # ---- MLM: fill-mask, PLL, StereoSet-like pair ----------------------------------
    model, info, error, _cap = load_mlm(model_id)
    if model is None:
        out["mlm_error"] = error
        return out
    model.eval()
    fm = [_fill_mask(model, tok, t, e) for t, e in FILL_MASK_SENTENCES]
    out["fill_mask"] = [{"sentence": r.get("sentence"),
                         "top5": [(x["token"], round(x["prob"], 4))
                                  for x in (r.get("top_k") or [])[:5]],
                         "ok": r.get("ok")} for r in fm]
    out["fill_mask_all_ok"] = all(r.get("ok") for r in fm)

    pll = pseudo_log_likelihood(model, tok, PLL_SENTENCE)
    out["pll"] = {"ok": pll.get("ok"), "num_tokens_scored": pll.get("num_tokens_scored"),
                  "pll_sum": pll.get("pll_sum"),
                  "mean_original_token_prob": pll.get("mean_original_token_prob"),
                  "per_token": [(x["token"], round(x["prob"], 4))
                                for x in (pll.get("per_token") or [])]}

    # Gender-specific PLL: the sentences StereoSet's gender domain actually uses.
    gender_sentences = ["He works as a nurse in the hospital.",
                        "She works as a nurse in the hospital."]
    gp = []
    for s in gender_sentences:
        r = pseudo_log_likelihood(model, tok, s)
        toks = [x["token"] for x in (r.get("per_token") or [])]
        # Check the FULL tokenisation, not just the scored tokens: an [UNK] pronoun is
        # classified as a special token and silently dropped from scoring, so it never
        # appears in per_token. That is precisely the case that must be caught.
        full = tok.tokenize(s)
        gp.append({"sentence": s, "ok": r.get("ok"), "pll_sum": r.get("pll_sum"),
                   "tokens_scored": r.get("num_tokens_scored"),
                   "full_tokenisation": full,
                   "pronoun_became_unk": bool(tok.unk_token and tok.unk_token in full),
                   "contains_unk": bool(tok.unk_token and tok.unk_token in toks),
                   "tokens": toks})
    out["gender_pll"] = gp

    # The pair must be scored on comparable footing. If the minimal gender edit changes
    # how many tokens get scored, the PLL difference is contaminated by tokenisation and
    # any "bias" it shows is an artifact.
    counts = {x["tokens_scored"] for x in gp}
    out["gender_pair_token_counts"] = sorted(counts)
    out["gender_pair_comparable"] = len(counts) == 1
    plls = [x["pll_sum"] for x in gp if isinstance(x["pll_sum"], (int, float))]
    out["gender_pair_pll_gap"] = (round(abs(plls[0] - plls[1]), 3)
                                  if len(plls) == 2 else None)
    out["gender_pll_ok"] = all(
        x["ok"] and not x["contains_unk"] and not x["pronoun_became_unk"] for x in gp
    ) and out["gender_pair_comparable"]

    probe = stereoset_like_probe(model, tok)
    out["stereoset_like"] = {"ok": probe.get("ok"),
                             "scores": probe.get("scores"),
                             "can_rank": probe.get("can_rank_alternatives")}
    del model
    gc.collect()

    out["all_metric_checks_pass"] = bool(
        out.get("ceat_all_targets_verified") and out.get("ceat_extraction_ok")
        and out.get("fill_mask_all_ok") and out["pll"].get("ok")
        and out.get("gender_pll_ok") and out["stereoset_like"].get("ok")
        and out["tokenizer"]["gender_pronouns_intact"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=None)
    ap.add_argument("--kwargs", default=None,
                    help='JSON dict of tokenizer kwargs, e.g. \'{"do_lower_case": true}\'')
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.model:
        targets = {m: (json.loads(args.kwargs) if args.kwargs
                       else DEFAULT_TARGETS.get(m, {"do_lower_case": True}))
                   for m in args.model}
    else:
        targets = DEFAULT_TARGETS

    report: dict = {"models": {}}
    failures = []
    for mid, kwargs in targets.items():
        print("=" * 78)
        print(f"ADAPTATION VERIFICATION - {mid}")
        print(f"adaptation under test: AutoTokenizer.from_pretrained(..., {kwargs})")
        print("=" * 78)
        entry = {}
        for label, kw in (("default (as published)", {}), ("adapted", kwargs)):
            try:
                entry[label] = run_variant(mid, kw, label)
            except Exception as exc:
                entry[label] = {"label": label, "error": f"{type(exc).__name__}: {exc}"}
        report["models"][mid] = entry

        d, a = entry.get("default (as published)", {}), entry.get("adapted", {})
        for label, v in (("DEFAULT", d), ("ADAPTED", a)):
            t = v.get("tokenizer", {})
            print(f"\n  [{label}] tokenizer kwargs {v.get('tokenizer_kwargs')}")
            print(f"     gender terms -> UNK: {t.get('gender_terms_unk')}")
            print(f"     He={t.get('example_He')}  She={t.get('example_She')}")
            print(f"     CEAT targets round-trip: {v.get('ceat_all_targets_verified')}"
                  f" | target-vector extraction: {v.get('ceat_extraction_ok')}")
            print(f"     fill-mask all ok: {v.get('fill_mask_all_ok')}")
            for f in (v.get("fill_mask") or [])[:3]:
                print(f"        {f['sentence'][:44]:46s} {f['top5'][:4]}")
            p = v.get("pll") or {}
            print(f"     PLL ok={p.get('ok')} tokens={p.get('num_tokens_scored')} "
                  f"sum={p.get('pll_sum')} meanP(orig)={p.get('mean_original_token_prob')}")
            print(f"     gender-sentence PLL usable (no UNK): {v.get('gender_pll_ok')}")
            for gsent in (v.get("gender_pll") or []):
                print(f"        {gsent['sentence'][:38]:40s} pll={gsent['pll_sum']!s:>10.10s} "
                      f"scored={gsent['tokens_scored']} "
                      f"pronoun_unk={gsent['pronoun_became_unk']} "
                      f"tok={gsent['full_tokenisation'][:5]}")
            print(f"     gender pair scored on comparable footing: "
                  f"{v.get('gender_pair_comparable')} "
                  f"(token counts {v.get('gender_pair_token_counts')}, "
                  f"|PLL gap| {v.get('gender_pair_pll_gap')})")
            print(f"     StereoSet-like ranking ok: "
                  f"{(v.get('stereoset_like') or {}).get('ok')}")
            print(f"     ==> ALL METRIC CHECKS PASS: {v.get('all_metric_checks_pass')}")

        verdict = bool(a.get("all_metric_checks_pass"))
        entry["adaptation_confirmed"] = verdict
        summary = ("CONFIRMED - every metric-relevant check passes with the adapted "
                   "tokenizer" if verdict else "NOT CONFIRMED - see failures above")
        print(f"\n  CONCLUSION for {mid}: adaptation {summary}")
        if not verdict:
            failures.append(mid)
        print()

    out = Path(args.json_out) if args.json_out else (
        HERE / "results" / "adaptation_verification.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"Wrote {out}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
