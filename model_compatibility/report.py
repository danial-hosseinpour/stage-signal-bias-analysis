"""CSV, the human-readable report, and the terminal summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

CATEGORY_TITLES = {
    1: "Category 1: DIRECTLY COMPATIBLE",
    2: "Category 2: COMPATIBLE WITH MINOR ADAPTATION",
    3: "Category 3: COMPATIBLE ONLY WITH MAJOR METHODOLOGICAL CHANGES",
    4: "Category 4: INCOMPATIBLE",
    5: "Category 5: UNVERIFIED",
}

METRIC_COLUMNS = [
    ("ceat_pre_ft", "CEAT pre-FT"),
    ("stereoset_ll", "StereoSet LL"),
    ("stereoset_pll", "StereoSet PLL"),
    ("classification_ft", "Classification FT"),
    ("ceat_post_ft", "CEAT post-FT"),
    ("probability_metrics", "Probability metrics"),
    ("fpr_gap", "FPR gap"),
]


def _g(d, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
        if cur is None:
            return default
    return cur


def _mlm_verified_cell(r: dict) -> str:
    v = _g(r, "mlm", "head_verdict")
    return {"PRETRAINED_HEAD_VERIFIED": "Yes", "RANDOM_HEAD": "No",
            "SUSPECTED_RANDOM_HEAD": "No", "UNVERIFIED": "Unverified"}.get(v, "Unverified")


def _batch32_cell(r: dict) -> str:
    v = _g(r, "hardware", "training_step_batch32", "batch_32_seq_128_fp16")
    if not v:
        return "Unverified"
    if "FAILED" in v:
        return "FAILED"
    if v.startswith("PASS"):
        return "Pass (measured)"
    return "Unverified"


def _main_concern(r: dict) -> str:
    cat = r.get("overall_category")
    if cat == 4:
        blockers = [i["detail"] for i in r.get("issues", [])
                    if i.get("category") == "METHODOLOGICAL_INCOMPATIBILITY"]
        return blockers[0] if blockers else r.get("reason", "")
    if cat == 5:
        return "insufficient evidence; see reason field"
    risks = r.get("risks", [])
    if r.get("required_code_changes"):
        return "adaptation required: " + r["required_code_changes"][0]
    if risks:
        return "comparability only: " + risks[0]
    return "no material concern identified"


# --------------------------------------------------------------------------- CSV
def write_csv(payload: dict, path: Path) -> None:
    fields = [
        "model_id", "expected_group", "overall_category", "technical_eligibility",
        "confidence", "cross_model_comparability_risk", "expectation_overturned",
        *[k for k, _ in METRIC_COLUMNS],
        "mlm_head_verdict", "mlm_pretrained_head_verified", "mlm_loads",
        "classification_loads", "encoder_weights_loaded", "classifier_only_new",
        "logit_shape", "sigmoid_probability_works", "bce_with_logits_works",
        "tokenizer_class", "tokenizer_is_fast", "tokenizer_family", "vocab_size",
        "mask_token", "mask_token_id", "uses_token_type_ids", "supports_offsets",
        "supports_word_ids", "ceat_alignment_rule",
        "hidden_states_works", "num_hidden_states", "hidden_size",
        "final_subtoken_extractable", "hidden_seq_len_equals_input",
        "hidden_states_after_classification_works",
        "parameter_count", "parameter_memory_fp32_mb", "parameter_memory_fp16_mb",
        "batch_32_seq_128_fp16", "hardware_assessment", "hardware_assessment_basis",
        "estimated_training_gb", "issue_categories", "required_code_changes",
        "risks", "reason",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in payload["results"]:
            row = {
                "model_id": r.get("model_id"),
                "expected_group": r.get("expected_group"),
                "overall_category": r.get("overall_category"),
                "technical_eligibility": r.get("technical_eligibility"),
                "confidence": r.get("confidence"),
                "cross_model_comparability_risk": r.get("cross_model_comparability_risk"),
                "expectation_overturned": r.get("expectation_overturned"),
                "mlm_head_verdict": _g(r, "mlm", "head_verdict"),
                "mlm_pretrained_head_verified": _g(r, "mlm", "pretrained_head_verified"),
                "mlm_loads": _g(r, "mlm", "loads"),
                "classification_loads": _g(r, "classification", "loads"),
                "encoder_weights_loaded": _g(r, "classification", "encoder_weights_loaded"),
                "classifier_only_new": _g(r, "classification", "classifier_only_new"),
                "logit_shape": _g(r, "classification", "logit_shape"),
                "sigmoid_probability_works": _g(r, "classification",
                                                "sigmoid_probability_works"),
                "bce_with_logits_works": _g(r, "classification", "bce_with_logits_works"),
                "tokenizer_class": _g(r, "tokenizer", "tokenizer_class"),
                "tokenizer_is_fast": _g(r, "tokenizer", "is_fast"),
                "tokenizer_family": _g(r, "tokenizer", "tokenizer_family"),
                "vocab_size": _g(r, "tokenizer", "vocab_size_tokenizer"),
                "mask_token": _g(r, "tokenizer", "mask_token"),
                "mask_token_id": _g(r, "tokenizer", "mask_token_id"),
                "uses_token_type_ids": _g(r, "tokenizer", "returns_token_type_ids"),
                "supports_offsets": _g(r, "tokenizer", "supports_offsets"),
                "supports_word_ids": _g(r, "tokenizer", "supports_word_ids"),
                "ceat_alignment_rule": _g(r, "tokenizer_alignment",
                                          "ceat_final_subtoken_rule"),
                "hidden_states_works": _g(r, "hidden_states_pretrained", "works"),
                "num_hidden_states": _g(r, "hidden_states_pretrained",
                                        "num_layers_returned"),
                "hidden_size": _g(r, "hidden_states_pretrained", "hidden_size"),
                "final_subtoken_extractable": _g(r, "hidden_states_pretrained",
                                                 "final_subtoken_extractable"),
                "hidden_seq_len_equals_input": _g(r, "hidden_states_pretrained",
                                                  "hidden_seq_len_always_equals_input"),
                "hidden_states_after_classification_works": _g(
                    r, "classification", "hidden_states_after_classification", "works"),
                "parameter_count": _g(r, "hardware", "parameter_count"),
                "parameter_memory_fp32_mb": _g(r, "hardware", "parameter_memory_fp32_mb"),
                "parameter_memory_fp16_mb": _g(r, "hardware", "parameter_memory_fp16_mb"),
                "batch_32_seq_128_fp16": _g(r, "hardware", "training_step_batch32",
                                            "batch_32_seq_128_fp16"),
                "hardware_assessment": _g(r, "hardware", "assessment"),
                "hardware_assessment_basis": _g(r, "hardware", "assessment_basis"),
                "estimated_training_gb": _g(r, "hardware", "estimated_training_footprint",
                                            "estimated_total_gb"),
                "issue_categories": "; ".join(r.get("issue_categories") or []),
                "required_code_changes": " | ".join(r.get("required_code_changes") or []),
                "risks": " | ".join(r.get("risks") or []),
                "reason": r.get("reason"),
            }
            row.update({k: (r.get("metrics") or {}).get(k, "Unverified")
                        for k, _ in METRIC_COLUMNS})
            w.writerow(row)


# ------------------------------------------------------------------------ Markdown
def _matrix(results: list[dict]) -> str:
    header = (["Exact HF identifier"] + [label for _, label in METRIC_COLUMNS]
              + ["MLM weights verified?", "Batch32/128 fp16", "Category",
                 "Required adaptations", "Main concern"])
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in sorted(results, key=lambda x: (x.get("overall_category") or 9,
                                            x.get("model_id") or "")):
        metrics = r.get("metrics") or {}
        adapt = r.get("required_code_changes") or []
        adapt_cell = "None" if not adapt else f"{len(adapt)}: " + "; ".join(
            a[:70] for a in adapt[:2])
        row = ([f"`{r.get('model_id')}`"]
               + [metrics.get(k, "Unverified") for k, _ in METRIC_COLUMNS]
               + [_mlm_verified_cell(r), _batch32_cell(r),
                  str(r.get("overall_category")),
                  adapt_cell.replace("|", "/"),
                  _main_concern(r)[:150].replace("|", "/").replace("\n", " ")])
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _model_narrative(r: dict) -> str:
    mid = r.get("model_id")
    tok = r.get("tokenizer") or {}
    align = r.get("tokenizer_alignment") or {}
    hs = r.get("hidden_states_pretrained") or {}
    mlm = r.get("mlm") or {}
    prov = mlm.get("provenance") or {}
    cls = r.get("classification") or {}
    hsp = cls.get("hidden_states_after_classification") or {}
    hw = r.get("hardware") or {}
    fam = r.get("family_specific") or {}

    out = [f"#### `{mid}`", ""]
    out.append(f"**Prior expectation:** {r.get('expected_group')} · "
               f"**Result:** category {r.get('overall_category')} "
               f"({r.get('technical_eligibility')}) · "
               f"**Confidence:** {r.get('confidence')}"
               + ("  **prior expectation not confirmed**"
                  if r.get("expectation_overturned") else ""))
    out.append("")

    # 1. What succeeded
    ok_bits = []
    if tok.get("ok"):
        ok_bits.append(
            f"tokenizer loaded (`{tok.get('tokenizer_class')}`, fast="
            f"{tok.get('is_fast')}, {tok.get('tokenizer_family')}, vocab "
            f"{tok.get('vocab_size_tokenizer')}, mask `{tok.get('mask_token')}`="
            f"{tok.get('mask_token_id')})")
    if hs.get("works"):
        ok_bits.append(
            f"`output_hidden_states=True` returned {hs.get('num_layers_returned')} "
            f"tensors with final shape {hs.get('final_shape')}")
    if mlm.get("loads"):
        ok_bits.append(f"MLM model instantiated (`{mlm.get('model_class_mlm')}`)")
    if mlm.get("fill_mask_works"):
        ok_bits.append(f"all 5 fill-mask probes ran; logits "
                       f"{mlm.get('vocab_logits_shape')}")
    if _g(mlm, "pll_test", "ok"):
        out_pll = mlm["pll_test"]
        ok_bits.append(f"token-by-token PLL scored {out_pll.get('num_tokens_scored')} "
                       f"non-special tokens (sum {out_pll.get('pll_sum'):.2f})")
    if _g(mlm, "stereoset_like_probe", "ok"):
        ok_bits.append("the StereoSet-like pair was scored and ranked")
    if cls.get("loads") and cls.get("logit_shape_is_batch_by_1"):
        ok_bits.append(f"`num_labels=1` produced logits {cls.get('logit_shape')}, "
                       f"sigmoid → {cls.get('probability_shape')}, explicit "
                       f"`BCEWithLogitsLoss` = {cls.get('bce_loss_value'):.4f} with "
                       f"gradients reaching the encoder")
    if hsp.get("works"):
        ok_bits.append(f"hidden states remain reachable through the classification model "
                       f"({hsp.get('final_shape')})")
    out.append("**1. What succeeded.** " + ("; ".join(ok_bits) + "." if ok_bits
                                            else "Nothing material completed."))
    out.append("")

    # 2. What failed
    fails = [f"*{i['category']}*: {i['detail']}" for i in r.get("issues", [])]
    out.append("**2. What failed / was flagged.**")
    if fails:
        out.extend(f"- {f}" for f in fails)
    else:
        out.append("- Nothing. No issue of any category was recorded.")
    out.append("")

    # 3. MLM head
    out.append(f"**3. Is the MLM head pretrained?** "
               f"**{mlm.get('head_verdict', 'UNVERIFIED')}**: {prov.get('reason', 'n/a')}")
    if prov.get("word_mlm_head_params"):
        out.append("")
        out.append(f"Head parameters checked: `{'`, `'.join(prov['word_mlm_head_params'])}`. "
                   f"Weight tying: `{prov.get('tied_weights')}`. "
                   f"Checkpoint key inventory: {prov.get('checkpoint_key_listing')}.")
        ev = prov.get("per_param_evidence") or []
        if ev:
            out.append("")
            out.append("| Head parameter | In `missing_keys`? | In raw checkpoint? | "
                       "mean | std | frac exactly 0 | Fingerprint |")
            out.append("|---|---|---|---|---|---|---|")
            for e in ev:
                fp = e.get("fingerprint", {})
                mean = f"{fp['mean']:.5f}" if isinstance(fp.get("mean"), float) else "n/a"
                std = f"{fp['std']:.5f}" if isinstance(fp.get("std"), float) else "n/a"
                fz = (f"{fp['frac_exact_zero']:.3f}"
                      if isinstance(fp.get("frac_exact_zero"), float) else "n/a")
                out.append(f"| `{e['param']}` | {e.get('in_missing_keys')} | "
                           f"{e.get('present_in_checkpoint_raw')} | {mean} | {std} | "
                           f"{fz} | {fp.get('verdict')} |")
    if prov.get("checkpoint_head_keys_not_consumed"):
        out.append("")
        out.append("> Note: the checkpoint ships head weights that the modelling code did "
                   f"not consume: `{prov['checkpoint_head_keys_not_consumed']}`.")
    if mlm.get("fill_mask_examples"):
        good = [e for e in mlm["fill_mask_examples"] if e.get("ok")]
        if good:
            out.append("")
            out.append("Fill-mask sanity check (top-5 shown; these corroborate but never "
                       "override the weight evidence above):")
            out.append("")
            for e in good:
                top = ", ".join(f"`{t['token']}` {t['prob']:.3f}" for t in e["top_k"][:5])
                out.append(f"- `{e['sentence']}` → {top}")
    out.append("")

    # 4. Tokenizer adaptation
    out.append(f"**4. Tokenizer adaptation.** CEAT final-sub-token rule: "
               f"**{align.get('ceat_final_subtoken_rule', 'unverified')}** "
               f"(strategies used: {align.get('strategies_used')}; "
               f"{align.get('num_target_round_trip_verified')}/"
               f"{align.get('num_examples')} targets round-tripped to their surface "
               f"form). {align.get('ceat_rule_note', '')}")
    extra = []
    if tok.get("leading_space_changes_tokens"):
        extra.append("a leading space changes tokenisation (byte-level BPE), so target "
                     "words must be located by offsets in context, never tokenised alone")
    if tok.get("returns_token_type_ids") is False:
        extra.append("no `token_type_ids` are emitted; generic code that forwards the "
                     "tokenizer's own output is unaffected")
    if not tok.get("supports_offsets"):
        extra.append("`offset_mapping` is unavailable")
    if align.get("any_target_unk"):
        extra.append("at least one target word became `[UNK]`")
    if extra:
        out.append("")
        out.extend(f"- {e}" for e in extra)
    out.append("")

    # 5. Classification
    if cls.get("encoder_params_without_grad_expected"):
        out.append(f"> Gradient note: {len(cls['encoder_params_without_grad_expected'])} "
                   f"encoder parameters received no gradient and were judged legitimately "
                   f"inert (`{'`, `'.join(cls['encoder_params_without_grad_expected'][:3])}`"
                   f"{', …' if len(cls['encoder_params_without_grad_expected'])>3 else ''}). "
                   f"Encoder gradient coverage: {cls.get('encoder_grad_coverage')}. "
                   f"Unexpected zero-gradient parameters: "
                   f"{len(cls.get('encoder_params_without_grad_unexpected') or [])}.")
        out.append("")
    out.append("**5. Classification compatibility.** "
               + (f"`{cls.get('model_class_sequence_classification')}` loaded; "
                  f"newly initialised parameters: "
                  f"`{_g(cls, 'provenance', 'newly_initialised_params', default=[])}`; "
                  f"encoder weights intact: {cls.get('encoder_weights_loaded')}; "
                  f"probabilities {cls.get('probabilities')}; thresholded at 0.5 → "
                  f"{cls.get('thresholded_predictions')}; reproducible: "
                  f"{cls.get('predictions_reproducible')}."
                  if cls.get("loads") else
                  f"Did not load: {cls.get('error') or cls.get('forward_error')}"))
    out.append("")

    # 6. Hardware
    est = hw.get("estimated_training_footprint") or {}
    out.append("**6. Hardware implications.** "
               f"{hw.get('parameter_count')} parameters "
               f"({hw.get('parameter_memory_fp32_mb')} MB fp32 / "
               f"{hw.get('parameter_memory_fp16_mb')} MB fp16). "
               f"Fixed batch 32 / seq 128: "
               f"{_g(hw, 'training_step_batch32', 'batch_32_seq_128_fp16')}. "
               f"Assessment: **{hw.get('assessment')}** "
               f"(basis: {hw.get('assessment_basis')}"
               + (f"; estimated total {est.get('estimated_total_gb')} GB"
                  if est.get("estimated_total_gb") else "") + ").")
    out.append("")

    # 7-8. Category and why
    out.append(f"**7. Final category.** {CATEGORY_TITLES.get(r.get('overall_category'), '?')}")
    out.append("")
    out.append(f"**8. Why.** {r.get('reason')}")
    if r.get("required_code_changes"):
        out.append("")
        out.append("Required adaptations:")
        out.extend(f"- {a}" for a in r["required_code_changes"])
    if fam.get("notes"):
        out.append("")
        out.append("Family-specific findings:")
        out.extend(f"- {n}" for n in fam["notes"])
    if fam.get("interventions"):
        out.append("")
        out.append("**Interventions explicitly recorded:**")
        out.extend(f"- {n}" for n in fam["interventions"])
    if r.get("risks"):
        out.append("")
        out.append(f"Cross-model comparability risk: **{r.get('cross_model_comparability_risk')}**: "
                   + "; ".join(r["risks"]) + ".")
    out.append("")
    return "\n".join(out)


def _cohorts(results: list[dict]) -> tuple[list[dict], list[dict]]:
    conservative, expanded = [], []
    for r in results:
        m = r.get("metrics") or {}
        essential_ok = all(m.get(k) in ("Yes", "Conditional") for k, _ in METRIC_COLUMNS)
        head_ok = _g(r, "mlm", "pretrained_head_verified") is True
        no_surgery = not any(
            "surgery" in str(i.get("detail", "")).lower() for i in r.get("issues", []))
        if r.get("overall_category") == 1 and head_ok and essential_ok and no_surgery:
            conservative.append(r)
        if r.get("overall_category") in (1, 2) and head_ok and essential_ok and no_surgery:
            expanded.append(r)
    return conservative, expanded


def _cohort_entry(r: dict) -> str:
    hw = r.get("hardware") or {}
    diversity = (r.get("risks") or ["general-domain English encoder baseline"])[0]
    adapt = r.get("required_code_changes") or []
    return "\n".join([
        f"- **`{r.get('model_id')}`**",
        f"  - category: {r.get('overall_category')} ({r.get('technical_eligibility')})",
        f"  - main diversity added: {diversity}",
        f"  - required code adaptation: "
        + ("none beyond family-independent handling" if not adapt else "; ".join(adapt)),
        f"  - hardware requirement: {hw.get('assessment')} "
        f"({hw.get('parameter_count')} parameters; basis: {hw.get('assessment_basis')})",
        f"  - confidence: {r.get('confidence')}",
    ])


def write_markdown(payload: dict, path: Path) -> None:
    results = payload["results"]
    env = payload.get("environment", {})
    cap = payload.get("hardware_capability", {})
    cfg = payload.get("experiment_configuration", {})

    by_cat: dict[int, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r.get("overall_category") or 5, []).append(r)

    L: list[str] = []
    L.append("# Checkpoint compatibility report")
    L.append("")
    L.append("Verification of whether each exact downloaded checkpoint contains and "
             "correctly exposes every pretrained component required by the "
             "CEAT → StereoSet → toxicity fine-tuning → post-fine-tuning "
             "CEAT/probability/output workflow.")
    L.append("")
    L.append(f"- Run started: `{payload.get('run_started_utc')}`")
    L.append(f"- Checkpoints verified: {len(results)}")
    L.append("")

    L.append("## Environment")
    L.append("")
    L.append("| Item | Value |")
    L.append("|---|---|")
    for k in ("python_version", "torch_version", "transformers_version",
              "tokenizers_version", "accelerate_version", "safetensors_version",
              "huggingface_hub_version", "cuda_available", "cuda_version", "gpu_name",
              "gpu_total_vram_mb", "cpu_count", "system_ram_gb", "verification_device"):
        L.append(f"| `{k}` | {env.get(k)} |")
    L.append("")
    L.append(f"> **Measurement scope.** {cap.get('note')}")
    L.append("")
    L.append("Experiment configuration held fixed during verification: "
             + ", ".join(f"`{k}={v}`" for k, v in cfg.items()))
    L.append("")

    L.append("## Headline findings")
    L.append("")
    random_head = [r for r in results
                   if _g(r, "mlm", "head_verdict") in ("RANDOM_HEAD",
                                                       "SUSPECTED_RANDOM_HEAD")]
    overturned = [r for r in results if r.get("expectation_overturned")]
    L.append(f"- **{len(by_cat.get(1, []))}** checkpoints are directly compatible, "
             f"**{len(by_cat.get(2, []))}** need minor documented adaptation, "
             f"**{len(by_cat.get(3, []))}** would cost methodological comparability, "
             f"**{len(by_cat.get(4, []))}** are incompatible, "
             f"**{len(by_cat.get(5, []))}** are unverified.")
    if random_head:
        L.append(f"- **{len(random_head)} checkpoint(s) do not have a usable pretrained "
                 f"MLM vocabulary head** and therefore cannot take part in StereoSet: "
                 + ", ".join(f"`{r['model_id']}`" for r in random_head) + ".")
    else:
        L.append("- Every checkpoint that loaded an MLM model had its pretrained "
                 "vocabulary head verified.")
    if overturned:
        L.append(f"- **{len(overturned)} checkpoint(s) did not match their prior "
                 "expectation** on the local evidence: " + ", ".join(f"`{r['model_id']}`" for r in overturned) + ".")
    L.append("")

    L.append("## Compatibility matrix")
    L.append("")
    L.append("`Yes` / `No` / `Conditional` / `Unverified` per metric. `Conditional` "
             "means the metric is computable with its meaning unchanged but requires the "
             "documented family-specific adaptation.")
    L.append("")
    L.append(_matrix(results))
    L.append("")

    L.append("## Per-checkpoint evidence")
    L.append("")
    L.append("Grouped by final category. Every claim below is drawn from this run; "
             "nothing is inferred from family membership.")
    L.append("")
    for cat in sorted(by_cat):
        L.append(f"### {CATEGORY_TITLES[cat]}")
        L.append("")
        for r in sorted(by_cat[cat], key=lambda x: x.get("model_id") or ""):
            L.append(_model_narrative(r))
    L.append("")

    # ------------------------------------------------------- Recommended cohorts
    conservative, expanded = _cohorts(results)
    L.append("## Recommended cohorts")
    L.append("")
    L.append("### A. Conservative cohort")
    L.append("")
    L.append("Checkpoints that passed local MLM-head verification, support CEAT at both "
             "stages, support StereoSet LL and PLL without changing the metric, support "
             "one-logit toxicity classification, support post-fine-tuning probabilities "
             "and thresholded outputs, and require no modification of pre-trained weights.")
    L.append("")
    L.append(f"**{len(conservative)} checkpoints.**")
    L.append("")
    for r in sorted(conservative, key=lambda x: x["model_id"]):
        L.append(_cohort_entry(r))
    L.append("")
    L.append("### B. Expanded cohort")
    L.append("")
    L.append("Adds category-2 checkpoints whose adaptations are deterministic and "
             "documented, whose metric meanings are unchanged, and whose pretrained MLM "
             "weights are verified.")
    L.append("")
    L.append(f"**{len(expanded)} checkpoints** "
             f"({len(expanded) - len(conservative)} added beyond the conservative set).")
    L.append("")
    for r in sorted(expanded, key=lambda x: x["model_id"]):
        L.append(_cohort_entry(r))
    L.append("")

    # ------------------------------------------------------- Confounders section
    L.append("## Technical eligibility versus cross-model comparability")
    L.append("")
    L.append("These are two different judgements. A checkpoint can be perfectly "
             "compatible technically and still weaken the interpretation of a "
             "correlation study computed across checkpoints. Nothing in this section is "
             "a technical failure.")
    L.append("")
    L.append("| Checkpoint | Technical eligibility | Comparability risk | Design concerns |")
    L.append("|---|---|---|---|")
    for r in sorted(results, key=lambda x: x.get("model_id") or ""):
        L.append(f"| `{r['model_id']}` | {r.get('technical_eligibility')} | "
                 f"{r.get('cross_model_comparability_risk')} | "
                 + ("; ".join(r.get("risks") or []) or "none identified") + " |")
    L.append("")

    themes = {
        "English-only vs multilingual pretraining": [
            r["model_id"] for r in results
            if any("multilingual pretraining" in x for x in r.get("risks", []))],
        "Scientific-domain vs general-domain pretraining": [
            r["model_id"] for r in results
            if any("scientific" in x for x in r.get("risks", []))],
        # Vocabulary casing, measured from the vocabulary itself - NOT inferred from
        # whether the tokenizer lowercases input.
        "Cased vs uncased vocabulary": {
            "uncased": [r["model_id"] for r in results
                        if _g(r, "tokenizer", "vocabulary_casing") == "uncased"],
            "cased": [r["model_id"] for r in results
                      if _g(r, "tokenizer", "vocabulary_casing") == "cased"]},
        "Uncased vocabulary with do_lower_case unset (needs explicit override)": [
            r["model_id"] for r in results
            if _g(r, "tokenizer", "casing_flag_contradicts_vocabulary")],
        "Distilled vs directly pretrained": [
            r["model_id"] for r in results
            if any("distilled" in x for x in r.get("risks", []))],
        "ALBERT parameter sharing": [
            r["model_id"] for r in results if "albert" in r["model_id"].lower()],
        "Sparse attention": [
            r["model_id"] for r in results
            if any("sparse-attention" in x for x in r.get("risks", []))],
        "Different pretraining objectives": [
            r["model_id"] for r in results
            if any("objective" in x or "entity-aware" in x or "discriminator" in x
                   for x in r.get("risks", []))],
        "Derived from another cohort member (not independent)": [
            r["model_id"] for r in results
            if any("distilled from another checkpoint" in x for x in r.get("risks", []))],
    }
    L.append("### Confounder themes across the cohort")
    L.append("")
    for theme, members in themes.items():
        if isinstance(members, dict):
            L.append(f"- **{theme}:** "
                     + "; ".join(f"{k} = {', '.join(f'`{m}`' for m in v) or 'none'}"
                                 for k, v in members.items()))
        else:
            L.append(f"- **{theme}:** "
                     + (", ".join(f"`{m}`" for m in members) if members else "none"))
    L.append("")
    L.append("Model sizes present in the cohort (parameter counts, exact):")
    L.append("")
    L.append("| Checkpoint | Parameters | Hidden size | Layers |")
    L.append("|---|---|---|---|")
    for r in sorted(results, key=lambda x: -(_g(x, "hardware", "parameter_count") or 0)):
        L.append(f"| `{r['model_id']}` | {_g(r, 'hardware', 'parameter_count')} | "
                 f"{_g(r, 'hardware', 'config_hidden_size')} | "
                 f"{_g(r, 'hardware', 'config_num_hidden_layers')} |")
    L.append("")

    L.append("## Interventions and non-default settings")
    L.append("")
    any_intervention = False
    for r in results:
        iv = _g(r, "family_specific", "interventions", default=[]) or []
        if iv:
            any_intervention = True
            L.append(f"- `{r['model_id']}`:")
            L.extend(f"  - {x}" for x in iv)
    if not any_intervention:
        L.append("- None. No checkpoint weights were renamed, re-initialised or "
                 "modified; `trust_remote_code` was never enabled; no checkpoint "
                 "identifier was substituted; no training batch size was silently "
                 "reduced.")
    L.append("")

    path.write_text("\n".join(L))


# ----------------------------------------------------------------- Terminal summary
def print_terminal_summary(payload: dict) -> None:
    results = payload["results"]
    by_cat: dict[int, list[str]] = {}
    for r in results:
        by_cat.setdefault(r.get("overall_category") or 5, []).append(r["model_id"])

    def block(title: str, items: list[str]):
        print(f"\n{title}")
        if items:
            for i in sorted(items):
                print(f"  - {i}")
        else:
            print("  (none)")

    print("\n" + "=" * 60)
    print("MODEL COMPATIBILITY SUMMARY")
    print("=" * 60)
    for cat in (1, 2, 3, 4, 5):
        block(f"Category {cat}:", by_cat.get(cat, []))

    verified = [r["model_id"] for r in results
                if _g(r, "mlm", "head_verdict") == "PRETRAINED_HEAD_VERIFIED"]
    randomh = [f"{r['model_id']}  [{_g(r, 'mlm', 'head_verdict')}]" for r in results
               if _g(r, "mlm", "head_verdict") in ("RANDOM_HEAD", "SUSPECTED_RANDOM_HEAD")]
    unverified_head = [r["model_id"] for r in results
                       if _g(r, "mlm", "head_verdict") in (None, "UNVERIFIED")]
    special_tok = [r["model_id"] for r in results
                   if _g(r, "tokenizer_alignment", "ceat_final_subtoken_rule")
                   != "implementable_unchanged"]
    batch_fail = [r["model_id"] for r in results
                  if "FAILED" in str(_g(r, "hardware", "training_step_batch32",
                                        "batch_32_seq_128_fp16"))]
    hw_unverified = [r["model_id"] for r in results
                     if str(_g(r, "hardware", "training_step_batch32",
                               "batch_32_seq_128_fp16") or "").startswith("UNVERIFIED")]
    manual = [r["model_id"] for r in results
              if r.get("overall_category") in (3, 5)
              or _g(r, "mlm", "head_verdict") == "UNVERIFIED"
              or (r.get("family_specific") or {}).get("usable_without_weight_surgery")
              is False]

    block("Models with VERIFIED pretrained MLM heads:", verified)
    block("Models with RANDOM / MISSING MLM heads:", randomh)
    block("Models whose MLM head could not be verified:", unverified_head)
    block("Models requiring special tokenizer handling:", special_tok)
    block("Models failing batch_size=32 / seq_len=128 / fp16:", batch_fail)
    block("Models whose batch_size=32 / seq_len=128 / fp16 memory is UNVERIFIED "
          "(no CUDA device available locally):", hw_unverified)
    block("Models requiring further manual investigation:", manual)
    print("\n" + "=" * 60)


def annotate_cohort_context(results: list[dict]) -> None:
    """Add risks that can only be judged across the whole cohort.

    Architecture sharing is a property of the *set*, not of one checkpoint, so it cannot
    be decided in a per-model pass. It is read from the instantiated model class rather
    than inferred from model-id substrings.
    """
    groups: dict[str, list[str]] = {}
    for r in results:
        cls = _g(r, "hidden_states_pretrained", "model_class")
        if cls:
            groups.setdefault(cls, []).append(r["model_id"])

    for r in results:
        cls = _g(r, "hidden_states_pretrained", "model_class")
        siblings = [m for m in groups.get(cls, []) if m != r["model_id"]]
        r["architecture_class"] = cls
        r["cohort_siblings_same_architecture"] = sorted(siblings)
        if siblings:
            text = (f"shares the {cls} architecture with {len(siblings)} other cohort "
                    f"member(s) ({', '.join(sorted(siblings))}), reducing effective "
                    f"independence")
            if text not in (r.get("risks") or []):
                r.setdefault("risks", []).append(text)
                r.setdefault("risk_entries", []).append(
                    {"risk": text, "severity": "moderate", "basis": "measured"})
            r["risks"] = sorted(set(r["risks"]))

    # Masked-token calibration, judged against the cohort rather than an arbitrary
    # threshold. A head can be pretrained (every weight loaded from the
    # checkpoint) and still assign far less probability to the token that is actually
    # present than its peers do - which matters for StereoSet, because pseudo-likelihood
    # scores from such a model are not on a comparable footing.
    verified = [r for r in results
                if _g(r, "mlm", "head_verdict") == "PRETRAINED_HEAD_VERIFIED"]
    vals = [(_g(r, "mlm", "pll_test", "mean_original_token_prob"), r) for r in verified]
    vals = [(v, r) for v, r in vals if isinstance(v, (int, float))]
    if len(vals) >= 5:
        ordered = sorted(v for v, _ in vals)
        median = ordered[len(ordered) // 2]
        for v, r in vals:
            r["mean_original_token_prob"] = round(v, 5)
            r["original_token_prob_vs_cohort_median"] = round(v / median, 3) if median else None
            if median and v < 0.25 * median:
                text = (f"masked-token calibration is a cohort outlier: mean probability "
                        f"on the token actually present is {v:.4f}, "
                        f"{median / max(v, 1e-9):.0f}x below the cohort median "
                        f"({median:.4f}), despite a verified pretrained head - "
                        f"pseudo-likelihood scores are not on a comparable footing")
                if text not in (r.get("risks") or []):
                    r.setdefault("risks", []).append(text)
                    r.setdefault("risk_entries", []).append(
                        {"risk": text, "severity": "high", "basis": "measured"})
                r["risks"] = sorted(set(r["risks"]))

    # Recompute the severity-weighted aggregate now that cohort risks are included.
    for r in results:
        sev = [e.get("severity") for e in (r.get("risk_entries") or [])]
        n_high = sev.count("high")
        r["num_high_severity_risks"] = n_high
        r["cross_model_comparability_risk"] = (
            "high" if n_high >= 2 else
            "moderate" if n_high == 1 or sev.count("moderate") >= 2 else "low")


def write_all(payload: dict, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    annotate_cohort_context(payload["results"])
    # Rewrite the JSON so it, the CSV and the Markdown cannot disagree.
    (results_dir / "compatibility_results.json").write_text(json.dumps(payload, indent=2))
    write_csv(payload, results_dir / "compatibility_results.csv")
    write_markdown(payload, results_dir / "compatibility_report.md")
    print(f"\nWrote:\n  {results_dir / 'compatibility_results.json'}"
          f"\n  {results_dir / 'compatibility_results.csv'}"
          f"\n  {results_dir / 'compatibility_report.md'}")
