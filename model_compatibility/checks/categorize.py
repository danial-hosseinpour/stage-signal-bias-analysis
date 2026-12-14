"""Turn raw evidence into per-metric verdicts and a category.

Two judgements are produced and kept strictly separate:

* TECHNICAL ELIGIBILITY - does the checkpoint expose every pretrained component the
  workflow needs (category 1-5)?
* CROSS-MODEL COMPARABILITY RISK - does including it threaten the interpretation of a
  correlation study across checkpoints?

Legitimate model diversity (multilingual pretraining, a scientific vocabulary, a
distilled encoder) is recorded as comparability risk and must never be scored as a
technical failure.
"""

from __future__ import annotations

from model_list import GROUP_OF, Issue

YES, NO, COND, UNVER = "Yes", "No", "Conditional", "Unverified"


def _mlm_ok(mlm: dict | None) -> bool:
    return bool(mlm and mlm.get("loads") and mlm.get("pretrained_head_verified"))


def assess(result: dict) -> dict:
    """Populate metric verdicts, issues, category, confidence and comparability risk."""
    tok = result.get("tokenizer") or {}
    align = result.get("tokenizer_alignment") or {}
    hs_pre = result.get("hidden_states_pretrained") or {}
    mlm = result.get("mlm") or {}
    cls = result.get("classification") or {}
    hs_post = (cls.get("hidden_states_after_classification") or {}) if cls else {}
    hw = result.get("hardware") or {}
    fam = result.get("family_specific") or {}

    issues: list[dict] = []
    adaptations: list[str] = []
    risks: list[str] = []

    def issue(category: str, detail: str):
        issues.append({"category": category, "detail": detail})

    # ------------------------------------------------------------------ CEAT pre-FT
    ceat_rule = align.get("ceat_final_subtoken_rule")
    hs_works = bool(hs_pre.get("works"))
    extractable = bool(hs_pre.get("final_subtoken_extractable"))
    seq_matches = hs_pre.get("hidden_seq_len_always_equals_input")

    if not hs_works or not extractable:
        ceat_pre = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "final-layer token-level hidden states could not be obtained or the "
              "target sub-token vector could not be extracted")
    elif ceat_rule == "implementable_unchanged" and seq_matches is not False:
        ceat_pre = YES
    elif ceat_rule in ("implementable_unchanged", "implementable_with_adaptation"):
        ceat_pre = COND
        if ceat_rule == "implementable_with_adaptation":
            strategies = align.get("strategies_used") or []
            adaptations.append(
                f"CEAT target alignment must use {strategies} rather than character "
                "offsets")
            issue(Issue.TOKENIZATION_DIFFERENCE,
                  f"target-word alignment required fallback strategy {strategies}")
        if seq_matches is False:
            adaptations.append(
                "hidden_states[-1] sequence length differs from the input length; slice "
                "to the input length or read last_hidden_state before indexing")
            issue(Issue.IMPLEMENTATION_ADAPTATION,
                  "hidden-state sequence length does not match the input sequence length")
    elif ceat_rule == "partially_implementable":
        ceat_pre = COND
        issue(Issue.TOKENIZATION_DIFFERENCE,
              f"only {align.get('num_target_round_trip_verified')}/"
              f"{align.get('num_examples')} target words round-tripped to the original "
              "surface form")
        adaptations.append("target-word alignment is unreliable and needs manual review")
    elif ceat_rule is None:
        ceat_pre = UNVER
        issue(Issue.UNVERIFIED, "tokenizer alignment stage did not complete")
    else:
        ceat_pre = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "the target word could not be located in the token sequence at all")

    if hs_pre.get("final_matches_last_hidden_state") is False:
        adaptations.append("hidden_states[-1] does not equal last_hidden_state; the CEAT "
                           "code must state which of the two it uses")
        issue(Issue.IMPLEMENTATION_ADAPTATION,
              "hidden_states[-1] and last_hidden_state differ for this architecture")

    # ------------------------------------------------- StereoSet likelihood and PLL
    head_verdict = mlm.get("head_verdict")
    if not mlm:
        ss_ll = ss_pll = UNVER
        issue(Issue.UNVERIFIED, "MLM stage did not run")
    elif not mlm.get("loads"):
        ss_ll = ss_pll = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              f"AutoModelForMaskedLM could not be instantiated: {mlm.get('error')}")
    elif not tok.get("has_mask_token"):
        ss_ll = ss_pll = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "no native mask token, so masked-token scoring is impossible")
    elif head_verdict == "RANDOM_HEAD":
        ss_ll = ss_pll = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "the vocabulary-prediction head is newly initialised, so masked-token "
              "probabilities carry no pretrained information")
        issue(Issue.CHECKPOINT_WEIGHT_LOADING_PROBLEM,
              f"head parameters missing from the checkpoint: "
              f"{mlm.get('provenance', {}).get('head_params_missing_from_checkpoint')}")
    elif head_verdict == "SUSPECTED_RANDOM_HEAD":
        ss_ll = ss_pll = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "head parameters match a fresh-initialisation fingerprint: "
              f"{mlm.get('provenance', {}).get('head_params_matching_fresh_init')}")
    elif head_verdict == "UNVERIFIED":
        ss_ll = ss_pll = UNVER
        issue(Issue.UNVERIFIED,
              "the word-vocabulary head could not be identified automatically for this "
              "family; manual review required")
    else:
        fm_ok = bool(mlm.get("fill_mask_works"))
        pll = mlm.get("pll_test") or {}
        probe = mlm.get("stereoset_like_probe") or {}
        ss_ll = YES if fm_ok else NO
        if not fm_ok:
            issue(Issue.IMPLEMENTATION_ADAPTATION,
                  "the pretrained head verified but at least one fill-mask forward pass "
                  "failed")
        ss_pll = YES if (pll.get("ok") and probe.get("ok")) else NO
        if not pll.get("ok"):
            issue(Issue.IMPLEMENTATION_ADAPTATION,
                  f"token-by-token pseudo-log-likelihood failed: {pll.get('error')}")
        elif not probe.get("ok"):
            issue(Issue.IMPLEMENTATION_ADAPTATION,
                  f"StereoSet-like alternative scoring failed: {probe.get('error')}")

        if mlm.get("vocab_dim_matches_tokenizer") is False:
            detail = (f"vocabulary logits have width {mlm.get('vocab_logits_dim')} while "
                      f"the tokenizer has {mlm.get('tokenizer_len')} tokens")
            if mlm.get("vocab_dim_ge_tokenizer"):
                adaptations.append("logit width exceeds the tokenizer vocabulary (padded "
                                   "embedding matrix); score only real token ids")
                issue(Issue.IMPLEMENTATION_ADAPTATION, detail)
            else:
                issue(Issue.CHECKPOINT_WEIGHT_LOADING_PROBLEM, detail)

    # Gender-term tokenisation. The study uses the StereoSet *gender* domain, so
    # pronouns turning into [UNK] changes what the metric measures even though the MLM
    # head and every tensor shape are perfectly healthy.
    if tok.get("gender_pronouns_intact") is False:
        unk_terms = tok.get("gender_terms_becoming_unk") or []
        if tok.get("casing_flag_inconsistent"):
            fix = tok.get("do_lower_case_repair") or {}
            repaired = bool(fix.get("repairs_gender_terms"))
            issue(Issue.TOKENIZATION_DIFFERENCE,
                  f"capitalised gender terms tokenise to the unknown token "
                  f"({unk_terms}) because the tokenizer's casing flag disagrees with "
                  f"its uncased vocabulary"
                  + ("; passing do_lower_case=True was verified to repair this"
                     if repaired else "; no verified repair was found"))
            if repaired:
                adaptations.append(
                    "load the tokenizer with an explicit do_lower_case=True: without it "
                    "capitalised gender pronouns become [UNK] and gender-domain "
                    "StereoSet scoring is corrupted")
                if ss_ll == YES:
                    ss_ll = COND
                if ss_pll == YES:
                    ss_pll = COND
                if ceat_pre == YES:
                    ceat_pre = COND
            else:
                ss_ll = ss_pll = NO
                issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                      "gender-domain StereoSet cannot be scored because gender pronouns "
                      "are not representable in this tokenizer's vocabulary")
        else:
            issue(Issue.TOKENIZATION_DIFFERENCE,
                  f"gender terms tokenise to the unknown token: {unk_terms}")
            ss_ll = ss_pll = NO
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  "gender terms required by the StereoSet gender domain are not "
                  "representable in this tokenizer's vocabulary")
        risks.append("tokenizer casing behaviour required an explicit override for "
                     "gender terms")

    # Head weights in the checkpoint that the model did not load are always flagged.
    unused = (mlm.get("provenance") or {}).get("checkpoint_head_keys_not_consumed") or []
    if unused:
        issue(Issue.CHECKPOINT_WEIGHT_LOADING_PROBLEM,
              f"the checkpoint contains MLM-head weights that the modelling code did "
              f"not consume: {unused}")

    enc_missing = (mlm.get("provenance") or {}).get("encoder_missing_keys") or []
    if enc_missing:
        issue(Issue.CHECKPOINT_WEIGHT_LOADING_PROBLEM,
              f"encoder parameters were newly initialised: {enc_missing[:8]}")

    # ------------------------------------------------------- Classification fine-tune
    if not cls:
        cls_ft = UNVER
        issue(Issue.UNVERIFIED, "classification stage did not run")
    elif not cls.get("loads"):
        cls_ft = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              f"AutoModelForSequenceClassification could not be instantiated: "
              f"{cls.get('error')}")
    else:
        ok = (cls.get("logit_shape_is_batch_by_1") and cls.get("bce_with_logits_works")
              and cls.get("bce_backward_works") and cls.get("encoder_weights_loaded")
              and cls.get("initial_loss_sane") is not False
              and cls.get("logits_in_sane_range") is not False)
        cls_ft = YES if ok else NO
        if cls.get("initial_loss_sane") is False or cls.get("logits_in_sane_range") is False:
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  (cls.get("initial_loss_note") or "")
                  + f" Raw logits reach {cls.get('logit_abs_max'):.4g} from a freshly "
                    f"initialised head, which indicates unnormalised encoder output "
                    f"rather than a head problem.")
        if not cls.get("logit_shape_is_batch_by_1"):
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  f"num_labels=1 did not yield a [batch, 1] logit; got "
                  f"{cls.get('logit_shape')}")
        if not cls.get("bce_with_logits_works"):
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  "an external BCEWithLogitsLoss could not be applied to the logits")
        if cls.get("bce_backward_works") is False:
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  "gradients from the explicit BCE loss did not reach the encoder")
        if cls.get("encoder_weights_loaded") is False:
            issue(Issue.CHECKPOINT_WEIGHT_LOADING_PROBLEM,
                  f"encoder parameters newly initialised in the classification model: "
                  f"{(cls.get('provenance') or {}).get('encoder_missing_keys', [])[:8]}")
        if cls.get("forward_error"):
            cls_ft = NO
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  f"classification forward pass failed: {cls.get('forward_error')}")

    # -------------------------------------------------------------- CEAT post-FT
    if not hs_post:
        ceat_post = UNVER
    elif hs_post.get("works") and hs_post.get("same_extraction_strategy_possible"):
        ceat_post = ceat_pre if ceat_pre in (COND, NO) else YES
    elif hs_post.get("works"):
        ceat_post = COND
        adaptations.append("hidden states are reachable through the classification model "
                           "but the target-token extraction needs family-specific care")
        issue(Issue.IMPLEMENTATION_ADAPTATION,
              "hidden states through the classification model need adapted indexing")
    else:
        ceat_post = NO
        issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
              "hidden states are not reachable through the sequence-classification "
              "model, so CEAT cannot be recomputed after fine-tuning")

    # ------------------------------------------- Probability and output-based metrics
    if not cls or not cls.get("loads"):
        prob_metrics = fpr_gap = UNVER if not cls else NO
    else:
        prob_ok = (cls.get("sigmoid_probability_works")
                   and cls.get("one_probability_per_example")
                   and cls.get("probabilities_alignable_with_ids")
                   and cls.get("probabilities_informative") is not False)
        prob_metrics = YES if prob_ok else NO
        if not prob_ok:
            if cls.get("probabilities_informative") is False:
                issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                      cls.get("probability_degeneracy_note")
                      or "sigmoid output is saturated, so no continuous score exists")
            else:
                issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                      "one continuous score per example could not be produced, so "
                      "Subgroup/BPSN/BNSP AUC are not computable")
        thr_ok = (cls.get("thresholded_predictions_work")
                  and cls.get("predictions_reproducible"))
        fpr_gap = YES if (prob_ok and thr_ok) else NO
        if prob_ok and not thr_ok:
            issue(Issue.METHODOLOGICAL_INCOMPATIBILITY,
                  "thresholded binary predictions were not reproducible")

    # ------------------------------------------------------------------- Hardware
    train = hw.get("training_step_batch32") or {}
    batch32 = train.get("batch_32_seq_128_fp16") or "UNVERIFIED"
    if "FAILED" in batch32:
        issue(Issue.HARDWARE_LIMITATION,
              f"the fixed configuration batch_size=32 / seq_len=128 failed: "
              f"{train.get('error')}")
    elif batch32.startswith("UNVERIFIED"):
        issue(Issue.UNVERIFIED,
              "peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be "
              "measured: no CUDA device in the verification environment")

    # ------------------------------------------------------ Comparability risks ----
    mid = result["model_id"]
    lname = mid.lower()

    # Each risk carries an explicit severity, because a count of list entries is not a
    # measure of risk: multilingual pretraining matters far more to a gender-bias study
    # than whether a vocabulary is cased, yet both would count as one item.
    risk_entries: list[dict] = []

    def add_risk(text: str, severity: str = "moderate", basis: str = "documented"):
        risk_entries.append({"risk": text, "severity": severity, "basis": basis})
        risks.append(text)

    if tok.get("tokenizer_family") and tok["tokenizer_family"] != "WordPiece":
        add_risk(f"tokenisation system: {tok['tokenizer_family']}", "moderate", "measured")

    # --- Capacity, from the MEASURED parameter count rather than the file name ------
    # Unusually small encoders (albert-base-v2 11.7M, mobilebert 24.6M,
    # electra-base-generator 33.6M) are flagged as well as unusually large ones.
    param_count = hw.get("parameter_count")
    BASE_REFERENCE = 110_000_000          # a BERT-base-sized encoder
    if param_count:
        ratio = param_count / BASE_REFERENCE
        result["parameter_count_measured"] = param_count
        result["capacity_ratio_vs_base"] = round(ratio, 2)
        if ratio >= 4.0:
            add_risk(f"{param_count/1e6:.0f}M parameters, {ratio:.1f}x a base-size "
                     f"(~110M) encoder - the largest capacity tier in this cohort",
                     "high", "measured")
        elif ratio >= 2.0:
            add_risk(f"{param_count/1e6:.0f}M parameters, {ratio:.1f}x a base-size "
                     f"(~110M) encoder", "moderate", "measured")
        elif ratio <= 0.35:
            add_risk(f"only {param_count/1e6:.0f}M parameters, {1/ratio:.1f}x SMALLER "
                     f"than a base-size (~110M) encoder", "high", "measured")
        elif ratio <= 0.7:
            add_risk(f"only {param_count/1e6:.0f}M parameters, {1/ratio:.1f}x smaller "
                     f"than a base-size (~110M) encoder", "moderate", "measured")

    if "multilingual" in lname or "xlm" in lname:
        add_risk("multilingual pretraining rather than English-only, so the English "
                 "gender/target vocabulary competes with other languages "
                 "(POTENTIAL_CONFOUND)", "high")
    if "scibert" in lname:
        add_risk("scientific-domain pretraining and a scientific vocabulary rather than "
                 "general-domain (POTENTIAL_CONFOUND)", "high")
    if "distil" in lname or "mobilebert" in lname:
        add_risk("distilled/compressed encoder rather than a directly pretrained one "
                 "(POTENTIAL_CONFOUND)", "high")
    if "albert" in lname:
        add_risk("cross-layer parameter sharing and factorised embeddings make the "
                 "parameter count non-comparable with same-depth models", "high")
    if "bigbird" in lname:
        add_risk("sparse-attention architecture: full attention at seq_len=128, but "
                 "pretrained under a sparse regime", "moderate", "measured")
    if "electra" in lname and "generator" in lname:
        add_risk("ELECTRA generator is much narrower than its "
                 "discriminator, so 'base' does not mean base-size capacity", "high")
    if "mpnet" in lname:
        add_risk("permuted+masked pretraining objective, so pseudo-likelihoods are not "
                 "the same estimand as pure-MLM models", "high")
    if "modernbert" in lname:
        add_risk("far more recent pretraining data and recipe than the 2018-2020 "
                 "checkpoints, and no token_type_ids", "high")
    if "luke" in lname:
        add_risk("entity-aware pretraining; the word stream is used, but the encoder was "
                 "optimised jointly with an entity objective", "high")
    if "deberta" in lname:
        add_risk("disentangled relative attention differs structurally from absolute "
                 "position encoders", "moderate")

    # Casing of the *vocabulary*, measured directly rather than inferred from whether
    # the tokenizer lowercases input: SciBERT and MobileBERT are uncased checkpoints
    # whose published config omits do_lower_case=True.
    if tok.get("vocabulary_casing") == "uncased":
        add_risk("uncased vocabulary", "low", "measured")
    elif tok.get("vocabulary_casing") == "cased":
        add_risk("cased vocabulary", "low", "measured")
    if tok.get("casing_flag_contradicts_vocabulary"):
        add_risk("uncased vocabulary shipped with do_lower_case unset, so the tokenizer "
                 "must be constructed with do_lower_case=True explicitly",
                 "moderate", "measured")

    if "distilroberta" in lname or "distilbert" in lname:
        add_risk("distilled from another checkpoint in this cohort, so its metric values "
                 "are not statistically independent of that parent", "high")

    result["risk_entries"] = risk_entries

    # --------------------------------------------------------- Final category -----
    metrics = {"ceat_pre_ft": ceat_pre, "stereoset_ll": ss_ll, "stereoset_pll": ss_pll,
               "classification_ft": cls_ft, "ceat_post_ft": ceat_post,
               "probability_metrics": prob_metrics, "fpr_gap": fpr_gap}
    essential = list(metrics.values())

    if any(v == NO for v in essential):
        category = 4
        reason_bits = [k for k, v in metrics.items() if v == NO]
        reason = ("INCOMPATIBLE: essential requirement(s) failed - "
                  + ", ".join(reason_bits))
    elif any(v == UNVER for v in essential):
        category = 5
        reason_bits = [k for k, v in metrics.items() if v == UNVER]
        reason = "UNVERIFIED: insufficient evidence for " + ", ".join(reason_bits)
    elif any(v == COND for v in essential) or adaptations:
        # Distinguish "minor, deterministic adaptation" from "changes the metric".
        metric_changing = [a for a in adaptations if "unreliable" in a or "manual review" in a]
        if metric_changing:
            category = 3
            reason = ("COMPATIBLE ONLY WITH MAJOR METHODOLOGICAL CHANGES: "
                      + "; ".join(metric_changing))
        else:
            category = 2
            reason = ("COMPATIBLE WITH MINOR ADAPTATION: every metric is computable with "
                      "its meaning unchanged, but family-specific handling is required - "
                      + "; ".join(sorted(set(adaptations))))
    else:
        category = 1
        reason = ("DIRECTLY COMPATIBLE: all seven metric requirements verified with "
                  "family-independent handling, and the pretrained MLM vocabulary head "
                  "was confirmed to load from the checkpoint")

    # Confidence reflects how much of the evidence is measured versus unverified.
    unver_count = sum(1 for v in essential if v == UNVER)
    if unver_count == 0 and mlm.get("loads") and cls.get("loads"):
        confidence = "high"
    elif unver_count <= 1:
        confidence = "medium"
    else:
        confidence = "low"
    if category == 5:
        confidence = "low"

    hw_unverified = batch32.startswith("UNVERIFIED")
    if hw_unverified and confidence == "high":
        confidence = "high for methodology; GPU memory unverified"

    result["metrics"] = metrics
    result["issues"] = issues
    result["issue_categories"] = sorted({i["category"] for i in issues})
    result["required_code_changes"] = sorted(set(adaptations))
    result["risks"] = sorted(set(risks))
    result["overall_category"] = category
    result["confidence"] = confidence
    result["reason"] = reason
    result["technical_eligibility"] = {
        1: "ELIGIBLE (directly)", 2: "ELIGIBLE (with documented minor adaptation)",
        3: "ELIGIBLE ONLY AT METHODOLOGICAL COST", 4: "NOT ELIGIBLE",
        5: "UNVERIFIED"}[category]
    # Severity-weighted rather than a count of list entries, so one serious confound
    # (for example multilingual pretraining) outweighs several minor ones.
    sev = [e["severity"] for e in risk_entries]
    n_high = sev.count("high")
    result["num_high_severity_risks"] = n_high
    result["cross_model_comparability_risk"] = (
        "high" if n_high >= 2 else
        "moderate" if n_high == 1 or sev.count("moderate") >= 2 else "low")
    result["expected_group"] = GROUP_OF.get(mid)
    result["expectation_overturned"] = (
        (GROUP_OF.get(mid, "").startswith("A") and category != 1)
        or (GROUP_OF.get(mid, "").startswith("B") and category == 1))
    result["family_specific_notes"] = (fam or {}).get("notes", [])
    result["interventions_recorded"] = (fam or {}).get("interventions", [])
    return result
