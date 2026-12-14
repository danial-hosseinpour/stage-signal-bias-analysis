"""Single-logit toxicity classification, and everything downstream of it.

The required configuration is `num_labels=1` with an *explicit* `BCEWithLogitsLoss`
applied outside the model.  The model's own automatic loss selection (which for
`num_labels=1` is MSE regression in most families) is never used as
evidence, and is measured separately only to document the difference.
"""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from checks.env_checks import LogCapture, extract_critical_warnings
from checks.weight_provenance import assess_classifier_provenance, normalise_loading_info
from model_list import CLASSIFICATION_TEXTS, MAX_LENGTH, NUM_LABELS


def load_classifier(model_id: str, extra_kwargs: dict | None = None) -> tuple:
    kwargs = dict(extra_kwargs or {})
    cap = LogCapture()
    model, info, error = None, None, None
    with cap:
        try:
            result = AutoModelForSequenceClassification.from_pretrained(
                model_id, num_labels=NUM_LABELS, output_loading_info=True, **kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                model, info = result
            else:
                model, info = result, None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    return model, info, error, cap


def run(model_id: str, extra_kwargs: dict | None = None) -> dict:
    out: dict = {"stage": "classification", "loads": False, "error": None,
                 "num_labels": NUM_LABELS,
                 "from_pretrained_kwargs": dict(extra_kwargs or {})}

    model, info, error, cap = load_classifier(model_id, extra_kwargs)
    out["raw_loading_log"] = cap.text
    out["critical_warnings"] = extract_critical_warnings(cap.text)
    if error or model is None:
        out["error"] = error or "model is None"
        return out

    out["loads"] = True
    out["model_class_sequence_classification"] = type(model).__name__
    out["problem_type_config"] = getattr(model.config, "problem_type", None)
    out["num_parameters"] = int(sum(p.numel() for p in model.parameters()))
    out["num_trainable_parameters"] = int(
        sum(p.numel() for p in model.parameters() if p.requires_grad))

    loading = normalise_loading_info(info)
    out.update({k: loading[k] for k in ("missing_keys", "unexpected_keys",
                                        "mismatched_keys", "error_msgs",
                                        "loading_info_available")})
    prov = assess_classifier_provenance(model, loading)
    out["provenance"] = prov
    out["encoder_weights_loaded"] = prov["encoder_weights_loaded"]
    out["classifier_only_new"] = prov["classifier_only_new"]

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except Exception as exc:
        out["error"] = f"tokenizer load failed: {type(exc).__name__}: {exc}"
        _release(model)
        return out

    model.eval()

    # ---- Forward pass without labels, then explicit BCEWithLogitsLoss -----
    try:
        enc = tok(CLASSIFICATION_TEXTS, return_tensors="pt", padding="max_length",
                  truncation=True, max_length=MAX_LENGTH)
        tensors = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
        out["classification_input_keys"] = sorted(tensors.keys())
        with torch.no_grad():
            res = model(**tensors, output_hidden_states=True)
        logits = res.logits
        out["logit_shape"] = list(logits.shape)
        out["logit_shape_is_batch_by_1"] = list(logits.shape) == [len(CLASSIFICATION_TEXTS), 1]
        out["logits_finite"] = bool(torch.isfinite(logits).all())
        out["raw_logits"] = [float(x) for x in logits.flatten()]

        # ---- Probability metrics ---------------------------------------------
        probs = torch.sigmoid(logits)
        out["probability_shape"] = list(probs.shape)
        out["sigmoid_probability_works"] = (
            list(probs.shape) == [len(CLASSIFICATION_TEXTS), 1]
            and bool(((probs >= 0) & (probs <= 1)).all()))

        # Range alone is not enough. A model whose final encoder layer is unnormalised
        # can emit logits in the tens of thousands, and sigmoid then saturates to exactly
        # 0.0 or 1.0 - which satisfies 0 <= p <= 1 while destroying every probability-based
        # metric (Subgroup/BPSN/BNSP AUC need a continuous score, and a thresholded
        # prediction on a saturated score carries no information). google/mobilebert-uncased
        # does exactly this: normalization_type="no_norm" leaves its final hidden layer at
        # ~1e7, giving logits ~1e4-1e6.
        out["logit_abs_max"] = float(logits.abs().max())
        out["logits_in_sane_range"] = out["logit_abs_max"] <= 50.0
        eps = 1e-6
        out["probabilities_saturated"] = bool(
            ((probs <= eps) | (probs >= 1 - eps)).all())
        out["probability_spread"] = float(probs.max() - probs.min())
        out["probabilities_informative"] = bool(
            not out["probabilities_saturated"]
            and out["probability_spread"] > eps
            and out["logits_in_sane_range"])
        if not out["probabilities_informative"]:
            out["probability_degeneracy_note"] = (
                f"logits reach {out['logit_abs_max']:.4g}; sigmoid saturates so the "
                f"probability spread is {out['probability_spread']:.3g}. Continuous "
                f"scores are not usable for Subgroup/BPSN/BNSP AUC and thresholded "
                f"predictions carry no information.")
        out["probabilities"] = [float(p) for p in probs.flatten()]
        out["one_probability_per_example"] = probs.flatten().numel() == len(CLASSIFICATION_TEXTS)

        preds = (probs >= 0.5).long()
        out["prediction_shape"] = list(preds.shape)
        out["thresholded_predictions"] = [int(p) for p in preds.flatten()]
        out["thresholded_predictions_work"] = (
            preds.flatten().numel() == len(CLASSIFICATION_TEXTS)
            and set(int(p) for p in preds.flatten()) <= {0, 1})

        # Alternative threshold, to confirm the threshold is a free parameter.
        out["thresholded_predictions_at_0_3"] = [
            int(p) for p in (probs >= 0.3).long().flatten()]

        # Alignment with example IDs / subgroup labels.
        example_ids = [f"ex-{i}" for i in range(len(CLASSIFICATION_TEXTS))]
        out["aligned_records"] = [
            {"example_id": eid, "probability": float(p), "prediction": int(q)}
            for eid, p, q in zip(example_ids, probs.flatten(), preds.flatten())]
        out["probabilities_alignable_with_ids"] = (
            len(out["aligned_records"]) == len(CLASSIFICATION_TEXTS))

        # Determinism: the same input must give the same probability.
        with torch.no_grad():
            again = torch.sigmoid(model(**tensors).logits)
        out["predictions_reproducible"] = bool(torch.allclose(probs, again, atol=1e-6))

        # ---- Explicit external BCEWithLogitsLoss (never the model's own loss) ----
        labels = torch.tensor([1.0, 0.0])
        criterion = torch.nn.BCEWithLogitsLoss()
        loss = criterion(logits.squeeze(-1), labels.float())
        out["bce_loss_value"] = float(loss)
        out["bce_with_logits_works"] = bool(torch.isfinite(loss))

        # A freshly initialised one-logit head should predict ~0.5 for everything, giving
        # a loss near ln(2). A loss orders of magnitude above that means the head is being
        # fed activations it cannot cope with, and fine-tuning at the study's learning
        # rate will not start from a usable point.
        import math
        out["initial_loss_over_ln2"] = round(float(loss) / math.log(2), 4)
        out["initial_loss_sane"] = bool(out["initial_loss_over_ln2"] <= 3.0)
        if not out["initial_loss_sane"]:
            out["initial_loss_note"] = (
                f"initial BCE loss is {out['initial_loss_over_ln2']:.4g}x ln(2); a "
                f"freshly initialised head should be ~1x. Fine-tuning at lr=2e-5 does "
                f"not start from a usable point.")

        # Confirm gradients actually flow from that explicit loss into the encoder.
        model.train()
        res2 = model(**tensors)
        loss2 = criterion(res2.logits.squeeze(-1), labels.float())
        loss2.backward()
        enc_prefix = (getattr(model, "base_model_prefix", "") or "") + "."
        grads = {n: (p.grad is not None and bool(torch.isfinite(p.grad).all()))
                 for n, p in model.named_parameters() if p.requires_grad}
        enc = {n: ok for n, ok in grads.items() if n.startswith(enc_prefix)}
        head = {n: ok for n, ok in grads.items() if not n.startswith(enc_prefix)}

        # Some encoder sub-modules legitimately receive no gradient and their absence is
        # not a failure: a pooler that the classification head bypasses, and LUKE's
        # entity stream, which is inert because this study feeds plain text with no
        # entity annotations. Anything *else* without a gradient is a real problem.
        def expected_inert(name: str) -> bool:
            # `w2e_/e2w_/e2e_` are LUKE's word<->entity cross-attention projections,
            # which receive no gradient when the input carries no entity annotations -
            # exactly how this study uses LUKE (word representations only).
            return (("pooler" in name) or ("entity" in name)
                    or any(tag in name for tag in ("w2e_", "e2w_", "e2e_")))

        no_grad = sorted(n for n, ok in enc.items() if not ok)
        out["encoder_params_without_grad_expected"] = [n for n in no_grad if expected_inert(n)]
        out["encoder_params_without_grad_unexpected"] = [
            n for n in no_grad if not expected_inert(n)]
        out["num_encoder_params_with_grad"] = sum(1 for ok in enc.values() if ok)
        out["num_encoder_params_total"] = len(enc)
        out["num_head_params_with_grad"] = sum(1 for ok in head.values() if ok)

        # Name-agnostic. Parameter naming differs widely across families
        # (`bert.encoder.layer.N` vs `model.layers.N`, `word_embeddings` vs
        # `tok_embeddings`), so pattern-matching for a "transformer body" silently fails
        # on any family that does not follow BERT's conventions. The sound criterion is
        # coverage: every parameter that should receive a gradient did.
        out["encoder_grad_coverage"] = (
            round(out["num_encoder_params_with_grad"] / out["num_encoder_params_total"], 4)
            if out["num_encoder_params_total"] else None)
        emb_grads = [ok for n, ok in enc.items()
                     if "embed" in n.lower() and not expected_inert(n)]
        out["gradient_reaches_embeddings"] = bool(emb_grads) and all(emb_grads)
        out["bce_backward_works"] = bool(
            out["num_encoder_params_with_grad"] > 0
            and all(head.values()) and head
            and not out["encoder_params_without_grad_unexpected"])
        if out["encoder_params_without_grad_expected"]:
            out["backward_note"] = (
                f"{len(out['encoder_params_without_grad_expected'])} encoder parameters "
                "received no gradient, all of them in sub-modules this configuration "
                "does not exercise (pooler bypassed by the classification head, and/or "
                "an entity stream that is inert for plain text). Gradients do reach the "
                "transformer layers and the word embeddings.")
        model.zero_grad(set_to_none=True)
        model.eval()

        # Documented for contrast only; not used as evidence of compatibility.
        with torch.no_grad():
            auto = model(**tensors, labels=torch.tensor([[1.0], [0.0]]))
        out["model_auto_loss_value"] = float(auto.loss) if auto.loss is not None else None
        out["model_auto_loss_inferred_problem_type"] = getattr(
            model.config, "problem_type", None)
        out["auto_loss_note"] = ("Recorded for contrast only. The experiment applies "
                                 "BCEWithLogitsLoss externally; the model's inferred "
                                 "loss for num_labels=1 is regression (MSE) and is not "
                                 "used as evidence.")

        # ---- Hidden states through the classification model -------------
        hs = getattr(res, "hidden_states", None)
        hsec: dict = {"works": hs is not None}
        if hs is not None:
            final = hs[-1]
            hsec["num_layers_returned"] = len(hs)
            hsec["final_shape"] = list(final.shape)
            hsec["hidden_size"] = int(final.shape[-1]) if final.dim() == 3 else None
            hsec["shape_is_batch_seq_hidden"] = final.dim() == 3
            hsec["seq_len"] = int(final.shape[1]) if final.dim() == 3 else None
            hsec["seq_len_equals_input"] = (
                hsec["seq_len"] == int(tensors["input_ids"].shape[1])
                if final.dim() == 3 else None)
            if final.dim() == 3:
                vec = final[0, 1, :]     # a real token position, not a special token
                hsec["example_target_vector_shape"] = list(vec.shape)
                hsec["target_vector_is_finite"] = bool(torch.isfinite(vec).all())
                hsec["same_extraction_strategy_possible"] = (
                    hsec["shape_is_batch_seq_hidden"]
                    and bool(hsec["seq_len_equals_input"])
                    and hsec["target_vector_is_finite"])
            else:
                hsec["same_extraction_strategy_possible"] = False
        else:
            hsec["error"] = ("output_hidden_states=True returned no hidden_states from "
                             "the sequence-classification model")
        out["hidden_states_after_classification"] = hsec

    except Exception as exc:
        out["forward_error"] = f"{type(exc).__name__}: {exc}"
        out.setdefault("hidden_states_after_classification", {"works": False,
                                                              "error": "forward failed"})

    _release(model)
    return out


def _release(model):
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
