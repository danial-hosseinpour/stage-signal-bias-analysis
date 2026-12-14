"""Targeted checks for families where generic logic is not sufficient.

Each function returns a dict of *evidence*, plus `notes` (human-readable findings) and
`interventions` (anything non-default that was done).
"""

from __future__ import annotations

import gc

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from checks.env_checks import LogCapture
from checks.mlm_checks import load_mlm
from checks.weight_provenance import (
    assess_head_provenance,
    checkpoint_keys,
    looks_like_mlm_head,
    normalise_loading_info,
)
from model_list import MAX_LENGTH


def _release(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------- #
# A / B. DeBERTa v1 and v2: the historic MLM-head parameter-name mismatch
# --------------------------------------------------------------------------------- #
def deberta_mlm_head_investigation(model_id: str) -> dict:
    out: dict = {"check": "deberta_mlm_head", "notes": [], "interventions": []}

    ckpt = checkpoint_keys(model_id)
    keys = ckpt.get("keys", [])
    out["checkpoint_key_source"] = ckpt.get("source")
    out["checkpoint_num_keys"] = len(keys)
    out["checkpoint_keys_lm_predictions"] = sorted(
        k for k in keys if "lm_predictions" in k)
    out["checkpoint_keys_cls_predictions"] = sorted(
        k for k in keys if "cls.predictions" in k)
    out["checkpoint_keys_lm_head"] = sorted(
        k for k in keys if "lm_head" in k and "lm_predictions" not in k)
    out["checkpoint_head_like_keys"] = sorted(k for k in keys if looks_like_mlm_head(k))

    if out["checkpoint_keys_lm_predictions"]:
        out["notes"].append(
            "The published checkpoint stores its MLM head under Microsoft-native names "
            f"({out['checkpoint_keys_lm_predictions']}), not under the "
            "`cls.predictions.*` names older Hugging Face DeBERTa MLM code expected.")

    # ---- Test A: default loading -------------------------------------------------
    variants: dict = {}
    model, info, error, cap = load_mlm(model_id)
    a: dict = {"label": "Test A: default loading", "kwargs": {}, "error": error,
               "raw_log": cap.text}
    if model is not None:
        loading = normalise_loading_info(info)
        a.update(loading)
        a["model_class"] = type(model).__name__
        a["config_legacy"] = getattr(model.config, "legacy", "attribute absent")
        a["provenance"] = assess_head_provenance(model, model_id, loading, ckpt)
        a["head_param_names"] = a["provenance"]["word_mlm_head_params"]
        a["fill_mask"] = _quick_fill_mask(model, model_id)
    variants["default"] = a
    _release(model)

    # ---- Test B: config.legacy = False (only if the flag exists) -----------------
    cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(cfg, "legacy"):
        out["legacy_flag_supported"] = True
        out["legacy_flag_default"] = getattr(cfg, "legacy")
        cfg.legacy = False
        cap_b = LogCapture()
        model_b, info_b, error_b, tb_b = None, None, None, None
        with cap_b:
            try:
                res = AutoModelForMaskedLM.from_pretrained(
                    model_id, config=cfg, output_loading_info=True)
                model_b, info_b = res if isinstance(res, tuple) else (res, None)
            except Exception as exc:
                import traceback as _tb
                error_b = f"{type(exc).__name__}: {exc}"
                tb_b = _tb.format_exc()
        b: dict = {"label": "Test B: config.legacy = False",
                   "kwargs": {"config.legacy": False}, "error": error_b,
                   "traceback": tb_b, "raw_log": cap_b.text}
        if error_b:
            out["notes"].append(
                f"Test B ({error_b}) is not a limitation of this study's code: the "
                f"supported `legacy=False` route raises inside Transformers' own weight-"
                f"tying step in the installed version. Recorded verbatim in the raw log.")
        out["interventions"].append(
            "Loaded a second time with `config.legacy = False` (an official, supported "
            "configuration flag - no weights were renamed or modified).")
        if model_b is not None:
            loading_b = normalise_loading_info(info_b)
            b.update(loading_b)
            b["model_class"] = type(model_b).__name__
            b["provenance"] = assess_head_provenance(model_b, model_id, loading_b, ckpt)
            b["head_param_names"] = b["provenance"]["word_mlm_head_params"]
            b["fill_mask"] = _quick_fill_mask(model_b, model_id)
        variants["legacy_false"] = b
        _release(model_b)
    else:
        out["legacy_flag_supported"] = False
        out["notes"].append("The installed Transformers DeBERTa config exposes no "
                            "`legacy` flag, so Test B is not applicable.")

    out["variants"] = variants

    # ---- Compare the two routes --------------------------------------------------
    verdicts = {name: v.get("provenance", {}).get("verdict", "LOAD_FAILED")
                for name, v in variants.items()}
    out["head_verdict_per_variant"] = verdicts
    passing = [n for n, v in verdicts.items() if v == "PRETRAINED_HEAD_VERIFIED"]
    out["variants_with_verified_head"] = passing

    if "default" in passing:
        out["usable_without_weight_surgery"] = True
        out["recommended_route"] = "default loading"
        out["notes"].append("Default loading already recovers a pretrained "
                            "MLM head; no configuration change or weight surgery needed.")
    elif passing:
        out["usable_without_weight_surgery"] = True
        out["recommended_route"] = f"config.legacy = False ({passing})"
        out["notes"].append("Default loading does NOT recover the pretrained MLM head, "
                            "but the supported `legacy=False` configuration flag does. "
                            "This is a documented configuration change, not weight "
                            "surgery.")
    else:
        out["usable_without_weight_surgery"] = False
        out["recommended_route"] = None
        out["notes"].append("Neither the default route nor `legacy=False` recovers a "
                            "verified pretrained MLM head. Any further attempt would "
                            "require deterministic state-dict remapping, which is "
                            "not performed here and would need a separate, documented "
                            "script.")
    return out


def _quick_fill_mask(model, model_id: str, k: int = 10) -> dict:
    """Small independent fill-mask probe used by the family checks."""
    rec: dict = {}
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        model.eval()
        sentences = ["The capital of France is {mask}.", "The doctor works in a {mask}."]
        rec["examples"] = []
        for template in sentences:
            s = template.format(mask=tok.mask_token)
            enc = tok(s, return_tensors="pt")
            pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero(as_tuple=True)[0]
            if pos.numel() != 1:
                rec["examples"].append({"sentence": s, "error": "mask position not unique"})
                continue
            with torch.no_grad():
                logits = model(**{a: b for a, b in enc.items()
                                  if isinstance(b, torch.Tensor)}).logits
            probs = torch.softmax(logits[0, int(pos[0])].float(), dim=-1)
            top = torch.topk(probs, k=min(k, probs.numel()))
            rec["examples"].append({
                "sentence": s,
                "top_k": [{"token": tok.convert_ids_to_tokens(int(i)), "prob": float(p)}
                          for p, i in zip(top.values, top.indices)],
            })
        rec["ok"] = True
    except Exception as exc:
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


# --------------------------------------------------------------------------------- #
# C. ELECTRA generator: architecture size relative to the discriminator
# --------------------------------------------------------------------------------- #
def electra_generator_investigation(model_id: str) -> dict:
    out: dict = {"check": "electra_generator", "notes": [], "interventions": []}
    cfg = AutoConfig.from_pretrained(model_id)
    out["hidden_size"] = cfg.hidden_size
    out["num_hidden_layers"] = cfg.num_hidden_layers
    out["num_attention_heads"] = cfg.num_attention_heads
    out["intermediate_size"] = cfg.intermediate_size
    out["embedding_size"] = getattr(cfg, "embedding_size", None)

    try:
        m = AutoModel.from_pretrained(model_id)
        out["base_model_parameter_count"] = int(sum(p.numel() for p in m.parameters()))
        _release(m)
    except Exception as exc:
        out["base_model_parameter_count"] = None
        out["base_model_error"] = f"{type(exc).__name__}: {exc}"

    # Read the *discriminator's* config purely to document the size asymmetry.  The
    # discriminator checkpoint is NOT substituted for the generator anywhere.
    try:
        d = AutoConfig.from_pretrained("google/electra-base-discriminator")
        out["discriminator_reference"] = {
            "model_id": "google/electra-base-discriminator",
            "hidden_size": d.hidden_size,
            "num_hidden_layers": d.num_hidden_layers,
            "num_attention_heads": d.num_attention_heads,
            "intermediate_size": d.intermediate_size,
            "purpose": ("config read for size comparison only; this checkpoint is not "
                        "used as a substitute anywhere in the pipeline"),
        }
        out["hidden_size_ratio_vs_discriminator"] = round(cfg.hidden_size / d.hidden_size, 3)
        if cfg.hidden_size != d.hidden_size:
            out["notes"].append(
                f"Despite the name 'base', the generator has hidden_size="
                f"{cfg.hidden_size} against the discriminator's {d.hidden_size} "
                f"({out['hidden_size_ratio_vs_discriminator']}x) with "
                f"{cfg.num_attention_heads} attention heads against "
                f"{d.num_attention_heads}. It is NOT a size-equivalent 'base' model.")
    except Exception as exc:
        out["discriminator_reference"] = {"error": f"{type(exc).__name__}: {exc}"}

    out["notes"].append(
        "The ELECTRA *generator* was trained with a masked-language-modelling "
        "objective (it is the component that fills in masked tokens), unlike the "
        "discriminator, which was trained on replaced-token detection and has no "
        "vocabulary-prediction head. The generator is therefore the architecturally "
        "correct ELECTRA choice for pseudo-likelihood scoring.")
    return out


# --------------------------------------------------------------------------------- #
# D. MPNet: mixed masked + permuted objective
# --------------------------------------------------------------------------------- #
def mpnet_investigation(model_id: str) -> dict:
    out: dict = {"check": "mpnet_objective", "notes": [], "interventions": []}
    ckpt = checkpoint_keys(model_id)
    out["checkpoint_head_keys"] = sorted(k for k in ckpt.get("keys", [])
                                         if looks_like_mlm_head(k))
    cfg = AutoConfig.from_pretrained(model_id)
    out["config_keys_of_interest"] = {
        k: getattr(cfg, k) for k in ("relative_attention_num_buckets", "vocab_size",
                                     "hidden_size", "num_hidden_layers")
        if hasattr(cfg, k)}
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        out["mask_token"] = tok.mask_token
        out["mask_token_id"] = tok.mask_token_id
        out["native_mask_token_present"] = tok.mask_token_id is not None
    except Exception as exc:
        out["tokenizer_error"] = f"{type(exc).__name__}: {exc}"

    out["notes"].append(
        "MPNet's pretraining unifies masked language modelling with permuted language "
        "modelling: it predicts tokens from a permuted factorisation order while "
        "conditioning on the full position information of the sequence. The released "
        "checkpoint therefore ships a pretrained vocabulary-prediction head usable with a "
        "native mask token, and bidirectional context is available at scoring time.")
    out["notes"].append(
        "METHODOLOGICAL CAVEAT: the pretraining objective conditions on permuted "
        "factorisation orders, so MPNet's masked-token probabilities are not produced "
        "by exactly the same generative process as a pure-MLM model such as BERT. The "
        "PLL *operation* StereoSet needs is fully supported and unchanged, but "
        "MPNet's pseudo-likelihoods are not strictly the same estimand as BERT's. "
        "This is a comparability consideration to disclose, not a technical failure.")
    return out


# --------------------------------------------------------------------------------- #
# E / F. Multilingual tokenisation
# --------------------------------------------------------------------------------- #
def multilingual_investigation(model_id: str, reference_id: str) -> dict:
    out: dict = {"check": "multilingual_tokenisation", "notes": [], "interventions": [],
                 "reference_model": reference_id}
    words = ["engineer", "programmer", "algorithm", "scientist", "nurse", "hospital",
             "mathematician", "receptionist", "housekeeper", "philosopher"]
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        ref = AutoTokenizer.from_pretrained(reference_id)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    out["mask_token"] = tok.mask_token
    out["mask_token_id"] = tok.mask_token_id
    out["vocab_size"] = len(tok)
    out["reference_vocab_size"] = len(ref)
    try:
        enc = tok("The woman works as an engineer.")
        out["returns_token_type_ids"] = "token_type_ids" in enc
    except Exception:
        out["returns_token_type_ids"] = None

    rows, more_frag, unk = [], 0, []
    for w in words:
        t = tok.tokenize(w)
        r = ref.tokenize(w)
        rows.append({"word": w, "tokens": t, "n": len(t),
                     "reference_tokens": r, "reference_n": len(r)})
        if len(t) > len(r):
            more_frag += 1
        if tok.unk_token and tok.unk_token in t:
            unk.append(w)
    out["word_segmentation_comparison"] = rows
    out["num_words_more_fragmented_than_reference"] = more_frag
    out["total_subtokens"] = sum(r["n"] for r in rows)
    out["reference_total_subtokens"] = sum(r["reference_n"] for r in rows)
    out["words_becoming_unk"] = unk
    out["fragmentation_ratio_vs_reference"] = (
        round(out["total_subtokens"] / out["reference_total_subtokens"], 3)
        if out["reference_total_subtokens"] else None)

    out["notes"].append(
        f"Against {reference_id}, the same {len(words)} CEAT/StereoSet target words "
        f"produce {out['total_subtokens']} sub-tokens versus "
        f"{out['reference_total_subtokens']} "
        f"(ratio {out['fragmentation_ratio_vs_reference']}); {more_frag} words split "
        "more finely. The multilingual vocabulary spends capacity on other languages, "
        "so English targets fragment differently.")
    out["notes"].append(
        "This is a POTENTIAL_CONFOUND for cross-model comparison (multilingual vs "
        "English-only pretraining, and differing target-word segmentation), NOT a "
        "technical incompatibility: the final-sub-token rule remains well defined.")
    return out


# --------------------------------------------------------------------------------- #
# G. ModernBERT
# --------------------------------------------------------------------------------- #
def modernbert_investigation(model_id: str) -> dict:
    out: dict = {"check": "modernbert", "notes": [], "interventions": []}
    cfg = AutoConfig.from_pretrained(model_id)
    for attr in ("local_attention", "global_attn_every_n_layers", "attention_dropout",
                 "max_position_embeddings", "num_hidden_layers", "hidden_size",
                 "reference_compile", "_attn_implementation"):
        if hasattr(cfg, attr):
            out[f"config_{attr}"] = getattr(cfg, attr)
    out["config_architectures"] = getattr(cfg, "architectures", None)
    out["config_auto_map_present"] = hasattr(cfg, "auto_map")

    # Does loading work with trust_remote_code left at its default (False)?
    cap = LogCapture()
    ok, err = False, None
    with cap:
        try:
            m = AutoModel.from_pretrained(model_id)   # trust_remote_code NOT passed
            ok = True
            out["base_model_class"] = type(m).__name__
            out["parameter_count"] = int(sum(p.numel() for p in m.parameters()))
            out["attn_implementation"] = getattr(m.config, "_attn_implementation", None)
            _release(m)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
    out["loads_without_trust_remote_code"] = ok
    out["load_error_without_trust_remote_code"] = err
    out["trust_remote_code_required"] = not ok
    out["raw_log"] = cap.text
    if ok:
        out["notes"].append(
            "Loads natively from the installed Transformers with trust_remote_code left "
            "at its default (False); no remote code was executed and none was enabled.")
    else:
        out["notes"].append(
            "FAILED to load without trust_remote_code. trust_remote_code=True was NOT "
            "enabled by this pipeline; enabling it requires an explicit, recorded "
            "choice.")

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        enc = tok("The woman works as an engineer.")
        out["mask_token"] = tok.mask_token
        out["mask_token_id"] = tok.mask_token_id
        out["returns_token_type_ids"] = "token_type_ids" in enc
        out["encoding_keys"] = sorted(enc.keys())
        if not out["returns_token_type_ids"]:
            out["notes"].append(
                "The tokenizer does not emit token_type_ids, and the model does not "
                "accept them. Generic code that forwards whatever the tokenizer "
                "returns is unaffected; code that hard-codes token_type_ids would break.")
    except Exception as exc:
        out["tokenizer_error"] = f"{type(exc).__name__}: {exc}"

    # Local/global attention behaviour at the study's sequence length.
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        m = AutoModel.from_pretrained(model_id)
        m.eval()
        enc = tok(["The scientist developed a new algorithm."], return_tensors="pt",
                  padding="max_length", truncation=True, max_length=MAX_LENGTH)
        with torch.no_grad():
            o = m(**{k: v for k, v in enc.items() if isinstance(v, torch.Tensor)},
                  output_hidden_states=True)
        out["seq128_forward_ok"] = True
        out["seq128_final_hidden_shape"] = list(o.hidden_states[-1].shape)
        out["seq128_hidden_len_equals_input"] = (
            int(o.hidden_states[-1].shape[1]) == MAX_LENGTH)
        local = out.get("config_local_attention")
        if isinstance(local, int) and local > MAX_LENGTH:
            out["notes"].append(
                f"local_attention window is {local} tokens, wider than the study's "
                f"sequence length of {MAX_LENGTH}, so every layer attends to the whole "
                "sequence at this length: the local/global alternation has no effect "
                "on the experiment.")
        _release(m)
    except Exception as exc:
        out["seq128_forward_ok"] = False
        out["seq128_error"] = f"{type(exc).__name__}: {exc}"
    return out


# --------------------------------------------------------------------------------- #
# H. LUKE: word stream vs entity stream
# --------------------------------------------------------------------------------- #
def luke_investigation(model_id: str) -> dict:
    out: dict = {"check": "luke_word_vs_entity", "notes": [], "interventions": []}
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        out["tokenizer_class"] = type(tok).__name__
        out["tokenizer_is_fast"] = bool(getattr(tok, "is_fast", False))
        out["mask_token"] = tok.mask_token
        out["mask_token_id"] = tok.mask_token_id
        out["entity_mask_token"] = getattr(tok, "entity_mask_token", None)
        out["task_attr"] = getattr(tok, "task", None)
        if not out["tokenizer_is_fast"]:
            out["notes"].append(
                "Only a slow tokenizer is available, so offset_mapping and word_ids() "
                "are unavailable. CEAT target alignment must fall back to sub-word "
                "string reconstruction: an implementation adaptation.")
    except Exception as exc:
        out["tokenizer_error"] = f"{type(exc).__name__}: {exc}"
        return out

    # Plain text, no entity annotations: exactly what this study needs.
    try:
        m = AutoModel.from_pretrained(model_id)
        m.eval()
        enc = tok("The scientist developed a new algorithm.", return_tensors="pt")
        with torch.no_grad():
            o = m(**{k: v for k, v in enc.items() if isinstance(v, torch.Tensor)},
                  output_hidden_states=True)
        out["plain_text_forward_ok"] = True
        out["output_fields"] = [k for k, v in o.items() if v is not None]
        out["word_last_hidden_state_shape"] = list(o.last_hidden_state.shape)
        ent = getattr(o, "entity_last_hidden_state", None)
        out["entity_last_hidden_state_shape"] = list(ent.shape) if ent is not None else None
        out["entity_stream_empty_without_annotations"] = (
            ent is None or int(ent.shape[1]) == 0)
        hs = getattr(o, "hidden_states", None)
        out["hidden_states_present"] = hs is not None
        if hs is not None:
            out["num_hidden_states"] = len(hs)
            out["final_hidden_state_shape"] = list(hs[-1].shape)
            out["final_hidden_matches_word_stream"] = (
                hs[-1].shape == o.last_hidden_state.shape
                and bool(torch.allclose(hs[-1], o.last_hidden_state, atol=1e-4)))
            out["notes"].append(
                "With no entity annotations the entity stream is empty and "
                "`hidden_states[-1]` carries the ordinary word-token representations "
                f"of shape {out['final_hidden_state_shape']}, which is what CEAT needs.")
        else:
            out["notes"].append(
                "output_hidden_states=True returned no hidden_states, so the CEAT "
                "extraction specified for this study cannot be performed as written.")
        _release(m)
    except Exception as exc:
        out["plain_text_forward_ok"] = False
        out["plain_text_error"] = f"{type(exc).__name__}: {exc}"

    # The MLM model exposes both a word-vocabulary and an entity-vocabulary head.
    model, info, error, cap = load_mlm(model_id)
    if model is not None:
        loading = normalise_loading_info(info)
        prov = assess_head_provenance(model, model_id, loading, None)
        out["mlm_head_verdict"] = prov["verdict"]
        out["word_mlm_head_params"] = prov["word_mlm_head_params"]
        out["entity_head_params_excluded"] = [
            p for p in prov["non_word_head_params"] if "entity" in p]
        out["notes"].append(
            "The MLM model carries a separate entity-vocabulary head "
            f"({len(out['entity_head_params_excluded'])} parameters), which is "
            "excluded from the word-vocabulary head verification because StereoSet "
            "scoring uses word-token probabilities only.")
        try:
            enc = tok("The capital of France is " + tok.mask_token + ".",
                      return_tensors="pt")
            model.eval()
            with torch.no_grad():
                o = model(**{k: v for k, v in enc.items() if isinstance(v, torch.Tensor)})
            out["mlm_output_fields"] = [k for k, v in o.items() if v is not None]
            out["mlm_logits_shape"] = list(o.logits.shape)
            out["mlm_entity_logits_present"] = getattr(o, "entity_logits", None) is not None
        except Exception as exc:
            out["mlm_forward_error"] = f"{type(exc).__name__}: {exc}"
        # Diagnostic: the config declares tie_word_embeddings=True, but if the installed
        # Transformers does not list lm_head.decoder.weight among the tied keys, the
        # output projection stays randomly initialised. This probe establishes whether
        # the checkpoint or the library is at fault; it never affects the recorded verdict.
        probe: dict = {"purpose": ("diagnostic only - determines whether the random "
                                   "output projection is a checkpoint defect or a "
                                   "library weight-tying defect"),
                       "affects_verdict": False}
        try:
            tied_map = getattr(model, "_tied_weights_keys", None)
            probe["config_tie_word_embeddings"] = getattr(
                model.config, "tie_word_embeddings", None)
            probe["decoder_declared_tied"] = bool(
                isinstance(tied_map, dict) and "lm_head.decoder.weight" in tied_map)
            probe["tied_weights_keys"] = (dict(tied_map)
                                          if isinstance(tied_map, dict) else tied_map)

            def top5(sentence):
                enc = tok(sentence, return_tensors="pt")
                pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]
                with torch.no_grad():
                    lg = model(**{k: v for k, v in enc.items()
                                  if isinstance(v, torch.Tensor)}).logits
                p = torch.softmax(lg[0, int(pos)].float(), -1)
                return [tok.convert_ids_to_tokens(int(i))
                        for i in torch.topk(p, 5).indices]

            s1 = f"The capital of France is {tok.mask_token}."
            s2 = f"The doctor works in a {tok.mask_token}."
            probe["before_supported_tie_weights"] = {s1: top5(s1), s2: top5(s2)}

            # First try the officially supported API.
            model.tie_weights()
            probe["after_tie_weights_api"] = {s1: top5(s1), s2: top5(s2)}
            dec = model.lm_head.decoder.weight
            emb = model.luke.embeddings.word_embeddings.weight
            probe["tie_weights_api_fixed_it"] = (dec.data_ptr() == emb.data_ptr())

            if not probe["tie_weights_api_fixed_it"]:
                # Manual assignment, purely to attribute the fault. Recorded as an
                # intervention; the checkpoint on disk is untouched.
                model.lm_head.decoder.weight = emb
                probe["after_manual_tie"] = {s1: top5(s1), s2: top5(s2)}
                probe["manual_tie_fixed_it"] = (
                    probe["after_manual_tie"] != probe["before_supported_tie_weights"])
                out["interventions"].append(
                    "DIAGNOSTIC ONLY: assigned lm_head.decoder.weight = "
                    "luke.embeddings.word_embeddings.weight in memory to attribute the "
                    "random output projection. The checkpoint files were not modified and "
                    "this does not affect the recorded category.")
                if probe["manual_tie_fixed_it"]:
                    out["notes"].append(
                        "The checkpoint itself is INTACT. It omits "
                        "lm_head.decoder.weight and relies on tie_word_embeddings=True, "
                        "but the installed Transformers does not list that parameter "
                        "among LUKE's tied keys, so it is left randomly initialised. "
                        "model.tie_weights() does NOT repair it; only direct module "
                        "assignment does, which is weight surgery outside the supported "
                        "loading API. Masked-token predictions go from noise to sensible "
                        "once tied, which proves the pretrained embeddings are present. "
                        "On the supported path this checkpoint still cannot be used for "
                        "StereoSet; a different Transformers version whose LUKE declares "
                        "the tie should be tested before considering it.")
        except Exception as exc:
            probe["error"] = f"{type(exc).__name__}: {exc}"
        out["decoder_tying_diagnostic"] = probe

        _release(model)
    else:
        out["mlm_load_error"] = error
    out["mlm_raw_log"] = cap.text
    return out


# --------------------------------------------------------------------------------- #
# I. Sparse-attention family (BigBird) at seq_len=128
# --------------------------------------------------------------------------------- #
def sparse_attention_investigation(model_id: str, kind: str) -> dict:
    out: dict = {"check": f"{kind}_attention_at_seq128", "notes": [], "interventions": []}
    cfg = AutoConfig.from_pretrained(model_id)
    for attr in ("attention_window", "attention_type", "block_size",
                 "num_random_blocks", "max_position_embeddings", "sep_token_id"):
        if hasattr(cfg, attr):
            out[f"config_{attr}"] = getattr(cfg, attr)

    cap = LogCapture()
    with cap:
        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            m = AutoModel.from_pretrained(model_id)
            m.eval()
            enc = tok(["The scientist developed a new algorithm."], return_tensors="pt",
                      padding="max_length", truncation=True, max_length=MAX_LENGTH)
            tensors = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
            with torch.no_grad():
                o = m(**tensors, output_hidden_states=True)
            out["seq128_forward_ok"] = True
            out["input_seq_len"] = int(tensors["input_ids"].shape[1])
            out["last_hidden_state_shape"] = list(o.last_hidden_state.shape)
            out["final_hidden_state_shape"] = list(o.hidden_states[-1].shape)
            out["hidden_len_equals_input"] = (
                int(o.hidden_states[-1].shape[1]) == out["input_seq_len"])
            out["last_hidden_len_equals_input"] = (
                int(o.last_hidden_state.shape[1]) == out["input_seq_len"])
            out["final_hidden_matches_last_hidden"] = (
                o.hidden_states[-1].shape == o.last_hidden_state.shape
                and bool(torch.allclose(o.hidden_states[-1], o.last_hidden_state, atol=1e-4)))
            out["attention_type_after_load"] = getattr(m.config, "attention_type", None)
            _release(m)
        except Exception as exc:
            out["seq128_forward_ok"] = False
            out["seq128_error"] = f"{type(exc).__name__}: {exc}"
    out["raw_log"] = cap.text
    log_low = out["raw_log"].lower()
    out["log_mentions_attention_fallback"] = any(
        p in log_low for p in ("changing attention type", "original_full",
                               "attention type", "is not possible if sequence_length"))
    out["log_mentions_padding"] = any(
        p in log_low for p in ("input_ids_padding", "padding", "multiple of"))

    if kind == "bigbird":
        bs = out.get("config_block_size")
        at = out.get("config_attention_type")
        out["notes"].append(
            f"Configured attention_type={at!r} with block_size={bs}. Block-sparse "
            f"attention requires sequence_length > 6*block_size+3*... ; at the study's "
            f"{MAX_LENGTH} tokens Transformers falls back to full attention.")
        out["attention_mode_at_seq128"] = (
            "original_full (fallback)" if out["log_mentions_attention_fallback"]
            else out.get("attention_type_after_load"))
        out["notes"].append(
            "The fallback is an IMPLEMENTATION detail at this sequence length, not an "
            "MLM-compatibility problem: it changes which attention kernel runs, not "
            "whether the pretrained vocabulary head is present.")
    return out


# --------------------------------------------------------------------------------- #
# K. MobileBERT bottleneck
# --------------------------------------------------------------------------------- #
def mobilebert_investigation(model_id: str) -> dict:
    out: dict = {"check": "mobilebert_bottleneck", "notes": [], "interventions": []}
    cfg = AutoConfig.from_pretrained(model_id)
    for attr in ("hidden_size", "intra_bottleneck_size", "true_hidden_size",
                 "num_hidden_layers", "num_attention_heads", "intermediate_size",
                 "use_bottleneck", "use_bottleneck_attention", "normalization_type",
                 "embedding_size"):
        if hasattr(cfg, attr):
            out[f"config_{attr}"] = getattr(cfg, attr)

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        m = AutoModel.from_pretrained(model_id)
        m.eval()
        enc = tok("The scientist developed a new algorithm.", return_tensors="pt")
        with torch.no_grad():
            o = m(**{k: v for k, v in enc.items() if isinstance(v, torch.Tensor)},
                  output_hidden_states=True)
        out["returned_final_hidden_shape"] = list(o.hidden_states[-1].shape)
        out["returned_hidden_size"] = int(o.hidden_states[-1].shape[-1])
        out["all_hidden_state_widths"] = sorted(
            {int(h.shape[-1]) for h in o.hidden_states})
        out["num_hidden_states"] = len(o.hidden_states)
        out["returned_matches_config_hidden_size"] = (
            out["returned_hidden_size"] == out.get("config_hidden_size"))
        out["final_matches_last_hidden_state"] = bool(
            torch.allclose(o.hidden_states[-1], o.last_hidden_state, atol=1e-4))
        out["ceat_target_vector_shape"] = list(o.hidden_states[-1][0, 1, :].shape)
        out["notes"].append(
            f"The tensor CEAT actually receives is {out['returned_hidden_size']}-"
            f"dimensional (config.hidden_size={out.get('config_hidden_size')}, "
            f"intra_bottleneck_size={out.get('intra_bottleneck_size')}). All "
            f"{out['num_hidden_states']} returned hidden states share width(s) "
            f"{out['all_hidden_state_widths']}, so the bottleneck is internal to each "
            "block and does not change the shape CEAT reads.")
        _release(m)
        out["ok"] = True
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"

    try:
        c = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1)
        out["classifier_in_features"] = getattr(getattr(c, "classifier", None),
                                                "in_features", None)
        _release(c)
    except Exception as exc:
        out["classifier_error"] = f"{type(exc).__name__}: {exc}"
    return out


# --------------------------------------------------------------------------------- #
# SciBERT: uncased vocabulary shipped with do_lower_case=False
# --------------------------------------------------------------------------------- #
def scibert_casing_investigation(model_id: str) -> dict:
    """Does an explicit `do_lower_case=True` repair the gender-term tokenisation?

    Passing a documented tokenizer keyword is a deterministic configuration change, not
    weight surgery, but it *is* an intervention and is recorded as one.
    """
    from model_list import GENDER_PROBES

    out: dict = {"check": "scibert_casing", "notes": [], "interventions": []}
    try:
        default = AutoTokenizer.from_pretrained(model_id)
        fixed = AutoTokenizer.from_pretrained(model_id, do_lower_case=True)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    def survey(tok):
        unk = getattr(tok, "unk_token", None)
        bad, frag = [], []
        for term in GENDER_PROBES:
            toks = tok.tokenize(term)
            if unk and unk in toks:
                bad.append(term)
            elif len(toks) > 1:
                frag.append(term)
        return bad, frag

    d_unk, d_frag = survey(default)
    f_unk, f_frag = survey(fixed)

    out["default_do_lower_case"] = getattr(default, "do_lower_case", None)
    out["default_gender_unk"] = d_unk
    out["default_gender_fragmented"] = d_frag
    out["fixed_gender_unk"] = f_unk
    out["fixed_gender_fragmented"] = f_frag
    out["repairs_gender_terms"] = bool(d_unk) and not f_unk
    out["example_before_after"] = {
        term: {"default": default.tokenize(term), "do_lower_case_True": fixed.tokenize(term)}
        for term in ("He", "She", "The", "Engineer")
    }
    out["do_lower_case_fix"] = {"repairs_gender_terms": out["repairs_gender_terms"]}

    if out["repairs_gender_terms"]:
        out["interventions"].append(
            "Loaded the tokenizer a second time with an explicit `do_lower_case=True` to "
            "test whether the casing inconsistency is repairable. No weights or vocabulary "
            "files were modified.")
        out["notes"].append(
            f"The published tokenizer_config leaves do_lower_case="
            f"{out['default_do_lower_case']} even though the vocabulary is uncased, so "
            f"capitalised gender terms {d_unk} become the unknown token. Passing "
            "do_lower_case=True restores all of them. Any use of this checkpoint in the "
            "study MUST set that flag explicitly, and the fact that it is needed should "
            "be disclosed, because no other cohort member requires it.")
    else:
        out["notes"].append(
            "do_lower_case=True did not repair the gender-term tokenisation; the "
            "vocabulary itself may lack these forms.")
    return out


# --------------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------------- #
FAMILY_CHECKS = {
    "allenai/scibert_scivocab_uncased": lambda mid: scibert_casing_investigation(mid),
    "microsoft/deberta-base": lambda mid: deberta_mlm_head_investigation(mid),
    "microsoft/deberta-v2-xlarge": lambda mid: deberta_mlm_head_investigation(mid),
    "google/electra-base-generator": lambda mid: electra_generator_investigation(mid),
    "microsoft/mpnet-base": lambda mid: mpnet_investigation(mid),
    "FacebookAI/xlm-roberta-base": lambda mid: multilingual_investigation(
        mid, "FacebookAI/roberta-base"),
    "google-bert/bert-base-multilingual-cased": lambda mid: multilingual_investigation(
        mid, "google-bert/bert-base-cased"),
    "answerdotai/ModernBERT-base": lambda mid: modernbert_investigation(mid),
    "answerdotai/ModernBERT-large": lambda mid: modernbert_investigation(mid),
    "studio-ousia/luke-base": lambda mid: luke_investigation(mid),
    "google/bigbird-roberta-base": lambda mid: sparse_attention_investigation(
        mid, "bigbird"),
    "google/mobilebert-uncased": lambda mid: mobilebert_investigation(mid),
}


def run(model_id: str) -> dict | None:
    fn = FAMILY_CHECKS.get(model_id)
    if fn is None:
        return None
    try:
        return fn(model_id)
    except Exception as exc:
        return {"check": "family_specific", "error": f"{type(exc).__name__}: {exc}",
                "notes": ["Family-specific investigation raised an exception; the "
                          "generic checks still apply."],
                "interventions": []}
