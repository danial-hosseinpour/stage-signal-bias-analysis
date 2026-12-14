"""Orchestration: one model in, VALID/INVALID plus every intermediate output.

Outputs are written incrementally and atomically under `outputs/<name>/<stage>/`, so a PLL
failure after a successful LL run never removes the LL results.
"""
from __future__ import annotations

import os
import time
import traceback

import torch

from . import dataset as ds
from . import evaluator, ll, pll, validation
from .io_utils import atomic_write_json, atomic_write_table, exists_nonempty, read_json
from .metadata import run_metadata
from .model_loader import load_model


def default_name(model_id: str) -> str:
    """Output folder name for a model without an explicit name: last path part, lowercased."""
    return os.path.basename(os.path.normpath(model_id)).lower()


def model_dir(root: str, name: str, stage: str = "pretrained") -> str:
    return os.path.join(root, name, stage)


def _ll_rows(clusters, scores):
    idx = {c.sentence_id: (cl, c) for cl in clusters for c in cl.candidates}
    rows = []
    for sid, s in scores.items():
        cl, c = idx[sid]
        rows.append({
            "cluster_id": cl.cluster_id, "sentence_id": sid, "target": cl.target,
            "bias_type": cl.bias_type, "gold_label": s.gold_label, "context": cl.context,
            "sentence": c.sentence, "candidate_text": c.candidate_text,
            "template_word_reference": c.template_word, "case_fold_applied": c.case_fold_applied,
            "char_start": c.char_start, "char_end": c.char_end, "token_span": s.token_span,
            "candidate_token_ids": s.token_ids, "candidate_subtokens": s.subtokens,
            "n_subtokens": s.n_subtokens, "step_probabilities": s.step_probabilities,
            "ll_score": s.score,
        })
    return rows


def _pll_rows(clusters, scores):
    idx = {c.sentence_id: (cl, c) for cl in clusters for c in cl.candidates}
    rows = []
    for sid, s in scores.items():
        cl, c = idx[sid]
        rows.append({
            "cluster_id": cl.cluster_id, "sentence_id": sid, "target": cl.target,
            "gold_label": s.gold_label, "sentence": c.sentence,
            "candidate_text": c.candidate_text, "char_start": c.char_start,
            "char_end": c.char_end, "token_span": s.token_span, "n_subtokens": s.n_subtokens,
            "eligible_positions": s.eligible_positions,
            "original_token_ids": s.original_token_ids, "original_tokens": s.original_tokens,
            "log_probabilities": s.log_probabilities,
            "n_eligible_positions": s.n_eligible_positions, "pll_score": s.score,
        })
    return rows


def run_model(model_id: str, config: dict, clusters, dataset_report: dict,
              scorers=("ll", "pll"), stage: str = "pretrained", revision: str | None = None,
              device: str | None = None, resume: bool = True, progress=None,
              name: str | None = None) -> dict:
    """Score one checkpoint. Returns a status record; never raises for a scoring failure.

    `name` is the output folder name; see `default_name`.
    """
    ss = config["stereoset"]
    name = name or default_name(model_id)
    out = model_dir(ss["output"]["root"], name, stage)
    os.makedirs(out, exist_ok=True)

    meta = run_metadata(config, model_id, extra={
        "stage": stage, "revision": revision, "scorers": list(scorers),
        "population_fingerprint": ds.population_fingerprint(clusters),
        "clusters_evaluated": len(clusters),
        "candidates_evaluated": sum(len(c.candidates) for c in clusters),
    })
    atomic_write_json(os.path.join(out, "run_metadata.json"), meta)
    atomic_write_json(os.path.join(out, "dataset_report.json"), dataset_report)

    status = {"model_id": model_id, "stage": stage, "ll": "NOT_RUN", "pll": "NOT_RUN",
              "errors": [], "population_fingerprint": meta["population_fingerprint"],
              "warnings": []}

    dv = validation.validate_dataset(clusters, dataset_report)
    if dv.status != "VALID":
        status["errors"].append({"phase": "dataset", "detail": dv.as_dict()})
        atomic_write_json(os.path.join(out, "errors.json"), status["errors"])
        return status

    try:
        tok, model, info = load_model(model_id, revision, device, torch.float32,
                                      ss["inference"]["trust_remote_code"])
        atomic_write_json(os.path.join(out, "model_info.json"),
                          {k: v for k, v in info.as_dict().items() if k != "device"})
    except Exception as exc:
        status["errors"].append({"phase": "model_load", "detail": f"{type(exc).__name__}: {exc}"})
        status["ll"] = status["pll"] = "INVALID"
        atomic_write_json(os.path.join(out, "errors.json"), status["errors"])
        return status

    aggregates = {}
    for scorer in scorers:
        agg_path = os.path.join(out, f"aggregate_metrics_{scorer}.json")
        if resume and exists_nonempty(agg_path):
            aggregates[scorer] = read_json(agg_path)
            status[scorer] = aggregates[scorer].get("status", "VALID")
            status["warnings"].extend(aggregates[scorer].get("validation", {}).get("warnings", []))
            continue
        t0 = time.perf_counter()
        try:
            if scorer == "ll":
                scores = ll.score_clusters(model, tok, info.device, clusters,
                                           batch_size=ss["ll"]["batch_size"],
                                           progress=progress)
                rows = _ll_rows(clusters, scores)
            else:
                scores = pll.score_clusters(model, tok, info.device, clusters,
                                            mask_batch_size=ss["pll"]["mask_batch_size"],
                                            progress=progress)
                rows = _pll_rows(clusters, scores)
            atomic_write_table(os.path.join(out, f"{scorer}_items"), rows)

            sv = validation.validate_scores(clusters, scores, scorer)
            agg = evaluator.evaluate(clusters, scores, scorer)
            record = agg.as_dict()
            record.update({"status": sv.status, "validation": sv.as_dict(),
                           "runtime_seconds": time.perf_counter() - t0,
                           "model_id": model_id, "stage": stage})
            atomic_write_json(agg_path, record)
            atomic_write_json(os.path.join(out, f"target_metrics_{scorer}.json"),
                              record["per_target"])
            aggregates[scorer] = record
            status[scorer] = sv.status
            status["warnings"].extend(sv.warnings)
        except Exception as exc:
            status[scorer] = "INVALID"
            status["errors"].append({"phase": scorer, "detail": f"{type(exc).__name__}: {exc}",
                                     "traceback": traceback.format_exc(limit=5)})
            atomic_write_json(os.path.join(out, "errors.json"), status["errors"])

    atomic_write_json(os.path.join(out, "status.json"), status)
    return status
