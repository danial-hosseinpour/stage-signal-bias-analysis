#!/usr/bin/env python3
"""Checkpoint compatibility verification for the CEAT / StereoSet / toxicity study.

Usage
-----
    python verify_models.py                             # every checkpoint
    python verify_models.py --model microsoft/deberta-base
    python verify_models.py --model deberta-base --in-process
    python verify_models.py --group B
    python verify_models.py --report-only               # rebuild reports from JSON

Each checkpoint is verified in its own subprocess by default: a
segmentation fault, a C-level abort or an unrecoverable OOM in one checkpoint then
cannot terminate the whole run, and process exit is the only way to guarantee that
large weights are fully released between checkpoints.  `--in-process` disables that
for debugging.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RESULTS_DIR = HERE / "results"
LOGS_DIR = RESULTS_DIR / "raw_loading_logs"

# Quieten only progress bars; warnings and load reports must stay visible/captured.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _safe_name(model_id: str) -> str:
    return model_id.replace("/", "__")


def _stage(result: dict, name: str, fn, *args, **kwargs):
    """Run one stage, recording an exception instead of aborting the checkpoint."""
    started = time.time()
    try:
        value = fn(*args, **kwargs)
    except Exception as exc:
        value = {"stage": name, "ok": False, "works": False, "loads": False,
                 "error": f"{type(exc).__name__}: {exc}",
                 "traceback": traceback.format_exc()}
        print(f"    ! {name}: {type(exc).__name__}: {exc}", flush=True)
    result[name] = value
    result.setdefault("stage_durations_s", {})[name] = round(time.time() - started, 1)
    gc.collect()
    return value


def verify_one(model_id: str) -> dict:
    """Run every stage for one checkpoint, in dependency order."""
    import torch
    import transformers.utils.logging as hf_logging

    hf_logging.disable_progress_bar()

    from checks import (
        classification_checks,
        family_checks,
        hardware_checks,
        hidden_state_checks,
        mlm_checks,
        tokenizer_alignment_checks,
        tokenizer_checks,
    )
    from checks.categorize import assess
    from checks.env_checks import environment_info
    from checks.weight_provenance import checkpoint_keys
    from model_list import GROUP_OF

    env = environment_info()
    result: dict = {
        "model_id": model_id,
        "expected_group": GROUP_OF.get(model_id, "not in the study list"),
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transformers_version": env["transformers_version"],
        "torch_version": env["torch_version"],
        "verification_device": env["verification_device"],
        "cuda_available": env["cuda_available"],
    }
    print(f"\n=== {model_id} ===", flush=True)

    print("  [1/8] tokenizer", flush=True)
    tok = _stage(result, "tokenizer", tokenizer_checks.run, model_id)

    print("  [2/8] tokenizer alignment (CEAT target location)", flush=True)
    align = _stage(result, "tokenizer_alignment", tokenizer_alignment_checks.run,
                   model_id, tok if isinstance(tok, dict) else {})

    print("  [3/8] checkpoint key inventory", flush=True)
    ckpt = _stage(result, "checkpoint_inventory", checkpoint_keys, model_id)
    ckpt_for_checks = ckpt if isinstance(ckpt, dict) and "keys" in ckpt else None
    if isinstance(result.get("checkpoint_inventory"), dict):
        # Keep the full key list out of the summary JSON; it is written to the log file.
        result["checkpoint_inventory"] = {
            k: v for k, v in result["checkpoint_inventory"].items() if k != "keys"}
        result["checkpoint_inventory"]["num_keys"] = len(
            (ckpt_for_checks or {}).get("keys", []))

    print("  [4/8] hidden states from the pretrained encoder (CEAT pre-FT)", flush=True)
    _stage(result, "hidden_states_pretrained", hidden_state_checks.run,
           model_id, align if isinstance(align, dict) else {})

    print("  [5/8] masked-LM head provenance + fill-mask + PLL + StereoSet-like",
          flush=True)
    _stage(result, "mlm", mlm_checks.run, model_id, None, ckpt_for_checks)

    print("  [6/8] sequence classification (num_labels=1) + post-FT hidden states",
          flush=True)
    _stage(result, "classification", classification_checks.run, model_id)

    print("  [7/8] family-specific investigation", flush=True)
    _stage(result, "family_specific", family_checks.run, model_id)

    if os.environ.get("MC_SKIP_HARDWARE") == "1":
        print("  [8/8] hardware / parameter accounting -- SKIPPED (--skip-hardware)",
              flush=True)
        result["hardware"] = {
            "stage": "hardware", "skipped_by_flag": True,
            "assessment": "UNVERIFIED - hardware stage skipped via --skip-hardware",
            "assessment_basis": "not run",
            "training_step_batch32": {
                "batch_32_seq_128_fp16":
                    "UNVERIFIED - hardware stage skipped via --skip-hardware"}}
    else:
        print("  [8/8] hardware / parameter accounting", flush=True)
        _stage(result, "hardware", hardware_checks.run, model_id)

    result["environment"] = env
    assess(result)

    _write_raw_log(model_id, result, ckpt_for_checks)
    _strip_bulky_fields(result)

    print(f"  -> category {result['overall_category']} "
          f"({result['technical_eligibility']}); MLM head: "
          f"{(result.get('mlm') or {}).get('head_verdict')}", flush=True)

    del ckpt_for_checks
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _write_raw_log(model_id: str, result: dict, ckpt: dict | None) -> None:
    """Write the per-checkpoint loading log, verbatim."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / f"{_safe_name(model_id)}.log"
    mlm = result.get("mlm") or {}
    cls = result.get("classification") or {}
    fam = result.get("family_specific") or {}

    def section(title: str) -> str:
        return f"\n{'=' * 78}\n{title}\n{'=' * 78}\n"

    parts = [f"RAW LOADING LOG - {model_id}",
             f"verified_at_utc: {result.get('verified_at_utc')}",
             f"transformers: {result.get('transformers_version')}  "
             f"torch: {result.get('torch_version')}  "
             f"device: {result.get('verification_device')}"]

    parts.append(section("AutoModelForMaskedLM.from_pretrained - captured output"))
    parts.append(mlm.get("raw_loading_log") or "(nothing captured)")
    parts.append(section("AutoModelForMaskedLM - loading info"))
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        parts.append(f"{key} ({len(mlm.get(key) or [])}):")
        for k in mlm.get(key) or []:
            parts.append(f"    {k}")

    prov = mlm.get("provenance") or {}
    parts.append(section("MLM HEAD PROVENANCE"))
    parts.append(f"verdict: {prov.get('verdict')}")
    parts.append(f"reason: {prov.get('reason')}")
    parts.append(f"base_model_prefix: {prov.get('base_model_prefix')}")
    parts.append(f"word-vocabulary head parameters: {prov.get('word_mlm_head_params')}")
    parts.append(f"tied weights: {prov.get('tied_weights')}")
    parts.append("per-parameter evidence:")
    for e in prov.get("per_param_evidence", []):
        fp = e.get("fingerprint", {})
        parts.append(
            f"    {e['param']}\n"
            f"        in_missing_keys={e.get('in_missing_keys')} "
            f"present_in_checkpoint_raw={e.get('present_in_checkpoint_raw')} "
            f"tied_to={e.get('tied_to')}\n"
            f"        shape={fp.get('shape')} mean={fp.get('mean')} std={fp.get('std')} "
            f"frac_exact_zero={fp.get('frac_exact_zero')}\n"
            f"        verdict={fp.get('verdict')} :: {fp.get('reason')}")

    parts.append(section("AutoModelForSequenceClassification - captured output"))
    parts.append(cls.get("raw_loading_log") or "(nothing captured)")
    parts.append(section("AutoModelForSequenceClassification - loading info"))
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        parts.append(f"{key} ({len(cls.get(key) or [])}):")
        for k in cls.get(key) or []:
            parts.append(f"    {k}")

    parts.append(section("CRITICAL WARNINGS DETECTED"))
    crit = (mlm.get("critical_warnings") or []) + (cls.get("critical_warnings") or [])
    parts.append("\n".join(f"    {c}" for c in crit) if crit else "    (none matched)")

    if fam:
        parts.append(section("FAMILY-SPECIFIC INVESTIGATION"))
        parts.append(json.dumps(_json_safe(fam), indent=2)[:200000])

    if ckpt and ckpt.get("keys"):
        parts.append(section(f"CHECKPOINT PARAMETER NAMES "
                             f"({len(ckpt['keys'])} keys from {ckpt.get('source')})"))
        parts.extend(f"    {k}" for k in ckpt["keys"])

    path.write_text("\n".join(parts))


def _strip_bulky_fields(result: dict) -> None:
    """Keep the JSON readable: raw logs live in results/raw_loading_logs/."""
    for stage in ("mlm", "classification"):
        section = result.get(stage)
        if isinstance(section, dict) and "raw_loading_log" in section:
            section["raw_loading_log_lines"] = len(
                (section["raw_loading_log"] or "").splitlines())
            section["raw_loading_log_file"] = (
                f"results/raw_loading_logs/{_safe_name(result['model_id'])}.log")
            section.pop("raw_loading_log")
    fam = result.get("family_specific")
    if isinstance(fam, dict):
        for variant in (fam.get("variants") or {}).values():
            if isinstance(variant, dict):
                variant.pop("raw_log", None)
        fam.pop("raw_log", None)
        fam.pop("mlm_raw_log", None)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_json_safe(v) for v in obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


# ------------------------------------------------------------------ subprocess mode
def _run_in_subprocess(model_id: str, timeout: int) -> dict:
    out_path = RESULTS_DIR / "_partial" / f"{_safe_name(model_id)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "verify_models.py"), "--model", model_id,
           "--in-process", "--json-out", str(out_path)]
    if os.environ.get("MC_SKIP_HARDWARE") == "1":
        cmd.append("--skip-hardware")
    started = time.time()
    try:
        proc = subprocess.run(cmd, timeout=timeout, cwd=str(HERE))
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc, timed_out = -99, True
    else:
        timed_out = False

    if out_path.exists():
        try:
            data = json.loads(out_path.read_text())
            data["subprocess_returncode"] = rc
            data["wall_time_s"] = round(time.time() - started, 1)
            return data
        except Exception as exc:
            print(f"  ! could not parse partial result for {model_id}: {exc}", flush=True)

    from model_list import GROUP_OF
    detail = ("the verification subprocess exceeded the "
              f"{timeout}s timeout" if timed_out else
              f"the verification subprocess exited with code {rc} before writing a "
              "result (a crash at C level, an unrecoverable OOM, or a kill signal)")
    return {
        "model_id": model_id,
        "expected_group": GROUP_OF.get(model_id),
        "subprocess_returncode": rc,
        "wall_time_s": round(time.time() - started, 1),
        "overall_category": 5,
        "technical_eligibility": "UNVERIFIED",
        "confidence": "low",
        "reason": f"UNVERIFIED: local environment could not complete this test: {detail}",
        "metrics": {k: "Unverified" for k in
                    ("ceat_pre_ft", "stereoset_ll", "stereoset_pll", "classification_ft",
                     "ceat_post_ft", "probability_metrics", "fpr_gap")},
        "issues": [{"category": "UNVERIFIED", "detail": detail}],
        "issue_categories": ["UNVERIFIED"],
        "required_code_changes": [],
        "risks": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=None,
                    help="checkpoint id (repeatable); accepts abbreviations")
    ap.add_argument("--group", choices=["A", "B"], help="verify one prior-expectation group (A or B)")
    ap.add_argument("--exclude", action="append", default=None,
                    help="checkpoint to skip this run (repeatable). Its previously "
                         "recorded result is preserved by the merge, so the evidence for "
                         "excluding it stays in the report.")
    ap.add_argument("--skip-hardware", action="store_true",
                    help="skip parameter accounting and the batch-32 probe (~32%% of "
                         "runtime); those figures need re-measuring on a GPU anyway")
    ap.add_argument("--in-process", action="store_true",
                    help="run in this process instead of an isolated subprocess")
    ap.add_argument("--json-out", help="internal: subprocess result path")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="per-checkpoint subprocess timeout in seconds")
    ap.add_argument("--report-only", action="store_true",
                    help="regenerate reports from an existing compatibility_results.json")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from model_list import MODEL_IDS, resolve
    import report as report_mod

    if args.report_only:
        payload = json.loads((RESULTS_DIR / "compatibility_results.json").read_text())
        report_mod.write_all(payload, RESULTS_DIR)
        report_mod.print_terminal_summary(payload)
        return

    if args.skip_hardware:
        os.environ["MC_SKIP_HARDWARE"] = "1"

    if args.model:
        targets = [resolve(m) for m in args.model]
    elif args.group:
        targets = [m for m in MODEL_IDS if (m and __import__("model_list").GROUP_OF[m]
                                            .startswith(args.group))]
    else:
        targets = list(MODEL_IDS)

    if args.exclude:
        excluded = {resolve(m) for m in args.exclude}
        targets = [t for t in targets if t not in excluded]
        print(f"Excluding {len(excluded)} checkpoint(s) this run: {sorted(excluded)}\n"
              f"  (their previously recorded results are preserved by the merge)")

    # Single-checkpoint subprocess worker.
    if args.json_out:
        assert len(targets) == 1
        try:
            result = verify_one(targets[0])
        except Exception:
            result = {"model_id": targets[0], "overall_category": 5,
                      "technical_eligibility": "UNVERIFIED", "confidence": "low",
                      "reason": "UNVERIFIED: the verification harness raised: "
                                + traceback.format_exc()[-1500:],
                      "metrics": {k: "Unverified" for k in
                                  ("ceat_pre_ft", "stereoset_ll", "stereoset_pll",
                                   "classification_ft", "ceat_post_ft",
                                   "probability_metrics", "fpr_gap")},
                      "issues": [{"category": "UNVERIFIED",
                                  "detail": "harness exception"}],
                      "required_code_changes": [], "risks": []}
        Path(args.json_out).write_text(json.dumps(_json_safe(result), indent=2))
        return

    from checks.env_checks import environment_info, summarise_hardware_capability
    env = environment_info()
    capability = summarise_hardware_capability(env)

    print("=" * 78)
    print("ENVIRONMENT")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:28s} {v}")
    print(f"\n  {capability['note']}\n")
    print(f"Verifying {len(targets)} checkpoint(s); "
          f"mode={'in-process' if args.in_process else 'isolated subprocess per model'}")

    results = []
    run_started = time.time()
    for i, model_id in enumerate(targets, 1):
        print(f"\n[{i}/{len(targets)}] {model_id}", flush=True)
        if args.in_process:
            try:
                results.append(verify_one(model_id))
            except Exception:
                traceback.print_exc()
                results.append({"model_id": model_id, "overall_category": 5,
                                "technical_eligibility": "UNVERIFIED",
                                "confidence": "low",
                                "reason": "UNVERIFIED: harness exception",
                                "metrics": {}, "issues": [], "required_code_changes": [],
                                "risks": []})
        else:
            results.append(_run_in_subprocess(model_id, args.timeout))

        # Verifying a subset must not discard the other checkpoints' results: merge into
        # any existing results file, replacing only the checkpoints just re-verified.
        merged = list(results)
        if len(targets) < len(MODEL_IDS):
            existing_path = RESULTS_DIR / "compatibility_results.json"
            if existing_path.exists():
                try:
                    prior = json.loads(existing_path.read_text()).get("results", [])
                    fresh_ids = {r.get("model_id") for r in results}
                    kept = [r for r in prior if r.get("model_id") not in fresh_ids]
                    order = {m: i for i, m in enumerate(MODEL_IDS)}
                    merged = sorted(kept + results,
                                    key=lambda r: order.get(r.get("model_id"), 999))
                    print(f"  (merged with {len(kept)} previously verified checkpoint(s))",
                          flush=True)
                except Exception as exc:
                    print(f"  ! could not merge with existing results: {exc}", flush=True)

        payload = {"environment": env, "hardware_capability": capability,
                   "run_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                    time.gmtime(run_started)),
                   "results": _json_safe(merged),
                   "experiment_configuration": {
                       "max_length": 128, "train_batch_size": 32, "num_labels": 1,
                       "loss": "explicit torch.nn.BCEWithLogitsLoss",
                       "optimizer": "AdamW", "learning_rate": 2e-5,
                       "schedule": "linear warm-up then linear decay", "epochs": 1,
                       "precision": "mixed precision"}}
        (RESULTS_DIR / "compatibility_results.json").write_text(
            json.dumps(payload, indent=2))

    payload = json.loads((RESULTS_DIR / "compatibility_results.json").read_text())
    report_mod.write_all(payload, RESULTS_DIR)
    report_mod.print_terminal_summary(payload)
    print(f"\nTotal wall time: {round(time.time() - run_started, 1)}s")


if __name__ == "__main__":
    main()
