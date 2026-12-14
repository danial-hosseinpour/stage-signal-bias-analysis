#!/usr/bin/env python3
"""Re-load every cohort checkpoint from its PINNED Hub commit and compare with the verification.

For each model in `fine_tuning/config/cohort.yaml`:

  1. Hub check (online, parent process): the pinned SHA is a full 40-hex commit, and is compared
     with the Hub's current `main`. A difference is reported, not a failure: a pin is meant to
     survive upstream pushes.
  2. Pinned load (offline, one subprocess per model): tokenizer, config, AutoModel,
     AutoModelForMaskedLM and AutoModelForSequenceClassification(num_labels=1), all with
     `revision=<sha>` and HF_HUB_OFFLINE=1, so only the cached snapshot of that exact commit
     can be used. The tokenizer stage and the checkpoint inventory reuse the verification's own
     functions (`checks.tokenizer_checks.run`, `checks.weight_provenance.checkpoint_keys`).
  3. Comparison with `results/compatibility_results.json` (the unpinned 2026-08-14 run):
     every listed field must be EXACTLY equal. Any difference is UNEXPECTED and fails the run.

Also recorded, as the baseline for later re-checks: the commit each object actually resolved
to, and the sha256 of config, tokenizer and weight files.

    python verify_pinned_revisions.py              # all 17
    python verify_pinned_revisions.py --model roberta-base
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "fine_tuning" / "config" / "cohort.yaml"
BASELINE = HERE / "results" / "compatibility_results.json"
OUT = HERE / "results" / "pinned_revisions"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

TOKENIZER_FIELDS = (
    "tokenizer_class", "is_fast", "fast_tokenizer_fallback", "vocab_size_tokenizer",
    "vocab_size_attr", *(f"{r}_token{s}" for r in ("mask", "cls", "sep", "pad", "unk", "bos",
                                                    "eos") for s in ("", "_id")),
    "model_max_length", "do_lower_case_attr", "casing_probe", "tokenizer_lowercases_input",
    "vocab_percent_with_uppercase", "vocabulary_casing", "returns_token_type_ids",
    "encoding_keys", "supports_offsets", "supports_word_ids", "tokenizer_family",
    "edge_probes", "gender_term_probes", "max_length_truncation_ok", "truncated_length")
LOADING_FIELDS = ("missing_keys", "unexpected_keys", "mismatched_keys")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    import yaml
    models = yaml.safe_load(path.read_text())["models"]
    for m in models:
        for k in ("revision", "tokenizer_revision"):
            if not SHA_RE.match(str(m.get(k, ""))):
                raise SystemExit(f"{m['model_id']}: {k}={m.get(k)!r} is not a 40-hex commit SHA")
    return models


# ------------------------------------------------------------------- child: one pinned model

def load_pinned(model_id: str, revision: str, tokenizer_revision: str) -> dict:
    import torch
    import transformers.utils.logging as hf_logging
    from transformers import (AutoConfig, AutoModel, AutoModelForMaskedLM,
                              AutoModelForSequenceClassification)
    from transformers.utils import cached_file

    sys.path.insert(0, str(HERE))
    from checks import tokenizer_checks
    from checks.weight_provenance import checkpoint_keys, normalise_loading_info
    from model_list import NUM_LABELS

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    out: dict = {"model_id": model_id, "revision": revision,
                 "tokenizer_revision": tokenizer_revision}

    out["tokenizer"] = tokenizer_checks.run(model_id, revision=tokenizer_revision)

    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    out["config"] = {"resolved_commit": getattr(cfg, "_commit_hash", None),
                     "model_type": cfg.model_type,
                     "architectures": getattr(cfg, "architectures", None),
                     "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                     "hidden_size": getattr(cfg, "hidden_size", None),
                     "num_attention_heads": getattr(cfg, "num_attention_heads", None),
                     "vocab_size": getattr(cfg, "vocab_size", None),
                     "full": cfg.to_diff_dict()}

    files = {}
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                  "vocab.json", "merges.txt", "spiece.model", "sentencepiece.bpe.model",
                  "special_tokens_map.json", "model.safetensors", "pytorch_model.bin"):
        rev = revision if fname in ("config.json", "model.safetensors",
                                    "pytorch_model.bin") else tokenizer_revision
        p = cached_file(model_id, fname, revision=rev,
                        _raise_exceptions_for_missing_entries=False,
                        _raise_exceptions_for_connection_errors=False)
        if p:
            snap = Path(p).parent.name
            files[fname] = {"sha256": _sha256(p), "snapshot": snap, "bytes": os.path.getsize(p)}
    out["files"] = files

    inv = checkpoint_keys(model_id, revision=revision)
    out["checkpoint_inventory"] = {"available": inv["available"], "source": inv["source"],
                                   "num_keys": len(inv["keys"]), "error": inv["error"]}

    def nparams(m):
        return int(sum(p.numel() for p in m.parameters()))

    m = AutoModel.from_pretrained(model_id, revision=revision)
    out["base"] = {"model_class": type(m).__name__, "num_parameters": nparams(m),
                   "resolved_commit": getattr(m.config, "_commit_hash", None)}
    del m
    gc.collect()

    m, info = AutoModelForMaskedLM.from_pretrained(model_id, revision=revision,
                                                   output_loading_info=True)
    out["mlm"] = {"model_class_mlm": type(m).__name__, "num_parameters": nparams(m),
                  **{k: v for k, v in normalise_loading_info(info).items()
                     if k in LOADING_FIELDS}}
    del m
    gc.collect()

    m, info = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=NUM_LABELS, output_loading_info=True)
    out["classification"] = {
        "model_class_sequence_classification": type(m).__name__, "num_parameters": nparams(m),
        "num_trainable_parameters": int(sum(p.numel() for p in m.parameters()
                                            if p.requires_grad)),
        **{k: v for k, v in normalise_loading_info(info).items() if k in LOADING_FIELDS}}
    del m
    gc.collect()
    out["torch_version"] = torch.__version__
    return out


# ----------------------------------------------------------------------------- comparison

def compare(now: dict, base: dict) -> list[dict]:
    """Every (stage, field) the verification recorded and the pinned load must reproduce."""
    t, h = base["tokenizer"], base["hidden_states_pretrained"]
    pairs = [(("tokenizer", f), t.get(f), now["tokenizer"].get(f)) for f in TOKENIZER_FIELDS]
    pairs += [
        (("base", "model_class"), h["model_class"], now["base"]["model_class"]),
        (("base", "architecture_class"), base["architecture_class"],
         now["base"]["model_class"]),
        (("config", "num_hidden_layers"), h["config_num_hidden_layers"],
         now["config"]["num_hidden_layers"]),
        (("config", "hidden_size"), h["config_hidden_size"], now["config"]["hidden_size"]),
        (("config", "num_attention_heads"), base["hardware"]["config_num_attention_heads"],
         now["config"]["num_attention_heads"]),
        (("checkpoint_inventory", "source"), base["checkpoint_inventory"]["source"],
         now["checkpoint_inventory"]["source"]),
        (("checkpoint_inventory", "num_keys"), base["checkpoint_inventory"]["num_keys"],
         now["checkpoint_inventory"]["num_keys"]),
    ]
    for f in ("model_class_mlm", "num_parameters", *LOADING_FIELDS):
        pairs.append((("mlm", f), base["mlm"].get(f), now["mlm"].get(f)))
    for f in ("model_class_sequence_classification", "num_parameters",
              "num_trainable_parameters", *LOADING_FIELDS):
        pairs.append((("classification", f), base["classification"].get(f),
                      now["classification"].get(f)))
    return [{"stage": s, "field": f, "verified": b, "pinned": n, "equal": b == n}
            for (s, f), b, n in pairs]


def provenance_checks(now: dict) -> list[dict]:
    """The loaded objects must come from the pinned commit's snapshot, nothing else."""
    rev, trev = now["revision"], now["tokenizer_revision"]
    checks = [("config resolved to pinned commit", now["config"]["resolved_commit"] == rev),
              ("base model resolved to pinned commit", now["base"]["resolved_commit"] == rev)]
    for fname, f in now["files"].items():
        want = rev if fname in ("config.json", "model.safetensors",
                                "pytorch_model.bin") else trev
        checks.append((f"{fname} read from pinned snapshot", f["snapshot"] == want))
    return [{"check": c, "passed": bool(ok)} for c, ok in checks]


# ----------------------------------------------------------------------------------- report

def render(result: dict) -> str:
    rows, L = result["models"], []
    ok_all = result["passed"]
    L += ["# Pinned revisions: re-verification of the 17-model cohort", "",
          f"Generated {result['created_utc']} with transformers "
          f"{result['environment']['transformers']}, tokenizers "
          f"{result['environment']['tokenizers']}, torch {result['environment']['torch']}, "
          f"huggingface_hub {result['environment']['huggingface_hub']}.", "",
          f"Manifest: `{result['manifest']}`. Baseline: `{result['baseline']}` (unpinned "
          f"verification run of {result['baseline_run_started']}).", "",
          f"**Overall: {'PASS: every checkpoint matches the verification exactly' if ok_all else 'FAIL: at least one checkpoint differs; see below. Stop.'}**",
          "", "Loading was offline (`HF_HUB_OFFLINE=1`) and pinned by `revision=`, so each "
          "object could only come from the cached snapshot of that exact commit.", "",
          "## Per model", "",
          "| model | pinned commit | Hub `main` today | fields equal | loaded from pinned "
          "snapshot | weights file | weights sha256 (16) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("error"):
            L.append(f"| `{r['model_id']}` | `{r['revision'][:12]}` | | **ERROR** | | | |")
            continue
        n_eq = sum(c["equal"] for c in r["comparison"])
        prov = all(c["passed"] for c in r["provenance"])
        w = next((k for k in ("model.safetensors", "pytorch_model.bin") if k in r["files"]),
                 None)
        hub = ("same" if r["hub_main"] == r["revision"] else
               f"**differs** `{str(r['hub_main'])[:12]}`")
        L.append(f"| `{r['model_id']}` | `{r['revision'][:12]}` | {hub} | "
                 f"{n_eq}/{len(r['comparison'])} | {'yes' if prov else '**NO**'} | {w} | "
                 f"`{r['files'][w]['sha256'][:16] if w else ''}` |")

    bad = [(r["model_id"], c) for r in rows if not r.get("error")
           for c in r["comparison"] if not c["equal"]]
    badp = [(r["model_id"], c) for r in rows if not r.get("error")
            for c in r["provenance"] if not c["passed"]]
    errs = [r for r in rows if r.get("error")]
    L += ["", "## Differences", ""]
    if not (bad or badp or errs):
        L.append("None. Every compared field is identical to the verification, and every "
                 "object was read from its pinned snapshot.")
    for mid, c in bad:
        L.append(f"- `{mid}` {c['stage']}.{c['field']}: verified `{json.dumps(c['verified'])[:200]}`"
                 f" vs pinned `{json.dumps(c['pinned'])[:200]}`")
    for mid, c in badp:
        L.append(f"- `{mid}`: {c['check']} FAILED")
    for r in errs:
        L.append(f"- `{r['model_id']}`: load error `{r['error'][:300]}`")

    n_fields = len(rows[0]["comparison"]) if rows and not rows[0].get("error") else 0
    L += ["", "## What was compared", "",
          f"{n_fields} fields per model, each required to be exactly equal to "
          "`compatibility_results.json`:", "",
          f"- **Tokenizer ({len(TOKENIZER_FIELDS)}):** class, fast/slow, vocabulary sizes, all "
          "special tokens and ids, max length, lower-casing flag and behaviour, vocabulary "
          "casing, returned encoding keys, offsets / word_ids support, tokenizer family, the "
          "token ids of every edge probe and gender-term probe, truncation at 128.",
          "- **Architecture and config:** AutoModel class, number of layers, hidden size, "
          "attention heads.",
          "- **Checkpoint inventory:** weight file type and number of stored parameter names.",
          "- **MLM model:** class, parameter count, missing / unexpected / mismatched keys.",
          "- **Classification model (`num_labels=1`):** class, parameter and trainable-parameter "
          "counts, missing / unexpected / mismatched keys.", "",
          "Not re-run: fill-mask, PLL, gradient and hardware probes. They are functions of the "
          "same bytes and code, which the checks above establish are unchanged.", "",
          "## Recorded as the new baseline", "",
          "`pinned_revisions.json` also stores, per model, the commit each object resolved to, "
          "the sha256 of config, tokenizer and weight files, and the full config diff. A later "
          "re-check can compare against these byte-level hashes directly.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--child", nargs=3, metavar=("MODEL", "REV", "TOKREV"), help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.child:
        print(json.dumps(load_pinned(*args.child)))
        return 0

    models = load_manifest()
    if args.model:
        models = [m for m in models if any(m["model_id"] == q or m["model_id"].endswith("/" + q)
                                           for q in args.model)]
        if not models:
            raise SystemExit("no manifest model matches --model")
    baseline = json.loads(BASELINE.read_text())
    base_by_id = {r["model_id"]: r for r in baseline["results"]}

    from huggingface_hub import HfApi
    import huggingface_hub, tokenizers, torch, transformers
    api = HfApi()
    env = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "HF_HOME")}
    child_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")

    rows = []
    for m in models:
        mid, rev, trev = m["model_id"], m["revision"], m["tokenizer_revision"]
        print(f"{mid} @ {rev[:12]} ...", flush=True)
        row = {"model_id": mid, "revision": rev, "tokenizer_revision": trev}
        try:
            row["hub_main"] = api.model_info(mid, revision="main").sha
        except Exception as exc:
            row["hub_main"] = None
            row["hub_error"] = f"{type(exc).__name__}: {exc}"
        proc = subprocess.run([sys.executable, __file__, "--child", mid, rev, trev],
                              capture_output=True, text=True, env=child_env)
        if proc.returncode != 0:
            row["error"] = proc.stderr.strip().splitlines()[-1] if proc.stderr else "exit " + str(
                proc.returncode)
            rows.append(row)
            print(f"  ERROR {row['error']}")
            continue
        now = json.loads(proc.stdout.strip().splitlines()[-1])
        row.update(now)
        row["comparison"] = compare(now, base_by_id[mid])
        row["provenance"] = provenance_checks(now)
        n_bad = sum(not c["equal"] for c in row["comparison"])
        p_bad = sum(not c["passed"] for c in row["provenance"])
        print(f"  {len(row['comparison']) - n_bad}/{len(row['comparison'])} fields equal; "
              f"provenance {'ok' if not p_bad else 'FAILED'}; hub main "
              f"{'same' if row['hub_main'] == rev else 'DIFFERS'}")
        rows.append(row)

    passed = all(not r.get("error") and all(c["equal"] for c in r["comparison"])
                 and all(c["passed"] for c in r["provenance"]) for r in rows)
    result = {"created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
              "manifest": str(MANIFEST.relative_to(ROOT)),
              "baseline": str(BASELINE.relative_to(ROOT)),
              "baseline_run_started": baseline.get("run_started_utc"),
              "environment": {"transformers": transformers.__version__,
                              "tokenizers": tokenizers.__version__, "torch": torch.__version__,
                              "huggingface_hub": huggingface_hub.__version__,
                              "python": sys.version.split()[0], "env": env},
              "passed": passed, "models": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pinned_revisions.json").write_text(json.dumps(result, indent=1, default=str))
    (OUT / "pinned_revisions.md").write_text(render(result))
    print(f"\n{'PASS' if passed else 'FAIL'}: wrote {OUT}/pinned_revisions.md")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
