import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def load_config(path=None):
    path = path or os.path.join(ROOT, "configs", "ceat.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in ("context_pool_path", "context_set_path"):
        if cfg.get(k):
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    return cfg


def find_model(cfg, name):
    """The config entry for a short model name."""
    for entry in cfg["models"]:
        if entry["name"] == name:
            return entry
    raise SystemExit(f"unknown model {name!r}; expected one of "
                     f"{[e['name'] for e in cfg['models']]}")
