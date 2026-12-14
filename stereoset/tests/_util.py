import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
DATA = os.path.join(ROOT, "data", "test.json")

def require_model(mid):
    """Skip unless the model's files are in the local Hugging Face cache."""
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(mid, "config.json"), str):
        raise unittest.SkipTest(f"{mid} not in the local cache")


def tokenizer(mid):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(mid)
    except Exception:
        raise unittest.SkipTest(f"{mid} not in the local cache")


def require_data():
    if not os.path.exists(DATA):
        raise unittest.SkipTest("data/test.json not present")
    return DATA
