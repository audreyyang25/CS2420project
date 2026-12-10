"""Shared helpers: seeds, environment logging, paths, chat-data loading."""
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"
RESULTS_MD = ROOT / "RESULTS.md"
RESULTS.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)

SEED = 0
KVTRANSFER_COMMIT = "0d39a44b15f46fd3072a90dd4e606ded76ded966"  # vendored in third_party_kvtransfer/

SMALL = "meta-llama/Llama-3.1-8B-Instruct"
LARGE_FP8 = "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8"
SRC_3B = "meta-llama/Llama-3.2-3B-Instruct"
TGT_8B = "meta-llama/Llama-3.1-8B-Instruct"


def set_seed(seed: int = SEED):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for mod in ("torch", "transformers", "vllm", "datasets", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    return info


def log_config(name: str, cfg: dict) -> Path:
    """Write the run config + environment next to the results."""
    path = RESULTS / f"{name}_config.json"
    path.write_text(json.dumps({"config": cfg, "env": env_info()}, indent=2, default=str))
    return path


def append_results_md(text: str):
    with open(RESULTS_MD, "a") as f:
        f.write(text.rstrip() + "\n\n")


def chat_ids(tok, msgs, **kw) -> list:
    """apply_chat_template -> list[int], across transformers versions (list vs BatchEncoding)."""
    ids = tok.apply_chat_template(msgs, tokenize=True, **kw)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def load_ultrachat(split: str = "test_sft", n: int | None = None, seed: int = SEED, min_turns: int = 1):
    """HuggingFaceH4/ultrachat_200k conversations as lists of {role, content} messages."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split)
    ds = ds.shuffle(seed=seed)
    out = []
    for row in ds:
        msgs = [m for m in row["messages"] if m["content"].strip()]
        # keep strictly alternating user/assistant conversations
        if not msgs or msgs[0]["role"] != "user":
            continue
        if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)):
            continue
        if sum(m["role"] == "assistant" for m in msgs) < min_turns:
            continue
        out.append({"id": row["prompt_id"], "messages": msgs})
        if n is not None and len(out) >= n:
            break
    return out
