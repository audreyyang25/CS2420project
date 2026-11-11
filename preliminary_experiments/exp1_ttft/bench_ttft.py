"""Exp 1: TTFT vs history length against a running vLLM OpenAI server.

Prompts are sent as token ids (exact lengths). Cold runs get a unique random nonce right after BOS,
so no prefix-cache block can match. Warm / switchback runs reuse one nonce between the warming
request and the measured request.

Usage: python bench_ttft.py --model <hf id> --tag small|large --port 8000 [--smoke]
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import RESULTS, SEED, chat_ids, load_ultrachat, log_config, set_seed  # noqa: E402

LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]
MISSED = [500, 2048, 8192]
NONCE_LEN = 16
NEW_TURN_TOKENS = 100
METRICS = ("vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count",
           "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
           "vllm:request_prefill_time_seconds_sum")


def build_material(tok, max_len, n_new_turns=64):
    """One long chat-templated history (>= max_len tokens) from concatenated ultrachat conversations,
    plus a pool of ~100-token new user turns from other conversations."""
    convs = load_ultrachat("test_sft", n=4000)
    msgs, i = [], 0
    while True:
        msgs.extend(convs[i]["messages"])
        i += 1
        if i % 20 == 0:
            ids = chat_ids(tok, msgs)
            if len(ids) >= max_len + 64:
                break
    history = chat_ids(tok, msgs)
    turns = []
    for c in convs[i:i + 5 * n_new_turns]:
        text_ids = tok(c["messages"][0]["content"], add_special_tokens=False)["input_ids"]
        if len(text_ids) < NEW_TURN_TOKENS:
            continue
        text = tok.decode(text_ids[:NEW_TURN_TOKENS - 10])
        turn = tok("<|start_header_id|>user<|end_header_id|>\n\n" + text +
                   "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                   add_special_tokens=False)["input_ids"]
        turns.append(turn)
        if len(turns) >= n_new_turns:
            break
    return history, turns


def scrape(base):
    try:
        txt = requests.get(base + "/metrics", timeout=5).text
    except Exception:
        return {}
    out = {}
    for name in METRICS:
        tot = 0.0
        found = False
        for m in re.finditer(r"^" + re.escape(name) + r"(\{[^}]*\})?\s+([0-9.eE+-]+)$", txt, re.M):
            tot += float(m.group(2))
            found = True
        if found:
            out[name] = tot
    return out


def request_ttft(base, model, prompt_ids):
    """Stream a max_tokens=1 completion; returns (client_ttft_s, cached_tokens or None)."""
    body = {"model": model, "prompt": prompt_ids, "max_tokens": 1, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, cached = None, None
    with requests.post(base + "/v1/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ttft is None and ev.get("choices"):
                ttft = time.perf_counter() - t0
            usage = ev.get("usage")
            if usage:
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return ttft, cached


def measure(base, model, prompt_ids, warm_ids=None):
    """Optionally send warm_ids first (to populate the prefix cache), then time prompt_ids."""
    if warm_ids is not None:
        request_ttft(base, model, warm_ids)
    m0 = scrape(base)
    ttft, cached = request_ttft(base, model, prompt_ids)
    m1 = scrape(base)
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    srv = None
    if d.get("vllm:time_to_first_token_seconds_count", 0) == 1:
        srv = d["vllm:time_to_first_token_seconds_sum"]
    return {"client_ttft_s": ttft, "server_ttft_s": srv, "cached_tokens": cached,
            "prefix_hits_delta": d.get("vllm:prefix_cache_hits_total"),
            "prefix_queries_delta": d.get("vllm:prefix_cache_queries_total"),
            "server_prefill_s": d.get("vllm:request_prefill_time_seconds_sum")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="small | large")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reps", type=int, default=7, help="first rep of each point is discarded as warmup")
    ap.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    ap.add_argument("--max-model-len", type=int, default=34816)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quantization", default="none")
    args = ap.parse_args()
    set_seed()
    rng = random.Random(SEED)
    base = f"http://localhost:{args.port}"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)  # Llama 3.1 tokenizer, identical for 8B and 70B
    lengths = [1024, 4096] if args.smoke else args.lengths
    reps = 3 if args.smoke else args.reps
    lengths = [L for L in lengths if L + NONCE_LEN + NEW_TURN_TOKENS + 8 <= args.max_model_len]
    history, turns = build_material(tok, max(lengths))
    bos = history[0]
    body = history[1:]  # history without BOS; nonce goes right after BOS

    def nonce():
        return [rng.randrange(1000, 120000) for _ in range(NONCE_LEN)]

    cfg = dict(vars(args), lengths=lengths, reps=reps, nonce_len=NONCE_LEN, new_turn_tokens=NEW_TURN_TOKENS,
               missed=MISSED, history_source="ultrachat_200k test_sft, concatenated + truncated")
    log_config(f"exp1_{args.tag}{'_smoke' if args.smoke else ''}", cfg)
    out = RESULTS / f"exp1_ttft_{args.tag}{'_smoke' if args.smoke else ''}.csv"
    fields = ["model", "tag", "quantization", "scenario", "history_len", "missed_len", "prompt_len", "rep",
              "warmup", "client_ttft_s", "server_ttft_s", "cached_tokens", "prefix_hits_delta",
              "prefix_queries_delta", "server_prefill_s"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for L in lengths:
            H = body[:L - 1]  # BOS + L-1 tokens = L history tokens (+ nonce)
            points = [("cold", None), ("warm", None)] + [("switchback", m) for m in MISSED if m < L]
            for scen, m in points:
                for rep in range(reps):
                    n = [bos] + nonce()
                    turn = turns[rep % len(turns)]
                    full = n + H + turn
                    if scen == "cold":
                        r = measure(base, args.model, full)
                    elif scen == "warm":
                        other = turns[(rep + 7) % len(turns)]
                        r = measure(base, args.model, full, warm_ids=n + H + other)
                    else:  # model saw history up to L-m, must prefill the m missed tokens + new turn
                        r = measure(base, args.model, full, warm_ids=n + H[:len(H) - m])
                    row = dict(model=args.model, tag=args.tag, quantization=args.quantization, scenario=scen,
                               history_len=L, missed_len=m if m else "", prompt_len=len(full), rep=rep,
                               warmup=int(rep == 0), **r)
                    w.writerow(row)
                    f.flush()
                    print(f"{args.tag} L={L} {scen}{'' if m is None else m} rep={rep} "
                          f"ttft={r['client_ttft_s']:.4f}s cached={r['cached_tokens']}", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
