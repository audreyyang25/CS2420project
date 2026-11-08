"""Exp 2: how much prefill do model switches cause? Tokenize-only simulation over multi-turn traces.

Traces
  bfcl:      BFCL v4 multi_turn_base (real per-turn user requests + ground-truth tool calls + tool docs).
             Tool *outputs* are not in the dataset; each call's result is assumed to be TOOL_OUT_TOKENS
             tokens, and each turn ends with a short assistant summary of SUMMARY_TOKENS tokens (SIMULATED).
  ultrachat: ultrachat_200k test_sft multi-turn chats (real user + assistant turns, no tools).

Per turn t: in_t tokens are appended (user msg, previous turn's tool outputs, and the system prompt at
t=0), the routed model prefills everything it has not cached, then generates out_t tokens (which end up
in its own cache only). Each model keeps its own cache for the whole conversation (no eviction).
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LARGE_FP8, PLOTS, RESULTS, SEED, append_results_md, chat_ids, load_ultrachat, log_config  # noqa: E402

BFCL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data"
TOOL_OUT_TOKENS = 40
SUMMARY_TOKENS = 30
P_SWITCH = [0.1, 0.2, 0.3, 0.5]
RANDOM_SEEDS = 10
CALM_M = 2
LONG_TURN = 300
HARD_RE = re.compile(r"```|error|exception|traceback|bug|debug|stack trace|fails?\b", re.I)
CLASS_FILES = {"GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api", "MessageAPI": "message_api",
               "PostingAPI": "posting_api", "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
               "TravelAPI": "travel_booking", "TwitterAPI": "posting_api", "VehicleControlAPI": "vehicle_control"}


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def bfcl_traces(tok, limit=None):
    q = [json.loads(l) for l in requests.get(f"{BFCL}/BFCL_v4_multi_turn_base.json", timeout=60).text.splitlines() if l.strip()]
    gt = {d["id"]: d["ground_truth"] for d in
          (json.loads(l) for l in requests.get(f"{BFCL}/possible_answer/BFCL_v4_multi_turn_base.json", timeout=60).text.splitlines() if l.strip())}
    docs = {}
    traces = []
    for d in q[:limit]:
        classes = d["involved_classes"]
        sys_txt = ""
        for c in classes:
            fn = CLASS_FILES.get(c)
            if fn not in docs:
                r = requests.get(f"{BFCL}/multi_turn_func_doc/{fn}.json", timeout=60)
                docs[fn] = r.text if r.ok else ""
            sys_txt += docs[fn]
        sys_tokens = ntok(tok, sys_txt) + 30  # + template/header overhead
        turns = []
        prev_tool_out = 0
        for i, msgs in enumerate(d["question"]):
            user = " ".join(m["content"] for m in msgs if m.get("role") == "user")
            calls = gt[d["id"]][i] if i < len(gt[d["id"]]) else []
            out = ntok(tok, "\n".join(calls)) + SUMMARY_TOKENS + 10
            in_t = ntok(tok, user) + 10 + prev_tool_out + (sys_tokens if i == 0 else 0)
            turns.append({"in": in_t, "out": out, "n_calls": len(calls), "user_tokens": ntok(tok, user),
                          "hard": len(calls) >= 3 or len(calls) == 0})
            prev_tool_out = TOOL_OUT_TOKENS * len(calls)
        traces.append({"id": d["id"], "dataset": "bfcl_multi_turn_base", "turns": turns})
    return traces


def ultrachat_traces(tok, n=1000):
    traces = []
    for c in load_ultrachat("test_sft", n=n, min_turns=2):
        msgs = c["messages"]
        sys_overhead = len(chat_ids(tok, msgs[:1])) - ntok(tok, msgs[0]["content"])  # BOS+system header etc.
        turns = []
        for i in range(0, len(msgs) - 1, 2):
            u, a = msgs[i]["content"], msgs[i + 1]["content"]
            ut = ntok(tok, u)
            turns.append({"in": ut + 5 + (sys_overhead if i == 0 else 0), "out": ntok(tok, a) + 5, "n_calls": 0,
                          "user_tokens": ut, "hard": ut > LONG_TURN or bool(HARD_RE.search(u))})
        traces.append({"id": c["id"], "dataset": "ultrachat_200k", "turns": turns})
    return traces


def policy_routes(trace, policy, rng):
    T = len(trace["turns"])
    if policy == "always_small":
        return ["small"] * T
    if policy == "always_large":
        return ["large"] * T
    if policy.startswith("random_p"):
        p = float(policy.split("p")[-1])
        cur, out = "small", []
        for _ in range(T):
            if out and rng.random() < p:
                cur = "large" if cur == "small" else "small"
            out.append(cur)
        return out
    if policy == "heuristic":
        cur, calm, out = "small", 0, []
        for t in trace["turns"]:
            if t["hard"]:
                cur, calm = "large", 0
            elif cur == "large":
                calm += 1
                if calm > CALM_M:
                    cur, calm = "small", 0
            out.append(cur)
        return out
    raise ValueError(policy)


class Latency:
    """TTFT(c, n) per model from Exp 1's fitted model (a + b*n + d*n*(c + n/2))."""

    def __init__(self, path):
        self.ok = path.exists()
        self.m = json.loads(path.read_text()) if self.ok else {}

    def __call__(self, model, cached, n):
        if not self.ok:
            return float("nan")
        p = self.m[model]
        return p["a_s"] + p["b_s_per_tok"] * n + p["d_s_per_tok2"] * n * (cached + n / 2)


def simulate(trace, routes, lat):
    cached = {"small": 0, "large": 0}
    ctx = 0
    r = dict(switches=0, prefill_tokens=0, switch_tokens=0, esc_full_tokens=0, esc_partial_tokens=0,
             back_full_tokens=0, back_partial_tokens=0, prefill_s=0.0, switch_s=0.0, ideal_prefill_s=0.0,
             ideal_prefill_tokens=0)
    prev = None
    for t, m in zip(trace["turns"], routes):
        if prev is not None and m != prev:
            r["switches"] += 1
        need = ctx + t["in"]
        n = need - cached[m]
        extra = n - t["in"]  # tokens recomputed only because this model missed earlier turns
        r["prefill_tokens"] += n
        r["ideal_prefill_tokens"] += t["in"]
        s = lat(m, cached[m], n)
        s_ideal = lat(m, ctx, t["in"])
        r["prefill_s"] += s
        r["ideal_prefill_s"] += s_ideal
        if extra > 0:
            r["switch_tokens"] += extra
            r["switch_s"] += s - s_ideal
            kind = ("esc" if m == "large" else "back") + ("_full" if cached[m] == 0 else "_partial")
            r[kind + "_tokens"] += extra
        cached[m] = need + t["out"]
        ctx = need + t["out"]
        prev = m
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LARGE_FP8)  # same Llama 3.1 tokenizer as the 8B
    lat = Latency(RESULTS / "exp1_prefill_model.json")
    traces = bfcl_traces(tok, limit=5 if args.smoke else None) + ultrachat_traces(tok, n=20 if args.smoke else 1000)
    policies = ["always_small", "always_large"] + [f"random_p{p}" for p in P_SWITCH] + ["heuristic"]
    log_config("exp2" + ("_smoke" if args.smoke else ""), dict(
        tool_out_tokens=TOOL_OUT_TOKENS, summary_tokens=SUMMARY_TOKENS, p_switch=P_SWITCH, random_seeds=RANDOM_SEEDS,
        calm_m=CALM_M, long_turn=LONG_TURN, hard_re=HARD_RE.pattern, latency_model_available=lat.ok,
        n_traces={ds: sum(t["dataset"] == ds for t in traces) for ds in {t["dataset"] for t in traces}},
        mtrouter="not attempted (no quickly runnable public checkpoint checked); skipped"))

    rows = []
    for pol in policies:
        seeds = range(RANDOM_SEEDS) if pol.startswith("random") else [0]
        for sd in seeds:
            rng = random.Random(SEED + sd)
            for tr in traces:
                routes = policy_routes(tr, pol, rng)
                res = simulate(tr, routes, lat)
                rows.append(dict(dataset=tr["dataset"], trace_id=tr["id"], policy=pol, seed=sd, n_turns=len(tr["turns"]),
                                 frac_large_turns=routes.count("large") / len(routes), **res))
    df = pd.DataFrame(rows)
    out = RESULTS / ("exp2_switch_cost" + ("_smoke" if args.smoke else "") + ".csv")
    df.to_csv(out, index=False)

    agg = df.groupby(["dataset", "policy"]).agg(
        traces=("trace_id", "nunique"), turns=("n_turns", "mean"), switches_per_trace=("switches", "mean"),
        prefill_tokens=("prefill_tokens", "sum"), switch_tokens=("switch_tokens", "sum"),
        esc_full=("esc_full_tokens", "sum"), esc_partial=("esc_partial_tokens", "sum"),
        back_full=("back_full_tokens", "sum"), back_partial=("back_partial_tokens", "sum"),
        prefill_s=("prefill_s", "sum"), switch_s=("switch_s", "sum"), ideal_prefill_s=("ideal_prefill_s", "sum"),
        frac_large=("frac_large_turns", "mean")).reset_index()
    agg["frac_tokens_from_switches"] = agg.switch_tokens / agg.prefill_tokens
    agg["frac_latency_from_switches"] = agg.switch_s / agg.prefill_s
    agg["ideal_transfer_saving"] = 1 - agg.ideal_prefill_s / agg.prefill_s
    turns_total = df.groupby(["dataset", "policy"]).n_turns.sum().values
    agg["switch_rate_per_turn"] = df.groupby(["dataset", "policy"]).switches.sum().values / turns_total
    agg.to_csv(RESULTS / ("exp2_summary" + ("_smoke" if args.smoke else "") + ".csv"), index=False)
    print(agg.to_string())

    if args.smoke:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ds, sub in agg.groupby("dataset"):
        sub = sub.sort_values("switch_rate_per_turn")
        y = sub.frac_latency_from_switches if lat.ok else sub.frac_tokens_from_switches
        ax.plot(sub.switch_rate_per_turn, y, marker="o", label=ds)
        for _, r in sub.iterrows():
            ax.annotate(r.policy.replace("random_", ""), (r.switch_rate_per_turn, y[_]), fontsize=7)
    ax.set_xlabel("switches per turn")
    ax.set_ylabel("fraction of prefill " + ("latency" if lat.ok else "tokens") + " caused by switches")
    ax.set_title("Exp 2: prefill attributable to model switches")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "exp2_switch_fraction.png", dpi=150)

    cols = ["dataset", "policy", "switch_rate_per_turn", "frac_tokens_from_switches", "frac_latency_from_switches",
            "ideal_transfer_saving"]
    tbl = agg[cols].copy()
    for c in cols[2:]:
        tbl[c] = tbl[c].map(lambda v: f"{v:.3f}")
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in tbl.values]
    append_results_md("### Exp 2 table (generated)\n\n" + "\n".join(md))


if __name__ == "__main__":
    main()
