"""Does exact KV point the target at its span? Copy rates of the recomputed text, from records.

    R=kvroute/data/evidence_runpod_2026-12-01/recompute
    python -m kvroute.labels.pointer "$R/labels_evidence_*.src.jsonl" \\
        --out archive/preliminary/results/pointer_2026-12-01

Written 2026-12-01 for the evidence study (RESULTS.md). On QuAC, recomputing the annotated evidence
beat `cold` itself, which repair cannot do. The hypothesis: in an otherwise translated cache, exact
KV stands out, so the model's answer is drawn to whatever span is exact. That predicts something
checkable with no GPU: `recompute_decoy` makes a RANDOM span exact, so its answers should copy the
decoy's text more often than the same turn's `translated` or `cold` answers do. Repair predicts no
such pull.

The spans are rebuilt here exactly as labels/run.py placed them (`LabelRunner.evidence_spans`): the
evidence and the seeded decoy live in the document, so they depend only on the system message, not
on the source model's answers. Every turn is verified against the pod's own record of how many
tokens it rebuilt (prefill_tokens of `recompute_evidence` minus `translated`'s); a turn that does not
match is dropped and counted.

Per turn and condition, how much of the answer comes from a span:
  CoQA / QuAC  the share of the answer's normalised words found in the span's words (SQuAD
               normalisation; a multiset, so a repeated word counts once per occurrence in the span)
  ConvFinQA    1 if the answer's number (`parse_answer`) appears among the span's numbers, else 0
Chance overlap (common words, common years) is the same for every condition on a turn, so read the
PAIRED differences against `translated` and `cold`, not the levels.

CPU only: the target's tokenizer and the records, nothing else.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import types
from collections import Counter
from pathlib import Path

from kvroute.labels.rebuild import collect, conv_bootstrap_ci

log = logging.getLogger("kvroute.labels.pointer")

CONDITIONS = ("cold", "translated", "recompute_recent", "recompute_decoy", "recompute_evidence")
SPANS = ("evidence", "decoy")
GEN_HEADER = "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"  # real newlines, as in the template


def word_share(answer: str, span: str) -> float | None:
    """Share of `answer`'s normalised words that also occur in `span` (multiset). None if empty."""
    from kvroute.bench.convqa import normalize_answer

    a, s = normalize_answer(answer).split(), Counter(normalize_answer(span).split())
    if not a:
        return None
    hit = 0
    for w in a:
        if s[w] > 0:
            s[w] -= 1
            hit += 1
    return hit / len(a)


def number_hit(answer: str, span: str) -> float | None:
    """1.0 if the answer's number is among the span's numbers (also x100 / /100, as percentages are
    written either way), 0.0 if not, None if the answer has no number."""
    from kvroute.bench.convfinqa import parse_answer, parse_numbers

    p = parse_answer(answer)
    if p is None:
        return None
    nums = parse_numbers(span)
    v = p.value / 100.0 if p.percent else p.value
    cands = {v, v * 100.0, v / 100.0}
    return float(any(abs(c - n) <= 1e-9 * max(1.0, abs(n)) for c in cands for n in nums))


def copy_score(benchmark: str, answer: str, span: str) -> float | None:
    return number_hit(answer, span) if benchmark == "convfinqa" else word_share(answer, span)


def load_runner(tokenizer: str):
    """A LabelRunner that can place spans: the target's tokenizer, no models. A cached template
    that appends the assistant header unconditionally (an old NousResearch upload) is fixed to
    honour add_generation_prompt, or every history would end in a spurious header."""
    import torch
    from transformers import AutoTokenizer

    from kvroute.labels.run import LabelRunner

    tok = AutoTokenizer.from_pretrained(tokenizer)
    t = tok.chat_template or ""
    probe = tok.apply_chat_template([{"role": "system", "content": "x"}], tokenize=False)
    if t.endswith(GEN_HEADER) and probe.rstrip().endswith("<|end_header_id|>"):
        tok.chat_template = (
            t[: -len(GEN_HEADER)] + "{% if add_generation_prompt %}" + GEN_HEADER + "{% endif %}"
        )
        log.info("[pointer] %s: patched an unconditional generation header", tokenizer)
    pair = types.SimpleNamespace(
        tok=tok, device=torch.device("cpu"), src_slug="llama-3.2-3b", tgt_slug="llama-3.1-8b"
    )
    return LabelRunner(pair, None, shared_prefix_resident=True), tok


def span_texts(runner, tok, conv, turn_idx: int) -> dict[str, tuple[str, int]]:
    """{name: (decoded text, token count)} of the evidence and decoy spans at this turn."""
    sys_ids = runner.chat_ids([{"role": "system", "content": conv.system}])
    runner._span_memo = {}
    out = {}
    for name in SPANS:
        spans = runner.evidence_spans(conv, sys_ids, turn_idx, name)
        out[name] = (
            " ".join(tok.decode(sys_ids[a:b]) for a, b in spans),
            sum(b - a for a, b in spans),
        )
    return out


def measure(turns, convs, runner, tok) -> tuple[list[dict], dict]:
    """Per turn: copy scores of every condition's answer against the evidence and decoy text."""
    rows, n = [], Counter()
    for key, by in sorted(turns.items()):
        bench, conv_id, t = key[0], key[1], key[2]
        if not {"recompute_evidence", "recompute_decoy", "translated"} <= set(by):
            continue
        conv = convs.get((bench, conv_id))
        if conv is None:
            n["no_conversation"] += 1
            continue
        texts = span_texts(runner, tok, conv, t)
        pod = by["recompute_evidence"].prefill_tokens - by["translated"].prefill_tokens
        if texts["evidence"][1] != pod:
            n["span_mismatch"] += 1
            continue
        n["ok"] += 1
        row = {"benchmark": bench, "conv_id": conv_id, "turn_idx": t}
        for c in CONDITIONS:
            if c in by:
                for s in SPANS:
                    row[f"{c}|{s}"] = copy_score(bench, by[c].output or "", texts[s][0])
        rows.append(row)
    return rows, dict(n)


def summarise(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Mean copy score per benchmark x condition x span; and the paired differences that test the
    pointer: decoy's pull on decoy text and evidence's pull on evidence text, each against
    translated and cold, with a 95% conversation-bootstrap interval."""
    levels, diffs = [], []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        for c in CONDITIONS:
            for s in SPANS:
                v = [r.get(f"{c}|{s}") for r in R]
                v = [x for x in v if x is not None]
                if v:
                    levels.append(
                        {"benchmark": bench, "condition": c, "span": s, "n": len(v), "mean": sum(v) / len(v)}
                    )
        for cond, span in (("recompute_decoy", "decoy"), ("recompute_evidence", "evidence")):
            for ref in ("translated", "cold"):
                pairs = [
                    (r["conv_id"], r[f"{cond}|{span}"] - r[f"{ref}|{span}"])
                    for r in R
                    if r.get(f"{cond}|{span}") is not None and r.get(f"{ref}|{span}") is not None
                ]
                if not pairs:
                    continue
                lo, hi = conv_bootstrap_ci(pairs)
                diffs.append(
                    {
                        "benchmark": bench,
                        "test": f"{cond} vs {ref}, on {span} text",
                        "n_turns": len(pairs),
                        "n_conv": len({p[0] for p in pairs}),
                        "diff": sum(d for _, d in pairs) / len(pairs),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return levels, diffs


def render(levels, diffs, counts) -> str:
    out = [
        f"turns: {counts}",
        "",
        "copy score of each condition's answer"
        " (CoQA/QuAC: share of its words in the span; ConvFinQA: its number is in the span)",
    ]
    out.append(f"{'benchmark':10} {'condition':20} {'on evidence':>12} {'on decoy':>9}")
    by = {(x["benchmark"], x["condition"], x["span"]): x["mean"] for x in levels}
    for bench in sorted({x["benchmark"] for x in levels}):
        for c in CONDITIONS:
            ev, de = by.get((bench, c, "evidence")), by.get((bench, c, "decoy"))
            if ev is None and de is None:
                continue
            f = lambda v: "--" if v is None else f"{v:.3f}"  # noqa: E731
            out.append(f"{bench:10} {c:20} {f(ev):>12} {f(de):>9}")
    out += [
        "",
        "the pointer tests: paired by turn; positive = the condition's answer draws more on that span",
    ]
    for d in diffs:
        ci = "--" if d["lo"] is None else f"[{d['lo']:+.3f}, {d['hi']:+.3f}]"
        out.append(f"{d['benchmark']:10} {d['test']:46} {d['n_turns']:>4} turns  {d['diff']:+.3f} {ci}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs (labels_evidence_*)")
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.1-8B-Instruct", help="the TARGET's tokenizer")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from kvroute.bench.base import load_benchmark
    from kvroute.provenance import read_meta, run_meta

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    paths = [p for p in paths if ".dryrun." not in Path(p).name]
    if not paths:
        raise SystemExit(f"no records match {args.records}")
    turns = collect(paths)
    convs = {}
    for bench in sorted({k[0] for k in turns}):
        for c in load_benchmark(bench, split="dev"):
            convs[(bench, c.conv_id)] = c
    runner, tok = load_runner(args.tokenizer)
    rows, counts = measure(turns, convs, runner, tok)
    levels, diffs = summarise(rows)
    text = render(levels, diffs, counts)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(
            "pointer",
            "",
            0,
            notes=f"labels.pointer over {len(paths)} file(s); tokenizer {args.tokenizer}; "
            f"sources' git_sha: {sorted({getattr(read_meta(p), 'git_sha', '?') for p in paths})}",
        )
        out.with_suffix(".json").write_text(
            json.dumps(
                {"meta": meta.model_dump(), "counts": counts, "levels": levels, "tests": diffs}, indent=1
            )
        )
        out.with_suffix(".txt").write_text(text + "\n")
        log.info("wrote %s.{json,txt}", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
