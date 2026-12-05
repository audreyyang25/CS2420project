# Evidence ranking from the 3B's reading (TODO #4, #5): implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract, for every turn of every conversation, the 3B's attention from the question to each document unit and its hidden states, then test offline whether rankers built on them find more of the annotated evidence than Audrey's boosted trees.

**Architecture:** `kvroute/predict/evidence_3b.py` (torch) runs one forward pass of Llama-3.2-3B-Instruct per conversation, rendered with the gold history, and writes one `.npz` per conversation. A forward hook on each attention module reduces the weights to question × unit masses as they are produced. `kvroute/predict/evidence_3b_eval.py` (numpy + scikit-learn, no torch) loads those files, builds rankers A (zero-shot attention), B (logistic regression over per-head masses), C (logistic regression over PCA-projected hidden-state products) and trees + 3B, and scores them against the annotations with Audrey's coverage metric and conversation-bootstrap intervals.

**Tech Stack:** Python 3.12, torch 2.14.0 (MPS), transformers 5.22.2, numpy, scikit-learn 1.9.1, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md`.

## Global Constraints

- Work only in the worktree `/Users/katherine/CS2420project-3bprobe`, branch `evidence-3b-probe`. Never push. Never modify Audrey's modules (`kvroute/predict/evidence.py`, `kvroute/predict/evidence_model.py`, `kvroute/labels/*`); import them.
- Model: `meta-llama/Llama-3.2-3B-Instruct`, bf16, `attn_implementation="eager"`, on MPS when available.
- Hidden-state layers `[14, 21]` (indices into `hidden_states`, where 0 is the embeddings; the 3B has 28 decoder layers, 24 query heads, hidden size 3072).
- `max_tokens: 4096`. `train_limit: 400` conversations per benchmark, as a seeded sample. Dev is used in full.
- Benchmarks: `convfinqa`, `coqa`, `quac`, one model per benchmark.
- History holds the **gold** answers. The last gold answer is never rendered.
- Features never read the annotation (`conv.meta["evidence"]`) or any answer at or after the scored turn.
- The eval module must import without torch.
- Every output records provenance (`kvroute.provenance.run_meta`).
- Tests run with the venv from Task 1: `~/venvs/kvroute/bin/python -m pytest -p no:cov ...`. The `-p no:cov` matters on this Mac, because miniconda's `pytest-cov` is broken.
- Go/no-go: "trees + 3B" beats the trees on coverage at ×1, with a 95% CI above zero, on CoQA or ConvFinQA. QuAC is reported, never decisive.

## File structure

| file | responsibility |
|---|---|
| `kvroute/predict/evidence_3b.py` | rendering, token alignment, the forward pass with its attention hook, the `extract` CLI with resume |
| `kvroute/predict/evidence_3b_eval.py` | loading `.npz` files into turns, rankers A/B/C/trees/trees + 3B, scoring, summary, report, CLI |
| `configs/evidence_3b_probe.yaml` | every parameter above, `out: kvroute/data/evidence_3b` |
| `tests/test_evidence_3b.py` | alignment, hook equivalence, no leakage, resume (tiny Llama, CPU) |
| `tests/test_evidence_3b_eval.py` | rankers on synthetic features, out-of-fold stacking, importable without torch |

---

### Task 1: Environment, config, and token alignment

**Files:**
- Create: `configs/evidence_3b_probe.yaml`
- Create: `kvroute/predict/evidence_3b.py`
- Test: `tests/test_evidence_3b.py`

**Interfaces:**
- Consumes: `kvroute.predict.evidence.units(conv) -> list[tuple[int, int]]`, `question_text(turn) -> str`, `_gold(conv, t) -> str | None`; `kvroute.translate.pair.chat_token_ids(tok, messages, add_generation_prompt=False) -> list[int]`.
- Produces: `gold_messages(conv) -> list[dict]`; `token_spans(tok, conv) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]`, i.e. (ids, unit spans, question spans) as `[a, b)` token positions; `_lcp(a, b) -> int`; `safe_name(conv_id) -> str`.

- [ ] **Step 1: Create the venv pinned to the pod's versions**

```bash
cd /Users/katherine/CS2420project-3bprobe
python3 -m venv ~/venvs/kvroute
~/venvs/kvroute/bin/pip install -q --upgrade pip
grep -E '^(torch|transformers|tokenizers|safetensors|numpy|scikit-learn|scipy|huggingface-hub|accelerate)==' pod-constraints.txt > /tmp/kvroute-mac-constraints.txt
~/venvs/kvroute/bin/pip install -q -c /tmp/kvroute-mac-constraints.txt torch transformers accelerate -e '.[dev]'
~/venvs/kvroute/bin/python -c "import torch, transformers, sklearn; print(torch.__version__, transformers.__version__, sklearn.__version__, torch.backends.mps.is_available())"
```

Expected: `2.14.0 5.22.2 1.9.1 True`. If a pinned version has no macOS wheel, install the nearest release with the same major.minor, and record the versions in the final report.

- [ ] **Step 2: Check the existing suite runs in the venv**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_evidence_model.py tests/test_chat_ids.py tests/test_ridge.py`
Expected: all pass (the `rotary_emb` errors seen under transformers 4.41 are gone).

- [ ] **Step 3: Write the config**

`configs/evidence_3b_probe.yaml`:

```yaml
# The 3B's reading of each question, for ranking a turn's evidence (TODO #4, #5).
# Design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md
defaults: base
model: meta-llama/Llama-3.2-3B-Instruct
dtype: bfloat16
layers: [14, 21]          # hidden_states indices (0 = embeddings) of the 3B's 28 decoder layers
max_tokens: 4096          # gold renderings longer than this are skipped and counted
train_limit: 400          # train conversations per benchmark, a seeded sample; dev is used in full
pca_dim: 128              # ranker C: hidden states projected to this many dimensions per layer
benchmarks: [convfinqa, coqa, quac]
out: kvroute/data/evidence_3b
```

- [ ] **Step 4: Write the failing alignment tests**

`tests/test_evidence_3b.py`:

```python
"""predict.evidence_3b: the 3B's reading of each question, aligned to the document's units."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from conftest import StubTokenizer, needs_torch

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytestmark = needs_torch


def _conv(i: int = 0, ev_unit: int = 3) -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {(k + i) % 7} happened in {2000 + k}." for k in range(6)]
    system = shared + "\n\nPassage:\n" + " ".join(sents)
    conv = Conversation(
        conv_id=f"c/{i}",
        benchmark="coqa",
        task_type="chat",
        system=system,
        user_turns=["what happened first?", f"and what about {2000 + ev_unit}?", "then?"],
        reference=["fact 0", f"fact {ev_unit}", f"fact {ev_unit + 1}"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    conv.meta["evidence"] = [[list(us[0])], [list(us[ev_unit])], [list(us[ev_unit + 1])]]
    return conv


def test_gold_messages_hold_every_question_and_all_but_the_last_answer():
    from kvroute.predict.evidence_3b import gold_messages

    c = _conv()
    m = gold_messages(c)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[2]["content"] == "fact 0" and m[-1]["content"] == "then?"
    assert all(x["content"] != "fact 4" for x in m), "the last gold answer is never rendered"


def test_unit_and_question_spans_hold_exactly_their_text():
    from kvroute.predict.evidence_3b import token_spans

    tok, c = StubTokenizer(), _conv()
    ids, uspans, qspans = token_spans(tok, c)
    assert len(uspans) == len(units(c)) and len(qspans) == c.n_turns
    for (c0, c1), (a, b) in zip(units(c), uspans, strict=True):
        assert ids[a:b] == tok.encode(c.system[c0:c1])[1:]
    for t, (a, b) in enumerate(qspans):
        assert ids[a:b] == tok.encode(c.user_turns[t]["content"])[1:]
    assert qspans[0][0] > uspans[-1][1], "questions come after the document"


def test_spans_on_the_real_llama_tokenizer_decode_back_to_their_text():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
    except Exception as exc:  # gated or offline
        pytest.skip(f"Llama tokenizer unavailable: {exc}")
    from kvroute.predict.evidence_3b import token_spans

    def close(decoded: str, text: str) -> bool:
        """Equal up to one boundary token: a BPE merge across a boundary (".\\n", ":\\n") moves it
        by one token, so a span may gain or lose a punctuation mark at either end."""
        d, t = decoded.strip(" .:\n"), text.strip(" .:\n")
        return (d in t or t in d) and abs(len(d) - len(t)) <= 3 and "<|" not in decoded

    c = _conv()
    ids, uspans, qspans = token_spans(tok, c)
    for (c0, c1), (a, b) in zip(units(c), uspans, strict=True):
        assert close(tok.decode(ids[a:b]), c.system[c0:c1]), (tok.decode(ids[a:b]), c.system[c0:c1])
    for t, (a, b) in enumerate(qspans):
        assert close(tok.decode(ids[a:b]), c.user_turns[t]["content"])


def test_safe_name_is_a_filename_and_keeps_ids_apart():
    from kvroute.predict.evidence_3b import safe_name

    a, b = safe_name("Single_JKHY/2009/page_28.pdf-3"), safe_name("Single_JKHY_2009_page_28.pdf-3")
    assert "/" not in a and a != b
```

- [ ] **Step 5: Run them to see them fail**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'kvroute.predict.evidence_3b'`.

- [ ] **Step 6: Write the alignment code**

`kvroute/predict/evidence_3b.py`:

```python
"""Read the 3B: the question's attention to each document unit, and their hidden states.

    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split train
    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split dev --limit 20

Written 2026-12-01 (TODO #4, #5; design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md).
The annotated evidence beats recency by 6-13 points when it is the part of a translated cache that
gets recomputed, but it has to be predicted from the question. At switch time the source model (the
3B) holds an exact cache of the history, so prefilling just this turn's question on it is cheap. This
records what that prefill sees.

One forward pass per conversation: the system message (instruction + document), then every question
with the gold answer between them. The model is causal, so question t's tokens see the document and
the earlier turns but never their own answer: every turn's signals come from the one pass. Stored
per conversation (`<out>/<split>/<benchmark>/<conv>.npz`):
  attn[t, u, layer, head]   question t's attention mass on unit u: summed over the unit's tokens,
                            averaged over the question's tokens; every decoder layer and head
  h_unit[u, k, :]           the unit's mean hidden state at `layers[k]`
  h_q[t, k, :]              the question's mean hidden state at `layers[k]`
  unit_tokens, units, n_tokens, layers, conv_id
Only document units are scored: the instruction, the template's special tokens and the dialogue
never are, so the attention sinks RaReCache blames for cross-model attention failing are left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import time
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import _gold, question_text, units

log = logging.getLogger("kvroute.predict.evidence_3b")

SENTINEL = " §"  # appended to a question to find where its tokens end


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def safe_name(conv_id: str) -> str:
    """A filename for `conv_id` (ConvFinQA ids hold slashes), kept unique by a hash suffix."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:80] + "-" + hashlib.sha1(conv_id.encode()).hexdigest()[:8]


def gold_messages(conv) -> list[dict]:
    """The system message, then every question with its gold answer after it, except the last
    answer: no question follows it, so it could only cost tokens."""
    msgs = [{"role": "system", "content": conv.system}] if conv.system else []
    for t in range(conv.n_turns):
        msgs.append({"role": "user", "content": question_text(conv.user_turns[t])})
        if t < conv.n_turns - 1:
            msgs.append({"role": "assistant", "content": _gold(conv, t) or ""})
    return msgs


def token_spans(tok, conv) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans): the gold rendering's token ids, and [a, b) positions of
    every document unit (`predict.evidence.units`) and of every question's content.

    Boundaries are found as `LabelRunner.system_char_pos` finds them: the longest common token
    prefix of the full rendering and a rendering cut at the boundary, so a BPE merge across a
    boundary moves it by one token instead of misaligning it. A question ends where its rendering
    and the same question followed by a sentinel part."""
    from kvroute.translate.pair import chat_token_ids

    msgs = gold_messages(conv)
    ids = chat_token_ids(tok, msgs)

    def render_system(text: str) -> list[int]:
        return chat_token_ids(tok, [{"role": "system", "content": text}])

    def at(c: int) -> int:
        return _lcp(render_system(conv.system[:c]), ids)

    # where the system message's content ends: without this cap, a unit that ends the document
    # would run on through its end-of-turn token, an attention sink
    content_end = _lcp(render_system(conv.system), render_system(conv.system + SENTINEL))
    uspans = []
    for c0, c1 in units(conv):
        a = at(c0)
        uspans.append((a, max(min(at(c1), content_end), a + 1)))
    head = 1 if conv.system else 0
    qspans = []
    for t in range(conv.n_turns):
        prefix, q = msgs[: head + 2 * t], msgs[head + 2 * t]["content"]
        a = _lcp(chat_token_ids(tok, [*prefix, {"role": "user", "content": ""}]), ids)
        b = _lcp(
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q}]),
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q + SENTINEL}]),
        )
        qspans.append((a, max(b, a + 1)))
    return ids, uspans, qspans
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py tests/test_configs.py -v`
Expected: PASS. The real-tokenizer test passes once you're logged in to Hugging Face; otherwise it skips. `test_configs.py` passes with the new config.

- [ ] **Step 8: Commit**

```bash
git add configs/evidence_3b_probe.yaml kvroute/predict/evidence_3b.py tests/test_evidence_3b.py
git commit -m "evidence_3b: gold rendering and token alignment of units and questions"
```

---

### Task 2: The forward pass and its attention hook

**Files:**
- Modify: `kvroute/predict/evidence_3b.py` (append)
- Test: `tests/test_evidence_3b.py` (append)

**Interfaces:**
- Consumes: `token_spans`, `units` (Task 1).
- Produces: `extract_conversation(model, tok, conv, layers: tuple[int, ...]) -> dict[str, np.ndarray]` with keys `attn` float16 `[T, U, n_layers, n_heads]`, `h_unit` float16 `[U, len(layers), d]`, `h_q` float16 `[T, len(layers), d]`, `unit_tokens` int32 `[U]`, `units` int64 `[U, 2]`, `n_tokens` int64, `layers` int64 `[len(layers)]`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_evidence_3b.py`:

```python
def _eager_tiny(layers: int = 3):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)


def test_shapes():
    from kvroute.predict.evidence_3b import extract_conversation

    c = _conv()
    z = extract_conversation(_eager_tiny(), StubTokenizer(), c, layers=(1, 2))
    U, T = len(units(c)), c.n_turns
    assert z["attn"].shape == (T, U, 3, 4)
    assert z["h_unit"].shape == (U, 2, 32) and z["h_q"].shape == (T, 2, 32)
    assert z["unit_tokens"].shape == (U,) and (z["unit_tokens"] > 0).all()


def test_the_hooks_reduction_equals_the_full_attention():
    import torch

    from kvroute.predict.evidence_3b import extract_conversation, token_spans

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    z = extract_conversation(model, tok, c, layers=(1,))
    ids, uspans, qspans = token_spans(tok, c)
    with torch.no_grad():
        full = model(torch.tensor([ids]), output_attentions=True, use_cache=False).attentions
    for li, w in enumerate(full):
        w = w[0].float().numpy()  # [H, L, L]
        for t, (qa, qb) in enumerate(qspans):
            for u, (ua, ub) in enumerate(uspans):
                ref = w[:, qa:qb, ua:ub].sum(-1).mean(-1)  # [H]
                np.testing.assert_allclose(z["attn"][t, u, li].astype(np.float32), ref, atol=2e-3, rtol=1e-2)


def test_no_turn_sees_its_own_answer_or_anything_later():
    from kvroute.predict.evidence_3b import extract_conversation

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    d = copy.deepcopy(c)
    d.reference[1] = {"role": "assistant", "content": "something else entirely"}
    d.user_turns[2] = {"role": "user", "content": "a different last question?"}
    a = extract_conversation(model, tok, c, layers=(1,))
    b = extract_conversation(model, tok, d, layers=(1,))
    for k in ("attn", "h_q"):
        np.testing.assert_allclose(a[k][:2].astype(np.float32), b[k][:2].astype(np.float32), atol=1e-3)
    np.testing.assert_allclose(a["h_unit"].astype(np.float32), b["h_unit"].astype(np.float32), atol=1e-3)


def test_features_never_read_the_annotation():
    from kvroute.predict.evidence_3b import extract_conversation

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    d = copy.deepcopy(c)
    d.meta["evidence"] = [[], [], []]
    a = extract_conversation(model, tok, c, layers=(1,))
    b = extract_conversation(model, tok, d, layers=(1,))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
```

- [ ] **Step 2: Run them to see them fail**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -v -k "shapes or hook or sees or annotation"`
Expected: FAIL with `ImportError: cannot import name 'extract_conversation'`.

- [ ] **Step 3: Write the forward pass**

Append to `kvroute/predict/evidence_3b.py`:

```python
def _needs_attn_flag() -> bool:
    """transformers 4.x returns eager attention weights only when asked; 5.x always returns them,
    and asking would also make the model keep every layer's full matrix."""
    import transformers

    return int(transformers.__version__.split(".")[0]) < 5


def extract_conversation(model, tok, conv, layers: tuple[int, ...]) -> dict[str, np.ndarray]:
    """One forward pass over `conv`'s gold rendering; see the module docstring for what is kept.

    Full attention for every layer would not fit beside a 3B in 16 GB, so a forward hook on each
    attention module reduces its weights to question x unit masses as they are produced and hands
    `None` on in their place."""
    import torch

    ids, uspans, qspans = token_spans(tok, conv)
    dev = next(model.parameters()).device
    L, U, T = len(ids), len(uspans), len(qspans)
    M = torch.zeros(L, U, device=dev)
    for u, (a, b) in enumerate(uspans):
        M[a:b, u] = 1.0
    qrows = torch.tensor([i for a, b in qspans for i in range(a, b)], device=dev)
    Q = torch.zeros(T, len(qrows), device=dev)
    k = 0
    for t, (a, b) in enumerate(qspans):
        Q[t, k : k + b - a] = 1.0 / (b - a)
        k += b - a

    masses: list[torch.Tensor] = []

    def hook(_module, _args, out):
        w = out[1]
        if w is None:
            raise RuntimeError("no attention weights: load the model with attn_implementation='eager'")
        rows = w[0].index_select(1, qrows).float()  # [H, nq, L]
        masses.append(torch.einsum("tq,hqu->tuh", Q, rows @ M).cpu())
        return (out[0], None, *out[2:])

    handles = [layer.self_attn.register_forward_hook(hook) for layer in model.model.layers]
    try:
        with torch.no_grad():
            kw = {"output_attentions": True} if _needs_attn_flag() else {}
            out = model(torch.tensor([ids], device=dev), output_hidden_states=True, use_cache=False, **kw)
    finally:
        for h in handles:
            h.remove()

    Mn = M / M.sum(0, keepdim=True)
    hs = out.hidden_states
    h_unit = torch.stack([Mn.T @ hs[li][0].float() for li in layers], dim=1)
    h_q = torch.stack([Q @ hs[li][0].float().index_select(0, qrows) for li in layers], dim=1)
    return {
        "attn": torch.stack(masses, dim=2).numpy().astype(np.float16),
        "h_unit": h_unit.cpu().numpy().astype(np.float16),
        "h_q": h_q.cpu().numpy().astype(np.float16),
        "unit_tokens": M.sum(0).cpu().numpy().astype(np.int32),
        "units": np.asarray(units(conv), dtype=np.int64).reshape(-1, 2),
        "n_tokens": np.int64(L),
        "layers": np.asarray(layers, dtype=np.int64),
    }
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -v`
Expected: PASS. If `test_the_hooks_reduction_equals_the_full_attention` fails, `out` from the attention module may not hold the weights at index 1 in this transformers version. Load superpowers:systematic-debugging and inspect `type(out), len(out)` inside the hook before changing anything.

- [ ] **Step 5: Commit**

```bash
git add kvroute/predict/evidence_3b.py tests/test_evidence_3b.py
git commit -m "evidence_3b: one forward pass per conversation, attention reduced by a hook"
```

---

### Task 3: The `extract` CLI with resume, limits and provenance

**Files:**
- Modify: `kvroute/predict/evidence_3b.py` (append)
- Test: `tests/test_evidence_3b.py` (append)

**Interfaces:**
- Consumes: `extract_conversation`, `gold_messages`, `safe_name`; `kvroute.config.load_config(name) -> Config` (a dict, with `.name` and `.sha256`); `kvroute.bench.base.load_benchmark(name, split) -> Benchmark` (iterable, `len`); `kvroute.provenance.run_meta(config_name, config_sha256, seed, notes) -> RunMeta`.
- Produces: `select_convs(bench: str, split: str, limit: int | None, seed: int) -> list`; `extract_split(model, tok, cfg, split: str, benchmarks: list[str], limit: int | None) -> dict[str, dict]` (per benchmark: `done`, `skipped`, `seconds`, `sec_per_conv`, `n_split`); `feature_dir(cfg, split, bench) -> Path`; `main(argv) -> int`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_evidence_3b.py`:

```python
def test_selection_is_seeded_and_limited(monkeypatch):
    from kvroute.predict import evidence_3b

    convs = [_conv(i) for i in range(10)]
    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: convs)
    a = evidence_3b.select_convs("coqa", "train", 4, seed=0)
    assert [c.conv_id for c in a] == [c.conv_id for c in evidence_3b.select_convs("coqa", "train", 4, seed=0)]
    assert len(a) == 4 and len(evidence_3b.select_convs("coqa", "dev", None, seed=0)) == 10


def test_extract_writes_one_file_per_conversation_and_resumes(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    convs = [_conv(i) for i in range(3)]
    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: convs)
    cfg = {"out": str(tmp_path), "layers": [1], "max_tokens": 4096, "seed": 0, "train_limit": 2}
    model, tok = _eager_tiny(), StubTokenizer()
    s1 = evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    files = sorted((tmp_path / "dev" / "coqa").glob("*.npz"))
    assert s1["coqa"]["done"] == 3 and len(files) == 3
    z = np.load(files[0])
    assert str(z["conv_id"]) in {c.conv_id for c in convs}
    mtimes = [f.stat().st_mtime_ns for f in files]
    s2 = evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    assert s2["coqa"]["done"] == 0 and [f.stat().st_mtime_ns for f in files] == mtimes


def test_conversations_over_the_token_limit_are_skipped_and_counted(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: [_conv(0)])
    cfg = {"out": str(tmp_path), "layers": [1], "max_tokens": 10, "seed": 0, "train_limit": 2}
    s = evidence_3b.extract_split(_eager_tiny(), StubTokenizer(), cfg, "dev", ["coqa"], limit=None)
    assert s["coqa"]["done"] == 0 and s["coqa"]["skipped"] == 1
    skips = json.loads((tmp_path / "dev" / "coqa" / "_skipped.json").read_text())
    assert skips[0][0] == "c/0"
```

Add `import json` to the test file's imports.

- [ ] **Step 2: Run them to see them fail**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -v -k "seeded or resumes or skipped"`
Expected: FAIL with `AttributeError: module 'kvroute.predict.evidence_3b' has no attribute '_load'`.

- [ ] **Step 3: Write the CLI**

Append to `kvroute/predict/evidence_3b.py`:

```python
def _load(bench: str, split: str) -> list:
    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark

    return list(load_benchmark(bench, split=split))


def select_convs(bench: str, split: str, limit: int | None, seed: int) -> list:
    """The split's conversations; with `limit`, a seeded sample of that many, in conv_id order."""
    convs = _load(bench, split)
    if limit is not None and limit < len(convs):
        convs = random.Random(f"{seed}|{bench}|{split}").sample(convs, limit)
    return sorted(convs, key=lambda c: c.conv_id)


def feature_dir(cfg, split: str, bench: str) -> Path:
    return Path(cfg["out"]) / split / bench


def load_model(name: str, dtype: str = "bfloat16"):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        name, attn_implementation="eager", **{key: getattr(torch, dtype)}
    )
    return model.to(dev).eval(), AutoTokenizer.from_pretrained(name)


def extract_split(model, tok, cfg, split: str, benchmarks: list[str], limit: int | None) -> dict:
    """Extract every selected conversation not already on disk. Train is sampled to `train_limit`
    unless `limit` is given; dev is used in full unless `limit` is given."""
    from kvroute.translate.pair import chat_token_ids

    if limit is None and split == "train":
        limit = cfg["train_limit"]
    layers = tuple(int(x) for x in cfg["layers"])
    stats = {}
    for bench in benchmarks:
        d = feature_dir(cfg, split, bench)
        d.mkdir(parents=True, exist_ok=True)
        skip_path = d / "_skipped.json"
        skips = json.loads(skip_path.read_text()) if skip_path.exists() else []
        skipped_ids = {s[0] for s in skips}
        convs = select_convs(bench, split, limit, int(cfg["seed"]))
        done, t0 = 0, time.perf_counter()
        for conv in convs:
            p = d / f"{safe_name(conv.conv_id)}.npz"
            if p.exists() or conv.conv_id in skipped_ids:
                continue
            n = len(chat_token_ids(tok, gold_messages(conv)))
            reason = "no units" if not units(conv) else f"{n} tokens" if n > cfg["max_tokens"] else None
            if reason:
                skips.append([conv.conv_id, reason])
                skipped_ids.add(conv.conv_id)
                skip_path.write_text(json.dumps(skips, indent=0))
                continue
            arrays = extract_conversation(model, tok, conv, layers)
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez(tmp, conv_id=np.str_(conv.conv_id), **arrays)
            tmp.rename(p)
            done += 1
            if done % 25 == 0:
                rate = (time.perf_counter() - t0) / done
                log.info("[evidence_3b] %s/%s: %d done, %.2f s/conv", split, bench, done, rate)
        secs = time.perf_counter() - t0
        stats[bench] = {
            "done": done,
            "skipped": len(skips),
            "seconds": round(secs, 1),
            "sec_per_conv": round(secs / done, 3) if done else None,
            "n_split": len(_load(bench, split)),
        }
        log.info("[evidence_3b] %s/%s: %s", split, bench, stats[bench])
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="one forward pass per conversation; resumes")
    e.add_argument("--config", default="evidence_3b_probe")
    e.add_argument("--split", required=True, choices=["train", "dev", "test"])
    e.add_argument("--limit", type=int, default=None, help="conversations per benchmark (seeded sample)")
    e.add_argument("--benchmarks", default=None, help="comma-separated; default: the config's")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from kvroute.config import load_config
    from kvroute.provenance import run_meta

    cfg = load_config(args.config)  # `out` is repo-relative: run from the worktree root
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    model, tok = load_model(cfg["model"], cfg.get("dtype", "bfloat16"))
    stats = extract_split(model, tok, cfg, args.split, benches, args.limit)
    for bench, s in stats.items():
        if s["sec_per_conv"]:
            todo = s["n_split"] if args.split != "train" else min(s["n_split"], cfg["train_limit"])
            log.info("[evidence_3b] %s: full %s projected at %.1f h", bench, args.split, todo * s["sec_per_conv"] / 3600)
    meta = run_meta(cfg.name, cfg.sha256, int(cfg["seed"]), notes=f"evidence_3b extract {args.split}").model_dump()
    with open(Path(cfg["out"]) / "_runs.jsonl", "a") as f:
        f.write(json.dumps({"meta": meta, "split": args.split, "limit": args.limit, "stats": stats}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add kvroute/predict/evidence_3b.py tests/test_evidence_3b.py
git commit -m "evidence_3b: extract CLI, seeded train sample, resume and skip log"
```

---

### Task 4: Rankers, scoring and the report

**Files:**
- Create: `kvroute/predict/evidence_3b_eval.py`
- Test: `tests/test_evidence_3b_eval.py`

**Interfaces:**
- Consumes: from `kvroute.predict.evidence`: `BM25`, `_chars`, `_gold`, `rank as bm25_rank`, `score`, `take`, `units`, `words`; from `kvroute.predict.evidence_model`: `FEATURES`, `turn_features`; `kvroute.labels.rebuild.conv_bootstrap_ci(pairs) -> (lo, hi)`; the `.npz` keys from Task 2.
- Produces: `Turn` (dataclass); `load_turns(convs: dict, feat_dir: Path) -> list[Turn]`; `fit_lr(X, y, groups, Cs=(0.01, 0.1, 1.0)) -> (model, oof: np.ndarray, C: float)`; `score_benchmark(bench, train: list[Turn], dev: list[Turn], seed: int, pca_dim: int) -> tuple[list[dict], dict]`; `summarise(rows) -> list[dict]`; `render(summary, info) -> str`; `main(argv) -> int`.

- [ ] **Step 1: Write the failing tests**

`tests/test_evidence_3b_eval.py`:

```python
"""predict.evidence_3b_eval: rankers over the 3B's reading, on synthetic features (no torch)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytest.importorskip("sklearn")

H, NL, D = 4, 3, 16  # heads, attention layers, hidden size of the fake model


def _conv(i: int) -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {(k * 3 + i) % 11} happened in year {1900 + 7 * k + i}." for k in range(8)]
    system = shared + "\n\nPassage:\n" + " ".join(sents)
    conv = Conversation(
        conv_id=f"c{i}", benchmark="coqa", task_type="chat", system=system,
        user_turns=["start?", "what next?", "and then?"], reference=["a", "b", "c"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    rng = np.random.default_rng(i)
    ev = [int(rng.integers(len(us))) for _ in range(3)]
    conv.meta["evidence"] = [[list(us[k])] for k in ev]
    conv.meta["_ev"] = ev
    return conv


def _write(conv: Conversation, path, signal: bool = True) -> None:
    """Fake features: head 2 of layer 1 attends to the evidence unit; the question's hidden state
    points the way of the evidence unit's."""
    rng = np.random.default_rng(int(conv.conv_id[1:]))
    U, T = len(units(conv)), conv.n_turns
    attn = rng.uniform(0.0, 0.02, size=(T, U, NL, H))
    hu = rng.normal(size=(U, 2, D))
    hq = rng.normal(size=(T, 2, D))
    for t, u in enumerate(conv.meta["_ev"]):
        if signal:
            attn[t, u, 1, 2] = 0.5
            hq[t] = hu[u] + 0.1 * rng.normal(size=(2, D))
    np.savez(
        path, conv_id=np.str_(conv.conv_id), attn=attn.astype(np.float16), h_unit=hu.astype(np.float16),
        h_q=hq.astype(np.float16), unit_tokens=np.full(U, 10, np.int32),
        units=np.asarray(units(conv), np.int64), n_tokens=np.int64(500), layers=np.asarray([14, 21]),
    )


def _turns(tmp_path, ids, split):
    from kvroute.predict.evidence_3b_eval import load_turns

    d = tmp_path / split
    d.mkdir()
    convs = {f"c{i}": _conv(i) for i in ids}
    for c in convs.values():
        _write(c, d / f"{c.conv_id}.npz")
    return load_turns(convs, d)


def test_turns_hold_labels_from_the_annotation_and_skip_turn_zero(tmp_path):
    tr = _turns(tmp_path, range(3), "train")
    assert {t.t for t in tr} == {1, 2}
    for x in tr:
        assert x.y.sum() >= 1 and x.y[x.conv.meta["_ev"][x.t]] == 1


def test_units_that_drifted_from_the_extraction_are_refused(tmp_path):
    from kvroute.predict.evidence_3b_eval import load_turns

    c = _conv(0)
    _write(c, tmp_path / "c0.npz")
    c.system = c.system.replace("Fact 3", "Fact three. And more")
    with pytest.raises(ValueError, match="re-extract"):
        load_turns({"c0": c}, tmp_path)


def test_attention_and_hidden_state_rankers_find_the_planted_evidence(tmp_path):
    from kvroute.predict.evidence_3b_eval import score_benchmark, summarise

    tr, dv = _turns(tmp_path, range(40), "train"), _turns(tmp_path, range(100, 115), "dev")
    rows, info = score_benchmark("coqa", tr, dv, seed=0, pca_dim=8)
    s = {x["ranker"]: x for x in summarise(rows)}
    assert s["b"]["top1"] > 0.9 and s["c"]["top1"] > 0.6
    assert s["a_mass"]["top1"] > s["bm25"]["top1"]
    assert info["b_top_heads"][0][:2] == (1, 2), "the planted head is the strongest"


def test_stacked_scores_on_train_are_out_of_fold():
    from sklearn.metrics import roc_auc_score

    from kvroute.predict.evidence_3b_eval import fit_lr

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 10)
    y = np.repeat(rng.integers(0, 2, 50), 10)
    X = np.eye(50)[groups] + 0.01 * rng.normal(size=(500, 50))  # memorises a group, generalises nothing
    model, oof, _ = fit_lr(X, y, groups)
    assert roc_auc_score(y, model.predict_proba(X)[:, 1]) > 0.95
    assert roc_auc_score(y, oof) < 0.75, "an out-of-fold score cannot have seen its own group"


def test_imports_without_torch():
    code = "import sys; sys.modules['torch'] = None; import kvroute.predict.evidence_3b_eval"
    subprocess.run([sys.executable, "-c", code], check=True)
```

- [ ] **Step 2: Run them to see them fail**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'kvroute.predict.evidence_3b_eval'`.

- [ ] **Step 3: Write the module**

`kvroute/predict/evidence_3b_eval.py`:

```python
"""Rank a turn's evidence from the 3B's reading of the question, and gate it against the trees.

    python -m kvroute.predict.evidence_3b_eval --config evidence_3b_probe --out archive/preliminary/results/evidence_3b_dev

Written 2026-12-01 (TODO #4, #5; design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md).
Reads the .npz files `evidence_3b extract` wrote: train to fit, dev to score. numpy and
scikit-learn only, so it runs on a laptop with no torch. Rankers, one model per benchmark:
  a_mass     the question's attention mass on the unit, averaged over every layer and head
  a_density  a_mass per unit token
  b          logistic regression over log attention mass, one input per (layer, head)
  c          logistic regression over PCA(h_q) * PCA(h_unit) and cos(h_q, h_unit), per layer
  trees      Audrey's gradient-boosted trees on her FEATURES, refit on the same train sample
  trees_3b   the same trees with a_density, b and c added; on train, b and c are out-of-fold
  bm25       `predict.evidence.rank`, the query the GPU study used
Scored as `predict.evidence_model` scores: coverage of the annotated evidence at 1x and 4x its
size, and top-1, with each ranker's gain over `trees` paired by turn, intervals resampling
conversations. The gate: trees_3b over trees at coverage x1, interval above zero, on CoQA or
ConvFinQA. QuAC's evidence is its answer span, so QuAC is an upper bound and never decides.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import BM25, _chars, _gold, score, take, units, words
from kvroute.predict.evidence import rank as bm25_rank
from kvroute.predict.evidence_model import turn_features

log = logging.getLogger("kvroute.predict.evidence_3b_eval")

EPS = 1e-6
MULTS = (1.0, 4.0)
RANKERS = ("a_mass", "a_density", "b", "c", "trees", "trees_3b", "bm25")
GATE_BENCHMARKS = ("coqa", "convfinqa")


@dataclass
class Turn:
    conv: object
    t: int
    y: np.ndarray  # [U] unit overlaps the evidence
    evidence: list
    attn: np.ndarray  # [U, n_layers * n_heads]
    n_heads: int
    unit_tokens: np.ndarray  # [U]
    h_unit: np.ndarray  # [U, k, d], shared by a conversation's turns
    h_q: np.ndarray  # [k, d]
    tree_x: np.ndarray  # [U, len(FEATURES)]

    @property
    def conv_id(self) -> str:
        return self.conv.conv_id


def load_turns(convs: dict, feat_dir: Path) -> list[Turn]:
    """Every turn t >= 1 with annotated evidence, for each conversation in `convs` that has a file."""
    out = []
    for p in sorted(Path(feat_dir).glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        z = np.load(p)
        conv = convs.get(str(z["conv_id"]))
        if conv is None:
            continue
        us = units(conv)
        if [tuple(u) for u in z["units"].tolist()] != us:
            raise ValueError(f"{p}: units differ from predict.evidence.units; re-extract this conversation")
        uw = [words(conv.system[a:b]) for a, b in us]
        bm = BM25(uw)
        h_unit = z["h_unit"].astype(np.float32)
        ev_all = conv.meta.get("evidence") or []
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev:
                continue
            evc = _chars(ev)
            a = z["attn"][t].astype(np.float32)  # [U, layers, heads]
            out.append(
                Turn(
                    conv=conv,
                    t=t,
                    y=np.array([int(bool(_chars([u]) & evc)) for u in us]),
                    evidence=ev,
                    attn=a.reshape(len(us), -1),
                    n_heads=a.shape[-1],
                    unit_tokens=z["unit_tokens"].astype(np.float32),
                    h_unit=h_unit,
                    h_q=z["h_q"][t].astype(np.float32),
                    tree_x=np.asarray(turn_features(conv, t, _gold(conv, t - 1), us, bm, uw), dtype=np.float32),
                )
            )
    return out


def a_mass(x: Turn) -> np.ndarray:
    return x.attn.mean(axis=1)


def a_density(x: Turn) -> np.ndarray:
    return a_mass(x) / np.maximum(x.unit_tokens, 1.0)


def b_features(x: Turn) -> np.ndarray:
    return np.log(x.attn + EPS)


def fit_pcas(turns: list[Turn], dim: int, seed: int) -> list:
    """One PCA per hidden-state layer, fitted on train units (one copy per conversation) and questions."""
    from sklearn.decomposition import PCA

    by_conv = {x.conv_id: x.h_unit for x in turns}
    pcas = []
    for k in range(turns[0].h_q.shape[0]):
        V = np.vstack([h[:, k] for h in by_conv.values()] + [x.h_q[k][None] for x in turns])
        pcas.append(PCA(n_components=min(dim, *V.shape), random_state=seed).fit(V))
    return pcas


def c_features(x: Turn, pcas: list) -> np.ndarray:
    cols = []
    for k, pca in enumerate(pcas):
        hu, hq = x.h_unit[:, k], x.h_q[k]
        cols.append(pca.transform(hu) * pca.transform(hq[None]))
        cos = hu @ hq / (np.linalg.norm(hu, axis=1) * np.linalg.norm(hq) + EPS)
        cols.append(cos[:, None])
    return np.hstack(cols)


def fit_lr(X, y, groups, Cs=(0.01, 0.1, 1.0)):
    """Grouped 5-fold CV picks C by ROC AUC. Returns the model refit on every row, its out-of-fold
    scores (each row scored by a model that never saw its conversation), and the chosen C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    best = None
    for C in Cs:
        oof = np.zeros(len(y))
        for tr, te in folds:
            oof[te] = make(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    _, C, oof = best
    return make(C).fit(X, y), oof, C


def _trees(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )


def _score_turn(bench: str, x: Turn, scores: dict) -> dict:
    us = units(x.conv)
    evc = _chars(x.evidence)
    row = {"benchmark": bench, "conv_id": x.conv_id, "turn_idx": x.t}
    orders = {k: [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))] for k, s in scores.items()}
    orders["bm25"] = bm25_rank(x.conv, x.t, 1, _gold(x.conv, x.t - 1))
    for k, order in orders.items():
        row[f"{k}_top1"] = bool(_chars([order[0]]) & evc)
        for m in MULTS:
            row[f"{k}_coverage_x{m:g}"] = score(take(order, int(len(evc) * m)), x.evidence)["coverage"]
    return row


def score_benchmark(bench: str, train: list[Turn], dev: list[Turn], seed: int, pca_dim: int):
    """Fit every ranker on `train`, score `dev`. Returns per-turn rows and fit info."""
    y = np.concatenate([x.y for x in train])
    g = np.concatenate([[x.conv_id] * len(x.y) for x in train])

    b_model, b_oof, b_C = fit_lr(np.vstack([b_features(x) for x in train]), y, g)
    pcas = fit_pcas(train, pca_dim, seed)
    c_model, c_oof, c_C = fit_lr(np.vstack([c_features(x, pcas) for x in train]), y, g)

    Xt = np.vstack([x.tree_x for x in train])
    a_tr = np.concatenate([a_density(x) for x in train])
    trees = _trees(seed).fit(Xt, y)
    trees_3b = _trees(seed).fit(np.column_stack([Xt, a_tr, b_oof, c_oof]), y)

    rows = []
    for x in dev:
        s = {"a_mass": a_mass(x), "a_density": a_density(x)}
        s["b"] = b_model.predict_proba(b_features(x))[:, 1]
        s["c"] = c_model.predict_proba(c_features(x, pcas))[:, 1]
        s["trees"] = trees.predict_proba(x.tree_x)[:, 1]
        s["trees_3b"] = trees_3b.predict_proba(np.column_stack([x.tree_x, s["a_density"], s["b"], s["c"]]))[:, 1]
        rows.append(_score_turn(bench, x, s))

    coef = b_model[-1].coef_[0]
    H = train[0].n_heads
    top = [(int(j // H), int(j % H), round(float(coef[j]), 3)) for j in np.argsort(-coef)[:10]]
    info = {
        "b_C": b_C,
        "c_C": c_C,
        "b_top_heads": top,
        "n_train_turns": len(train),
        "n_train_conv": len({x.conv_id for x in train}),
    }
    return rows, info


def summarise(rows: list[dict]) -> list[dict]:
    from kvroute.labels.rebuild import conv_bootstrap_ci

    keys = ["top1"] + [f"coverage_x{m:g}" for m in MULTS]
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        for k in RANKERS:
            s = {"benchmark": bench, "ranker": k, "n_turns": len(R), "n_conv": len({r["conv_id"] for r in R})}
            for m in keys:
                s[m] = sum(float(r[f"{k}_{m}"]) for r in R) / len(R)
                pairs = [(r["conv_id"], float(r[f"{k}_{m}"]) - float(r[f"trees_{m}"])) for r in R]
                s[f"gain_{m}"] = sum(d for _, d in pairs) / len(pairs)
                s[f"gain_{m}_lo"], s[f"gain_{m}_hi"] = conv_bootstrap_ci(pairs)
            out.append(s)
    return out


def gate(summary: list[dict]) -> dict:
    res = {}
    for s in summary:
        if s["ranker"] == "trees_3b" and s["benchmark"] in GATE_BENCHMARKS:
            lo = s["gain_coverage_x1_lo"]
            res[s["benchmark"]] = lo is not None and lo > 0
    return {"per_benchmark": res, "go": any(res.values())}


def render(summary: list[dict], info: dict) -> str:
    lines = ["evidence ranking from the 3B's reading; gain = ranker - trees [95% CI, by conversation]"]
    for bench in sorted({s["benchmark"] for s in summary}):
        S = [s for s in summary if s["benchmark"] == bench]
        lines.append(f"\n{bench}: {S[0]['n_turns']} dev turns, {S[0]['n_conv']} conversations"
                     + ("  (upper bound: evidence is the answer span)" if bench == "quac" else ""))
        lines.append(f"  {'ranker':10} {'top1':>6} {'cov_x1':>7} {'cov_x4':>7}   gain cov_x1")
        for s in S:
            lo, hi = s["gain_coverage_x1_lo"], s["gain_coverage_x1_hi"]
            ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else ""
            lines.append(
                f"  {s['ranker']:10} {s['top1']:6.3f} {s['coverage_x1']:7.3f} {s['coverage_x4']:7.3f}   "
                f"{s['gain_coverage_x1']:+.3f} {ci}"
            )
        i = info.get(bench, {})
        if i:
            heads = ", ".join(f"L{l}H{h}" for l, h, _ in i["b_top_heads"])
            lines.append(f"  b: C={i['b_C']}, top heads {heads}; c: C={i['c_C']}; "
                         f"train {i['n_train_turns']} turns / {i['n_train_conv']} conversations")
    g = gate(summary)
    lines.append(f"\ngate (trees_3b > trees at cov_x1 on {'/'.join(GATE_BENCHMARKS)}): "
                 f"{'GO' if g['go'] else 'NO-GO'} {g['per_benchmark']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="evidence_3b_probe")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    ap.add_argument("--benchmarks", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config

    cfg = load_config(args.config)
    root = cfg.out_path()
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    rows, info = [], {}
    for bench in benches:
        split_turns = {}
        for split in ("train", "dev"):
            convs = {c.conv_id: c for c in load_benchmark(bench, split=split)}
            split_turns[split] = load_turns(convs, root / split / bench)
        if not split_turns["train"] or not split_turns["dev"]:
            log.warning("[evidence_3b_eval] %s: no train or no dev features; skipped", bench)
            continue
        r, info[bench] = score_benchmark(
            bench, split_turns["train"], split_turns["dev"], int(cfg["seed"]), int(cfg["pca_dim"])
        )
        rows += r
    summary = summarise(rows)
    text = render(summary, info)
    print(text)
    if args.out:
        from kvroute.provenance import run_meta

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(cfg.name, cfg.sha256, int(cfg["seed"]), notes="evidence_3b_eval dev").model_dump()
        out.with_suffix(".json").write_text(
            json.dumps({"meta": meta, "info": info, "gate": gate(summary), "summary": summary}, indent=1)
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b_eval.py -v`
Expected: PASS.

- [ ] **Step 5: Run the whole suite and lint**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov -q && ~/venvs/kvroute/bin/ruff check kvroute/predict/evidence_3b*.py tests/test_evidence_3b*.py && ~/venvs/kvroute/bin/ruff format --check kvroute/predict/evidence_3b*.py tests/test_evidence_3b*.py`
Expected: all pass. Fix lint with `ruff format` and re-run. GPU tests are skipped.

- [ ] **Step 6: Commit**

```bash
git add kvroute/predict/evidence_3b_eval.py tests/test_evidence_3b_eval.py
git commit -m "evidence_3b_eval: rankers A/B/C and trees+3B, coverage gate against the trees"
```

---

### Task 5: Stage, time, run in the background, report

This task runs the real model. Its steps are operational and have no new code.

**Files:**
- Modify: `RESULTS.md` (a new dated section, only after the eval has run)

- [ ] **Step 1: Check disk, stage ConvFinQA, download the 3B**

```bash
df -h ~ | tail -1        # need >= 15 GB free; ask the user to delete old transfer archives if not
cd /Users/katherine/CS2420project-3bprobe
CFQ_DIR=kvroute/data/bench/convfinqa/raw
mkdir -p $CFQ_DIR
curl -fsSL -o $CFQ_DIR/data.zip https://github.com/czyssrs/ConvFinQA/raw/cf3eed2d5984960bf06bb8145bcea5e80b0222a6/data.zip
shasum -a 256 $CFQ_DIR/data.zip   # must be d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a
python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2], ["data/train.json", "data/dev.json"])' $CFQ_DIR/data.zip $CFQ_DIR
cp -R /Users/katherine/CS2420project/kvroute/data/bench/coqa /Users/katherine/CS2420project/kvroute/data/bench/quac kvroute/data/bench/
~/venvs/kvroute/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('meta-llama/Llama-3.2-3B-Instruct', allow_patterns=['*.json','*.safetensors']))"
```

Expected: the sha256 matches, and the snapshot path prints. Stop if the hash differs.

- [ ] **Step 2: Real-tokenizer alignment test**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov tests/test_evidence_3b.py -k real_llama -v`
Expected: PASS, not skipped.

- [ ] **Step 3: Timing pilot, 20 dev conversations per benchmark**

Run: `~/venvs/kvroute/bin/python -m kvroute.predict.evidence_3b extract --split dev --limit 20 2>&1 | tee logs/evidence_3b_pilot.log`
Expected: one `projected at X h` line per benchmark. Sum dev's projections, plus train at 400 per benchmark (`sec_per_conv × 400` each). If the total exceeds about 4 h, report the numbers to the user and propose `--limit` values for dev before going on. The pilot's files are reused.

- [ ] **Step 4: Full extraction in the background**

```bash
mkdir -p logs
nohup sh -c '~/venvs/kvroute/bin/python -m kvroute.predict.evidence_3b extract --split train && \
             ~/venvs/kvroute/bin/python -m kvroute.predict.evidence_3b extract --split dev' \
  > logs/evidence_3b_extract.log 2>&1 &
echo $! > logs/evidence_3b_extract.pid
```

Progress is in `logs/evidence_3b_extract.log`. If it is interrupted, run the same command again: it resumes. Keep the Mac awake (`caffeinate -i -w $(cat logs/evidence_3b_extract.pid) &`).

- [ ] **Step 5: Evaluate**

Run: `~/venvs/kvroute/bin/python -m kvroute.predict.evidence_3b_eval --out archive/preliminary/results/evidence_3b_dev`
Expected: a table per benchmark and a `gate: GO|NO-GO` line. Check `archive/preliminary/results/evidence_3b_dev.json`'s `meta.git_dirty` is `false`; commit any code first if it is not.

- [ ] **Step 6: Write the RESULTS.md section and commit**

Add a section titled `## Ranking the evidence by reading the 3B, offline (YYYY-MM-DD)`, in the style of Audrey's sections. Include:
- setup: model, layers, splits and sizes, train sample, skipped counts from `_skipped.json`, machine (M2 Pro, MPS), commit;
- the coverage and top-1 table per benchmark, with gains over the trees and CIs;
- the gate's verdict;
- B's top heads;
- caveats: gold history; QuAC is an upper bound; the trees here are refit on the train sample (quote her full-train numbers beside them); the selector's serving cost is not measured yet.

Add a row to the commands table at the end of RESULTS.md with the three commands from Steps 3–5.

```bash
git add RESULTS.md archive/preliminary/results/evidence_3b_dev.json archive/preliminary/results/evidence_3b_dev.txt
git commit -m "RESULTS: evidence ranking from the 3B's reading, offline gate against the trees"
```
