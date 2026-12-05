# The 3B-attention selector on the GPU, Phase 1: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `recompute_attn` to the rebuild harness: at each turn the 3B reads the question on its own cache, its attention ranks the document's units (trees + learned heads), and the 8B rebuilds the top units; run it at 5% then 20% against recency and the trees.

**Architecture:** `predict/evidence_3b.py` gains `message_spans` (alignment for any message list). A new `predict/attn_rows.py` recomputes the question's attention rows from a cache (sdpa model, no attention weights needed). A new `predict/attn_ranker.py` fits/loads "trees + learned heads" from the offline features. `labels/run.py` gets an `attn` selector branch, an optional pinned chat-template date, and optional selection timing added to TTFT. Configs and `runpod_rebuild.sh` add studies `attn05`, `attn20`.

**Tech Stack:** Python 3.12, torch 2.14, transformers 5.22.2, scikit-learn 1.9.1, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-attn-selector-gpu-design.md` (Phase 1 section governs).

## Global Constraints

- Worktree `/Users/katherine/CS2420project-3bprobe`, branch `evidence-3b-probe`. Commit per task; never push.
- Tests: `~/venvs/kvroute/bin/python -m pytest -p no:cov -p no:warnings -q <files>` from the worktree; ruff check + format clean on changed files (`~/venvs/kvroute/bin/ruff`).
- Existing studies must behave exactly as before: every new LabelRunner kwarg defaults to the old behaviour; new config keys are read only if present.
- Do not modify `kvroute/predict/evidence.py`, `kvroute/predict/evidence_model.py`, `kvroute/translate/rare.py`.
- Attention masses must have the offline definition: question's content tokens (template tokens excluded) → document units (sentences/table rows of `predict.evidence.units`, end-of-turn excluded); per unit, summed over the unit's tokens, averaged over the question's tokens; every decoder layer × query head; float32 softmax; shape `[U, n_layers, n_heads]`.
- Pinned date for the new studies: `date_string: "26 Jul 2024"`.
- Selection time is added to `ttft_ms` and recorded as `features.selector_ms` only when `timing.include_selector: true`.
- Condition names: `recompute_attn` (one lowercase word; no `_` inside the selector name).

---

### Task 1: Alignment for any message list, and question→unit attention recomputed from a cache

**Files:**
- Modify: `kvroute/predict/evidence_3b.py` (add `message_spans`; make `token_spans` delegate to it)
- Create: `kvroute/predict/attn_rows.py`
- Test: `tests/test_attn_rows.py`

**Interfaces:**
- Produces: `evidence_3b.message_spans(tok, conv, msgs, date_string=None) -> (ids, uspans, qspans)` where `ids = chat_token_ids(tok, msgs)` (no generation prompt), `uspans` as in `token_spans`, `qspans` one `[a, b)` per **user** message in `msgs`, in order.
- Produces: `attn_rows.question_unit_masses(model, cache, new_ids: list[int], past_len: int, qspan: tuple[int,int], uspans: list[tuple[int,int]]) -> np.ndarray` float32 `[U, n_layers, n_heads]`. Runs `new_ids` at positions `past_len…` on top of `cache` (which it **modifies**: pass a copy), and returns question→unit masses for the query positions `qspan` (absolute positions, inside the new tokens).

- [ ] **Step 1: Write the failing tests** — `tests/test_attn_rows.py`:

```python
"""attn_rows: the question's attention rows recomputed from a cache equal eager attention."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from conftest import StubTokenizer, needs_torch

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytestmark = needs_torch


def _conv() -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {k % 3} happened in {2000 + k}." for k in range(6)]
    conv = Conversation(
        conv_id="c0", benchmark="coqa", task_type="chat",
        system=shared + "\n\nPassage:\n" + " ".join(sents),
        user_turns=["what happened first?", "and in 2003?", "then?"],
        reference=["fact 0", "fact 3", "fact 4"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    conv.meta["evidence"] = [[list(us[0])], [list(us[3])], [list(us[4])]]
    return conv


def _tiny(impl: str):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=2048, rope_theta=10000.0, attn_implementation=impl,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)


def test_message_spans_on_the_gold_messages_equal_token_spans():
    from kvroute.predict.evidence_3b import gold_messages, message_spans, token_spans

    tok, c = StubTokenizer(), _conv()
    assert message_spans(tok, c, gold_messages(c)) == token_spans(tok, c)


def test_message_spans_find_the_last_question_of_a_partial_conversation():
    from kvroute.predict.evidence_3b import message_spans

    tok, c = StubTokenizer(), _conv()
    msgs = c.prompt_messages(1, [c.user_turns[0], {"role": "assistant", "content": "fact 0"}])
    ids, uspans, qspans = message_spans(tok, c, msgs)
    a, b = qspans[-1]
    assert len(qspans) == 2 and ids[a:b] == tok.encode("and in 2003?")[1:]


@pytest.mark.parametrize("t", [1, 2])
def test_recomputed_rows_on_an_sdpa_model_equal_the_offline_eager_extraction(t):
    import torch

    from kvroute.predict.attn_rows import question_unit_masses
    from kvroute.predict.evidence_3b import extract_conversation, message_spans
    from kvroute.translate.pair import chat_token_ids

    tok, c = StubTokenizer(), _conv()
    eager, sdpa = _tiny("eager"), _tiny("sdpa")
    sdpa.load_state_dict(eager.state_dict())
    offline = extract_conversation(eager, tok, c, layers=(1,))["attn"][t].astype(np.float32)

    history = []
    for k in range(t):
        history += [c.user_turns[k], {"role": "assistant", "content": c.reference[k]["content"]}]
    head = [{"role": "system", "content": c.system}]
    hist_ids = chat_token_ids(tok, head + history)
    ids, uspans, qspans = message_spans(tok, c, c.prompt_messages(t, history))
    with torch.no_grad():
        cache = sdpa(torch.tensor([hist_ids]), use_cache=True).past_key_values
    got = question_unit_masses(sdpa, copy.deepcopy(cache), ids[len(hist_ids):], len(hist_ids), qspans[-1], uspans)
    assert got.shape == offline.shape
    np.testing.assert_allclose(got, offline, atol=2e-3, rtol=1e-2)
```

- [ ] **Step 2: Run them, expect failure**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_attn_rows.py`
Expected: FAIL — `ImportError: cannot import name 'message_spans'`.

- [ ] **Step 3: Implement `message_spans`** — in `kvroute/predict/evidence_3b.py`, replace the body of `token_spans` with a call to a new `message_spans`:

```python
def message_spans(
    tok, conv, msgs: list[dict], date_string: str | None = None
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans) for any rendering of `conv`: `msgs` is the system message
    followed by user/assistant messages (`gold_messages`, or `conv.prompt_messages(t, history)` in
    the labelling harness). `ids` is `msgs` rendered without a generation prompt; question spans are
    one [a, b) per user message, in order. Boundaries are found as `token_spans` documents."""
    from kvroute.translate.pair import chat_token_ids

    kw = {} if date_string is None else {"date_string": date_string}
    ids = chat_token_ids(tok, msgs, **kw)

    def render_system(text: str) -> list[int]:
        return chat_token_ids(tok, [{"role": "system", "content": text}], **kw)

    def at(c: int) -> int:
        return _lcp(render_system(conv.system[:c]), ids)

    content_end = _lcp(render_system(conv.system), render_system(conv.system + SENTINEL))
    uspans = []
    for c0, c1 in units(conv):
        a = min(at(c0), content_end - 1)
        uspans.append((a, max(min(at(c1), content_end), a + 1)))
    qspans = []
    for i, m in enumerate(msgs):
        if m.get("role") != "user":
            continue
        prefix, q = msgs[:i], m["content"]
        a = _lcp(chat_token_ids(tok, [*prefix, {"role": "user", "content": ""}], **kw), ids)
        b = _lcp(
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q}], **kw),
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q + SENTINEL}], **kw),
        )
        qspans.append((a, max(b, a + 1)))
    return ids, uspans, qspans


def token_spans(
    tok, conv, date_string: str | None = None
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans) of the gold rendering (`gold_messages`); see `message_spans`."""
    return message_spans(tok, conv, gold_messages(conv), date_string)
```

Keep the existing docstring content of `token_spans` (boundary method, content-end cap) on `message_spans`.

- [ ] **Step 4: Implement `kvroute/predict/attn_rows.py`**

```python
"""The question's attention to each document unit, recomputed from a cache (labelling harness).

Offline, `evidence_3b.extract_conversation` reads eager attention weights over a whole conversation.
In the labelling harness the models run with sdpa, which returns no weights, and the 3B already holds
an exact cache of the history. So the 3B runs only this turn's new tokens on (a copy of) that cache,
a pre-hook captures each layer's input to rebuild the question tokens' queries exactly as
`LlamaAttention.forward` does (q_proj, RoPE), and their attention over the layer's keys (the cache
after the layer ran) is recomputed as eager attention does: scaling, grouped-query keys repeated,
causal mask, float32 softmax. Reduced to the offline definition: mass per document unit, summed over
the unit's tokens, averaged over the question's tokens, for every layer and query head.
"""

from __future__ import annotations

import numpy as np


def question_unit_masses(model, cache, new_ids, past_len, qspan, uspans) -> np.ndarray:
    """[U, n_layers, n_heads] float32. `cache` covers positions < `past_len` and is extended in
    place (pass a copy); `qspan` / `uspans` are absolute positions; `qspan` lies in the new tokens."""
    import torch
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    import kvroute.translate.pair  # noqa: F401  (puts third_party_kvtransfer on sys.path)
    from kvtransfer.hf import cache_layer, forward_with_cache

    qa, qb = qspan
    if not past_len <= qa < qb <= past_len + len(new_ids):
        raise ValueError(
            f"question span {qspan} is not inside the new tokens [{past_len}, {past_len + len(new_ids)})"
        )
    dev = next(model.parameters()).device
    L = past_len + len(new_ids)
    M = torch.zeros(L, len(uspans), device=dev)
    for u, (a, b) in enumerate(uspans):
        M[a:b, u] = 1.0
    rel = torch.arange(qa - past_len, qb - past_len, device=dev)
    qpos = torch.arange(qa, qb, device=dev)
    causal = torch.arange(L, device=dev)[None, :] <= qpos[:, None]  # [nq, L]

    queries: dict[int, torch.Tensor] = {}
    masses: list[torch.Tensor] = []

    def pre(module, args, kwargs):  # the layer's input: rebuild the question's queries as forward does
        h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        cos, sin = kwargs["position_embeddings"]
        q = module.q_proj(h[:, rel]).view(1, len(rel), -1, module.head_dim).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, rel], sin[:, rel])
        queries[module.layer_idx] = q

    def post(module, args, kwargs, out):  # the cache now holds this layer's keys for all L positions
        k, _ = cache_layer(cache, module.layer_idx)
        k = repeat_kv(k[:, :, :L], module.num_key_value_groups)
        s = (queries.pop(module.layer_idx) @ k.transpose(-1, -2)).float() * module.scaling  # [1, H, nq, L]
        s = s.masked_fill(~causal[None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        masses.append((p @ M).mean(dim=2)[0].T.cpu())  # [U, H]

    attns = [layer.self_attn for layer in model.model.layers]
    hooks = [a.register_forward_pre_hook(pre, with_kwargs=True) for a in attns]
    hooks += [a.register_forward_hook(post, with_kwargs=True) for a in attns]
    try:
        with torch.no_grad():
            forward_with_cache(model, cache, torch.tensor([list(new_ids)], device=dev), past_len=past_len)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(masses, dim=1).numpy().astype(np.float32)  # [U, layers, H]
```

If `kwargs` lacks `hidden_states` or `position_embeddings` in this transformers version, read `LlamaDecoderLayer.forward` in `~/venvs/kvroute/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py` and take them from where it passes them; the equivalence test is the gate.

- [ ] **Step 5: Run the tests, expect pass**

Run: `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_attn_rows.py tests/test_evidence_3b.py`
Expected: all pass (the existing `token_spans` tests guard the refactor). If the equivalence test fails, load superpowers:systematic-debugging; do not loosen tolerances.

- [ ] **Step 6: Lint and commit**

```bash
~/venvs/kvroute/bin/ruff check kvroute/predict/attn_rows.py kvroute/predict/evidence_3b.py tests/test_attn_rows.py
~/venvs/kvroute/bin/ruff format kvroute/predict/attn_rows.py kvroute/predict/evidence_3b.py tests/test_attn_rows.py
git add kvroute/predict/attn_rows.py kvroute/predict/evidence_3b.py tests/test_attn_rows.py
git commit -m "attn_rows: the question's attention rows recomputed from a cache; message_spans for any rendering"
```

---

### Task 2: The ranker — trees + learned heads, fitted from the offline features

**Files:**
- Create: `kvroute/predict/attn_ranker.py`
- Test: `tests/test_attn_ranker.py`

**Interfaces:**
- Consumes: `evidence_3b_eval.load_turns(convs, feat_dir) -> list[Turn]`, `evidence_3b_eval.b_features(Turn)`, `evidence_3b_eval.fit_lr(X, y, groups) -> (model, oof, C)`, `evidence_3b_eval._trees(seed)`, `evidence_3b_eval.EPS`; `evidence_model.turn_features(conv, t, last_answer)`.
- Produces: `AttnRanker` with `.scores(conv, t, last_answer, masses: np.ndarray[U, L, H]) -> np.ndarray[U]`, `.rank(conv, t, last_answer, masses) -> list[(c0, c1)]` (units best first), `.save(path)`, `AttnRanker.load(path)`; `fit(turns_by_bench: dict[str, list[Turn]], seed=0) -> AttnRanker`; CLI `python -m kvroute.predict.attn_ranker fit --config evidence_3b_probe --out kvroute/data/predict/attn_ranker.pkl`.

- [ ] **Step 1: Write the failing tests** — `tests/test_attn_ranker.py` (reuse the synthetic-feature helpers of `tests/test_evidence_3b_eval.py` by importing them: `from test_evidence_3b_eval import _conv, _turns, NL, H`):

```python
"""attn_ranker: trees + learned heads, fitted from offline features, used per turn."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
from test_evidence_3b_eval import _turns  # noqa: E402  (synthetic features with a planted head)


def test_the_fitted_ranker_puts_the_planted_evidence_first(tmp_path):
    from kvroute.predict.attn_ranker import fit

    train = _turns(tmp_path, range(40), "train")
    dev = _turns(tmp_path, range(100, 110), "dev")
    ranker = fit({"coqa": train}, seed=0)
    hits = [x.y[int(np.argmax(ranker.scores(x.conv, x.t, None, x.attn.reshape(len(x.y), -1, x.n_heads))))] for x in dev]
    assert np.mean(hits) > 0.9


def test_rank_returns_units_best_first_and_round_trips(tmp_path):
    from kvroute.predict.attn_ranker import AttnRanker, fit
    from kvroute.predict.evidence import units

    train = _turns(tmp_path, range(40), "train")
    ranker = fit({"coqa": train}, seed=0)
    ranker.save(tmp_path / "r.pkl")
    back = AttnRanker.load(tmp_path / "r.pkl")
    x = train[0]
    m = x.attn.reshape(len(x.y), -1, x.n_heads)
    order = back.rank(x.conv, x.t, None, m)
    assert sorted(order) == sorted(units(x.conv)) and order == ranker.rank(x.conv, x.t, None, m)


def test_the_trees_see_the_heads_score_out_of_fold(tmp_path):
    from kvroute.predict.attn_ranker import fit

    ranker = fit({"coqa": _turns(tmp_path, range(40), "train")}, seed=0)
    assert ranker.meta["coqa"]["heads_score_on_train"] == "out-of-fold"


def test_an_unknown_benchmark_is_an_error(tmp_path):
    from kvroute.predict.attn_ranker import fit

    ranker = fit({"coqa": _turns(tmp_path, range(20), "train")}, seed=0)
    x = _turns(tmp_path, range(200, 201), "dev")[0]
    x.conv.benchmark = "quac"
    with pytest.raises(KeyError, match="quac"):
        ranker.scores(x.conv, x.t, None, x.attn.reshape(len(x.y), -1, x.n_heads))
```

- [ ] **Step 2: Run, expect failure** — `ModuleNotFoundError: kvroute.predict.attn_ranker`.

- [ ] **Step 3: Implement `kvroute/predict/attn_ranker.py`**

```python
"""Trees + learned heads: the ranker `recompute_attn` uses (TODO #4; offline: RESULTS.md, predictors #4/#5).

The learned heads are a logistic regression over log attention masses (one input per decoder
layer x head), as in `evidence_3b_eval`; its score joins the trees' features (`evidence_model`), and
the trees rank a turn's units. On train the trees see the heads' score out of fold (grouped by
conversation), so they never see a score fitted on their own row. Fitted from the offline features
(`evidence_3b extract --split train`) on the machine that will use it: scikit-learn pickles do not
travel across versions.

    python -m kvroute.predict.attn_ranker fit --config evidence_3b_probe --out kvroute/data/predict/attn_ranker.pkl
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import units
from kvroute.predict.evidence_3b_eval import EPS, _trees, b_features, fit_lr
from kvroute.predict.evidence_model import FEATURES, turn_features

log = logging.getLogger("kvroute.predict.attn_ranker")
DEFAULT_PATH = "kvroute/data/predict/attn_ranker.pkl"


class AttnRanker:
    def __init__(self, models: dict, meta: dict):
        self.models, self.meta = models, meta  # bench -> (heads_lr, trees)

    def scores(self, conv, t: int, last_answer, masses: np.ndarray) -> np.ndarray:
        if conv.benchmark not in self.models:
            raise KeyError(f"no attn ranker for benchmark {conv.benchmark!r}; have {sorted(self.models)}")
        heads, trees = self.models[conv.benchmark]
        h = heads.predict_proba(np.log(masses.reshape(masses.shape[0], -1).astype(np.float32) + EPS))[:, 1]
        x = np.asarray(turn_features(conv, t, last_answer), dtype=np.float32)
        return trees.predict_proba(np.column_stack([x, h]))[:, 1]

    def rank(self, conv, t: int, last_answer, masses: np.ndarray) -> list[tuple[int, int]]:
        us, s = units(conv), self.scores(conv, t, last_answer, masses)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "meta": self.meta, "features": FEATURES}, f)

    @classmethod
    def load(cls, path) -> AttnRanker:
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `fit`
        if d.get("features") != FEATURES:
            raise ValueError(f"{path}: written with a different trees feature list; refit it")
        return cls(d["models"], d["meta"])


def fit(turns_by_bench: dict, seed: int = 0) -> AttnRanker:
    import sklearn

    models, meta = {}, {}
    for bench, turns in turns_by_bench.items():
        y = np.concatenate([x.y for x in turns])
        g = np.concatenate([[x.conv_id] * len(x.y) for x in turns])
        heads, oof, C = fit_lr(np.vstack([b_features(x) for x in turns]), y, g)
        X = np.vstack([x.tree_x for x in turns])
        trees = _trees(seed).fit(np.column_stack([X, oof]), y)
        models[bench] = (heads, trees)
        meta[bench] = {
            "C": C, "n_turns": len(turns), "n_conv": len({x.conv_id for x in turns}),
            "heads_score_on_train": "out-of-fold", "sklearn": sklearn.__version__, "seed": seed,
        }
        log.info("[attn_ranker] %s: %s", bench, meta[bench])
    return AttnRanker(models, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", default="evidence_3b_probe")
    f.add_argument("--out", default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config
    from kvroute.predict.evidence_3b_eval import load_turns

    cfg = load_config(args.config)
    root = cfg.out_path()
    turns = {}
    for bench in cfg["benchmarks"]:
        convs = {c.conv_id: c for c in load_benchmark(bench, split="train")}
        turns[bench] = load_turns(convs, root / "train" / bench)
        if not turns[bench]:
            raise SystemExit(f"no train features for {bench} under {root}/train; run evidence_3b extract --split train")
    fit(turns, seed=int(cfg["seed"])).save(args.out)
    log.info("[attn_ranker] wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`Turn.attn` is stored flattened `[U, L*H]` by `evidence_3b_eval.load_turns`; `b_features(x)` is `log(x.attn + EPS)`. `AttnRanker.scores` flattens `[U, L, H]` the same way (layer-major), so the train and serve inputs line up — keep that order.

- [ ] **Step 4: Run, expect pass** — `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_attn_ranker.py`

- [ ] **Step 5: Lint and commit**

```bash
git add kvroute/predict/attn_ranker.py tests/test_attn_ranker.py
git commit -m "attn_ranker: trees + learned heads, fitted from the offline features (recompute_attn's ranker)"
```

---

### Task 3: The `attn` selector in the harness, the pinned date, and selection time in TTFT

**Files:**
- Modify: `kvroute/labels/run.py` (LabelRunner `__init__`, `chat_ids`, new `attn_spans`, `segment_spans`, `_one`, `main`)
- Test: `tests/test_labels.py` (append)

**Interfaces:**
- Consumes: `evidence_3b.message_spans`, `attn_rows.question_unit_masses`, `AttnRanker.rank`.
- Produces: `LabelRunner(..., attn_ranker=None, date_string=None, include_selector_time=False)`; `LabelRunner.attn_spans(conv, hist_ids, history, turn_idx, src_cache) -> list[(a, b)]`; records of `recompute_*` conditions carry `features["selector_ms"]` and `ttft_ms` includes it when `include_selector_time`.

Exact changes:

1. `__init__`: add keyword args `attn_ranker=None, date_string: str | None = None, include_selector_time: bool = False` after `single_pass_rebuild`, stored as `self.attn_ranker`, `self.date_string`, `self.include_selector_time`, plus `self._selector_ms: dict = {}`.
2. `chat_ids`: pass the date when set:
```python
    def chat_ids(self, messages, add_generation_prompt: bool = False) -> list[int]:
        kw = {} if self.date_string is None else {"date_string": self.date_string}
        return chat_token_ids(self.pair.tok, messages, add_generation_prompt, **kw)
```
3. New method beside `retrieved_spans`:
```python
    def attn_spans(self, conv, hist_ids, history, turn_idx, src_cache) -> list[tuple[int, int]]:
        """[a, b) runs of the selector budget's worth of document positions the 3B probe ranks
        highest: the 3B (the source) runs this turn's prompt on a copy of its own history cache, its
        question->unit attention is recomputed (predict.attn_rows), and trees + learned heads rank
        the units (predict.attn_ranker). No annotation or gold answer of THIS conversation is read."""
        from kvroute.predict.attn_rows import question_unit_masses
        from kvroute.predict.evidence_3b import message_spans

        if self.attn_ranker is None or src_cache is None:
            raise RuntimeError(f"{conv.conv_id}: recompute_attn needs attn_ranker.path and a source cache")
        last = next(
            (m.get("content") for m in reversed(history) if isinstance(m, dict) and m.get("role") == "assistant"),
            None,
        )
        _, prompt_ids = self.split_prompt(conv, turn_idx, history)
        ids, uspans, qspans = message_spans(self.pair.tok, conv, conv.prompt_messages(turn_idx, history), self.date_string)
        H = len(hist_ids)
        if not uspans or not qspans or ids[:H] != hist_ids:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no units, no question, or a misaligned rendering")
        masses = question_unit_masses(
            self.pair.load("src"), self._prefix_copy_src(src_cache, H), prompt_ids, H, qspans[-1], uspans
        )
        lo = len(self.shared_prefix_ids(conv)) or 1
        doc_a, doc_b = self.segment_span(conv, hist_ids, "system")
        doc_a = max(doc_a, lo)
        budget = self.selector_budget(H, lo)
        chosen: set[int] = set()
        for c0, c1 in self.attn_ranker.rank(conv, turn_idx, last, masses):
            a, b = self.system_char_pos(conv, hist_ids, c0), self.system_char_pos(conv, hist_ids, c1)
            new = [i for i in range(a, b) if doc_a <= i < doc_b and i not in chosen]
            chosen.update(new[: budget - len(chosen)])
            if len(chosen) >= budget:
                break
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no document units to rebuild")
        return _runs(sorted(chosen))
```
   `_prefix_copy_src(cache, n)`: like `_prefix_copy` but `list_to_cache(kvs, self.pair.src)` (the source's layout). Add it next to `_prefix_copy`.
4. `segment_spans`: add a branch before `elif name == "tail"`:
```python
        elif name == "attn":
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment 'attn' needs the turn index")
            spans = self.attn_spans(conv, hist_ids, history, turn_idx, src_cache)
```
   and time every first computation: at the top, after the memo check, `t0 = self._sync_clock()`; just before `memo[key] = spans` at the end (and in the union branch), `self._selector_ms[key] = (self._sync_clock() - t0) * 1e3` where `_sync_clock()` synchronises CUDA when `self.dev.type == "cuda"` and returns `time.perf_counter()`.
5. `_one`: after the medians are taken, for a `recompute_*` condition:
```python
        extra = dict(extra_features or {})
        m = CONDITION_RE.match(cond)
        if self.include_selector_time and m and m.group("seg"):
            key = (conv.conv_id, len(hist_ids), turn_idx, m.group("seg"), self.shared_prefix_resident)
            sel_ms = float(self._selector_ms.get(key, 0.0))
            ttft_ms += sel_ms
            extra["selector_ms"] = sel_ms
```
   and use `extra` where `extra_features` was spread into `features`. Records of other conditions, and all records with the flag off, are unchanged.
6. `main`: load the ranker like `evidence_model`, keyed on `any("attn" in c.split("_") for c in conditions)`, from `cfg.get_path("attn_ranker.path", "kvroute/data/predict/attn_ranker.pkl")`, exiting with `"recompute_attn needs the ranker at {path!r}; fit it with python -m kvroute.predict.attn_ranker fit"` if missing; pass `attn_ranker=..., date_string=cfg.get("date_string"), include_selector_time=bool(cfg.get_path("timing.include_selector", False))` to `LabelRunner`.

- [ ] **Step 1: Write the failing tests** — append to `tests/test_labels.py`, following the existing `runner_and_conv` / `_setup_evidence(runner)` fixtures used by `test_predicted_spans_fill_the_budget_from_the_models_top_unit` (read it first; reuse its pattern exactly):
  - `test_attn_spans_fill_the_budget_from_the_rankers_top_unit`: a stub ranker whose `rank` returns the units in reverse document order; with `runner.retrieval_tokens = 3`, `segment_spans(..., "attn", turn_idx=1, src_cache=src_cache)` covers exactly 3 positions inside `segment_span(..., "system")`, taken from the last unit.
  - `test_attn_needs_a_ranker_and_a_source_cache`: `attn_ranker=None` → `RuntimeError` matching `attn_ranker`; `src_cache=None` → `RuntimeError` matching `source cache` (clear `runner._span_memo` between calls).
  - `test_attn_reads_no_annotation_or_gold`: changing `conv.meta["evidence"]` and `conv.reference` leaves `attn_spans` unchanged (a stub ranker that ranks by the masses, e.g. `rank` = units sorted by `-masses.sum((1, 2))`).
  - `test_selector_time_is_added_to_ttft_only_with_the_flag`: run `run_turn` with conditions `["cold", "recompute_tail"]` twice (flag off, flag on) using a stub `_sync_clock` that advances 5 ms per call inside `segment_spans` (monkeypatch `runner._sync_clock`); flag on → `features["selector_ms"] > 0` and `ttft_ms` larger by that amount than the flag-off record's (patch time so the rest is identical, or assert `"selector_ms" not in features` with the flag off and `ttft_ms >= selector_ms` with it on).
  - `test_the_pinned_date_reaches_every_rendering`: a `StubTokenizer` subclass recording kwargs of `apply_chat_template`; `LabelRunner(..., date_string="26 Jul 2024").split_prompt(...)` passes `date_string` on every call; without it, no call carries it.
  - Add `"recompute_attn"` to the parametrize list of `test_single_pass_rebuild_matches_span_by_span`, giving that runner a stub ranker (as above).

- [ ] **Step 2: Run, expect failures** — `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_labels.py -k "attn or selector_time or pinned_date or single_pass"`.

- [ ] **Step 3: Implement the six changes above.**

- [ ] **Step 4: Run the whole CPU suite** — `CUDA_VISIBLE_DEVICES="" ~/venvs/kvroute/bin/python -m pytest -p no:cov -p no:warnings -q; echo exit=$?` → `exit=0` (GPU tests skip).

- [ ] **Step 5: Lint and commit**

```bash
git add kvroute/labels/run.py tests/test_labels.py
git commit -m "labels: recompute_attn (the 3B probe's selector), a pinned template date, selection time in TTFT"
```

---

### Task 4: Studies attn05 / attn20 and the pod script

**Files:**
- Create: `configs/labels_attn05_convfinqa.yaml`, `configs/labels_attn05_convqa.yaml`, `configs/labels_attn20_convfinqa.yaml`, `configs/labels_attn20_convqa.yaml`
- Modify: `runpod_rebuild.sh`
- Test: `tests/test_configs.py` (existing checks must pass)

- [ ] **Step 1: Configs.** `configs/labels_attn05_convqa.yaml`:

```yaml
# Phase 1 of docs/superpowers/specs/2026-12-02-attn-selector-gpu-design.md: the 3B probe's selector
# (recompute_attn) against recency and the trees at 5% of the history, with the annotated evidence
# as the ceiling. Selection time is added to TTFT for every selector; the template date is pinned.
#
#   python -m kvroute.labels.run --config labels_attn05_convqa --rollout src --split dev --limit 30
defaults: base
benchmarks: [coqa, quac]
pair: primary
translator_ckpt: kvroute/data/translators/primary_ridge_k8
conditions: [cold, translated, recompute_tail, recompute_predicted, recompute_attn, recompute_evidence]
rebuild: {single_pass: true}
evidence_model: {path: kvroute/data/predict/evidence_model.pkl}
attn_ranker: {path: kvroute/data/predict/attn_ranker.pkl}
selector: {fraction: 0.05}
date_string: "26 Jul 2024"
kl_tokens: 64
gold_tokens: 128
shared_prefix_resident: true
max_history_tokens: 32768
splits: [dev]
decode: {max_new_tokens: 512, temperature: 0.0}
probes: {positions: 64}
timing: {warmup: 2, repeats: 5, report: median, include_selector: true}
out: kvroute/data/recompute/labels_attn05_convqa.jsonl
```

`labels_attn05_convfinqa.yaml`: the same with `benchmarks: [convfinqa]`, `decode: {max_new_tokens: 128, temperature: 0.0}` (as `labels_rare20_convfinqa.yaml`), `--limit 60` in the comment, `out: kvroute/data/recompute/labels_attn05_convfinqa.jsonl`. The two `attn20` files: identical except `selector: {fraction: 0.2}`, no `recompute_evidence` in `conditions`, and `attn20` in the comment and `out`.

- [ ] **Step 2: `runpod_rebuild.sh`.**
  - Line 45–46 `case`: accept `attn05|attn20` with `REPORT=$STUDY`; update the error message.
  - After the `rare20*` evidence-model block (line ~148), add:

```bash
if [[ "$STUDY" == attn* ]]; then  # recompute_predicted's trees, and recompute_attn's ranker from the 3B's own reading
  if [[ ! -f kvroute/data/predict/evidence_model.pkl ]]; then
    step evidence_model python -m kvroute.predict.evidence_model fit ||
      { echo "[rb] the evidence model did not fit -- see logs/rb_evidence_model.log"; exit 1; }
  fi
  if [[ ! -f kvroute/data/predict/attn_ranker.pkl ]]; then
    step attn_features python -m kvroute.predict.evidence_3b extract --split train ||
      { echo "[rb] the 3B train features failed -- see logs/rb_attn_features.log"; exit 1; }
    step attn_ranker python -m kvroute.predict.attn_ranker fit ||
      { echo "[rb] the attn ranker did not fit -- see logs/rb_attn_ranker.log"; exit 1; }
  fi
fi
```
  - `COMPARE` branch for `attn*` before the final `else`:

```bash
elif [[ "$STUDY" == attn* ]]; then  # the 3B probe against recency, the trees and the translation alone
  COMPARE=(--compare recompute_tail:recompute_attn --compare recompute_predicted:recompute_attn
           --compare translated:recompute_attn --compare recompute_tail:recompute_predicted)
  [[ "$STUDY" == attn05 ]] && COMPARE+=(--compare recompute_attn:recompute_evidence)
```
  - Header comment: one line for `STUDY=attn05|attn20`.

- [ ] **Step 3: Check** — `~/venvs/kvroute/bin/python -m pytest -p no:cov -q tests/test_configs.py` passes; `bash -n runpod_rebuild.sh` passes; `STUDY=bogus bash runpod_rebuild.sh` prints the updated message (it exits before doing anything).

- [ ] **Step 4: Commit**

```bash
git add configs/labels_attn0*.yaml configs/labels_attn20*.yaml runpod_rebuild.sh
git commit -m "configs, runpod_rebuild.sh: studies attn05 and attn20 (Phase 1 of the 3B-probe GPU test)"
```

---

### Task 5 (controller, operational): deploy, run, retrieve, delete

Not a subagent task. After Tasks 1–4 pass review: bundle the branch; create one A40 Secure Cloud pod with `runpodctl pod create` (container disk 60 GB, volume 40 GB, the Runpod PyTorch image, `HF_TOKEN` in `--env`, SSH); start a laptop-side timer that stops the pod at 8 hours; over SSH, set up as in CLAUDE.md (code and venv on `/root`, models and outputs on `/workspace`), stage (with `STAGE_CALIB=0`), then run `STOP_POD=0 HOLD_MIN=0 STUDY=attn05 bash runpod_rebuild.sh && STOP_POD=0 HOLD_MIN=0 STUDY=attn20 bash runpod_rebuild.sh` under `nohup`; after `attn05` finishes, copy its records and report to the laptop; after `attn20`, copy those; verify; delete the pod.
