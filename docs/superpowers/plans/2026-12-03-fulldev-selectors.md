# Selectors on the Full Dev Split: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything the 8-pod full-dev selector run needs: one branch holding every selector,
two new selectors (`recompute_xenc`, `recompute_precise{xenc,trees}`), a laptop fit of every model
into one checksummed archive, the run configs, and the pod and Mac scripts.

**Architecture:** Merge Wency's and Ben's branches into `fulldev-selectors`. A new
`predict/xenc_ranker.py` serves Wency's #3 (fine-tuned cross-encoder inside the trees) per turn, reusing
`predict/evidence_neural.py` for every feature so offline and live features cannot drift. `labels/run.py`
gains the two selectors next to `recompute_attn`. `kvroute/manifest.py` writes and verifies the model
archive; `runpod_fulldev.sh` runs one shard on a pod; Mac-side scripts deploy and watch 8 pods.

**Tech Stack:** Python 3.12, PyTorch 2.14, transformers 5.22.2, scikit-learn 1.9.1, numpy 2.3.5,
pytest, bash, Runpod.

Spec: `docs/superpowers/specs/2026-12-03-fulldev-selectors-design.md`. Worktree:
`/Users/katherine/CS2420project-fulldev` (branch `fulldev-selectors`). Laptop venv:
`~/venvs/kvroute/bin/python` (call it `$PY` below: `PY=~/venvs/kvroute/bin/python`).

## Global Constraints

- One budget: `selector.fraction: 0.2`, for every percentage selector (D1).
- The 10 conditions, exactly: `cold, translated, recompute_evidence, recompute_tail, recompute_predicted, recompute_split25, recompute_attn, recompute_xenc, recompute_precisexenc, recompute_precisetrees` (D2).
- Condition names may not contain `_` inside one part: `_` means "union of parts" (`schema.CONDITION_RE`).
- `recompute_xenc` = `evidence_neural`'s `trees_xft`: trees over `base` (Audrey's `FEATURES`) + `dense` (bge-small cosines of `q` and `ctx`, three columns each via `group_features`) + `xft` (fine-tuned cross-encoder on the `tagged` query, three columns). No zero-shot cross-encoder (D3).
- Live queries read the history's own previous assistant message (the 3B's answer), never gold (D4). The selector's per-turn compute is inside TTFT via `_core_timer`; once-per-conversation unit embeddings are computed outside it and land in `selection_total_ms` (D4).
- "Small and precise": special tokens + last `precise.recent_tokens` (64) history tokens + top `precise.top_units` (2) units; no percentage budget (D5).
- Fit settings, as Wency's run: part A ≤ 1500 conversations fine-tunes (2 epochs, 8 negatives, lr 2e-5, seed 0); part B ≤ 1000 fits the trees (`HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)`).
- Every model is fitted once, on the laptop, from a clean tree; pods only verify and load (D7).
- 8 A40 pods, `--shard i/8`, all A40 (D8). `timing: {warmup: 2, repeats: 5, report: median, include_selector: true}`, `rebuild.single_pass: true`, `date_string: "26 Jul 2024"`.
- CPU tests must pass with no network and no model download (`tests/` convention: tiny models or fakes).
- Do not merge into `main` (D10).

---

## File Structure

| file | status | responsibility |
|---|---|---|
| (merge) `RESULTS.md`, `kvroute/labels/run.py`, `runpod_rebuild.sh`, `tests/test_labels.py` | conflicts | resolved in Task 1 |
| `kvroute/predict/evidence_neural.py` | modify | cached model loaders; `embed()` and `cross_scores()` primitives that `dense_scores` / `xenc_scores` and the live ranker share |
| `kvroute/predict/xenc_ranker.py` | create | `XencRanker` (per-turn features, scores, rank, save/load), `fit`, CLI |
| `tests/test_xenc_ranker.py` | create | ranker tests with fake encoders |
| `kvroute/labels/run.py` | modify | `xenc_spans`, `precise_spans`, dispatch, `check_xenc_ranker`, main() wiring |
| `tests/test_labels.py` | modify | selector tests |
| `kvroute/manifest.py` | create | write / verify `MANIFEST.json` (sha256 per file, git sha, versions) |
| `tests/test_manifest.py` | create | manifest tests |
| `configs/labels_fulldev_convfinqa.yaml`, `configs/labels_fulldev_convqa.yaml` | create | the run's configs |
| `fit_fulldev_models.sh` | create | laptop: fit the three models, pack `fulldev_models.tgz` with its manifest |
| `runpod_fulldev.sh` | create | pod: preflight, verify archive, CPU tests, optional smoke, label one shard of both configs, stop |
| `fulldev_deploy.sh`, `fulldev_poll.sh` | create | Mac: deploy to one pod over SSH and start its shard; watch all pods |

---

### Task 1: The integration branch

**Files:**
- Modify (conflicts): `RESULTS.md`, `kvroute/labels/run.py`, `runpod_rebuild.sh`, `tests/test_labels.py`

**Interfaces:**
- Produces: a branch where `recompute_attn` (`LabelRunner.attn_spans`), `recompute_split<P>` (`LabelRunner.split_spans`, `SPLIT_RE`, `needs_evidence_model`, `LabelRunner._ranked_doc_positions`) and `kvroute/predict/evidence_neural.py` (`collect`, `queries`, `group_features`, `dense_scores`, `xenc_scores`, `finetune`, `capped`, `part`, `_fit_trees`, `DENSE`, `DENSE_QUERY_PREFIX`, `XENC`) all exist, and the CPU suite passes.

- [ ] **Step 1: Confirm the starting point**

```bash
cd /Users/katherine/CS2420project-fulldev
git fetch -q origin && git status -sb | head -1 && git log --oneline -3
```
Expected: `## fulldev-selectors`, top commits are the spec (`spec: selectors on the full dev split...`) on top of `bb09a9f`.

- [ ] **Step 2: Merge Wency's branch**

```bash
git merge --no-ff origin/predictors-dense-xenc -m "merge predictors-dense-xenc: Wency's evidence rankers that read the words (#2, #3)"
```
Expected: `CONFLICT (content): Merge conflict in RESULTS.md` only. Resolve by keeping **both** sides' sections in date order (each side added its own `## ...` sections; nothing is deleted). Remove every conflict marker, then:

```bash
grep -c '^<<<<<<<\|^>>>>>>>\|^=======$' RESULTS.md   # expect 0
git add RESULTS.md && git commit --no-edit
```

- [ ] **Step 3: Merge Ben's branch**

```bash
git merge --no-ff origin/split-router -m "merge split-router: Ben's split budget (#8) and per-turn selector router (#9)"
```
Expected conflicts: `RESULTS.md`, `kvroute/labels/run.py`, `runpod_rebuild.sh`, `tests/test_labels.py`. Resolution rules (both sides only **added**; keep every addition):
- `RESULTS.md`: keep both sides' sections.
- `kvroute/labels/run.py`:
  - keep `SPLIT_RE`, `needs_evidence_model`, `split_spans`, `_ranked_doc_positions` (Ben) **and** `attn_spans`, `_core_timer`, `_sync_clock`, `check_attn_ranker`, the `attn_ranker` / `date_string` / `include_selector_time` parameters (attn branch);
  - in `_segment_spans_uncached`, keep both dispatch branches: `elif name == "attn": ...` and `elif m := SPLIT_RE.fullmatch(name): ...`;
  - **timing must survive Ben's refactor**: Ben moved the ranking out of `retrieved_spans` into `_ranked_doc_positions`. In `_ranked_doc_positions`, wrap the two ranking calls in `with self._core_timer():` exactly as the attn branch's `retrieved_spans` did:
    ```python
        if learned:
            if self.evidence_model is None:
                raise RuntimeError(f"{conv.conv_id}: recompute_predicted needs evidence_model.path")
            with self._core_timer():
                ranked = self.evidence_model.rank(conv, turn_idx, last)
        else:
            with self._core_timer():
                ranked = rank(conv, turn_idx, prev=1, last_answer=last)
    ```
    and make sure `retrieved_spans` does not also time it (no double count);
  - in `main()`, the evidence model must load when `needs_evidence_model(c)` is true for any condition (Ben's rule, which covers `split<P>`), and the attn ranker block stays as is.
- `runpod_rebuild.sh`: keep both sides' `STUDY` values in the `case` line and both `if [[ "$STUDY" == ... ]]` blocks (`split20` from Ben, `attn05|attn20` from the attn branch).
- `tests/test_labels.py`: keep both sides' tests and helper classes (`_LastUnitModel`, `_split_setup`, `_ReversedRanker`, `_MassRanker`, ...).

```bash
grep -rc '^<<<<<<<\|^>>>>>>>' RESULTS.md kvroute/labels/run.py runpod_rebuild.sh tests/test_labels.py  # all 0
bash -n runpod_rebuild.sh && echo "syntax ok"
```

- [ ] **Step 4: Run the full CPU suite**

```bash
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q 2>&1 | tail -5
$PY -m ruff check kvroute tests && $PY -m ruff format --check kvroute tests
```
Expected: 0 failed (skips are the GPU / scienceworld / tau2 ones); ruff clean. A failure here is a merge mistake: fix it before committing.

- [ ] **Step 5: Add one test that the split selector's ranking is timed**

Append to `tests/test_labels.py`, beside Ben's split tests:

```python
@needs_torch
def test_split_selector_ms_times_the_ranker(runner_and_conv, monkeypatch):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _, _ = _split_setup(runner, extra=4)
    runner.include_selector_time = True
    clock = iter([0.0, 0.1, 0.103, 0.2])  # total start, ranker start, ranker end, total end (s)
    monkeypatch.setattr(runner, "_sync_clock", lambda: next(clock))
    runner.segment_spans(conv, hist_ids, history, "split10", turn_idx=1)
    key = (conv.conv_id, len(hist_ids), 1, "split10", runner.shared_prefix_resident)
    assert runner._selector_core_ms[key] == pytest.approx(3.0)
    assert runner._selection_total_ms[key] == pytest.approx(200.0)
    runner.evidence_model = None
```

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_labels.py -q -k "split" 2>&1 | tail -3`
Expected: PASS (if it fails, the `_core_timer` wrap from Step 3 is missing; add it).

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "merge split-router: keep the attn selector's timing in Ben's _ranked_doc_positions; test it"
```

---

### Task 2: Shared encoder primitives in `evidence_neural`

**Files:**
- Modify: `kvroute/predict/evidence_neural.py` (the `device` / `dense_scores` / `xenc_scores` section)
- Test: `tests/test_evidence_neural.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `load_encoder(name: str) -> tuple[tokenizer, model, torch.device]` (cached per name)
  - `load_cross(model: str) -> tuple[tokenizer, model, torch.device]` (cached per name or folder)
  - `embed(texts: list[str], model_name: str = DENSE, batch: int = 256) -> np.ndarray` — `[len(texts), d]` float32, L2-normalised CLS vectors, in input order
  - `cross_scores(model: str, left: list[str], right: list[str], batch: int = 256, max_length: int = 192) -> np.ndarray` — `[len(left)]` float32 logits
  - `dense_scores` and `xenc_scores` keep their signatures and outputs, now built on these.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_evidence_neural.py`:

```python
def test_dense_and_xenc_scores_are_built_on_embed_and_cross_scores(monkeypatch):
    import kvroute.predict.evidence_neural as en

    def fake_embed(texts, model_name=en.DENSE, batch=256):
        v = np.array([[len(t), t.count("o") + 1.0] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def fake_cross(model, left, right, batch=256, max_length=192):
        return np.array([len(set(a.split()) & set(b.split())) for a, b in zip(left, right)], dtype=np.float32)

    monkeypatch.setattr(en, "embed", fake_embed)
    monkeypatch.setattr(en, "cross_scores", fake_cross)
    d = collect([_conv(i) for i in range(3)])
    dn = en.dense_scores(d)
    for t in d["turns"]:
        a, b = t["rows"]
        uv = fake_embed(d["text"][a:b])
        qv = fake_embed([en.DENSE_QUERY_PREFIX + t["queries"]["q"]])[0]
        assert np.allclose(dn["q"][a:b], uv @ qv)
    xs = en.xenc_scores(d, "some/model", "tagged")
    left = [d["turns"][i]["queries"]["tagged"] for i in d["turn"]]
    assert np.allclose(xs, fake_cross("some/model", left, d["text"]))


def test_model_loaders_are_cached(monkeypatch):
    import kvroute.predict.evidence_neural as en

    calls = []
    monkeypatch.setattr(en, "_from_pretrained", lambda kind, name: calls.append((kind, name)) or (object(), object()))
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()
    assert en.load_encoder("m") is en.load_encoder("m")
    assert en.load_cross("x") is en.load_cross("x")
    assert calls == [("encoder", "m"), ("cross", "x")]
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()
```

- [ ] **Step 2: Run them to verify they fail**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_evidence_neural.py -q -k "built_on or cached" 2>&1 | tail -3`
Expected: FAIL (`AttributeError: ... has no attribute 'embed'` / `'_from_pretrained'`).

- [ ] **Step 3: Implement**

In `kvroute/predict/evidence_neural.py`, replace the bodies of `dense_scores` and `xenc_scores` and add the primitives (keep `device()` and `_batches()` as they are). Put this right after `_batches`:

```python
def _from_pretrained(kind: str, name: str):
    """(tokenizer, model) for a dense encoder (`kind="encoder"`) or a cross-encoder (`"cross"`)."""
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    cls = AutoModel if kind == "encoder" else AutoModelForSequenceClassification
    return tok, cls.from_pretrained(name)


@functools.lru_cache(maxsize=None)
def load_encoder(name: str):
    """(tokenizer, model, device) for a dense encoder, loaded once per process and name."""
    tok, model = _from_pretrained("encoder", name)
    dev = device()
    return tok, model.to(dev).eval() if hasattr(model, "to") else model, dev


@functools.lru_cache(maxsize=None)
def load_cross(model: str):
    """(tokenizer, model, device) for a cross-encoder (a hub name or a saved folder), loaded once."""
    tok, net = _from_pretrained("cross", model)
    dev = device()
    return tok, net.to(dev).eval() if hasattr(net, "to") else net, dev


def embed(texts: list[str], model_name: str = DENSE, batch: int = 256):
    """L2-normalised CLS embeddings, one row per text in input order (each distinct text once)."""
    import numpy as np
    import torch

    tok, model, dev = load_encoder(model_name)
    uniq = sorted(set(texts), key=len)
    vecs = {}
    with torch.no_grad():
        for ids in _batches(len(uniq), batch):
            enc = tok([uniq[i] for i in ids], truncation=True, max_length=192, padding=True, return_tensors="pt")
            h = model(**enc.to(dev)).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
            for i, v in zip(ids, h, strict=True):
                vecs[uniq[i]] = v
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack([vecs[t] for t in texts]).astype(np.float32)


def cross_scores(model: str, left: list[str], right: list[str], batch: int = 256, max_length: int = 192):
    """A cross-encoder's logit for every (left[i], right[i]) pair, in input order."""
    import numpy as np
    import torch

    tok, net, dev = load_cross(model)
    order = sorted(range(len(left)), key=lambda i: len(left[i]) + len(right[i]))
    out = np.empty(len(left), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k, ids in enumerate(_batches(len(order), batch, order)):
            enc = tok(
                [left[i] for i in ids],
                [right[i] for i in ids],
                truncation="longest_first",
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            out[ids] = net(**enc.to(dev)).logits.float().squeeze(-1).cpu().numpy()
            if k % 200 == 0 and k:
                rate = (k * batch) / (time.time() - t0)
                log.info("[neural]   scored %d / %d rows (%.0f/s)", k * batch, len(order), rate)
    return out


def dense_scores(data: dict, model_name: str = DENSE, batch: int = 256) -> dict:
    """Cosine of each unit's embedding with the embedding of `q` and of `ctx`."""
    out = {}
    uv = embed(data["text"], model_name, batch)
    for key in ("q", "ctx"):
        qs = [DENSE_QUERY_PREFIX + t["queries"][key] for t in data["turns"]]
        qv = embed(qs, model_name, batch)
        import numpy as np

        s = np.empty(len(data["text"]), dtype=np.float32)
        for k, t in enumerate(data["turns"]):
            a, b = t["rows"]
            s[a:b] = uv[a:b] @ qv[k]
        out[key] = s
    return out


def xenc_scores(data: dict, model, key: str, batch: int = 256, max_length: int = 192):
    """A cross-encoder's logit for every (query, unit) row. `model` is a name or a saved folder."""
    left, right = _pairs(data, key)
    return cross_scores(str(model), left, right, batch, max_length)
```

Add `import functools` to the module's imports. Keep `_pairs` as it is (it must stay defined before `xenc_scores` is called; module order does not matter for a call at run time).

- [ ] **Step 4: Run the tests**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_evidence_neural.py -q 2>&1 | tail -3`
Expected: all PASS (the existing tests too: `collect`, `queries`, `group_features` are untouched).

- [ ] **Step 5: Commit**

```bash
$PY -m ruff check kvroute/predict/evidence_neural.py tests/test_evidence_neural.py && $PY -m ruff format kvroute/predict/evidence_neural.py tests/test_evidence_neural.py
git add kvroute/predict/evidence_neural.py tests/test_evidence_neural.py
git commit -m "evidence_neural: cached loaders, embed() and cross_scores(), shared by the offline scorers and the live ranker"
```

---

### Task 3: `XencRanker`: Wency's #3, fitted once and served per turn

**Files:**
- Create: `kvroute/predict/xenc_ranker.py`
- Test: `tests/test_xenc_ranker.py`

**Interfaces:**
- Consumes (Task 2): `evidence_neural.embed`, `evidence_neural.cross_scores`, `evidence_neural.dense_scores`, `evidence_neural.xenc_scores`, `evidence_neural.collect`, `evidence_neural.queries`, `evidence_neural.group_features`, `evidence_neural.finetune`, `evidence_neural.capped`, `evidence_neural.part`, `evidence_neural._fit_trees`, `evidence_neural.DENSE`, `evidence_neural.DENSE_QUERY_PREFIX`; `evidence_model.turn_features`, `evidence_model.FEATURES`; `evidence.units`.
- Produces:
  - `DEFAULT_PATH = "kvroute/data/predict/xenc/xenc_ranker.pkl"`
  - `class XencRanker(trees: dict[str, clf], xft_dirs: dict[str, str], meta: dict, dense: str = DENSE)`
    - `.prepare(conv) -> None` — embeds the conversation's units once (memo by `conv_id`)
    - `.features(conv, t: int, last_answer: str | None) -> np.ndarray` `[U, len(FEATURES) + 9]`
    - `.scores(conv, t, last_answer) -> np.ndarray` `[U]`
    - `.rank(conv, t, last_answer) -> list[tuple[int, int]]` — units, best first
    - `.save(path)`, `XencRanker.load(path)`; `.models` (alias of `trees`, for `check_xenc_ranker`)
  - `fit(convs_by_bench: dict[str, list], out_dir, limit_a=1500, limit_b=1000, epochs=2, seed=0) -> XencRanker`
  - CLI: `python -m kvroute.predict.xenc_ranker fit [--out PATH] [--benchmarks convfinqa,coqa,quac]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_xenc_ranker.py`:

```python
"""xenc_ranker: Wency's #3 (fine-tuned cross-encoder inside the trees), fitted once, served per turn."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import kvroute.predict.evidence_neural as en  # noqa: E402
from kvroute.predict.evidence import units  # noqa: E402
from tests.test_evidence_model import _conv  # noqa: E402


def _fake_embed(texts, model_name=en.DENSE, batch=256):
    v = np.array([[len(t) + 1.0, sum(map(ord, t)) % 97 + 1.0, t.count(" ") + 1.0] for t in texts], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True) if len(texts) else np.zeros((0, 3), np.float32)


def _fake_cross(model, left, right, batch=256, max_length=192):
    return np.array([len(set(a.lower().split()) & set(b.lower().split())) for a, b in zip(left, right)], np.float32)


def _fake_finetune(data, out_dir, **kw):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "config.json").write_text("{}")


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(en, "embed", _fake_embed)
    monkeypatch.setattr(en, "cross_scores", _fake_cross)
    monkeypatch.setattr(en, "finetune", _fake_finetune)


def _fit(tmp_path, n=60):
    from kvroute.predict.xenc_ranker import fit

    return fit({"coqa": [_conv(i) for i in range(n)]}, tmp_path / "xenc", limit_a=None, limit_b=None)


def test_live_features_match_the_offline_rows(fakes, tmp_path):
    ranker = _fit(tmp_path)
    c = _conv(500)
    d = en.collect([c])
    t = d["turns"][0]
    a, b = t["rows"]
    turn = d["turn"][a:b]
    dn = en.dense_scores({"turns": [t], "text": d["text"][a:b], "turn": [0] * (b - a)})
    off = np.hstack(
        [
            np.asarray(d["X"][a:b], dtype=np.float64),
            en.group_features(dn["q"], [0] * (b - a)),
            en.group_features(dn["ctx"], [0] * (b - a)),
            en.group_features(en.xenc_scores({"turns": [t], "text": d["text"][a:b], "turn": [0] * (b - a)}, "m", "tagged"), turn),
        ]
    )
    live = ranker.features(c, t["t"], en._gold(c, t["t"] - 1))
    assert live.shape == off.shape and np.allclose(live, off)


def test_the_fitted_ranker_finds_the_planted_evidence(fakes, tmp_path):
    ranker = _fit(tmp_path)
    hits = []
    for i in range(300, 310):
        c = _conv(i)
        top = ranker.rank(c, 2, en._gold(c, 1))[0]
        hits.append(list(top) == c.meta["evidence"][2][0])
    assert np.mean(hits) >= 0.8


def test_the_query_reads_the_given_previous_answer_never_gold(fakes, tmp_path):
    ranker = _fit(tmp_path)
    c = _conv(400)
    d = copy.deepcopy(c)
    d.reference = ["x", "y", "z"]
    d.meta["evidence"] = [[], [], []]
    assert np.allclose(ranker.features(c, 2, "my own answer"), ranker.features(d, 2, "my own answer"))
    assert not np.allclose(ranker.features(c, 2, "my own answer"), ranker.features(c, 2, "fact 3"))


def test_units_are_embedded_once_per_conversation(fakes, tmp_path, monkeypatch):
    ranker = _fit(tmp_path)
    c = _conv(401)
    n_units = len(units(c))
    seen = []
    monkeypatch.setattr(en, "embed", lambda texts, *a, **k: seen.append(len(texts)) or _fake_embed(texts))
    ranker.rank(c, 1, "fact 0")
    ranker.rank(c, 2, "fact 3")
    assert seen.count(n_units) == 1, "the document's units once; each turn embeds only its 2 queries"


def test_save_load_round_trip_and_relative_model_dirs(fakes, tmp_path):
    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path)
    ranker.save(tmp_path / "xenc" / "xenc_ranker.pkl")
    moved = tmp_path / "moved"
    (tmp_path / "xenc").rename(moved)
    back = XencRanker.load(moved / "xenc_ranker.pkl")
    assert Path(back.xft_dirs["coqa"]).is_dir() and str(moved) in back.xft_dirs["coqa"]
    c = _conv(402)
    assert back.rank(c, 2, "fact 3") == ranker.rank(c, 2, "fact 3")


def test_an_unknown_benchmark_is_refused(fakes, tmp_path):
    ranker = _fit(tmp_path, n=20)
    c = _conv(403)
    c.benchmark = "quac"
    with pytest.raises(KeyError, match="quac"):
        ranker.rank(c, 1, None)


def test_a_ranker_written_with_another_feature_list_is_refused(fakes, tmp_path):
    import pickle

    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path, n=20)
    p = tmp_path / "xenc" / "xenc_ranker.pkl"
    ranker.save(p)
    d = pickle.loads(p.read_bytes())
    d["features"] = d["features"][:-1]
    p.write_bytes(pickle.dumps(d))
    with pytest.raises(ValueError, match="feature list"):
        XencRanker.load(p)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_xenc_ranker.py -q 2>&1 | tail -3`
Expected: FAIL (`ModuleNotFoundError: No module named 'kvroute.predict.xenc_ranker'`).

- [ ] **Step 3: Implement `kvroute/predict/xenc_ranker.py`**

```python
"""Cross-encoder inside the trees: the ranker `recompute_xenc` and `recompute_precisexenc` use.

Wency's predictor #3 (RESULTS.md, "Rankers that read the words", 2026-12-02), served per turn: a
cross-encoder fine-tuned on train part A scores (previous question, previous answer, this question)
against every unit; with bge-small cosines and Audrey's features (`evidence_model.FEATURES`) it feeds
trees fitted on train part B (`evidence_neural`'s `trees_xft`). Every feature is built by
`evidence_neural`, offline and live, so the two cannot drift (`tests/test_xenc_ranker.py` checks they
agree row for row). Live, the previous answer is the one the history holds (the 3B's own), never gold.

    python -m kvroute.predict.xenc_ranker fit --out kvroute/data/predict/xenc/xenc_ranker.pkl

Fitted once (on a laptop whose library versions match the pods) and copied to every pod: see
docs/superpowers/specs/2026-12-03-fulldev-selectors-design.md, D7.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np

from kvroute.predict import evidence_neural as en
from kvroute.predict.evidence import units
from kvroute.predict.evidence_model import FEATURES, turn_features

log = logging.getLogger("kvroute.predict.xenc_ranker")
DEFAULT_PATH = "kvroute/data/predict/xenc/xenc_ranker.pkl"
COLUMNS = ("base", "dense_q", "dense_ctx", "xft")  # evidence_neural's trees_xft, in its order
N_EXTRA = 9  # three group_features columns each for dense q, dense ctx and xft


def _columns(base, dense_q, dense_ctx, xft, turn) -> np.ndarray:
    return np.hstack(
        [
            np.asarray(base, dtype=np.float64),
            en.group_features(dense_q, turn),
            en.group_features(dense_ctx, turn),
            en.group_features(xft, turn),
        ]
    )


class XencRanker:
    def __init__(self, trees: dict, xft_dirs: dict, meta: dict, dense: str = en.DENSE):
        self.trees, self.xft_dirs, self.meta, self.dense = trees, xft_dirs, meta, dense
        self._unit_vecs: dict = {}  # conv_id -> [U, d]: a server indexes the document once

    @property
    def models(self) -> dict:
        return self.trees

    def prepare(self, conv) -> None:
        """Embed `conv`'s units once. Called outside the selector's timed compute."""
        if conv.conv_id not in self._unit_vecs:
            self._unit_vecs[conv.conv_id] = en.embed([conv.system[a:b] for a, b in units(conv)], self.dense)

    def features(self, conv, t: int, last_answer: str | None) -> np.ndarray:
        if conv.benchmark not in self.trees:
            raise KeyError(f"no xenc ranker for benchmark {conv.benchmark!r}; have {sorted(self.trees)}")
        us = units(conv)
        if not us:
            raise ValueError(f"{conv.conv_id}: no document units to rank")
        self.prepare(conv)
        uv = self._unit_vecs[conv.conv_id]
        q = en.queries(conv, t, last_answer)
        qv = en.embed([en.DENSE_QUERY_PREFIX + q["q"], en.DENSE_QUERY_PREFIX + q["ctx"]], self.dense)
        text = [conv.system[a:b] for a, b in us]
        xft = en.cross_scores(self.xft_dirs[conv.benchmark], [q["tagged"]] * len(us), text)
        turn = [0] * len(us)
        return _columns(turn_features(conv, t, last_answer), uv @ qv[0], uv @ qv[1], xft, turn)

    def scores(self, conv, t: int, last_answer: str | None) -> np.ndarray:
        X = self.features(conv, t, last_answer)
        return self.trees[conv.benchmark].predict_proba(X)[:, 1]

    def rank(self, conv, t: int, last_answer: str | None) -> list[tuple[int, int]]:
        us, s = units(conv), self.scores(conv, t, last_answer)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rel = {b: str(Path(d).resolve().relative_to(path.parent.resolve())) for b, d in self.xft_dirs.items()}
        with open(path, "wb") as f:
            pickle.dump(
                {"trees": self.trees, "xft_dirs": rel, "meta": self.meta, "dense": self.dense,
                 "features": [*FEATURES, *COLUMNS[1:]]},
                f,
            )

    @classmethod
    def load(cls, path) -> XencRanker:
        path = Path(path)
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `save`
        if d.get("features") != [*FEATURES, *COLUMNS[1:]]:
            raise ValueError(f"{path}: written with a different feature list; refit it")
        dirs = {b: str(path.parent / r) for b, r in d["xft_dirs"].items()}
        for b, p in dirs.items():
            if not (Path(p) / "config.json").exists():
                raise FileNotFoundError(f"{path}: the fine-tuned cross-encoder for {b!r} is missing at {p}")
        return cls(d["trees"], dirs, d["meta"], d.get("dense", en.DENSE))


def fit(convs_by_bench: dict, out_dir, limit_a=1500, limit_b=1000, epochs: int = 2, seed: int = 0) -> XencRanker:
    """Per benchmark: fine-tune on part A (skipped if `out_dir/<bench>/xft` exists), fit the trees
    on part B's dense + fine-tuned features, exactly as evidence_neural's `trees_xft`."""
    import sklearn

    out_dir = Path(out_dir)
    trees, dirs, meta = {}, {}, {}
    for bench, train in convs_by_bench.items():
        A = en.capped([c for c in train if en.part(c.conv_id) == "A"], limit_a)
        B = en.capped([c for c in train if en.part(c.conv_id) == "B"], limit_b)
        dA, dB = en.collect(A), en.collect(B)
        ft = out_dir / bench / "xft"
        if not (ft / "config.json").exists():
            log.info("[xenc_ranker] %s: fine-tuning on part A (%d conversations)", bench, len(A))
            en.finetune(dA, ft, epochs=epochs, seed=seed)
        dn = en.dense_scores(dB)
        xf = en.xenc_scores(dB, str(ft), "tagged")
        X = _columns(dB["X"], dn["q"], dn["ctx"], xf, dB["turn"])
        trees[bench] = en._fit_trees(X, dB["y"], seed)
        dirs[bench] = str(ft)
        meta[bench] = {
            "A_conv": len(A), "B_conv": len(B), "A_rows": len(dA["y"]), "B_rows": len(dB["y"]),
            "epochs": epochs, "seed": seed, "sklearn": sklearn.__version__, "device": str(en.device()),
            "previous_answer_in_training": "gold", "previous_answer_live": "the history's own",
        }
        log.info("[xenc_ranker] %s: %s", bench, meta[bench])
    return XencRanker(trees, dirs, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", default=DEFAULT_PATH)
    f.add_argument("--benchmarks", default="convfinqa,coqa,quac")
    f.add_argument("--limit-a", type=int, default=1500)
    f.add_argument("--limit-b", type=int, default=1000)
    f.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark

    convs = {b: list(load_benchmark(b, split="train")) for b in args.benchmarks.split(",") if b}
    out = Path(args.out)
    ranker = fit(convs, out.parent, args.limit_a, args.limit_b, args.epochs, seed=0)
    ranker.save(out)
    log.info("[xenc_ranker] wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Note `test_live_features_match_the_offline_rows` builds the offline row from `collect` (gold previous answer) and calls `ranker.features` with that same gold answer: the comparison is about the feature code, not about which answer is used.

- [ ] **Step 4: Run the tests**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_xenc_ranker.py -q 2>&1 | tail -3`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
$PY -m ruff check kvroute/predict/xenc_ranker.py tests/test_xenc_ranker.py && $PY -m ruff format kvroute/predict/xenc_ranker.py tests/test_xenc_ranker.py
git add kvroute/predict/xenc_ranker.py tests/test_xenc_ranker.py
git commit -m "xenc_ranker: Wency's #3 (fine-tuned cross-encoder inside the trees), fitted once, served per turn"
```

---

### Task 4: `recompute_xenc` and "small and precise" in the labelling harness

**Files:**
- Modify: `kvroute/labels/run.py` (docstring block after `SPLIT_RE`; `LabelRunner.__init__`; new methods beside `attn_spans`; `_segment_spans_uncached`; `needs_evidence_model`; new `check_xenc_ranker` beside `check_attn_ranker`; `main()`)
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes (Task 3): `XencRanker.load(path)`, `.prepare(conv)`, `.rank(conv, t, last_answer)`, `.models`; `xenc_ranker.DEFAULT_PATH`. (Task 1): `_core_timer`, `segment_span`, `system_char_pos`, `shared_prefix_ids`, `_special_ids`, `selector_budget`, `_runs`, `needs_evidence_model`.
- Produces: conditions `recompute_xenc`, `recompute_precisexenc`, `recompute_precisetrees`; `LabelRunner(..., xenc_ranker=None, precise_top_units=2, precise_recent_tokens=64)`; `LabelRunner.xenc_spans(conv, hist_ids, history, turn_idx)`; `LabelRunner.precise_spans(conv, hist_ids, history, turn_idx, ranker: str)`; `needs_xenc_ranker(condition) -> bool`; `check_xenc_ranker(ranker, benchmarks) -> None`; config keys `xenc_ranker.path`, `precise.top_units`, `precise.recent_tokens`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_labels.py` (it already defines `needs_torch`, `runner_and_conv`, `_setup_evidence`, `_LastUnitModel`):

```python
# ------------------------------ recompute_xenc and "small and precise" (recompute_precise<ranker>)


class _XencStub:
    """A stand-in XencRanker: ranks the document's units in reverse; records calls."""

    def __init__(self):
        self.prepared, self.calls, self.models = [], [], {"stub": object()}

    def prepare(self, conv):
        self.prepared.append(conv.conv_id)

    def rank(self, conv, t, last_answer):
        from kvroute.predict.evidence import units

        self.calls.append((t, last_answer))
        return list(reversed(units(conv)))


def test_new_selector_conditions_are_valid_and_say_what_they_need():
    from kvroute.labels.run import needs_evidence_model, needs_xenc_ranker
    from kvroute.schema import is_translating_condition

    for c in ("recompute_xenc", "recompute_precisexenc", "recompute_precisetrees"):
        assert is_translating_condition(c)
    assert needs_xenc_ranker("recompute_xenc") and needs_xenc_ranker("recompute_precisexenc")
    assert not needs_xenc_ranker("recompute_precisetrees") and not needs_xenc_ranker("recompute_tail")
    assert needs_evidence_model("recompute_precisetrees") and not needs_evidence_model("recompute_precisexenc")


@needs_torch
def test_xenc_spans_fill_the_budget_from_the_rankers_top_unit_with_the_own_answer(runner_and_conv):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.xenc_ranker = stub = _XencStub()
    spans = runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    covered = [i for a, b in spans for i in range(a, b)]
    c0, c1 = units(conv)[-1]
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    assert len(covered) == 3 and all(i in top for i in covered)
    assert stub.calls == [(1, "revenue")], "the history's own previous answer, never gold"
    assert stub.prepared == [conv.conv_id]
    runner.xenc_ranker = None


@needs_torch
def test_xenc_needs_a_ranker(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.xenc_ranker = None
    with pytest.raises(RuntimeError, match="xenc_ranker"):
        runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)


@needs_torch
@pytest.mark.parametrize("name", ["precisexenc", "precisetrees"])
def test_precise_is_specials_plus_recent_plus_the_top_units(runner_and_conv, name):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.xenc_ranker = _XencStub()
    runner.evidence_model = _LastUnitModel()
    runner.precise_top_units, runner.precise_recent_tokens = 1, 3
    runner.selector_fraction = None
    floor = len(runner.shared_prefix_ids(conv)) or 1
    H = len(hist_ids)
    got = {i for a, b in runner.segment_spans(conv, hist_ids, history, name, turn_idx=1) for i in range(a, b)}
    special = {i for i in range(floor, H) if hist_ids[i] in runner._special_ids()}
    recent = set(range(H - 3, H))
    c0, c1 = units(conv)[-1]  # both stand-ins rank the last unit first
    doc_a, doc_b = runner.segment_span(conv, hist_ids, "system")
    top = {i for i in range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
           if max(doc_a, floor) <= i < doc_b}
    assert got == special | recent | top
    assert min(got) >= floor
    runner.xenc_ranker = runner.evidence_model = None


@needs_torch
def test_precise_ignores_the_percentage_budget(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.evidence_model = _LastUnitModel()
    runner.precise_top_units, runner.precise_recent_tokens = 1, 3
    runner.selector_fraction = None
    a = runner.segment_spans(conv, hist_ids, history, "precisetrees", turn_idx=1)
    runner._span_memo.clear()
    runner.selector_fraction = 0.9
    b = runner.segment_spans(conv, hist_ids, history, "precisetrees", turn_idx=1)
    assert a == b
    runner.selector_fraction = None
    runner.evidence_model = None


@needs_torch
def test_xenc_selector_ms_times_the_ranking_not_the_unit_embedding(runner_and_conv, monkeypatch):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.include_selector_time = True
    stub = _XencStub()
    clock = iter([0.0, 0.1, 0.105, 0.3])  # total start, ranking start, ranking end, total end (s)
    monkeypatch.setattr(runner, "_sync_clock", lambda: next(clock))
    runner.xenc_ranker = stub
    runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    key = (conv.conv_id, len(hist_ids), 1, "xenc", runner.shared_prefix_resident)
    assert runner._selector_core_ms[key] == pytest.approx(5.0)
    assert runner._selection_total_ms[key] == pytest.approx(300.0)
    runner.xenc_ranker = None


@needs_torch
def test_an_xenc_ranker_failure_is_a_skip_not_an_abort(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)

    class Broken(_XencStub):
        def rank(self, conv, t, last_answer):
            raise KeyError("no xenc ranker for benchmark 'stub'")

    runner.xenc_ranker = Broken()
    with pytest.raises(RuntimeError, match="xenc selector"):
        runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    runner.xenc_ranker = None


def test_check_xenc_ranker_refuses_a_missing_benchmark():
    from kvroute.labels.run import check_xenc_ranker

    class R:
        models = {"coqa": object()}

    check_xenc_ranker(R(), ["coqa"])
    with pytest.raises(SystemExit, match="quac"):
        check_xenc_ranker(R(), ["coqa", "quac"])
```

- [ ] **Step 2: Run them to verify they fail**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_labels.py -q -k "xenc or precise" 2>&1 | tail -3`
Expected: FAIL (`ImportError: cannot import name 'needs_xenc_ranker'`).

- [ ] **Step 3: Implement in `kvroute/labels/run.py`**

(a) Under `SPLIT_RE` / `needs_evidence_model`, add the docstring note and helpers, and extend `needs_evidence_model` to cover `precisetrees` (add `or p == "precisetrees"` to its `any(...)`):

```python
PRECISE_RE = re.compile(r"precise(xenc|trees)")
"""`recompute_precise<ranker>` (added 2026-12-03, "small and precise"): every special token of the
chat template + the last `precise_recent_tokens` history positions + the top `precise_top_units`
document units of the ranker (`xenc`: the cross-encoder inside the trees; `trees`: Audrey's evidence
model, as `predicted`). No percentage budget: the record's rebuilt share says what it came to.
`recompute_xenc` (added 2026-12-03) is `predicted` with the cross-encoder ranker (predict.xenc_ranker).
Neither reads an annotation or a gold answer of the labelled conversation."""


def needs_xenc_ranker(condition: str) -> bool:
    """True if `condition` ranks the document with the cross-encoder ranker."""
    parts = condition.removeprefix("recompute_").split("_") if condition.startswith("recompute_") else []
    return any(p in ("xenc", "precisexenc") for p in parts)
```

(b) `LabelRunner.__init__`: add keyword parameters `xenc_ranker=None, precise_top_units: int = 2, precise_recent_tokens: int = 64` after `include_selector_time`, and in the body:

```python
        # recompute_xenc / recompute_precisexenc's ranker (kvroute.predict.xenc_ranker.XencRanker).
        self.xenc_ranker = xenc_ranker
        # "small and precise": the top units and recent positions it rebuilds (PRECISE_RE).
        self.precise_top_units = int(precise_top_units)
        self.precise_recent_tokens = int(precise_recent_tokens)
```

(c) New methods, beside `attn_spans`:

```python
    @staticmethod
    def _last_assistant(history: list[dict]) -> str | None:
        return next(
            (m.get("content") for m in reversed(history) if isinstance(m, dict) and m.get("role") == "assistant"),
            None,
        )

    def _xenc_ranked(self, conv: Conversation, history: list[dict], turn_idx: int) -> list[tuple[int, int]]:
        """The cross-encoder ranker's units for this turn, best first. The document's unit embeddings
        are computed once per conversation outside the timed compute; the ranking is inside it."""
        if self.xenc_ranker is None:
            raise RuntimeError(f"{conv.conv_id}: recompute_xenc needs xenc_ranker.path")
        last = self._last_assistant(history)
        try:
            self.xenc_ranker.prepare(conv)
            with self._core_timer():
                return self.xenc_ranker.rank(conv, turn_idx, last)
        except (ValueError, KeyError, IndexError) as e:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: xenc selector: {e}") from e

    def _unit_positions(self, conv: Conversation, hist_ids: list[int], unit) -> list[int]:
        lo = len(self.shared_prefix_ids(conv)) or 1
        doc_a, doc_b = self.segment_span(conv, hist_ids, "system")
        a = self.system_char_pos(conv, hist_ids, unit[0])
        b = self.system_char_pos(conv, hist_ids, unit[1])
        return [i for i in range(a, b) if max(doc_a, lo) <= i < doc_b]

    def xenc_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int
    ) -> list[tuple[int, int]]:
        """[a, b) runs of the selector budget's worth of document positions the cross-encoder ranker
        ranks highest (`predicted` with predict.xenc_ranker in place of the trees)."""
        lo = len(self.shared_prefix_ids(conv)) or 1
        budget = self.selector_budget(len(hist_ids), lo)
        chosen: set[int] = set()
        for unit in self._xenc_ranked(conv, history, turn_idx):
            new = [i for i in self._unit_positions(conv, hist_ids, unit) if i not in chosen]
            chosen.update(new[: budget - len(chosen)])
            if len(chosen) >= budget:
                break
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no document units to rebuild")
        return _runs(sorted(chosen))

    def precise_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int, ranker: str
    ) -> list[tuple[int, int]]:
        """`recompute_precise<ranker>` (PRECISE_RE): special tokens + the last precise_recent_tokens
        positions + the ranker's top precise_top_units units. No percentage budget."""
        floor = len(self.shared_prefix_ids(conv)) or 1
        H = len(hist_ids)
        special = self._special_ids()
        chosen = {i for i in range(floor, H) if hist_ids[i] in special}
        chosen |= set(range(max(floor, H - self.precise_recent_tokens), H))
        if ranker == "xenc":
            ranked = self._xenc_ranked(conv, history, turn_idx)
        else:
            if self.evidence_model is None:
                raise RuntimeError(f"{conv.conv_id}: recompute_precisetrees needs evidence_model.path")
            with self._core_timer():
                ranked = self.evidence_model.rank(conv, turn_idx, self._last_assistant(history))
        for unit in ranked[: self.precise_top_units]:
            chosen.update(self._unit_positions(conv, hist_ids, unit))
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: nothing to recompute after the prefix")
        return _runs(sorted(chosen))
```

(d) In `_segment_spans_uncached`, before the `elif name in EVIDENCE_SEGMENTS:` branch:

```python
        elif name == "xenc":
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment 'xenc' needs the turn index")
            spans = self.xenc_spans(conv, hist_ids, history, turn_idx)
        elif m := PRECISE_RE.fullmatch(name):
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment {name!r} needs the turn index")
            spans = self.precise_spans(conv, hist_ids, history, turn_idx, m.group(1))
```

(e) Beside `check_attn_ranker`:

```python
def check_xenc_ranker(ranker, benchmarks) -> None:
    """Refuse to start if the cross-encoder ranker has no model for a benchmark being labelled."""
    missing = sorted(set(benchmarks) - set(ranker.models))
    if missing:
        raise SystemExit(f"recompute_xenc: the xenc ranker has no model for {missing}; it has {sorted(ranker.models)}")
```

(f) In `main()`, after the attn ranker block:

```python
    xenc_ranker = None
    if any(needs_xenc_ranker(c) for c in conditions):
        from kvroute.predict.xenc_ranker import DEFAULT_PATH as XR_PATH
        from kvroute.predict.xenc_ranker import XencRanker

        xr_path = cfg.get_path("xenc_ranker.path", XR_PATH)
        if not Path(xr_path).exists():
            raise SystemExit(
                f"recompute_xenc needs the ranker at {xr_path!r}; fit it with python -m kvroute.predict.xenc_ranker fit"
            )
        xenc_ranker = XencRanker.load(xr_path)
        log.info("[run] xenc ranker from %s (%s)", xr_path, xenc_ranker.meta)
        check_xenc_ranker(xenc_ranker, cfg["benchmarks"])
```

and pass to `LabelRunner(...)`:

```python
        xenc_ranker=xenc_ranker,
        precise_top_units=int(cfg.get_path("precise.top_units", 2)),
        precise_recent_tokens=int(cfg.get_path("precise.recent_tokens", 64)),
```

(g) Check that a failing selector is a `[skip]`: `run_turn` already logs a `RuntimeError` from `segment_spans` as `[skip]` (that is how `recompute_attn` failures behave); `_xenc_ranked` converts the ranker's errors into `RuntimeError`, so nothing more is needed. Confirm with `grep -n "except RuntimeError" kvroute/labels/run.py`.

- [ ] **Step 4: Run the tests**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_labels.py -q 2>&1 | tail -3`
Expected: all PASS, including the new ones and every existing selector test.

- [ ] **Step 5: Run the full suite, lint, commit**

```bash
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q 2>&1 | tail -3
$PY -m ruff check kvroute tests && $PY -m ruff format kvroute/labels/run.py tests/test_labels.py
git add kvroute/labels/run.py tests/test_labels.py
git commit -m "labels: recompute_xenc (the cross-encoder ranker) and recompute_precise<xenc|trees> (small and precise)"
```

---

### Task 5: The model archive manifest

**Files:**
- Create: `kvroute/manifest.py`
- Test: `tests/test_manifest.py`

**Interfaces:**
- Produces:
  - `write_manifest(root: Path, files: list[str], out: Path) -> dict` — `{"git_sha", "git_dirty", "created_utc", "versions": {...}, "files": {relpath: sha256}}`
  - `verify_manifest(root: Path, manifest: Path) -> list[str]` — list of problems (empty = OK)
  - CLI: `python -m kvroute.manifest write ROOT OUT FILE...` and `python -m kvroute.manifest verify ROOT MANIFEST` (exit 1 on any problem, printing each)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_manifest.py`:

```python
"""manifest: one archive of fitted models, checked on every pod before it labels."""

from __future__ import annotations

import json

from kvroute.manifest import verify_manifest, write_manifest


def _tree(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "m.pkl").write_bytes(b"model")
    (tmp_path / "b.bin").write_bytes(b"weights")
    return ["a/m.pkl", "b.bin"]


def test_a_written_manifest_verifies(tmp_path):
    files = _tree(tmp_path)
    m = write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    assert set(m["files"]) == set(files) and "git_sha" in m and "sklearn" in m["versions"]
    assert verify_manifest(tmp_path, tmp_path / "MANIFEST.json") == []


def test_a_changed_or_missing_file_is_caught(tmp_path):
    files = _tree(tmp_path)
    write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    (tmp_path / "b.bin").write_bytes(b"other")
    (tmp_path / "a" / "m.pkl").unlink()
    problems = verify_manifest(tmp_path, tmp_path / "MANIFEST.json")
    assert any("b.bin" in p and "checksum" in p for p in problems)
    assert any("a/m.pkl" in p and "missing" in p for p in problems)


def test_a_version_mismatch_is_caught(tmp_path):
    files = _tree(tmp_path)
    write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    m = json.loads((tmp_path / "MANIFEST.json").read_text())
    m["versions"]["sklearn"] = "0.0.1"
    (tmp_path / "MANIFEST.json").write_text(json.dumps(m))
    assert any("sklearn" in p for p in verify_manifest(tmp_path, tmp_path / "MANIFEST.json"))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_manifest.py -q 2>&1 | tail -3`
Expected: FAIL (`ModuleNotFoundError: No module named 'kvroute.manifest'`).

- [ ] **Step 3: Implement `kvroute/manifest.py`**

```python
"""A manifest for an archive of fitted models: a checksum per file, the git sha, and the library
versions that must match where the models are loaded (scikit-learn pickles do not travel across
versions). Written on the machine that fits; verified on every pod before it labels.

    python -m kvroute.manifest write ROOT OUT FILE...
    python -m kvroute.manifest verify ROOT MANIFEST
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PINNED = ("sklearn", "torch", "transformers", "numpy")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    out = {}
    for name in PINNED:
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    return out


def write_manifest(root: Path, files: list[str], out: Path) -> dict:
    from kvroute.provenance import git_dirty, git_sha

    root = Path(root)
    m = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": versions(),
        "files": {f: _sha256(root / f) for f in sorted(files)},
    }
    Path(out).write_text(json.dumps(m, indent=1) + "\n")
    return m


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    root, m = Path(root), json.loads(Path(manifest).read_text())
    problems = []
    for name, want in m.get("versions", {}).items():
        have = versions().get(name)
        if want != have:
            problems.append(f"version mismatch: {name} {have} here, {want} where the models were fitted")
    for rel, digest in m.get("files", {}).items():
        p = root / rel
        if not p.exists():
            problems.append(f"{rel}: missing")
        elif _sha256(p) != digest:
            problems.append(f"{rel}: checksum differs from the manifest")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "write":
        m = write_manifest(Path(argv[1]), argv[3:], Path(argv[2]))
        print(f"[manifest] {len(m['files'])} files, git {m['git_sha'][:7]} dirty={m['git_dirty']}")
        return 0
    if len(argv) == 3 and argv[0] == "verify":
        problems = verify_manifest(Path(argv[1]), Path(argv[2]))
        for p in problems:
            print(f"[manifest] {p}")
        print("[manifest] OK" if not problems else f"[manifest] {len(problems)} problem(s)")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

Check that `kvroute.provenance` exports `git_dirty`: `grep -n "def git_dirty\|def git_sha" kvroute/provenance.py`. If `git_dirty` is named differently (e.g. it is computed inside `run_meta`), use that function's name instead; do not add a second implementation.

- [ ] **Step 4: Run the tests**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_manifest.py -q 2>&1 | tail -3`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
$PY -m ruff check kvroute/manifest.py tests/test_manifest.py && $PY -m ruff format kvroute/manifest.py tests/test_manifest.py
git add kvroute/manifest.py tests/test_manifest.py
git commit -m "manifest: checksums, git sha and library versions for an archive of fitted models"
```

---

### Task 6: Run configs, the laptop fit script, and the pod and Mac scripts

**Files:**
- Create: `configs/labels_fulldev_convfinqa.yaml`, `configs/labels_fulldev_convqa.yaml`, `fit_fulldev_models.sh`, `runpod_fulldev.sh`, `fulldev_deploy.sh`, `fulldev_poll.sh`
- Test: `tests/test_configs.py` (one new test)

**Interfaces:**
- Consumes: Tasks 3–5 (`xenc_ranker fit`, `manifest write/verify`, the three new conditions).
- Produces: `fulldev_models.tgz` layout (relative to the repo root): `kvroute/data/predict/evidence_model.pkl`, `kvroute/data/predict/attn_ranker.pkl`, `kvroute/data/predict/xenc/xenc_ranker.pkl`, `kvroute/data/predict/xenc/<bench>/xft/*`, `kvroute/data/predict/MANIFEST.json`. Outputs on the pods: `kvroute/data/recompute/labels_fulldev_{convfinqa,convqa}.src.shard<i>of8.jsonl` (the name `shard_path` gives; confirm with `grep -n "def shard_path" -A8 kvroute/labels/run.py`).

- [ ] **Step 1: Write the failing config test**

Append to `tests/test_configs.py`:

```python
def test_fulldev_configs_run_the_ten_conditions_on_all_of_dev():
    from kvroute.config import load_config

    want = [
        "cold", "translated", "recompute_evidence", "recompute_tail", "recompute_predicted",
        "recompute_split25", "recompute_attn", "recompute_xenc", "recompute_precisexenc",
        "recompute_precisetrees",
    ]
    for name, benches in (("labels_fulldev_convfinqa", ["convfinqa"]), ("labels_fulldev_convqa", ["coqa", "quac"])):
        cfg = load_config(name)
        assert cfg["conditions"] == want and cfg["benchmarks"] == benches
        assert cfg["splits"] == ["dev"] and cfg.get_path("selector.fraction") == 0.2
        assert cfg.get_path("rebuild.single_pass") is True and cfg.get_path("timing.include_selector") is True
        assert cfg.get_path("precise.top_units") == 2 and cfg.get_path("precise.recent_tokens") == 64
        assert cfg["date_string"] == "26 Jul 2024"
```

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_configs.py -q -k fulldev 2>&1 | tail -3` → FAIL (config not found).

- [ ] **Step 2: Write the two configs**

`configs/labels_fulldev_convfinqa.yaml`:

```yaml
# Every selector on all of dev, 3B -> 8B (docs/superpowers/specs/2026-12-03-fulldev-selectors-design.md).
# Run sharded over 8 A40 pods (runpod_fulldev.sh); the models come from fit_fulldev_models.sh.
#
#   python -m kvroute.labels.run --config labels_fulldev_convfinqa --rollout src --split dev --shard i/8
defaults: base
benchmarks: [convfinqa]
pair: primary
translator_ckpt: kvroute/data/translators/primary_ridge_k8
conditions: [cold, translated, recompute_evidence, recompute_tail, recompute_predicted, recompute_split25,
             recompute_attn, recompute_xenc, recompute_precisexenc, recompute_precisetrees]
rebuild: {single_pass: true}
evidence_model: {path: kvroute/data/predict/evidence_model.pkl}   # from fit_fulldev_models.sh
attn_ranker: {path: kvroute/data/predict/attn_ranker.pkl}         # from fit_fulldev_models.sh
xenc_ranker: {path: kvroute/data/predict/xenc/xenc_ranker.pkl}    # from fit_fulldev_models.sh
selector: {fraction: 0.2}
precise: {top_units: 2, recent_tokens: 64}
date_string: "26 Jul 2024"
kl_tokens: 64
gold_tokens: 128
shared_prefix_resident: true
max_history_tokens: 32768
splits: [dev]
decode: {max_new_tokens: 128, temperature: 0.0}
probes: {positions: 64}
timing: {warmup: 2, repeats: 5, report: median, include_selector: true}
out: kvroute/data/recompute/labels_fulldev_convfinqa.jsonl
```

`configs/labels_fulldev_convqa.yaml`: identical except `benchmarks: [coqa, quac]`,
`decode: {max_new_tokens: 512, temperature: 0.0}`, the usage line's config name, and
`out: kvroute/data/recompute/labels_fulldev_convqa.jsonl`.

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_configs.py -q 2>&1 | tail -3` → all PASS.

- [ ] **Step 3: Write `fit_fulldev_models.sh` (laptop)**

```bash
#!/usr/bin/env bash
# Fit every model the full-dev run needs, once, on the laptop, and pack them with a manifest
# (spec D7). Run from a clean tree of fulldev-selectors. Needs the 3B train features in
# kvroute/data/evidence_3b/train (extracted 2026-12-02) and the staged benchmarks.
#
#   bash fit_fulldev_models.sh        # -> fulldev_models.tgz (copy it to every pod)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$HOME/venvs/kvroute/bin/python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"   # the first run downloads bge-small and MiniLM
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty tree: commit first"; exit 1; }
P=kvroute/data/predict
mkdir -p "$P" logs
echo "[fit] $(date '+%F %T') evidence model (Audrey's trees)"
"$PY" -m kvroute.predict.evidence_model fit > logs/fit_evidence_model.log 2>&1
echo "[fit] $(date '+%F %T') attn ranker (from the 3B train features)"
"$PY" -m kvroute.predict.attn_ranker fit > logs/fit_attn_ranker.log 2>&1
echo "[fit] $(date '+%F %T') xenc ranker (fine-tunes on part A, trees on part B)"
"$PY" -m kvroute.predict.xenc_ranker fit > logs/fit_xenc_ranker.log 2>&1
FILES=$(cd "$P" && find evidence_model.pkl attn_ranker.pkl xenc -type f | sort)
"$PY" -m kvroute.manifest write "$P" "$P/MANIFEST.json" $FILES
tar czf fulldev_models.tgz -C . "$P/MANIFEST.json" $(for f in $FILES; do echo "$P/$f"; done)
ls -la fulldev_models.tgz && tail -2 logs/fit_*.log
```

- [ ] **Step 4: Write `runpod_fulldev.sh` (one shard on one pod)**

```bash
#!/usr/bin/env bash
# One shard of the full-dev selector run on one A40 pod (spec section 4). Setup as CLAUDE.md
# "Pods: code and venv on /root"; fulldev_models.tgz unpacked at the repo root by fulldev_deploy.sh.
#
#   SHARD=3 bash runpod_fulldev.sh            # shard 3 of 8; SMOKE=1 on the first pod only
# Resumable: rerun the same command; finished records are skipped.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_fulldev.log) 2>&1
SHARD="${SHARD:?set SHARD=0..7}"; NSHARD="${NSHARD:-8}"; SMOKE="${SMOKE:-0}"
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
MAX_HOURS="${MAX_HOURS:-24}"
export HF_HUB_OFFLINE=1
# stop_pod and step: as runpod_rebuild.sh (keep them in step)
step() {
  local name=$1; shift
  echo "[fd] $(date '+%F %T')  start  $name"
  if "$@" >"logs/fd_$name.log" 2>&1; then echo "[fd] $(date '+%F %T')  done   $name"
  else local rc=$?; echo "[fd] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/fd_$name.log"; return "$rc"; fi
}
stop_pod() {
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  [[ -e logs/KEEP_POD ]] && { echo "[fd] logs/KEEP_POD: NOT stopping"; return 0; }
  echo "[fd] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID"; sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null || runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||
    echo "[fd] WARNING: could not stop the pod -- stop it from the console"
}
trap stop_pod EXIT
[[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$MAX_HOURS" != 0 ]] &&
  ( sleep $((MAX_HOURS * 3600)); echo "[fd] MAX_HOURS reached"; stop_pod ) &

echo "[fd] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) shard=$SHARD/$NSHARD smoke=$SMOKE"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A40 || { echo "[fd] not an A40: TTFTs would not compare"; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || echo "[fd] WARNING: dirty tree; records will say git_dirty: true"
python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b || exit 1
[[ -f kvroute/data/translators/primary_ridge_k8/ridge.json ]] || { echo "[fd] translator missing"; exit 1; }
python -m kvroute.manifest verify kvroute/data/predict kvroute/data/predict/MANIFEST.json ||
  { echo "[fd] the model archive does not verify -- nothing was run"; exit 1; }
step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || { echo "[fd] CPU tests fail here"; exit 1; }

if [[ "$SMOKE" == 1 ]]; then
  step smoke python -m kvroute.labels.run --config labels_fulldev_convfinqa --rollout src --split dev --dry-run ||
    { echo "[fd] smoke failed"; exit 1; }
  python - <<'PY' || { echo "[fd] stopping: the smoke check failed"; exit 1; }
import collections, glob, json
from kvroute.config import load_config
seen, sel = collections.Counter(), collections.defaultdict(list)
for p in glob.glob("kvroute/data/recompute/labels_fulldev_convfinqa.src*.dryrun.jsonl"):
    for line in open(p, encoding="utf-8"):
        o = json.loads(line)
        if "_meta" in o:
            continue
        seen[o["condition"]] += 1
        if o["condition"].startswith("recompute_") and o["condition"] != "recompute_evidence":
            sel[o["condition"]].append((o.get("features") or {}).get("selector_ms"))
print("[fd] smoke records per condition:", dict(sorted(seen.items())))
missing = [c for c in load_config("labels_fulldev_convfinqa")["conditions"] if not seen.get(c)]
nosel = [c for c, v in sel.items() if any(x is None for x in v)]
print("[fd] missing:", missing, "| no selector_ms:", nosel)
raise SystemExit(1 if missing or nosel else 0)
PY
fi

ok=1
step convfinqa python -m kvroute.labels.run --config labels_fulldev_convfinqa --rollout src --split dev --shard "$SHARD/$NSHARD" || ok=0
step convqa python -m kvroute.labels.run --config labels_fulldev_convqa --rollout src --split dev --shard "$SHARD/$NSHARD" || ok=0
echo "[fd] $(date '+%F %T')  end  shard=$SHARD (all steps ok: $ok)"
[[ "$ok" == 1 ]]
```

- [ ] **Step 5: Write the Mac scripts**

`fulldev_deploy.sh`:

```bash
#!/usr/bin/env bash
# From the Mac: put the code and the models on one pod and start its shard in tmux.
#   bash fulldev_deploy.sh <host> <port> <shard> [smoke]
# Expects on the Mac: /tmp/fulldev.bundle (git bundle create /tmp/fulldev.bundle fulldev-selectors)
# and fulldev_models.tgz at the repo root. On the pod: models staged in /workspace/hf (stage_models.sh)
# and the translator at /workspace/translators/primary_ridge_k8.
set -euo pipefail
HOST=$1 PORT=$2 SHARD=$3 SMOKE=${4:-0}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$PORT" -i "$HOME/.ssh/id_rsa" "root@$HOST")
SCP=(scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new -P "$PORT" -i "$HOME/.ssh/id_rsa")
"${SCP[@]}" /tmp/fulldev.bundle fulldev_models.tgz "root@$HOST:/workspace/"
"${SSH[@]}" bash -s -- "$SHARD" "$SMOKE" <<'POD'
set -euo pipefail
SHARD=$1 SMOKE=$2
cd /root
[[ -d CS2420project ]] || git clone -q -b fulldev-selectors /workspace/fulldev.bundle CS2420project
cd CS2420project && git fetch -q /workspace/fulldev.bundle fulldev-selectors && git checkout -q FETCH_HEAD
tar xzf /workspace/fulldev_models.tgz
mkdir -p /workspace/results/logs /workspace/results/recompute kvroute/data/translators
[[ -e logs ]] || ln -s /workspace/results/logs logs
[[ -e kvroute/data/recompute ]] || ln -s /workspace/results/recompute kvroute/data/recompute
[[ -e kvroute/data/translators/primary_ridge_k8 ]] || ln -s /workspace/translators/primary_ridge_k8 kvroute/data/translators/primary_ridge_k8
grep -qx logs .git/info/exclude || echo logs >> .git/info/exclude
[[ -d /root/venv ]] || HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh > /workspace/results/logs/setup.log 2>&1
tmux new -d -s fd "source /root/venv/bin/activate && export HF_HOME=/workspace/hf && SHARD=$SHARD SMOKE=$SMOKE bash runpod_fulldev.sh"
echo "started shard $SHARD (smoke=$SMOKE)"
POD
```

`fulldev_poll.sh`:

```bash
#!/usr/bin/env bash
# From the Mac: one line per pod, every POLL_S seconds, and copy finished shards home.
#   PODS="host1:port1 host2:port2 ..." bash fulldev_poll.sh      (pod k = shard k)
# Exits when every shard has logged "end"; prints a pod's FAILED lines as soon as they appear.
set -uo pipefail
POLL_S="${POLL_S:-600}"; DEST="${DEST:-$HOME/fulldev_results}"; mkdir -p "$DEST"
read -ra PODS <<< "${PODS:?set PODS}"
while true; do
  done_n=0
  for k in "${!PODS[@]}"; do
    IFS=: read -r host port <<< "${PODS[$k]}"
    SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$port" -i "$HOME/.ssh/id_rsa" "root@$host")
    last=$("${SSH[@]}" 'tail -1 /workspace/results/logs/runpod_fulldev.log; grep -h FAILED /workspace/results/logs/runpod_fulldev.log | tail -2' 2>&1)
    echo "$(date -u +%H:%MZ) shard $k: $last"
    if grep -q " end " <<< "$last"; then
      done_n=$((done_n + 1))
      rsync -a -e "ssh -o BatchMode=yes -p $port -i $HOME/.ssh/id_rsa" \
        "root@$host:/workspace/results/" "$DEST/shard$k/" 2>/dev/null
    fi
  done
  (( done_n == ${#PODS[@]} )) && { echo "all ${#PODS[@]} shards ended"; exit 0; }
  sleep "$POLL_S"
done
```

- [ ] **Step 6: Check the scripts and commit**

```bash
chmod +x fit_fulldev_models.sh runpod_fulldev.sh fulldev_deploy.sh fulldev_poll.sh
for f in fit_fulldev_models.sh runpod_fulldev.sh fulldev_deploy.sh fulldev_poll.sh; do bash -n "$f" && echo "$f ok"; done
grep -n "def shard_path" -A8 kvroute/labels/run.py   # confirm the per-shard output name used in the poller's rsync
grep -qx 'fulldev_models.tgz' .gitignore || echo 'fulldev_models.tgz' >> .gitignore
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q 2>&1 | tail -2
git add configs/labels_fulldev_*.yaml tests/test_configs.py fit_fulldev_models.sh runpod_fulldev.sh fulldev_deploy.sh fulldev_poll.sh .gitignore
git commit -m "fulldev: configs, the laptop fit script, the pod shard script and the Mac deploy/poll scripts"
```

---

### Task 7: Fit every model on the laptop and pack the archive (operational)

**Files:** none changed (outputs under `kvroute/data/predict/`, gitignored, and `fulldev_models.tgz`).

- [ ] **Step 1: Pre-checks**

```bash
cd /Users/katherine/CS2420project-fulldev
git status --porcelain --untracked-files=no            # must print nothing
ls kvroute/data/evidence_3b/train/*/ | head -3          # the 3B train features
```
If `kvroute/data/evidence_3b` is absent in this worktree, link the one from the probe worktree:
`ln -s /Users/katherine/CS2420project-3bprobe/kvroute/data/evidence_3b kvroute/data/evidence_3b`.
Likewise link the staged benchmarks if missing: `ls kvroute/data/bench/` (CoQA, QuAC parquet and ConvFinQA
JSON); copy or link from `/Users/katherine/CS2420project/kvroute/data/bench` or the probe worktree.

- [ ] **Step 2: Run the fit (expect ~1 h; the cross-encoder fine-tunes dominate)**

```bash
caffeinate -i bash fit_fulldev_models.sh
```
Expected: `fulldev_models.tgz` of a few hundred MB, `MANIFEST.json` with `git_dirty: false`, and each
`logs/fit_*.log` ending without a traceback. `logs/fit_xenc_ranker.log` prints per-benchmark sizes; they
should be near Wency's (A ≤ 1500 conversations, 1,040 on ConvFinQA; B = 1000).

- [ ] **Step 3: Sanity check the xenc ranker offline on a few dev conversations**

```bash
$PY - <<'EOF'
import kvroute.bench  # noqa
from kvroute.bench.base import load_benchmark
from kvroute.predict.evidence import _gold
from kvroute.predict.xenc_ranker import XencRanker
r = XencRanker.load("kvroute/data/predict/xenc/xenc_ranker.pkl")
for b in ("convfinqa", "coqa", "quac"):
    hits = n = 0
    for c in list(load_benchmark(b, split="dev"))[:40]:
        ev = c.meta.get("evidence") or []
        for t in range(1, c.n_turns):
            if t < len(ev) and ev[t]:
                top = r.rank(c, t, _gold(c, t - 1))[0]
                hits += any(top[0] < e1 and e0 < top[1] for e0, e1 in ev[t]); n += 1
    print(b, f"top-1 hit {hits/n:.2f} over {n} turns")
EOF
```
Expected: roughly Wency's offline top-1 (0.88 / 0.76 / 0.40). Far below that means a feature-order
mismatch: stop and debug before any pod is started.

---

### Task 8: Launch, watch, collect (operational, the night run)

- [ ] **Step 1: Bundle the code** — `git bundle create /tmp/fulldev.bundle fulldev-selectors`
- [ ] **Step 2: One network volume, 8 pods.** Create ONE Runpod network volume (~60 GB: 3B ~6 + 8B ~16 + benchmarks + translator + deploy files, with headroom for 8 shards' results) in a data center that has A40s, then create 8 A40 pods in that same data center, all attached to it at `/workspace`. Set `HF_TOKEN` as a pod environment variable on every pod (the account must have accepted the meta-llama licenses). Container disk ~60 GB each (code and `/root/venv` live there, per pod). Record `host:port` for each, in shard order. Shared and read-only to the shards: `/workspace/hf`, `/workspace/bench`, `/workspace/translators/primary_ridge_k8`, `/workspace/deploy/`.
- [ ] **Step 3: Stage once, then smoke on pod 0.** `bash fulldev_stage.sh <host0> <port0>` (rsyncs the translator from the Mac, uploads `/tmp/fulldev.bundle` and `fulldev_models.tgz` to `/workspace/deploy/` with a `SHA256SUMS` unless the pod's hashes already match, then stages the models and benchmarks on the pod and runs `kvroute.check_staged`; it must end `OK`). Then `bash fulldev_deploy.sh <host0> <port0> 0 1`, and watch `/workspace/results/shard0/logs/runpod_fulldev.log` until `fd_smoke` is done and the check prints no missing conditions and no missing `selector_ms`. A failure here stops the launch.
- [ ] **Step 4: The other 7** — `bash fulldev_deploy.sh <host_k> <port_k> k` for k = 1..7. Each deploy refuses unless `/workspace/deploy/SHA256SUMS` matches the Mac's files (rerun `fulldev_stage.sh` if the bundle changed), clones the bundle onto the pod's own `/root`, and links `logs -> /workspace/results/shard<k>/logs` and `kvroute/data/recompute -> /workspace/results/shard<k>/recompute`. A shard writes only under `/workspace/results/shard<k>/`.
- [ ] **Step 5: Watch** — `PODS="h0:p0 h1:p1 ... h7:p7" caffeinate -i bash fulldev_poll.sh` (in the background; every poll mirrors each reachable pod's `/workspace/results/shard<k>/` to `~/fulldev_results/shard<k>/`). Each shard is `RUNNING`, `DONE` (end line, all steps ok: 1), `FAILED` (end line, ok: 0) or `LOST` (unreachable for `LOST_AFTER` consecutive polls, default 18 = 3 h at POLL_S=600, so a laptop sleep or wifi drop does not end monitoring; whether or not it was ever reached). The poller exits when every shard is `DONE`, `FAILED` or `LOST` (status 1 if any failed or was lost), with a summary line listing each.
  - **Redeploy a failed shard** while its pod is still in the hold (its tmux session `fd` is up, the log's latest run has an end line): `REDEPLOY=1 bash fulldev_deploy.sh <host_k> <port_k> k`. It touches `logs/KEEP_POD` so the old run's stop is skipped, kills the session, waits for the old script to exit, unpacks, starts the shard again and only then removes `KEEP_POD`; resume skips every record already written. Without `REDEPLOY=1` the deploy refuses and says so; a shard still running (no end line after its last begin) is always refused. If the pod has already stopped itself, start it from the console and deploy normally (no session, so no `REDEPLOY` needed).
  - The poller follows a redeploy on its own: it re-reads each reachable pod's latest `begin` line every poll, and a new one puts a `DONE` / `FAILED` / `LOST` shard back to `RUNNING`; a `LOST` pod that answers again is classified afresh. A redeploy after the poller has exited needs the poller started again (it re-mirrors everything; rsync copies only what changed).
  - `MAX_HOURS` (default 24) kills only the labelling (or CPU-test) python, then logs the end line and holds `HOLD_MIN` like any other exit, so the poller still mirrors the shard before the pod stops.
  - Timing note for the report: for `recompute_precisexenc`, `selection_total_ms` excludes the per-conversation unit embedding. The units are embedded once per conversation, by the first xenc-ranked condition to run (`recompute_xenc`, listed before it in both configs, so its `selection_total_ms` on each conversation's first turn carries that cost; a resume that restarts mid-turn may shift it), and reused (a server indexes the document once). All ranker models are loaded and run once at startup (`XencRanker.warm`), so no model load lands in any turn's TTFT.
- [ ] **Step 6: Collect and report** (laptop). Check the poller's summary first: a `LOST` or `FAILED` shard that was not redeployed leaves its slice of dev unlabelled, so say so in the report (or redeploy it and rerun the poller before collecting).
```bash
R=~/fulldev_results
$PY -m kvroute.labels.rebuild "$R/shard*/recompute/labels_fulldev_*.src*.jsonl" --out results/fulldev_2026-12-04 \
  --compare recompute_tail:recompute_xenc --compare recompute_tail:recompute_attn --compare recompute_tail:recompute_split25 \
  --compare recompute_tail:recompute_predicted --compare recompute_xenc:recompute_precisexenc \
  --compare recompute_predicted:recompute_precisetrees --compare recompute_precisetrees:recompute_precisexenc \
  --compare recompute_xenc:recompute_evidence --compare translated:recompute_xenc
```
- [ ] **Step 7:** Katherine terminates the 8 pods once every shard is home.
