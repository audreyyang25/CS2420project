"""MTRouter's own estimator and decision rule, retrained on our records. Adapter only.

MTRouter (Zhang et al., ACL 2026, arXiv 2604.23530) routes per turn with a learned outcome
estimator s-hat(history, model) and picks argmax over models. Its official code is vendored
unmodified in `third_party_mtrouter/` (see the README there for the commit and what was left out).
This module is everything of ours that touches it, so a difference between `mtrouter` and `ours`
is not a difference between two reimplementations:

  upstream, called as is   NeuralQFunction (estimator, predict, save/load), ModelEncoder,
                           HistoryEncoder + its history segmentation, GreedyPolicy (the argmax)
  ours, and stated         * the training loop: upstream's script is tied to its trajectory files,
                             so `train` repeats its recipe (HPARAMS, copied from upstream's
                             training.yaml) on precomputed embeddings via `forward_precomputed`
                           * the target: a model's task score ON THIS TURN. Upstream regresses the
                             episode's terminal score; CoQA and QuAC score every turn and have no
                             terminal score
                           * the data: single-model rollouts in both directions of a pair. Upstream
                             also collects uniform-random-router trajectories; we have none
                           * the input shape: `render_messages` puts the system message (passage and
                             instructions) where upstream's segmenter looks for the task, because it
                             drops system messages
                           * the pool: three local Llamas with relative prices, not six API models

What cannot be reused is upstream's episode loop: a "switch" there re-sends the whole message list
as text through litellm. Handoff execution and timing are ours (labels/run.py, route/live.py).

The label records hold no turn-0 answer (labels/ writes no record for turn 0), so a history
reconstructed from records lacks the first assistant message. `meta.json` records
`turn0_answer: false` in that case and route/live.py then renders its histories the same way.

    python -m kvroute.route.mtrouter --config route_mtrouter     # embeds on the GPU if there is one
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.config import REPO, load_config

log = logging.getLogger("kvroute.route.mtrouter")

VENDOR = REPO / "third_party_mtrouter" / "src"
VENDOR_COMMIT = "ee9e4573a128c3e54aa8c83800318bfb783c4dfe"

#: upstream's config/research/training.yaml at VENDOR_COMMIT (and the paper's section 4.1)
HPARAMS = {
    "epochs": 100,
    "batch_size": 64,
    "lr": 1.0e-3,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "min_lr": 1.0e-5,
    "early_stop": 3,
    "val_ratio": 0.1,
    "hidden_dims": [256, 256],
    "dropout": 0.1,
    "encoder": "Qwen/Qwen3-Embedding-0.6B",
    "max_tokens": 8192,
    "min_recent_turns": 1,
}
#: ModelEncoder metadata the Llama 3.x pool shares; prices come from the config's `model_cost`
POOL_DEFAULTS = {"max_input_tokens": 131072, "max_output_tokens": 4096, "knowledge_cutoff": "2023-12-01"}

EmbKey = tuple[str, str, int, str]  # (benchmark, conv_id, turn_idx, model that wrote the history)


def vendor() -> types.SimpleNamespace:
    """Upstream's modules. `learned.py` imports its litellm agent stack's BaseRouter at module
    level only to subclass it in a router we do not use, so that one name is stubbed."""
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    if "miniagenticrouter.routers.base" not in sys.modules:
        pkg = types.ModuleType("miniagenticrouter.routers")
        pkg.__path__ = []
        base = types.ModuleType("miniagenticrouter.routers.base")
        base.BaseRouter = type("BaseRouter", (), {})
        sys.modules.setdefault("miniagenticrouter.routers", pkg)
        sys.modules["miniagenticrouter.routers.base"] = base
    from miniagenticrouter.research.routers.policies import GreedyPolicy
    from miniagenticrouter.research.training import encoders, model_encoder, q_network

    return types.SimpleNamespace(
        GreedyPolicy=GreedyPolicy,
        NeuralQFunction=q_network.NeuralQFunction,
        NeuralQFunctionConfig=q_network.NeuralQFunctionConfig,
        QNetworkConfig=q_network.QNetworkConfig,
        ModelEncoder=model_encoder.ModelEncoder,
        HistoryEncoder=encoders.HistoryEncoder,
        HistoryEncoderConfig=encoders.HistoryEncoderConfig,
    )


# ------------------------------------------------------------------------------------ inputs


def render_messages(conv, turn_idx: int, answers: dict[int, str]) -> list[dict]:
    """Turn `turn_idx`'s decision input in the message shape upstream's segmenter parses.

    Upstream skips system messages and reads the task from `<task_description>` in the first user
    message and the opening observation from `<initial_observation>`; later messages are context.
    So the passage and instructions go in the first tag and question 0 in the second. `answers`
    maps an earlier turn to the assistant's reply; a missing turn is left out.
    """
    q = [m["content"] for m in conv.user_turns]
    first = (
        f"<task_description>{conv.system or ''}</task_description>\n"
        f"<initial_observation>{q[0]}</initial_observation>"
    )
    msgs = [{"role": "user", "content": first}]
    for i in range(turn_idx):
        if answers.get(i) is not None:
            msgs.append({"role": "assistant", "content": answers[i]})
        msgs.append({"role": "user", "content": q[i + 1]})
    return msgs


def read_trajectories(paths: list[str]):
    """From label records: each model's own answers, and every cold score by who wrote the history.

    answers[(bench, conv, m)][t]         m's reply at turn t on its own trajectory (tgt rollout)
    scores[(bench, conv, t, hist, m)]    m's cold task score at turn t on a history `hist` wrote
    """
    from kvroute.provenance import read_jsonl

    answers: dict[tuple, dict[int, str]] = defaultdict(dict)
    scores: dict[tuple, float] = {}
    for p in paths:
        for r in read_jsonl(p):
            hist = r.tgt_model if r.rollout == "tgt" else r.src_model
            own = answers[(r.benchmark, r.conv_id, r.tgt_model)]
            usable = r.rollout == "tgt" and r.output is not None and r.condition in ("cold", "warm")
            if usable and (r.condition == "cold" or r.turn_idx not in own):
                own[r.turn_idx] = r.output
            if r.condition == "cold" and r.task_score is not None:
                scores[(r.benchmark, r.conv_id, r.turn_idx, hist, r.tgt_model)] = r.task_score
    return dict(answers), scores


def history_answers(answers: dict, bench: str, conv_id: str, t: int, hist: str) -> dict[int, str] | None:
    """`hist`'s replies before turn t, or None when one is missing (turn 0 is never recorded)."""
    own = answers.get((bench, conv_id, hist), {})
    if any(i not in own for i in range(1, t)):
        return None
    return {i: own[i] for i in range(t) if i in own}


def pool_metadata(models: list[str], model_cost: dict, overrides: dict | None = None) -> dict:
    """The `custom_models.yaml` entries upstream's ModelEncoder reads, for our pool."""
    pool = {}
    for m in models:
        price = float(model_cost.get(m, 1.0))
        pool[m] = {
            **POOL_DEFAULTS,
            "input_cost_per_million": price,
            "output_cost_per_million": price,
            **((overrides or {}).get(m) or {}),
        }
    return pool


# --------------------------------------------------------------------------------- estimator


def _absent_encoder(dim: int):
    """Stands in for the history encoder where embeddings are precomputed (the simulator):
    NeuralQFunction would otherwise load Qwen3-Embedding just to read its width."""
    import torch.nn as nn

    class Absent(nn.Module):
        encoder = None
        output_dim = dim

        def forward(self, *a, **kw):
            raise RuntimeError("this MTRouter estimator was loaded without its history encoder")

        forward_batch = forward

    return Absent()


def history_encoder(hp: dict = HPARAMS, device=None):
    """Upstream's frozen history encoder, with the paper's token budget."""
    import torch

    v = vendor()
    enc = v.HistoryEncoder(
        v.HistoryEncoderConfig(
            model_name=hp["encoder"], max_tokens=hp["max_tokens"], min_recent_turns=hp["min_recent_turns"]
        )
    )
    return enc.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


def build_qf(models: list[str], pool: dict, encoder, hp: dict = HPARAMS):
    v = vendor()
    cfg = v.NeuralQFunctionConfig(
        q_network_config=v.QNetworkConfig(hidden_dims=list(hp["hidden_dims"]), dropout=hp["dropout"])
    )
    return v.NeuralQFunction(
        model_names=list(models),
        config=cfg,
        history_encoder=encoder,
        model_encoder=v.ModelEncoder(model_names=list(models), custom_models_config=pool),
    )


def embed(encoder, batch_messages: list[list[dict]], batch_size: int = 8) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(batch_messages), batch_size):
            out.append(encoder.forward_batch(batch_messages[i : i + batch_size]).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, encoder.output_dim), dtype=np.float32)


def train(samples: list[tuple], emb: dict[EmbKey, np.ndarray], qf, seed: int = 0, hp: dict = HPARAMS):
    """Upstream's recipe on (history embedding, model) -> this turn's score: MSE plus the
    residual-embedding L2, AdamW, cosine schedule, gradient clipping, early stopping on a held-out
    tenth. `samples` are (emb_key, model_idx, y); the held-out tenth is whole conversations, which
    is our convention (turns of one conversation are not independent).
    """
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    convs = sorted({k[:2] for k, _, _ in samples})
    held = {convs[i] for i in rng.permutation(len(convs))[: round(hp["val_ratio"] * len(convs))]}

    def tensors(rows):
        X = torch.tensor(np.stack([emb[k] for k, _, _ in rows]), dtype=torch.float32)
        return X, [i for _, i, _ in rows], torch.tensor([y for _, _, y in rows], dtype=torch.float32)

    fit_rows = [s for s in samples if s[0][:2] not in held]
    val_rows = [s for s in samples if s[0][:2] in held]
    Xf, If, Yf = tensors(fit_rows)
    val = tensors(val_rows) if val_rows else None
    params = [p for p in qf.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"], eta_min=hp["min_lr"])
    best, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(hp["epochs"]):
        qf.train()
        order = torch.tensor(rng.permutation(len(fit_rows)))
        total = 0.0
        for i in range(0, len(order), hp["batch_size"]):
            b = order[i : i + hp["batch_size"]]
            pred = qf.forward_precomputed(Xf[b], [If[j] for j in b.tolist()])
            loss = F.mse_loss(pred, Yf[b].to(pred.device)) + qf.get_regularization_loss()
            opt.zero_grad()
            loss.backward()
            if hp["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(params, hp["grad_clip"])
            opt.step()
            total += float(loss.detach()) * len(b)
        sched.step()
        train_loss = total / max(len(fit_rows), 1)
        monitored = train_loss
        if val is not None:
            qf.eval()
            with torch.no_grad():
                pv = qf.forward_precomputed(val[0], val[1])
                monitored = float(F.mse_loss(pv, val[2].to(pv.device)))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mse": monitored if val else None})
        if monitored < best - 1e-9:
            best, stale = monitored, 0
            best_state = {k: v.detach().clone() for k, v in qf.state_dict().items()}
        else:
            stale += 1
            if hp["early_stop"] and stale >= hp["early_stop"]:
                break
    if best_state is not None:
        qf.load_state_dict(best_state)
    qf.eval()
    return {"n_fit": len(fit_rows), "n_val": len(val_rows), "best": best, "epochs": history}


class MTRouterQ:
    """The trained estimator behind the two interfaces route/ needs.

    Simulator: `predict(m, key, history, frm)` scores from the stored embedding of this turn's
    history as model `frm` wrote it. Live: `set_live(key, messages)` runs upstream's own `predict`
    on the real messages. `greedy` is upstream's decision rule on either.
    """

    def __init__(self, qf, models: list[str], emb: dict | None = None, fallback=None, turn0_answer=True):
        self.qf, self.models, self.emb = qf, list(models), emb or {}
        self.fallback, self.turn0_answer = fallback, turn0_answer
        self._q: dict[tuple, np.ndarray] = {}
        self.misses = 0
        self._policy = vendor().GreedyPolicy()

    def set_live(self, key: tuple, messages: list[dict]) -> np.ndarray:
        self._q = {(key, None): self.qf.predict(messages, self.models)}
        return self._q[(key, None)]

    def all_q(self, key: tuple, frm: str | None) -> np.ndarray | None:
        """Scores for every pool model at this turn, or None when the history was never embedded."""
        if (key, None) in self._q:
            return self._q[(key, None)]
        if (key, frm) not in self._q:
            import torch

            e = self.emb.get((*key, frm))
            if e is None:  # the same turn on a history another model wrote: path independence
                e = next((self.emb[(*key, m)] for m in self.models if (*key, m) in self.emb), None)
            if e is None:
                return None
            self.qf.eval()
            with torch.no_grad():
                x = torch.tensor(e, dtype=torch.float32).unsqueeze(0).expand(len(self.models), -1)
                q = self.qf.forward_precomputed(x, list(range(len(self.models))))
            self._q[(key, frm)] = q.cpu().numpy()
        return self._q[(key, frm)]

    def predict(self, m: str, key: tuple, history: int, frm: str | None = None) -> float:
        q = self.all_q(key, frm)
        if q is None or m not in self.models:
            self.misses += 1
            return self.fallback.predict(m, key, history) if self.fallback is not None else 0.0
        return float(q[self.models.index(m)])

    def greedy(self, key: tuple, frm: str | None, available: list[str]) -> str | None:
        """Upstream's GreedyPolicy over the models that can answer this turn."""
        q = self.all_q(key, frm)
        idx = [self.models.index(m) for m in available if m in self.models]
        if q is None or not idx:
            return None
        return self.models[self._policy.select(q, idx)]


# ------------------------------------------------------------------------------- persistence


def save(out: Path, qf, emb: dict[EmbKey, np.ndarray], meta: dict) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    qf.save(out / "q.pt")  # upstream's checkpoint format: trainable weights + model_names
    keys = sorted(emb)
    mat = np.stack([emb[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)
    torch.save({"keys": [list(k) for k in keys], "emb": torch.tensor(mat)}, out / "embeddings.pt")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def load(path: Path, fallback=None, with_encoder: bool = False, encoder=None) -> MTRouterQ:
    """`with_encoder` loads Qwen3-Embedding for live decisions; the simulator does not need it."""
    import torch

    meta = json.loads((path / "meta.json").read_text())
    if encoder is None:
        encoder = history_encoder(meta["hparams"]) if with_encoder else _absent_encoder(meta["state_dim"])
    qf = build_qf(meta["models"], meta["pool"], encoder, meta["hparams"])
    qf.load(path / "q.pt")
    qf.eval()
    emb = {}
    if (path / "embeddings.pt").exists():
        blob = torch.load(path / "embeddings.pt", map_location="cpu", weights_only=True)
        emb = {
            (b, c, int(t), m): e.numpy() for (b, c, t, m), e in zip(blob["keys"], blob["emb"], strict=True)
        }
    return MTRouterQ(qf, meta["models"], emb, fallback, meta.get("turn0_answer", True))


def fit_from_records(
    paths: list[str], convs: dict, train_ids: dict[str, set], models: list[str], model_cost: dict,
    encoder, seed: int = 0, hp: dict = HPARAMS, pool_overrides: dict | None = None,
):  # fmt: skip
    """Embed every reconstructable history, train on the `train_ids` conversations.

    Returns (qf, embeddings, meta). Embedding is label-free, so dev and test histories are embedded
    too: that is what the simulator scores from.
    """
    answers, scores = read_trajectories(paths)
    keys: list[EmbKey] = []
    msgs = []
    for bench, conv_id, t, hist in sorted({k[:4] for k in scores}):
        conv = convs.get((bench, conv_id))
        prior = history_answers(answers, bench, conv_id, t, hist)
        if conv is None or prior is None or hist not in models:
            continue
        keys.append((bench, conv_id, t, hist))
        msgs.append(render_messages(conv, t, prior))
    if not keys:
        raise SystemExit(
            "MTRouter: no history could be rebuilt. It needs each model's own answers, i.e. the "
            "`tgt` rollout of both directions of the pair, and the benchmark conversations."
        )
    emb = dict(zip(keys, embed(encoder, msgs), strict=True))
    samples = [
        ((b, c, t, hist), models.index(m), float(y))
        for (b, c, t, hist, m), y in sorted(scores.items())
        if (b, c, t, hist) in emb and m in models and c in train_ids.get(b, set())
    ]
    if not samples:
        raise SystemExit("MTRouter: no training-split turn has both a rebuilt history and a cold score")
    pool = pool_metadata(models, model_cost, pool_overrides)
    qf = build_qf(models, pool, encoder, hp)
    report = train(samples, emb, qf, seed, hp)
    turn0 = any(0 in a for a in answers.values())
    by_hist = {m: sum(1 for k in keys if k[3] == m) for m in models}
    meta = {
        "vendor_commit": VENDOR_COMMIT,
        "models": list(models),
        "pool": pool,
        "hparams": dict(hp),
        "state_dim": int(encoder.output_dim),
        "target": "task score of the answering model on this turn (cold), not a terminal score",
        "turn0_answer": turn0,
        "n_histories": len(keys),
        "histories_by_model": by_hist,
        "n_samples": len(samples),
        "train": report,
    }
    for m, n in by_hist.items():
        if n == 0:
            log.warning("MTRouter: no history written by %s could be rebuilt (its tgt rollout is missing)", m)
    return qf, emb, meta


def main(argv=None) -> int:
    from kvroute.bench.splits import load_split
    from kvroute.predict.train import load_conversations
    from kvroute.provenance import run_meta
    from kvroute.route.table import record_paths
    from kvroute.schema import MODEL_RANK

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="route_mtrouter")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    models = sorted(cfg["models"], key=lambda m: MODEL_RANK[m])
    paths = record_paths([p if p.startswith("/") else str(REPO / p) for p in cfg["records"]])
    if not paths:
        raise SystemExit(f"no record files matched {cfg['records']}")
    benches = {k[0] for k in read_trajectories(paths)[1]}
    splits_dir = REPO / cfg.get("splits_dir", "splits")
    train_ids = {b: load_split(b, cfg.get("fit_split", "train"), splits_dir) or set() for b in benches}
    hp = {**HPARAMS, **(cfg.get("hparams") or {})}
    qf, emb, meta = fit_from_records(
        paths, load_conversations(benches), train_ids, models, cfg.get("model_cost") or {},
        history_encoder(hp), seed, hp, cfg.get("pool"),
    )  # fmt: skip
    meta["meta"] = run_meta(cfg.name, cfg.sha256, seed, notes="route/mtrouter.py").model_dump()
    meta["sources"] = paths
    out = cfg.out_path()
    save(out, qf, emb, meta)
    r = meta["train"]
    log.info(
        "MTRouter estimator: %d samples (%d held out), best held-out MSE %.4f, %d epochs -> %s",
        meta["n_samples"], r["n_val"], r["best"], len(r["epochs"]), out,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
