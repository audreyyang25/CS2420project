"""The live router: a policy's choices executed on real models, one turn at a time. Owner C.

route/simulate.py replays labelled records as if a turn's cost and quality did not depend on how
earlier turns were routed. This runs the same policies for real, so that assumption is measured
instead of stated:

    turn arrives -> the options the CACHE STATE allows -> policy.choose -> execute that handoff,
    timed -> decode -> the answer joins the history -> next turn

What is reused, so the live number and the simulated one differ only by the trajectory:
  decisions   route/policies.py, unchanged, on q-hat / l-hat / the latency fit from
              simulate.estimates (train conversations). `mtrouter*` policies call MTRouter's own
              estimator on the real messages (route/mtrouter.py).
  handoffs    labels/run.py::LabelRunner.build_target_cache, one runner per direction, both
              sharing one copy of each model.

What only exists here is the cache state. Each model keeps the KV cache of what it last processed
and the token ids that cache covers. When a turn arrives, the reusable part is the longest common
prefix of those ids and the new history's ids: exact, because a causal model's KV at a position
depends only on the tokens before it. So:

  stay on the previous model   `warm` when its cache covers the whole history; `resume_N` when the
                               re-rendered history differs from what it generated in its last N
                               tokens (the chat template re-tokenises the answer); `cold` if it
                               holds nothing
  switch                       `cold`, `translated`, `hybrid_N`, `text`, or `resume_N` when the
                               other model served an earlier turn and still holds a prefix

Three things a reader must know about the records (rollout = "live"):
  * A handoff runs ONCE, as it would when serving, so timings are single readings, not the median
    of repeats that labels/ records. `ttft_ms` is the handoff plus the first token; the policy's
    own decision time is in the trace (`decide_ms`), not in `ttft_ms`.
  * After `translated` / `hybrid_N` the target's cache holds translated KV for the history, and
    later `warm` turns continue from it: lossless only relative to that cache. `shadow_cold` runs
    an untimed cold prefill of the same history on the same model each turn, which gives
    `kl_cold_vs_cond` and `score_drop` on the live trajectory.
  * After `text` the target holds a cache of the summary prompt, not of the history, so the next
    turn finds nothing to reuse.

    python -m kvroute.route.live --config route_live
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass

import numpy as np

from kvroute.config import REPO, load_config
from kvroute.route import policies as P
from kvroute.route.estimates import LossModel
from kvroute.schema import CONDITION_RE, MODEL_RANK, TurnRecord

log = logging.getLogger("kvroute.route.live")


@dataclass
class Held:
    """What one model has resident: a KV cache and the token ids it covers."""

    cache: object
    ids: list[int]
    lossy: int = 0  # leading positions whose KV came through a translator, not this model


def cold_tail(cond: str) -> int:
    """N of `hybrid_N`: the tokens cold-prefilled after the translated prefix. 0 for `translated`."""
    m = CONDITION_RE.match(cond)
    return int(m.group("n")) if m and m.group("n") else 0


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class OnlineLoss(LossModel):
    """l-hat for a turn nobody has labelled: Part B's classifier applied to this turn's pre-commit
    features, where the simulator looks its prediction up. Falls back to the handoff's train base
    rate, as LossModel does, for a condition Part B has no model for."""

    def __init__(self, base: LossModel, predictor: dict | None, headline: dict | None):
        super().__init__(base.base, base.drop, base.per_turn)
        self.predictor, self.headline = predictor, headline or {}
        self.turn: dict | None = None  # set by the router: {"view": ..., "conv": ...}

    @classmethod
    def load(cls, base: LossModel, models_pkl) -> OnlineLoss:
        import pickle

        if models_pkl is None or not models_pkl.exists():
            return cls(base, None, None)
        blob = pickle.loads(models_pkl.read_bytes())  # written by predict/train.py on this project
        summary = json.loads((models_pkl.parent / "summary.json").read_text())
        head = {
            (e["pair"], e["condition"]): (e["feature_set"], e["kind"])
            for e in summary["results"]
            if e.get("headline")
        }
        return cls(base, blob, head)

    def p_safe(self, opt, key, use_predictor=True):
        from kvroute.labels.validate import pair_label
        from kvroute.predict.features import build_features, vectorise

        frm, to, cond = opt
        pick = self.headline.get((pair_label(frm, to), cond))
        if not (use_predictor and self.predictor and self.turn and pick):
            return super().p_safe(opt, key, use_predictor)
        entry = self.predictor["models"].get((pair_label(frm, to), cond, pick[0], pick[1], "clf"))
        if entry is None:
            return super().p_safe(opt, key, use_predictor)
        view = {**self.turn["view"], "src_model": frm, "tgt_model": to, "condition": cond}
        feats = build_features(view, self.predictor["feature_sets"][pick[0]], self.turn["conv"])
        X, _ = vectorise([feats], entry["columns"])
        return float(entry["model"].predict_proba(X)[0, 1])


class LiveRouter:
    """Two models, one policy, real caches.

    `runners[(frm, to)]` is the LabelRunner whose pair goes frm -> to; both directions are needed,
    and they must share model objects (see `load_runners`).
    """

    def __init__(
        self,
        runners: dict,
        policy,
        q,
        loss,
        latency,
        *,
        lam: float = 0.0,
        mu: float = 0.0,
        model_cost: dict | None = None,
        q_mt=None,
        handoffs=("cold", "translated", "hybrid_64", "hybrid_256", "text"),
        shadow_cold: bool = True,
        seed: int = 0,
        sha: str = "",
    ):
        if isinstance(policy, P.Oracle):
            raise ValueError("the oracle reads realised outcomes, which do not exist before a live turn")
        if policy.needs_mtrouter and q_mt is None:
            raise ValueError(f"policy {policy.name!r} needs MTRouter's estimator (config `mtrouter:`)")
        self.runners, self.policy = runners, policy
        self.q, self.loss, self.latency, self.q_mt = q, loss, latency, q_mt
        self.lam, self.mu, self.model_cost = lam, mu, model_cost or {}
        self.handoffs, self.shadow_cold = tuple(handoffs), shadow_cold
        self.seed, self.sha = seed, sha
        self.rng = np.random.default_rng(seed)
        slugs = sorted({m for pair in runners for m in pair}, key=lambda m: MODEL_RANK[m])
        if len(slugs) != 2 or set(runners) != {(slugs[0], slugs[1]), (slugs[1], slugs[0])}:
            raise ValueError(f"the live router needs both directions of one pair, got {sorted(runners)}")
        self.small, self.large = slugs
        self.trace: list[dict] = []

    # ---- plumbing ------------------------------------------------------------------------

    def other(self, m: str) -> str:
        return self.large if m == self.small else self.small

    def into(self, m: str):
        """The runner whose target is m: the one that can make m answer."""
        return self.runners[(self.other(m), m)]

    def _sync(self, runner) -> None:
        if runner.dev.type == "cuda":
            import torch

            torch.cuda.synchronize()

    # ---- options ---------------------------------------------------------------------------

    def options(self, prev: str, held: dict[str, Held], H: int, P_: int) -> list[P.Candidate]:
        """What the cache state allows. `warm` here means "stay": executed as warm, resume_N or
        cold depending on how much of the history the model's cache still covers."""
        other = self.other(prev)
        have = len(held[prev].ids) if prev in held else 0
        opts = [((prev, prev, "warm"), (H - have) + P_)]
        tr = self.runners[(prev, other)].tr
        for cond in self.handoffs:
            if cond == "cold":
                opts.append(((prev, other, cond), H + P_))
            elif cond == "text":
                opts.append(((prev, other, cond), P_))
            elif tr is not None and have > 0:  # translating: needs a translator and a source cache
                n = cold_tail(cond)
                if H - n >= 1:
                    opts.append(((prev, other, cond), n + P_))
        kept = len(held[other].ids) if other in held else 0
        if 0 < kept < H:
            opts.append(((prev, other, f"resume_{H - kept}"), (H - kept) + P_))
        out = []
        for opt, prefill in opts:
            est = self.latency.predict(opt, H, prefill)
            out.append(P.Candidate(opt, None, None, 0.0 if est is None else est, prefill))
        return out

    # ---- one turn --------------------------------------------------------------------------

    def execute(self, conv, t, history, hist_ids, prompt_ids, prev, to, cond, held, scorer):
        """Run one handoff for real. Returns (record, answer text); updates `held` in place."""
        import torch

        from kvroute.labels.run import _clamp_kl
        from kvroute.translate.pair import crop_cache

        runner = self.into(to) if prev == to else self.runners[(prev, to)]
        model = runner.pair.load("tgt")
        H, n_prompt = len(hist_ids), len(prompt_ids)
        translating = cond == "translated" or cond.startswith("hybrid_")
        tgt_cache = src_cache = None
        actual = cond
        if prev == to:
            have = len(held[to].ids) if to in held else 0
            actual = "warm" if have == H and H > 0 else (f"resume_{H - have}" if have >= 1 else "cold")
        if actual == "warm" or actual.startswith("resume_"):
            tgt_cache = held[to].cache
        topup = 0
        self._sync(runner)
        t0 = time.perf_counter()
        topup_ms = 0.0
        if translating:
            # The source must hold the whole history before its cache can be translated. It
            # generated the last answer itself, so only the template's re-tokenised tail is missing.
            src = held[prev]
            topup = H - len(src.ids)
            if topup > 0:
                _, src.cache, topup_ms = runner._prefill(
                    runner.pair.load("src"), hist_ids[len(src.ids) :], cache=src.cache, past_len=len(src.ids)
                )
                src.ids = list(hist_ids)
            src_cache = src.cache
        with torch.no_grad():
            logits, cache, past_len, (translate_ms, prefill_ms), _, prefill_tokens = (
                runner.build_target_cache(
                    actual, hist_ids, prompt_ids, src_cache, conv, t, history, tgt_history_cache=tgt_cache
                )
            )
            first = int(logits.argmax())
        self._sync(runner)
        ttft_ms = (time.perf_counter() - t0) * 1e3

        # ---- quality, untimed: the same history cold on the same model --------------------
        kl = cold_score = None
        if actual == "cold":
            kl = 0.0
        elif self.shadow_cold:
            cl, cc, _ = runner._prefill(model, hist_ids + prompt_ids)
            cold_ids, cold_text = runner._greedy(model, cl, cc, H + n_prompt, runner.max_new_tokens)
            forced = cold_ids[: runner.kl_tokens]
            cold_logp = runner._forced_logprobs(crop_cache(cc, H + n_prompt), H + n_prompt, cl, forced)
            del cc
            logp = runner._forced_logprobs(cache, past_len, logits, forced)
            crop_cache(cache, past_len)
            n = min(len(forced), cold_logp.shape[0], logp.shape[0])
            p = cold_logp[:n].exp()
            kl = _clamp_kl(float((p * (cold_logp[:n] - logp[:n])).sum(-1).mean()), actual, conv.conv_id, t)
            cold_score = scorer(conv, t, cold_text)

        ids, text = runner._greedy(model, logits, cache, past_len, runner.max_new_tokens)
        assert ids[0] == first
        score = scorer(conv, t, text)

        # ---- what the target now holds -------------------------------------------------------
        if cond == "text":
            held.pop(to, None)  # a cache of the summary prompt: no prefix of the real history
        else:
            covered = (hist_ids + prompt_ids + ids)[: cache.get_seq_length()]
            lossy = held[to].lossy if (to in held and tgt_cache is not None) else 0
            if translating:
                lossy = H - cold_tail(cond)
            held[to] = Held(cache, covered, lossy)

        own = actual == "warm" or actual.startswith("resume_")
        drop = None if (cold_score is None or score is None) else cold_score - score
        rec = TurnRecord(
            conv_id=conv.conv_id,
            benchmark=conv.benchmark,
            turn_idx=t,
            task_type=conv.task_type,
            history_tokens=H if t > 0 else 0,
            rollout="live",
            src_model=to if own else prev,  # the schema: warm / resume_N continue the target's own cache
            tgt_model=to,
            condition=actual,
            translator=runner.tr.name if translating else None,
            ttft_ms=ttft_ms,
            prefill_ms=prefill_ms,
            prefill_tokens=prefill_tokens,
            translate_ms=(translate_ms + topup_ms) if (translating or cond == "text") else 0.0,
            output=text,
            task_score=score,
            kl_cold_vs_cond=kl,
            score_drop=0.0 if (actual == "cold" and score is not None) else drop,
            score_reference="cold" if (actual == "cold" and score is not None) or drop is not None else None,
            features={
                "history_tokens": float(H),
                "turn_idx": float(t),
                "prompt_tokens": float(n_prompt),
                "switched": float(prev != to),
                "prev_rank": float(MODEL_RANK[prev]),
                "src_topup_tokens": float(topup),
                "cache_lossy_tokens": float(held[to].lossy if to in held else 0),
            },
            seed=self.seed,
            git_sha=self.sha,
        )
        return rec, text

    def run_conversation(self, conv, scorer) -> list[TurnRecord]:
        from kvroute.translate.pair import crop_cache

        held: dict[str, Held] = {}
        prev = self.large if self.policy.start_large else self.small
        history: list[dict] = []
        recs = []
        for t in range(conv.n_turns):
            hist_ids, prompt_ids = self.into(prev).split_prompt(conv, t, history)
            H = len(hist_ids)
            for m in list(held):  # keep only what is still a prefix of this turn's history
                h = held[m]
                n = common_prefix(h.ids, hist_ids)
                if n == 0:
                    del held[m]
                    continue
                crop_cache(h.cache, n)
                h.ids, h.lossy = h.ids[:n], min(h.lossy, n)
            key = (conv.benchmark, conv.conv_id, t)
            decide_ms, n_opts = 0.0, 1
            if t == 0:
                to, cond = prev, "cold"  # no history: nothing to hand off, nothing to decide
            else:
                t0 = time.perf_counter()
                cands = self.options(prev, held, H, len(prompt_ids))
                if isinstance(self.loss, OnlineLoss):
                    self.loss.turn = {"conv": conv, "view": self._view(conv, t, H, len(prompt_ids))}
                if self.q_mt is not None:
                    from kvroute.route.mtrouter import render_messages

                    said = {i: m["content"] for i, m in enumerate(history[1::2])}
                    if not self.q_mt.turn0_answer:
                        said.pop(0, None)  # the estimator was trained on histories without it
                    self.q_mt.set_live(key, render_messages(conv, t, said))
                ctx = P.Ctx(
                    key, H, prev, cands, self.q, self.loss, self.latency, self.lam, self.rng,
                    self.mu, self.model_cost, self.q_mt,
                )  # fmt: skip
                pick = self.policy.choose(ctx) or cands[0]
                decide_ms = (time.perf_counter() - t0) * 1e3
                (_, to, cond), n_opts = pick.opt, len(cands)
            rec, answer = self.execute(conv, t, history, hist_ids, prompt_ids, prev, to, cond, held, scorer)
            recs.append(rec)
            self.trace.append(
                {
                    "benchmark": conv.benchmark,
                    "conv_id": conv.conv_id,
                    "turn_idx": t,
                    "skipped": False,
                    "to": to,
                    "chosen": cond,
                    "condition": "resume" if rec.condition.startswith("resume_") else rec.condition,
                    "score": rec.task_score,
                    "cold_score": None if rec.score_drop is None else rec.task_score + rec.score_drop,
                    "ttft_ms": rec.ttft_ms,
                    "switched": to != prev,
                    "model_cost": self.model_cost.get(to, 0.0),
                    "decide_ms": decide_ms,
                    "n_options": n_opts,
                    "kl": rec.kl_cold_vs_cond,
                }
            )
            history = [*history, conv.user_turns[t], {"role": "assistant", "content": answer}]
            prev = to
        return recs

    @staticmethod
    def _view(conv, t, H, n_prompt) -> dict:
        return {
            "benchmark": conv.benchmark, "conv_id": conv.conv_id, "turn_idx": t,
            "task_type": conv.task_type, "history_tokens": H, "rollout": "src",
            "features": {"prompt_tokens": float(n_prompt)}, "probe": {},
        }  # fmt: skip


def summarise(router: LiveRouter, policy: str, lam, mu) -> list[dict]:
    """route_sim.csv's columns over the routed turns (turn 0 has no decision and is left out),
    plus what only a live run measures."""
    from kvroute.route.simulate import summarise as sim_rows

    turns = [t for t in router.trace if t["turn_idx"] > 0]
    rows = sim_rows(policy, lam, turns, router.large, mu)
    for r in rows:
        ts = [t for t in turns if r["benchmark"] in ("all", t["benchmark"])]
        kls = [t["kl"] for t in ts if t["kl"] is not None]
        drops = [t["cold_score"] - t["score"] for t in ts if t["cold_score"] is not None]
        r["mean_decide_ms"] = float(np.mean([t["decide_ms"] for t in ts])) if ts else None
        r["mean_kl_vs_cold"] = float(np.mean(kls)) if kls else None
        r["mean_score_drop_vs_cold"] = float(np.mean(drops)) if drops else None
    return rows


def load_runners(cfg) -> dict:
    """Both directions of the pair on ONE copy of each model: the down pair borrows the up pair's
    model objects, so nothing is loaded twice."""
    from kvroute.labels.run import LabelRunner
    from kvroute.translate.pair import ModelPair, resolve_pair
    from kvroute.translate.ridge import RidgeTranslator

    s, big = resolve_pair(cfg["pairs"]["up"])
    if resolve_pair(cfg["pairs"]["down"]) != (big, s):
        raise SystemExit(f"pairs.down must be the reverse of pairs.up ({s} -> {big})")
    up = ModelPair(s, big)
    down = ModelPair(big, s, load_models=False)
    down.src, down.src_codec, down.tgt, down.tgt_codec = up.tgt, up.tgt_codec, up.src, up.src_codec
    runners = {}
    for name, pair in (("up", up), ("down", down)):
        ckpt = (cfg.get("translators") or {}).get(name)
        tr = None
        if ckpt and (REPO / ckpt).exists():
            tr = RidgeTranslator.load(REPO / ckpt, device=pair.device).bind(pair)
        elif any(h == "translated" or h.startswith("hybrid_") for h in cfg["handoffs"]):
            log.warning(
                "[live] no translator for %s at %s: its translating handoffs are unavailable", name, ckpt
            )
        runners[(pair.src_slug, pair.tgt_slug)] = LabelRunner(
            pair,
            tr,
            max_new_tokens=cfg.get_path("decode.max_new_tokens", 512),
            kl_tokens=cfg.get("kl_tokens", 64),
            max_history_tokens=cfg.get("max_history_tokens"),
            shared_prefix_resident=bool(cfg.get("shared_prefix_resident")),
        )
    return runners


def main(argv=None) -> int:
    import torch

    from kvroute.labels.run import iter_conversations
    from kvroute.provenance import JsonlWriter, git_sha, read_jsonl, run_meta
    from kvroute.route.simulate import estimates

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="route_live")
    ap.add_argument("--policy", default=None, help="override the config's policy")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max conversations per benchmark")
    ap.add_argument("--jsonl", default=None, help="use the jsonl bench adapter on this file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    name = args.policy or cfg["policy"]
    lam = cfg["lam"] if args.lam is None else args.lam
    mu = cfg["mu"] if args.mu is None else args.mu
    (policy,) = P.build([name])
    seed = int(cfg["seed"])
    torch.manual_seed(seed)

    est = estimates(cfg)  # q-hat, l-hat and the latency fit: the simulator's, from train
    pkl = cfg.get("predictor")
    loss = OnlineLoss.load(est["loss"], (REPO / pkl) if pkl else None)
    if loss.predictor is None:
        log.warning("[live] no Part B models at %s: l-hat uses train base rates", pkl)
    q_mt = None
    if policy.needs_mtrouter:
        from kvroute.route import mtrouter

        q_mt = mtrouter.load(REPO / cfg["mtrouter"], fallback=est["q"], with_encoder=True)
    router = LiveRouter(
        load_runners(cfg), policy, est["q"], loss, est["latency"], lam=lam, mu=mu,
        model_cost=cfg.get("model_cost"), q_mt=q_mt, handoffs=cfg["handoffs"],
        shadow_cold=bool(cfg.get("shadow_cold", True)), seed=seed, sha=git_sha(),
    )  # fmt: skip

    out_dir = cfg.out_path()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"route_live.{name}.lam{lam:g}.mu{mu:g}"
    out = out_dir / f"{stem}.jsonl"
    meta = run_meta(
        f"{cfg.name}.yaml", cfg.sha256, seed,
        notes=f"route/live.py: policy={name} lambda={lam:g} mu={mu:g}; timing: single shot per handoff; "
        f"shadow_cold={router.shadow_cold}",
    )  # fmt: skip
    # A routed conversation is one unit: its turns depend on each other, so resume skips whole
    # conversations and a conversation's records are written only once it has finished.
    done = {(r.benchmark, r.conv_id) for r in read_jsonl(out)} if out.exists() else set()
    limit = args.limit or cfg.get("max_conversations_per_benchmark")
    with JsonlWriter(out, meta) as w:
        for conv, scorer in iter_conversations(
            cfg["benchmarks"], cfg.get("split", "test"), limit, args.jsonl, cfg.get("bench_kwargs")
        ):
            if (conv.benchmark, conv.conv_id) in done:
                continue
            for rec in router.run_conversation(conv, scorer):
                w.write(rec)
            log.info("[live] %s/%s: %d turns", conv.benchmark, conv.conv_id, conv.n_turns)
    rows = summarise(router, name, lam, mu)
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"meta": meta.model_dump(), "rows": rows, "turns": router.trace}, indent=1)
    )
    for r in rows:
        log.info("[live] %s", {k: v for k, v in r.items() if v is not None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
