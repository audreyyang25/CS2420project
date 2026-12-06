"""RaReCache's token selector (Sarkar et al. 2026, arXiv 2610.11358, Sec. 3.2), reimplemented.

    python -m kvroute.translate.rare --config labels_rare_convfinqa          # fit the basis (GPU)
    python -m kvroute.translate.rare --config labels_rare_convfinqa --check  # fidelity checks

Written 2026-12-01 to compare their selector with ours (recency `hybrid_N`, BM25
`recompute_retrieved`) on multi-turn benchmarks. Their code is not released ("will be made
publicly available"), so this follows the paper's description; where it is ambiguous, the choice
made here is stated, and `--check` tests two properties the paper reports.

**The score.** RaReCache uses the same closed-form ridge map as this project (Heo et al.), and on
the same pair (Llama 3.2 3B -> 3.1 8B, K = 8, lambda = 0.01). For every target layer and kind (K,
V), take the eigenvectors of the covariance of the map's PREDICTIONS on calibration data and keep
the top r = 128: the "well-described subspace". A token's reduced-rank prediction keeps only its
component in that subspace, with the bias refit (reduced-rank regression, Izenman 1975), and its
score is the squared distance between the full and the reduced-rank prediction, summed over
layers and K/V. With the refit bias that distance is exactly the part of the CENTRED prediction
outside the subspace:

    s_i = sum over (layer, kind) of || (y_i - mu) - (y_i - mu) V V^T ||^2

where `mu` is the mean calibration prediction and `V` the [width, r] basis. The highest-scoring
tokens are where the map strays from what it usually predicts, which the paper argues is where it
is least reliable; they are recomputed by the target. The score needs no target forward pass: `mu`
and `V` come once from calibration, and the score from the translation itself.

**Choices made here** (the paper's description leaves them open, or our pipeline forces them):
- Keys are scored in content space, before the target's RoPE, where the map is fitted and where
  its predictions have one distribution across positions.
- The basis is fitted either on the map's own calibration texts (`rare.calib: ultrachat`, the
  default: the chat-formatted UltraChat file the 3B -> 8B ridge was fitted on), or, as the paper does
  (Sec. 3.2 and 4.1: the basis comes from the task's training subset), on each benchmark's own
  **train** conversations (`rare.calib: task`): one basis per benchmark, under `<rare.basis>/<bench>/`,
  from the gold histories rendered as labelling renders them. The paper also calibrates its MAP per
  task; ours stays one map for every benchmark, so `task` matches the paper's basis, not its map.
- Positions the target already holds exactly are never chosen: position 0 (the target's own BOS)
  and the resident shared prefix. The paper reports 0.23% of its picks there.
- Each (layer, kind) contributes its raw squared distance, unnormalised, as the paper's sum does.

`--check` reports, on dev histories: the share of the chosen budget that falls on chat-template
special tokens (which the paper says score near zero because they recur in calibration, and which
recomputing recovered 6 points on ConvFinQA in our rebuild study), the overlap between two
layers' own top-30% sets (the paper's text: 0.87), and each layer's agreement with the shared
(summed) top-30% set, the measure of the paper's appendix figure (0.86-0.97 per layer).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import torch

log = logging.getLogger("kvroute.translate.rare")

KINDS = ("K", "V")
DEFAULT_R = 128
BASIS_FILE = "rare_basis.safetensors"


@dataclass
class RareBasis:
    """Per (kind, target layer): the mean calibration prediction `mu` [width] and the top-r
    eigenvectors `V` [width, r] of the prediction covariance."""

    mu: dict  # kind -> [L_t] of [width]
    V: dict  # kind -> [L_t] of [width, r]
    meta: dict

    @property
    def r(self) -> int:
        return int(self.V["K"][0].shape[1])

    def save(self, directory: str | Path) -> Path:
        from safetensors.torch import save_file

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for kind in KINDS:
            for lt, (m, v) in enumerate(zip(self.mu[kind], self.V[kind], strict=True)):
                tensors[f"{kind}.mu.{lt}"] = m.float().cpu().contiguous()
                tensors[f"{kind}.V.{lt}"] = v.float().cpu().contiguous()
        save_file(tensors, str(d / BASIS_FILE))
        (d / "rare_basis.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return d / BASIS_FILE

    @classmethod
    def load(cls, directory: str | Path, device=None) -> RareBasis:
        from safetensors.torch import load_file

        d = Path(directory)
        t = load_file(str(d / BASIS_FILE))
        n = 1 + max(int(k.rsplit(".", 1)[1]) for k in t)
        mu = {kind: [t[f"{kind}.mu.{lt}"].to(device) for lt in range(n)] for kind in KINDS}
        V = {kind: [t[f"{kind}.V.{lt}"].to(device) for lt in range(n)] for kind in KINDS}
        meta = json.loads((d / "rare_basis.json").read_text()) if (d / "rare_basis.json").exists() else {}
        return cls(mu=mu, V=V, meta=meta)


class _Moments:
    """Streaming mean and second moment of [T, width] rows, float64."""

    def __init__(self):
        self.n, self.s, self.ss = 0, None, None

    def add(self, y: torch.Tensor) -> None:
        y = y.double()
        if self.s is None:
            self.s = torch.zeros(y.shape[1], dtype=torch.float64, device=y.device)
            self.ss = torch.zeros(y.shape[1], y.shape[1], dtype=torch.float64, device=y.device)
        self.n += y.shape[0]
        self.s += y.sum(0)
        self.ss += y.T @ y

    def basis(self, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.s / self.n
        cov = self.ss / self.n - torch.outer(mu, mu)
        _, evecs = torch.linalg.eigh(cov)  # eigenvalues ascending
        return mu.float(), evecs[:, -r:].flip(1).float().contiguous()


@torch.no_grad()
def fit_basis(tr, src_model, token_lists, r: int = DEFAULT_R, stride: int = 4, max_tokens: int | None = None):
    """The basis from the map's predictions on calibration token lists (already encoded). Every
    `stride`-th position from 1 on is used (position 0 is BOS, which the map never translates)."""
    moments = {(kind, lt): _Moments() for kind in KINDS for lt in range(tr.tgt_spec.n_layers)}
    dev = next(src_model.parameters()).device
    seen = 0
    for ids in token_lists:
        if len(ids) < 2:
            continue
        cache = src_model(input_ids=torch.tensor([ids], device=dev), use_cache=True).past_key_values
        keep = torch.arange(1, len(ids), stride, device=dev)
        for lt, preds in tr.content_predictions(cache, n_tokens=len(ids)):
            for kind in KINDS:
                moments[(kind, lt)].add(preds[kind][keep])
        seen += len(keep)
        if max_tokens and seen >= max_tokens:
            break
    mu, V = {k: [] for k in KINDS}, {k: [] for k in KINDS}
    for kind in KINDS:
        for lt in range(tr.tgt_spec.n_layers):
            m, v = moments[(kind, lt)].basis(r)
            mu[kind].append(m)
            V[kind].append(v)
    return RareBasis(
        mu=mu, V=V, meta={"r": r, "stride": stride, "tokens": seen, "method": "RaReCache Sec. 3.2"}
    )


@torch.no_grad()
def scores(tr, basis: RareBasis, src_cache, n_tokens: int, per_layer: bool = False, timer=None):
    """The rank-disagreement score of every history position, [n_tokens] float (CPU). With
    `per_layer`, also {(kind, lt): [n_tokens]} for the layer-overlap check.

    `timer`, a context-manager factory, wraps only the scoring arithmetic, never the map's
    predictions. Those are the tensors `apply` computes anyway (`content_predictions` repeats its
    arithmetic, `tests/test_rare.py` checks they agree), and the paper scores them as the map
    produces them: its stated extra cost is one d_t x r projection per layer and side,
    s = ||z||^2 - ||z V_r||^2 (Sec. 3.2). We recompute them here only because `apply` does not
    return them; charging that second pass to the selector would bill RaReCache for our plumbing
    (until 2026-12-03 it did: selection read 48-77 ms, about one more translation).
    """
    from contextlib import nullcontext

    timer = timer or nullcontext
    total, parts = None, {}
    for lt, preds in tr.content_predictions(src_cache, n_tokens=n_tokens):
        with timer():
            for kind in KINDS:
                mu, V = (t.to(preds[kind].device) for t in (basis.mu[kind][lt], basis.V[kind][lt]))
                c = preds[kind] - mu
                resid = c - (c @ V) @ V.T
                s = (resid * resid).sum(-1)
                total = s if total is None else total + s
                if per_layer:
                    parts[(kind, lt)] = s.cpu()
    with timer():
        total = total.cpu()
    return (total, parts) if per_layer else total


def select(score: torch.Tensor, budget: int, floor: int) -> list[int]:
    """The `budget` highest-scoring positions at or after `floor`, sorted."""
    s = score.clone().float()
    s[:floor] = -math.inf
    k = max(0, min(budget, len(s) - floor))
    return sorted(int(i) for i in torch.topk(s, k).indices) if k else []


def basis_for(basis, benchmark: str) -> RareBasis:
    """`basis` is one RareBasis, or {benchmark: RareBasis} when calibrated per task."""
    if isinstance(basis, dict):
        if benchmark not in basis:
            raise KeyError(f"no RaReCache basis for benchmark {benchmark!r}; have {sorted(basis)}")
        return basis[benchmark]
    return basis


def calib_mode(cfg) -> str:
    mode = str(cfg.get_path("rare.calib", "ultrachat"))
    if mode not in ("ultrachat", "task"):
        raise ValueError(f"rare.calib must be 'ultrachat' or 'task', not {mode!r}")
    return mode


def load_bases(cfg, root, device=None):
    """What `recompute_rare` scores with: one basis (`ultrachat`), or one per benchmark (`task`)."""
    root = Path(root)
    if calib_mode(cfg) == "task":
        return {b: RareBasis.load(root / b, device=device) for b in cfg["benchmarks"]}
    return RareBasis.load(root, device=device)


def basis_exists(cfg, root) -> bool:
    root = Path(root)
    if calib_mode(cfg) == "task":
        return all((root / b / BASIS_FILE).exists() for b in cfg["benchmarks"])
    return (root / BASIS_FILE).exists()


def task_token_lists(runner, benchmark: str, split: str = "train"):
    """Each `split` conversation's whole gold history (system message, every question and gold
    answer), rendered as the label runner renders a history: the task text the paper calibrates on."""
    from kvroute.bench.base import load_benchmark
    from kvroute.translate.overlap import gold_history

    for conv in load_benchmark(benchmark, split=split):
        ref = list(conv.reference or [])
        n = 0  # the leading turns that have a gold answer
        while n < conv.n_turns and n < len(ref) and ref[n] is not None:
            n += 1
        hist = gold_history(conv, n)
        if not hist:
            continue
        head = [{"role": "system", "content": conv.system}] if conv.system else []
        yield runner.chat_ids(head + hist)


# ------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="labels_rare_convfinqa", help="a labels config with a `rare:` block")
    ap.add_argument("--texts-jsonl", default="kvroute/data/calib/ultrachat_train_sft_chat.jsonl")
    ap.add_argument(
        "--max-tokens", type=int, default=128_000, help="calibration positions (paper: 128k-350k)"
    )
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument(
        "--check", action="store_true", help="fidelity checks on dev histories instead of fitting"
    )
    ap.add_argument("--check-convs", type=int, default=20)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from kvroute.config import REPO, load_config
    from kvroute.translate.fit import load_calib_texts
    from kvroute.translate.pair import ModelPair, resolve_pair
    from kvroute.translate.ridge import RidgeTranslator

    cfg = load_config(args.config)
    pair = ModelPair(*resolve_pair(cfg["pair"]))
    tr = RidgeTranslator.load(cfg["translator_ckpt"], device=pair.device).bind(pair)
    out_dir = REPO / cfg.get_path("rare.basis", f"{cfg['translator_ckpt']}/rare")
    r = int(cfg.get_path("rare.r", DEFAULT_R))

    if not args.check:
        if calib_mode(cfg) == "task":
            from kvroute.labels.run import LabelRunner

            runner = LabelRunner(pair, tr, date_string=cfg.get("date_string"))
            for bench in cfg["benchmarks"]:
                ids = (x[: args.max_len] for x in task_token_lists(runner, bench, "train"))
                basis = fit_basis(tr, pair.load("src"), ids, r=r, max_tokens=args.max_tokens)
                basis.meta.update(
                    {
                        "translator": str(cfg["translator_ckpt"]),
                        "calib": "task",
                        "benchmark": bench,
                        "split": "train",
                    }
                )
                log.info(
                    "[rare] %s basis r=%d from %d train positions -> %s",
                    bench,
                    r,
                    basis.meta["tokens"],
                    basis.save(out_dir / bench),
                )
            return 0
        texts = load_calib_texts(args.texts_jsonl, None, seed=int(cfg["seed"]))
        token_lists = (pair.encode(t, args.max_len) for t in texts)
        basis = fit_basis(tr, pair.load("src"), token_lists, r=r, max_tokens=args.max_tokens)
        basis.meta.update({"translator": str(cfg["translator_ckpt"]), "texts": args.texts_jsonl})
        log.info(
            "[rare] basis r=%d from %d calibration positions -> %s",
            r,
            basis.meta["tokens"],
            basis.save(out_dir),
        )
        return 0
    return _check(cfg, pair, tr, load_bases(cfg, out_dir, device=pair.device), args.check_convs)


def _check(cfg, pair, tr, basis, n_convs: int) -> int:
    """Share of the selector's budget on special tokens; overlap of two layers' top-30% sets."""
    import statistics as st

    from kvroute.bench.base import load_benchmark
    from kvroute.labels.run import LabelRunner
    from kvroute.translate.overlap import gold_history
    from kvroute.translate.pair import crop_cache

    runner = LabelRunner(
        pair,
        tr,
        shared_prefix_resident=bool(cfg.get("shared_prefix_resident", False)),
        date_string=cfg.get("date_string"),
    )
    bases = basis
    special = runner._special_ids()
    src = pair.load("src")
    rows = []
    for bench in cfg["benchmarks"]:
        for conv in load_benchmark(bench, split="dev", limit=n_convs):
            for t in range(1, min(conv.n_turns, 6)):
                hist = gold_history(conv, t)
                if hist is None:
                    continue
                hist_ids, _ = runner.split_prompt(conv, t, hist)
                H = len(hist_ids)
                _, cache, _ = runner._prefill(src, hist_ids)
                total, parts = scores(tr, basis_for(bases, bench), crop_cache(cache, H), H, per_layer=True)
                floor = len(runner.shared_prefix_ids(conv)) or 1
                is_sp = [hist_ids[i] in special for i in range(H)]
                row = {
                    "benchmark": bench,
                    "H": H,
                    "special_share_history": sum(is_sp[floor:]) / max(1, H - floor),
                }
                for name, budget in (("64", 64), ("20pct", math.ceil(0.2 * (H - floor)))):
                    chosen = select(total, budget, floor)
                    row[f"special_share_{name}"] = sum(is_sp[i] for i in chosen) / max(1, len(chosen))
                k30 = math.ceil(0.3 * (H - floor))
                a = set(select(parts[("K", 8)], k30, floor))
                b = set(select(parts[("K", 24)], k30, floor))
                row["layer_overlap_top30"] = len(a & b) / max(1, k30)
                shared = set(select(total, k30, floor))
                row["layer_vs_shared_top30"] = st.mean(
                    len(set(select(v, k30, floor)) & shared) / max(1, k30) for v in parts.values()
                )
                rows.append(row)
    for bench in cfg["benchmarks"]:
        R = [x for x in rows if x["benchmark"] == bench]
        if not R:
            continue
        m = {k: st.mean(x[k] for x in R) for k in R[0] if k not in ("benchmark",)}
        print(
            f"{bench}: {len(R)} turns, median H {st.median(x['H'] for x in R):.0f} | special tokens: "
            f"{m['special_share_history']:.1%} of the history, {m['special_share_64']:.1%} of the top 64, "
            f"{m['special_share_20pct']:.1%} of the top 20% | layer 8 vs 24 top-30% overlap "
            f"{m['layer_overlap_top30']:.2f} (paper: 0.87) | each layer vs the shared top 30% "
            f"{m['layer_vs_shared_top30']:.2f} (paper's appendix: 0.86-0.97)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
