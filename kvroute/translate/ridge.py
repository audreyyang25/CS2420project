"""Closed-form ridge KV translator, generalised from Exp 3a to any pair in `schema.MODEL_PAIRS`.

Method (Heo et al. 2026 Sec. 3, as in Exp 3a):

1. **Calibration.** Run source and target on the *same tokens* and collect per-layer content-space
   features: keys un-rotated with each model's own rotary module, values as cached. Accumulate
   streaming cross-layer moments (X^T X, X^T Y) so no raw KV is ever held -- the constraint Exp 3a
   was built around and the reason a 70B target is tractable at all.
2. **Selection.** Head-averaged single-source R^2 for every (source layer, target layer) pair,
   averaged over K and V; keep the top `k_src_layers` source layers per target layer.
3. **Ridge.** Per target layer, a centered ridge from the concatenated k * src_width source
   features to that layer's target features, solved in closed form from the moments.

**Per layer AND per head.** The solve is run once per target layer over all of its target heads at
once, which is not an approximation: in a multi-output ridge the output columns are independent, so
the columns of `W` belonging to head `h` are *exactly* the per-head closed-form solution, and
sharing one Gram factorisation across the heads is what makes it affordable (Heo et al. App. E).
`head_map(lt, h, kind)` returns that per-head map, and `fit_r2[kind][lt][h]` its per-head R^2.

Each target head is regressed on the *full* source width, not on a matched source head. For a
matched-KV pair (3b -> 8b, 8b -> 70b) that is a superset of the head-matched fit; for a
mismatched one (head_dim differing) it is the only well-defined fit, so one path fits every pair.
See `pair.MATCHED_KV_NOTE`.

Keys are mapped in content space and re-rotated with the *target's* RoPE on apply, so a
source/target RoPE-scaling difference (3.1 vs 3) is handled exactly rather than approximately.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party_kvtransfer" / "src"))

from kvtransfer.calibration import CalibrationStats  # noqa: E402
from kvtransfer.hf import ModelSpec, cache_layer, cache_num_layers, list_to_cache, model_spec  # noqa: E402
from kvtransfer.ridge import MomentAccumulator  # noqa: E402
from kvtransfer.select import selection_score, top_k_layers  # noqa: E402

from kvroute.translate.pair import ModelPair, unflatten  # noqa: E402
from kvroute.translate.shards import ShardReader, ShardWriter  # noqa: E402

log = logging.getLogger("kvroute.translate")

KINDS = ("K", "V")
DEFAULT_K = 8  # selected by KL-to-cold in Exp 3a
DEFAULT_LAM = 0.01
DEFAULT_STRIDE = 4  # calibration token subsampling
BOS_OFFSET = 1  # position 0 excluded from the fit; the target's own BOS KV is used instead


# ------------------------------------------------------------------------------------- budgeting


def estimate_fit_memory(
    src: ModelSpec,
    tgt: ModelSpec,
    k: int = DEFAULT_K,
    tokens_per_batch: int = 8192,
    stats_dtype_bytes: int = 4,
) -> dict:
    """Bytes needed by each phase, so "does this fit on our GPU" is answered before a 70B is loaded.

    Returned keys are bytes. `gram` + `cross` + `batch` is the accumulation peak for ONE kind
    (K and V are accumulated in separate passes, so the peak is one kind, not both).
    """
    p = src.n_layers * src.kv_width
    q = tgt.n_layers * tgt.kv_width
    pk = k * src.kv_width
    out = {
        "p": p,
        "q": q,
        "gram": p * p * stats_dtype_bytes,
        "cross": p * q * stats_dtype_bytes,
        "batch": tokens_per_batch * (p + q) * stats_dtype_bytes,
        "solve_gram_fp64": pk * pk * 8,
        "weights": 2 * tgt.n_layers * pk * tgt.kv_width * 4,
    }
    out["accumulate_peak"] = out["gram"] + out["cross"] + out["batch"]
    out["solve_peak"] = out["gram"] + out["cross"] + 2 * out["solve_gram_fp64"]
    out["peak"] = max(out["accumulate_peak"], out["solve_peak"])
    return out


def format_memory(est: dict) -> str:
    gb = lambda n: f"{n / 2**30:.1f} GiB"  # noqa: E731
    return (
        f"p={est['p']} q={est['q']} | gram {gb(est['gram'])} cross {gb(est['cross'])} "
        f"batch {gb(est['batch'])} | accumulate peak {gb(est['accumulate_peak'])}, "
        f"solve peak {gb(est['solve_peak'])}, weights {gb(est['weights'])}"
    )


# ------------------------------------------------------------------------------------ translator


@dataclass
class RidgeTranslator:
    """Fitted per-layer/per-head ridge maps plus everything needed to interpret them."""

    src_spec: ModelSpec
    tgt_spec: ModelSpec
    selected: np.ndarray  # [L_t, k] source layers per target layer, best first
    lam: float
    W: dict = field(default_factory=dict)  # kind -> [L_t] of [k*src_width, tgt_width]
    b: dict = field(default_factory=dict)  # kind -> [L_t] of [tgt_width]
    fit_r2: dict = field(default_factory=dict)  # kind -> [L_t][n_kv_t] per-head in-sample R^2
    meta: dict = field(default_factory=dict)

    # bound at apply time (not serialised)
    src_codec: object | None = None
    tgt_codec: object | None = None
    target_model: object | None = None
    tgt_bos_kv: list | None = None
    last_translate_ms: float | None = None
    # weights kept in host RAM and streamed to the cache's device one layer at a time. Exact, but
    # `last_translate_ms` then includes the transfer (~2 GiB fp32 for 3b -> 8b), so it is for hosts
    # where pair + translator do not fit on one card (24 GB), never for timing runs.
    offload: bool = False

    # ---- shape ------------------------------------------------------------------------------

    @property
    def k(self) -> int:
        return int(self.selected.shape[1])

    @property
    def name(self) -> str:
        """The `translator` field of a TurnRecord, e.g. 'ridge_k8'."""
        return f"ridge_k{self.k}"

    def head_map(self, lt: int, h: int, kind: str = "K") -> tuple[torch.Tensor, torch.Tensor]:
        """The per-head closed-form map for target layer `lt`, head `h`: (W [k*src_width, d_h], b [d_h]).

        These are the exact per-head ridge solutions of Eq. 3 -- see the module docstring.
        """
        d = self.tgt_spec.head_dim
        return self.W[kind][lt][:, h * d : (h + 1) * d], self.b[kind][lt][h * d : (h + 1) * d]

    def mean_r2(self, kind: str = "K") -> float:
        return float(np.nanmean(self.fit_r2[kind])) if self.fit_r2.get(kind) else float("nan")

    def summary(self) -> str:
        n = sum(int(w.numel()) for ws in self.W.values() for w in ws)
        return (
            f"{self.src_spec.name} -> {self.tgt_spec.name}: {self.name}, lambda={self.lam}, "
            f"{n / 1e6:.1f}M weights ({n * 4 / 2**30:.2f} GiB fp32), in-sample per-head R^2 "
            f"K={self.mean_r2('K'):.3f} V={self.mean_r2('V'):.3f}"
        )

    # ---- binding ----------------------------------------------------------------------------

    def bind(self, pair: ModelPair, use_tgt_bos: bool = True) -> RidgeTranslator:
        """Attach the live models' RoPE codecs so `apply` can re-rotate keys.

        Also caches the target's own BOS key/value. Position 0 attends only to itself, so its KV is
        a constant: using the target's real BOS KV instead of a translated one is free at switch
        time and removes the worst-fitted position from the cache (Exp 3a design choice).
        """
        pair.load("tgt")
        self.src_codec, self.tgt_codec = pair.src_codec, pair.tgt_codec
        self.target_model = pair.tgt
        if use_tgt_bos and self.tgt_bos_kv is None:
            bos_id = pair.tok.bos_token_id
            if bos_id is not None:
                ids = torch.tensor([[bos_id]], device=pair.device)
                with torch.no_grad():
                    out = pair.tgt(input_ids=ids, use_cache=True, logits_to_keep=1)
                self.tgt_bos_kv = [
                    tuple(t.detach().clone() for t in cache_layer(out.past_key_values, li))
                    for li in range(self.tgt_spec.n_layers)
                ]
        self.to(device=pair.device)
        return self

    def to(self, device=None, dtype=None) -> RidgeTranslator:
        if self.offload:
            device = "cpu"
        pin = self.offload and torch.cuda.is_available()
        for kind in list(self.W):
            if pin:
                self.W[kind] = [w.to(dtype=dtype).pin_memory() for w in self.W[kind]]
                self.b[kind] = [x.to(dtype=dtype).pin_memory() for x in self.b[kind]]
                continue
            self.W[kind] = [w.to(device=device, dtype=dtype) for w in self.W[kind]]
            self.b[kind] = [x.to(device=device, dtype=dtype) for x in self.b[kind]]
        return self

    # ---- application ------------------------------------------------------------------------

    @torch.no_grad()
    def apply(
        self,
        src_cache,
        n_tokens: int | None = None,
        positions: torch.Tensor | None = None,
        out_dtype=None,
        use_tgt_bos: bool = True,
    ):
        """Map a source `DynamicCache` into a target-shaped HF `DynamicCache`.

        Timed end to end; the elapsed wall time lands in `self.last_translate_ms`, which is what
        `TurnRecord.translate_ms` records. CUDA is synchronised first so the number is the real
        cost and not an async launch.
        """
        if self.src_codec is None or self.tgt_codec is None:
            raise RuntimeError("translator is not bound to live models; call .bind(pair) first")
        dev = cache_layer(src_cache, 0)[0].device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        n_src = cache_num_layers(src_cache)
        src_kv = []
        for li in range(n_src):
            k, v = cache_layer(src_cache, li)
            if n_tokens is not None:
                k, v = k[:, :, :n_tokens], v[:, :, :n_tokens]
            src_kv.append((k, v))
        T = src_kv[0][0].shape[2]
        if positions is None:
            positions = torch.arange(T, device=dev)
        wdt = self.W["K"][0].dtype
        out_dtype = out_dtype or (
            next(self.target_model.parameters()).dtype
            if self.target_model is not None
            else src_kv[0][0].dtype
        )

        needed = sorted({int(x) for x in self.selected.flatten()})
        # content space: strip the SOURCE's RoPE (fp32, exact) then flatten to [T, src_width]
        kc = {li: _flat(self.src_codec.strip(src_kv[li][0].float(), positions)).to(wdt) for li in needed}
        vc = {li: _flat(src_kv[li][1].float()).to(wdt) for li in needed}

        n_kv_t = self.tgt_spec.n_kv
        mapped = []
        for lt in range(self.tgt_spec.n_layers):
            layers = [int(x) for x in self.selected[lt]]
            xk = torch.cat([kc[li] for li in layers], dim=-1)
            xv = torch.cat([vc[li] for li in layers], dim=-1)
            # no-ops unless offloaded, in which case one layer's maps cross to the GPU at a time
            wk, bk = (t.to(dev, non_blocking=True) for t in (self.W["K"][lt], self.b["K"][lt]))
            wv, bv = (t.to(dev, non_blocking=True) for t in (self.W["V"][lt], self.b["V"][lt]))
            k_hat = unflatten(xk @ wk + bk, n_kv_t)
            v_hat = unflatten(xv @ wv + bv, n_kv_t)
            # re-rotate with the TARGET's RoPE: this is what absorbs a 3.1-vs-3 scaling difference
            k_hat = self.tgt_codec.apply(k_hat.float(), positions).to(out_dtype)
            v_hat = v_hat.to(out_dtype)
            if use_tgt_bos and self.tgt_bos_kv is not None and T > 0:
                k_hat[:, :, :1] = self.tgt_bos_kv[lt][0].to(out_dtype)
                v_hat[:, :, :1] = self.tgt_bos_kv[lt][1].to(out_dtype)
            mapped.append((k_hat.contiguous(), v_hat.contiguous()))

        if cuda:
            torch.cuda.synchronize()
        self.last_translate_ms = (time.perf_counter() - t0) * 1e3
        log.info("translate_ms=%.2f (T=%d, %s)", self.last_translate_ms, T, self.name)
        return list_to_cache(mapped, self.target_model)

    @torch.no_grad()
    def content_predictions(self, src_cache, n_tokens: int | None = None):
        """Yield `(lt, {"K": [T, tgt_width], "V": [T, tgt_width]})`: the map's prediction for every
        target layer in CONTENT space (keys before the target's RoPE), fp32, the same arithmetic
        `apply` does before it re-rotates. For selectors that score tokens by the translation
        itself (kvroute.translate.rare); `apply` is left untouched so translation stays exact."""
        if self.src_codec is None:
            raise RuntimeError("translator is not bound to live models; call .bind(pair) first")
        src_kv = []
        for li in range(cache_num_layers(src_cache)):
            k, v = cache_layer(src_cache, li)
            if n_tokens is not None:
                k, v = k[:, :, :n_tokens], v[:, :, :n_tokens]
            src_kv.append((k, v))
        dev = src_kv[0][0].device
        positions = torch.arange(src_kv[0][0].shape[2], device=dev)
        wdt = self.W["K"][0].dtype
        needed = sorted({int(x) for x in self.selected.flatten()})
        kc = {li: _flat(self.src_codec.strip(src_kv[li][0].float(), positions)).to(wdt) for li in needed}
        vc = {li: _flat(src_kv[li][1].float()).to(wdt) for li in needed}
        for lt in range(self.tgt_spec.n_layers):
            layers = [int(x) for x in self.selected[lt]]
            out = {}
            for kind, feats in (("K", kc), ("V", vc)):
                x = torch.cat([feats[li] for li in layers], dim=-1)
                w, b = (t.to(dev) for t in (self.W[kind][lt], self.b[kind][lt]))
                out[kind] = (x @ w + b).float().reshape(x.shape[0], -1)
            yield lt, out

    def apply_timed(self, src_cache, **kw):
        """`(cache, translate_ms)` for callers that want the timing inline."""
        cache = self.apply(src_cache, **kw)
        return cache, self.last_translate_ms

    # ---- (de)serialisation -------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """safetensors weights + a JSON sidecar. `path` is a directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for kind in KINDS:
            for lt in range(len(self.W[kind])):
                tensors[f"{kind}.W.{lt}"] = self.W[kind][lt].detach().float().cpu().contiguous()
                tensors[f"{kind}.b.{lt}"] = self.b[kind][lt].detach().float().cpu().contiguous()
        save_file(tensors, str(path / "ridge.safetensors"))
        (path / "ridge.json").write_text(
            json.dumps(
                {
                    "format": "kvroute.ridge.v1",
                    "translator": self.name,
                    "src_spec": self.src_spec.to_dict(),
                    "tgt_spec": self.tgt_spec.to_dict(),
                    "k": self.k,
                    "lam": self.lam,
                    "selected": self.selected.tolist(),
                    "fit_r2": {
                        kind: [list(map(float, r)) for r in self.fit_r2.get(kind, [])] for kind in KINDS
                    },
                    "meta": self.meta,
                },
                indent=2,
                default=str,
            )
        )
        return path

    @classmethod
    def load(cls, path: str | Path, device=None, dtype=None, offload: bool = False) -> RidgeTranslator:
        path = Path(path)
        meta = json.loads((path / "ridge.json").read_text())
        t = load_file(str(path / "ridge.safetensors"))
        Lt = len(meta["selected"])
        obj = cls(
            src_spec=ModelSpec(**meta["src_spec"]),
            tgt_spec=ModelSpec(**meta["tgt_spec"]),
            selected=np.asarray(meta["selected"]),
            lam=float(meta["lam"]),
            W={kind: [t[f"{kind}.W.{lt}"] for lt in range(Lt)] for kind in KINDS},
            b={kind: [t[f"{kind}.b.{lt}"] for lt in range(Lt)] for kind in KINDS},
            fit_r2=meta.get("fit_r2", {}),
            meta=meta.get("meta", {}),
            offload=offload,
        )
        return obj.to(device=device, dtype=dtype)


def _flat(t: torch.Tensor) -> torch.Tensor:
    """[B, n_kv, T, d] -> [B*T, n_kv*d]; B is 1 everywhere in this project."""
    b, n_kv, T, d = t.shape
    return t.permute(0, 2, 1, 3).reshape(b * T, n_kv * d)


# ------------------------------------------------------------------------------------------ fit


def _new_stats(
    src: ModelSpec, tgt: ModelSpec, stride: int, device, dtype=torch.float32, kinds: Sequence[str] = KINDS
) -> CalibrationStats:
    stats = CalibrationStats(src, tgt, stride, seq_len=0)
    p, q = src.n_layers * src.kv_width, tgt.n_layers * tgt.kv_width
    for kind in kinds:
        stats.acc[kind] = MomentAccumulator(p, q, device=device, dtype=dtype)
    return stats


def _subsample(feats, stride: int, offset: int = BOS_OFFSET):
    """Keep positions offset::stride. BOS is dropped: its KV is a constant the target supplies."""
    sel = slice(offset, None, stride)
    return [(k[sel], v[sel]) for k, v in feats]


def _solve_all_layers(
    stats: CalibrationStats,
    selected: np.ndarray,
    lam: float,
    solve_dtype=torch.float64,
    progress: bool = False,
) -> tuple[dict, dict, dict]:
    """Per target layer, the closed-form ridge for every target head at once.

    Target layers that select the same source layers share one regularised Gram, so it is factored
    once per group -- that is what keeps an 80-layer target affordable.
    """
    Lt = stats.target.n_layers
    W = {kind: [None] * Lt for kind in KINDS}
    B = {kind: [None] * Lt for kind in KINDS}
    R2 = {kind: [None] * Lt for kind in KINDS}
    groups: dict[tuple, list[int]] = {}
    for lt in range(Lt):
        groups.setdefault(tuple(sorted(int(x) for x in selected[lt])), []).append(lt)
    src_w = stats.source.kv_width

    for layers, lts in groups.items():
        for kind in KINDS:
            acc = stats.acc[kind]
            if len(lts) == 1:
                lt = lts[0]
                w, b, _ = acc.solve(
                    lam,
                    rows=stats.src_rows([int(x) for x in selected[lt]]),
                    cols=stats.tgt_cols(lt),
                    solve_dtype=solve_dtype,
                )
                W[kind][lt], B[kind][lt] = w.float().cpu(), b.float().cpu()
                R2[kind][lt] = acc.block_r2(*acc.last_column_residuals, block=stats.target.head_dim)
                continue
            rows = stats.src_rows(list(layers))  # canonical (sorted) group order
            slot = {li: i for i, li in enumerate(layers)}
            solved = acc.solve_shared(lam, rows, [stats.tgt_cols(lt) for lt in lts], solve_dtype=solve_dtype)
            for lt, (w, b, _pooled, resid) in zip(lts, solved, strict=True):
                # reorder W's rows from the group's sorted order into this layer's best-first order
                perm = torch.cat(
                    [torch.arange(slot[int(li)] * src_w, (slot[int(li)] + 1) * src_w) for li in selected[lt]]
                )
                W[kind][lt] = w[perm.to(w.device)].float().cpu()
                B[kind][lt] = b.float().cpu()
                R2[kind][lt] = acc.block_r2(*resid, block=stats.target.head_dim)
        if progress:
            for lt in lts:
                log.info(
                    "[fit] target layer %d <- src %s | per-head R^2 K=%.3f V=%.3f",
                    lt,
                    [int(x) for x in selected[lt]],
                    float(np.nanmean(R2["K"][lt])),
                    float(np.nanmean(R2["V"][lt])),
                )
    return W, B, R2


def _finish(
    stats: CalibrationStats,
    k_src_layers: int,
    lam: float,
    score: np.ndarray,
    extra_meta: dict,
    progress: bool,
) -> RidgeTranslator:
    selected = top_k_layers(score, k_src_layers)
    W, B, R2 = _solve_all_layers(stats, selected, lam, progress=progress)
    tr = RidgeTranslator(
        src_spec=stats.source,
        tgt_spec=stats.target,
        selected=selected,
        lam=lam,
        W=W,
        b=B,
        fit_r2=R2,
        meta={
            "stride": stats.stride,
            "n_seqs": stats.n_seqs,
            "max_seq_len": stats.seq_len,
            "n_calib_tokens": {kind: int(acc.n) for kind, acc in stats.acc.items()},
            "selection_score": score.tolist(),
            "bos_excluded": True,
            "per_head_note": "each target head regressed on the full k * src_width source features; "
            "ridge output columns are independent, so these are the exact per-head "
            "closed-form solutions",
            **extra_meta,
        },
    )
    log.info("[fit] %s", tr.summary())
    return tr


def fit(
    src_model,
    tgt_model,
    calib_texts,
    k_src_layers: int = DEFAULT_K,
    lam: float = DEFAULT_LAM,
    *,
    tokenizer=None,
    tokenizer_src=None,
    stride: int = DEFAULT_STRIDE,
    max_len: int = 2048,
    max_tokens: int | None = None,
    stats_device=None,
    progress: bool = True,
    pair: ModelPair | None = None,
) -> RidgeTranslator:
    """Fit a translator with both models resident. The 3b -> 8b path.

    `calib_texts` is an iterable of raw strings or chat message lists. Both models are run on the
    *same* token ids, and `assert_same_tokens` has to pass first -- a pair that tokenizes
    differently cannot be translated at all.

    For a large target use `fit_sharded`, which never holds a model and the statistics together.
    """
    if pair is None:
        if tokenizer is None:
            raise ValueError("pass `pair=ModelPair(...)` or a `tokenizer=`")
        pair = _AdHocPair(src_model, tgt_model, tokenizer, tokenizer_src or tokenizer)
    texts = list(calib_texts)
    pair.assert_same_tokens(texts, max_len)
    report = pair.warn_rope_mismatch()

    src_spec, tgt_spec = model_spec(src_model, pair.src_slug), model_spec(tgt_model, pair.tgt_slug)
    est = estimate_fit_memory(src_spec, tgt_spec, k_src_layers)
    log.info("[fit] memory: %s", format_memory(est))
    stats = _new_stats(src_spec, tgt_spec, stride, stats_device or pair.device)

    for i, text in enumerate(texts):
        ids = torch.tensor([pair.encode(text, max_len)], device=pair.device)
        stats.seq_len = max(stats.seq_len, ids.shape[1])
        stats.n_seqs += 1
        s = _subsample(pair.content_kv("src", ids), stride)
        t = _subsample(pair.content_kv("tgt", ids), stride)
        for ki, kind in enumerate(KINDS):
            stats.acc[kind].update(torch.cat([f[ki] for f in s], dim=1), torch.cat([f[ki] for f in t], dim=1))
        if progress and (i + 1) % 25 == 0:
            log.info("[fit] %d/%d texts, %d calibration tokens", i + 1, len(texts), stats.acc["K"].n)
        if max_tokens and stats.acc["K"].n >= max_tokens:
            log.info("[fit] stopping at %d tokens (max_tokens)", stats.acc["K"].n)
            break

    score = selection_score(stats, 0.0)["mean"]
    return _finish(stats, k_src_layers, lam, score, {"mode": "memory", "compat": report.to_dict()}, progress)


def fit_sharded(
    pair: ModelPair,
    calib_texts,
    k_src_layers: int = DEFAULT_K,
    lam: float = DEFAULT_LAM,
    *,
    shard_dir: str | Path,
    stride: int = DEFAULT_STRIDE,
    max_len: int = 2048,
    tokens_per_shard: int = 8192,
    max_tokens: int | None = None,
    stats_device=None,
    keep_shards: bool = False,
    progress: bool = True,
) -> RidgeTranslator:
    """Fit without ever holding a model and the full statistics together. The 8b -> 70b path.

    Pass 1: the source model is resident and its content-space activations are streamed to disk in
    shards. Pass 2: the source model is dropped, the target model is loaded, and each shard is read
    back to accumulate the moments against the target's live activations -- one cache kind at a
    time, so the peak is one kind's Gram + Cross rather than both. Pass 3: the target model is
    dropped and the per-layer ridge is solved with no model resident at all.

    Peak GPU is reported before the target is loaded, so an over-budget fit fails cheaply instead
    of OOMing an hour in.
    """
    texts = list(calib_texts)
    pair.assert_same_tokens(texts, max_len)
    report = pair.warn_rope_mismatch()
    shard_dir = Path(shard_dir)

    # ---- pass 1: source -> disk
    src_spec = pair.spec("src")
    token_ids: list[list[int]] = []
    with ShardWriter(
        shard_dir, "src", src_spec.n_layers, src_spec.kv_width, tokens_per_shard=tokens_per_shard
    ) as w:
        for i, text in enumerate(texts):
            ids_list = pair.encode(text, max_len)
            token_ids.append(ids_list)
            ids = torch.tensor([ids_list], device=pair.device)
            w.add(_subsample(pair.content_kv("src", ids), stride))
            if progress and (i + 1) % 25 == 0:
                log.info("[shard] source %d/%d texts, %d tokens", i + 1, len(texts), w.n_tokens)
            # The same budget `fit` honours. Without it every text is captured to disk -- for 16k
            # calibration texts that is hundreds of GB of activations. Pass 2 walks `token_ids`,
            # so stopping here keeps both passes on identical tokens.
            if max_tokens and w.n_tokens >= max_tokens:
                log.info("[shard] stopping at %d tokens (max_tokens)", w.n_tokens)
                break
    pair.unload("src")

    # ---- pass 2: target live, moments accumulated against the shards, one kind at a time
    tgt_spec = pair.spec("tgt")
    est = estimate_fit_memory(src_spec, tgt_spec, k_src_layers, tokens_per_shard)
    log.info("[fit] memory (one kind at a time): %s", format_memory(est))
    reader = ShardReader(shard_dir, "src")
    stats = _new_stats(src_spec, tgt_spec, stride, stats_device or pair.device, kinds=())
    stats.n_seqs = len(token_ids)
    stats.seq_len = max(len(t) for t in token_ids)
    p, q = src_spec.n_layers * src_spec.kv_width, tgt_spec.n_layers * tgt_spec.kv_width

    for ki, kind in enumerate(KINDS):
        acc = MomentAccumulator(p, q, device=stats_device or pair.device, dtype=torch.float32)
        shard_i, buf, buffered = 0, [], 0
        for text_i, ids_list in enumerate(token_ids):
            ids = torch.tensor([ids_list], device=pair.device)
            t = _subsample(pair.content_kv("tgt", ids), stride)
            buf.append(torch.cat([f[ki] for f in t], dim=1))
            buffered += buf[-1].shape[0]
            # mirror the writer's flush boundary so shard i lines up token-for-token
            if buffered >= tokens_per_shard or text_i == len(token_ids) - 1:
                y = torch.cat(buf)
                x = reader.read(shard_i, kind, device=pair.device, dtype=torch.float32)
                if x.shape[0] != y.shape[0]:
                    raise RuntimeError(
                        f"shard {shard_i} holds {x.shape[0]} source tokens but the target pass "
                        f"produced {y.shape[0]}. The two passes must see identical tokens; re-run "
                        f"the capture with the same stride, max_len and text order."
                    )
                acc.update(x, y)
                del x, y
                buf, buffered = [], 0
                shard_i += 1
                if pair.device.type == "cuda":
                    torch.cuda.empty_cache()
            if progress and (text_i + 1) % 25 == 0:
                log.info("[fit] %s: %d/%d texts, %d tokens", kind, text_i + 1, len(token_ids), acc.n)
        stats.acc[kind] = acc
    pair.unload("tgt")

    score = selection_score(stats, 0.0)["mean"]
    tr = _finish(
        stats,
        k_src_layers,
        lam,
        score,
        {
            "mode": "sharded",
            "compat": report.to_dict(),
            "shard_dir": str(shard_dir),
            "tokens_per_shard": tokens_per_shard,
            "memory_estimate_bytes": est,
        },
        progress,
    )
    if not keep_shards:
        from kvroute.translate.shards import clear_shards

        clear_shards(shard_dir)
    return tr


class _AdHocPair(ModelPair):
    """`fit()` called with bare models and a tokenizer, no slugs. Used by the CPU tests."""

    def __init__(self, src_model, tgt_model, tok, tok_src):
        self.src_slug, self.tgt_slug = "src", "tgt"
        self.src_id = self.tgt_id = ""
        self.src, self.tgt = src_model, tgt_model
        self.tok, self.tok_src = tok, tok_src
        self.device = next(tgt_model.parameters()).device
        self.dtype = next(tgt_model.parameters()).dtype
        self.device_map = None
        from kvtransfer.rope import RopeCodec

        self.src_codec = RopeCodec.from_model(src_model)
        self.tgt_codec = RopeCodec.from_model(tgt_model)
