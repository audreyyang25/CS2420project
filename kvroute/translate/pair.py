"""Loading a source/target model pair, and the compatibility checks that must happen before any fit.

Two mismatches matter for this project and both are checked here rather than discovered later in a
bad number:

**Tokenizer.** Translation only means anything if both models saw the *same tokens at the same
positions*. Llama 3 and Llama 3.1 ship different configs; `assert_same_tokens` re-tokenizes every
calibration text with both tokenizers and raises on the first disagreement.

**RoPE scaling.** Llama 3.1 uses `rope_scaling: {rope_type: llama3, ...}`; original Llama 3 does
not. The content-space method is what makes that survivable: keys are un-rotated with the
*source's* own rotary module and re-rotated with the *target's*, so differing theta or scaling is
handled exactly (`RopeCodec` reads cos/sin from each model's rotary module instead of re-deriving
frequencies). `compat_report()` records the mismatch so it can be stated in the paper, and
`warn_rope_mismatch()` prints it once.

**Matched-KV.** Heo et al. only validate pairs with the same KV-head count and per-head dim. Our
every shipped pair is one of those -- see `MATCHED_KV_NOTE`.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party_kvtransfer" / "src"))

from kvtransfer.hf import (  # noqa: E402
    ModelSpec,
    cache_layer,
    load_model,
    load_tokenizer,
    model_spec,
    tokenizer_compatibility,
)
from kvtransfer.rope import RopeCodec  # noqa: E402

from kvroute.schema import MODEL_PAIRS, MODEL_SLUGS  # noqa: E402


def chat_token_ids(tok, messages, add_generation_prompt: bool = False, **template_kwargs) -> list[int]:
    """Token ids of a chat, as a flat `list[int]`, whatever transformers version is installed.

    `apply_chat_template(..., tokenize=True)` returned a plain list up to transformers 4.x and
    returns a `BatchEncoding` (a dict) from 5.x on. `list()` of that dict is its *keys*
    (`['input_ids', 'attention_mask']`), which fails far downstream as "too many dimensions 'str'"
    when the ids reach `torch.tensor`. Normalise here, once, so every caller gets ids.

    `template_kwargs` (e.g. `date_string`) go to the template unchanged.
    """
    out = tok.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, tokenize=True, **template_kwargs
    )
    if isinstance(out, Mapping):
        out = out["input_ids"]
    if hasattr(out, "tolist"):  # a tensor or array
        out = out.tolist()
    if out and isinstance(out[0], (list, tuple)):  # a batch of one
        if len(out) != 1:
            raise ValueError(f"expected one chat, got a batch of {len(out)}")
        out = out[0]
    if not all(isinstance(i, int) for i in out):
        raise TypeError(f"chat template returned non-integer ids: {out[:4]!r}")
    return list(out)


def crop_cache(cache, n_tokens: int):
    """Keep the first `n_tokens` positions of a HF cache, in place, on transformers 4.x and 5.x.

    `Cache.crop(n)` meant "keep n tokens" in 4.x; 5.x rejects a positive n. A *negative* argument
    means "remove that many tokens" in both, so crop by removal. Cropping to the current length or
    beyond is a no-op (and must not reach `crop(0)`, which in 4.x would empty the cache).
    """
    if n_tokens < 0:
        raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
    excess = cache.get_seq_length() - n_tokens
    if excess > 0:
        cache.crop(-excess)
    return cache


MATCHED_KV_NOTE = """\
Every pair in MODEL_PAIRS is matched-KV: 8 KV heads x head_dim 128 on llama-3.2-3b, llama-3.1-8b
and both 70Bs. That is the regime Heo et al. validate, and the primary pair is now exactly what
Exp 3a measured (llama-3.2-3b -> llama-3.1-8b), so Exp 3a's numbers -- including the
15%-of-cold sanity threshold -- apply directly rather than having to be re-established.

`compat_report().matched_kv` is still checked at run time and still warns, because:

  * nothing stops a caller passing an ad-hoc 'src->tgt' pair with different geometry, and
  * the fit itself does not depend on matching. Each target head is regressed on the source
    layer's FULL width (k * n_kv_s * d_h_s features), which is well defined either way and is the
    only well-defined per-head fit when the geometries differ. One code path fits every pair.

So a mismatched pair is supported and tested (tests/test_ridge.py builds one from tiny models);
it is simply not something any pair we ship is, and a warning from a shipped pair means the
registry and the checkpoint have drifted apart.
"""


@dataclass
class CompatReport:
    """Everything about a pair that a result needs to be interpreted against."""

    src: dict
    tgt: dict
    matched_kv: bool
    tokenizer: str  # "identical" | "compatible" | "incompatible"
    rope_mismatch: bool
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "src": self.src,
            "tgt": self.tgt,
            "matched_kv": self.matched_kv,
            "tokenizer": self.tokenizer,
            "rope_mismatch": self.rope_mismatch,
            "notes": self.notes,
        }


def _spec_dict(model, slug: str) -> dict:
    spec = model_spec(model, slug)
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", None) or cfg
    return {
        **spec.to_dict(),
        "hf_id": MODEL_SLUGS.get(slug, slug),
        "n_attention_heads": int(getattr(text_cfg, "num_attention_heads", 0)),
        "hidden_size": int(getattr(text_cfg, "hidden_size", 0)),
        "rope_scaling": getattr(text_cfg, "rope_scaling", None) or getattr(text_cfg, "rope_parameters", None),
        "dtype": str(next(model.parameters()).dtype),
    }


def resolve_pair(pair: str) -> tuple[str, str]:
    """'primary' -> ('llama-3.2-3b', 'llama-3.1-8b'); also accepts 'src_slug->tgt_slug'."""
    if pair in MODEL_PAIRS:
        return MODEL_PAIRS[pair]
    if "->" in pair:
        src, tgt = (s.strip() for s in pair.split("->", 1))
        for s in (src, tgt):
            if s not in MODEL_SLUGS:
                raise ValueError(f"unknown model slug {s!r}; add it to schema.MODEL_SLUGS first")
        return src, tgt
    raise ValueError(f"unknown pair {pair!r}; expected one of {sorted(MODEL_PAIRS)} or 'src->tgt'")


def quant_kwargs(config) -> dict:
    """Extra `from_pretrained` kwargs that keep a compressed-tensors checkpoint compressed.

    The 70B is `RedHatAI/...-FP8`, a compressed-tensors checkpoint. Loaded without this, transformers
    registers a hook that decompresses every layer to bf16 on the first forward -- ~140 GB, which OOMs
    an H200 (2026-11-23, `rq_secondary_load.log`: `ct_decompress_hook` -> `decompress_model`).
    `run_compressed=True` keeps the weights in FP8. Any other checkpoint gets no extra kwargs.

    Newer transformers (5.2x) deprecate `run_compressed` for `dequantize` and drop the attribute:
    `run_compressed=True` still maps to `dequantize=False`, but passing the old name warns and a
    check that reads `.run_compressed` breaks (it failed the pod's CPU suite, 2026-11-28). So pass
    whichever this version's constructor takes; `is_kept_compressed` reads either back.
    """
    qc = getattr(config, "quantization_config", None)
    method = qc.get("quant_method") if isinstance(qc, Mapping) else getattr(qc, "quant_method", None)
    if method != "compressed-tensors":
        return {}
    import inspect

    from transformers import CompressedTensorsConfig

    params = inspect.signature(CompressedTensorsConfig.__init__).parameters
    kw = {"dequantize": False} if "dequantize" in params else {"run_compressed": True}
    return {"quantization_config": CompressedTensorsConfig(**kw)}


def is_kept_compressed(qconfig) -> bool:
    """True when a CompressedTensorsConfig keeps FP8 weights compressed, under either API."""
    if hasattr(qconfig, "dequantize"):
        return qconfig.dequantize is False
    return getattr(qconfig, "run_compressed", None) is True


class ModelPair:
    """Source and target, their tokenizers, their RoPE codecs, and the compatibility report.

    `load_models=False` builds tokenizers and the report only, which is what the sharded fit wants
    between its two passes: it loads one model at a time so a 70B never shares the GPU with
    the other model or with the moment statistics.
    """

    def __init__(
        self,
        src_slug: str,
        tgt_slug: str,
        device=None,
        dtype=None,
        load_models: bool = True,
        device_map: str | None = None,
    ):
        self.src_slug, self.tgt_slug = src_slug, tgt_slug
        self.src_id, self.tgt_id = MODEL_SLUGS[src_slug], MODEL_SLUGS[tgt_slug]
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = dtype
        self.device_map = device_map
        self.tok = load_tokenizer(self.tgt_id)  # the target's tokenizer is the reference
        self.tok_src = load_tokenizer(self.src_id)
        self.src = self.tgt = None
        self.src_codec = self.tgt_codec = None
        if load_models:
            self.load("src")
            self.load("tgt")

    # ---- model residency ---------------------------------------------------------------------

    def load(self, role: str):
        """Load one side. Idempotent. Use with `unload` to keep peak memory to one model."""
        model_id = self.src_id if role == "src" else self.tgt_id
        if getattr(self, role) is None:
            from transformers import AutoConfig

            extra = quant_kwargs(AutoConfig.from_pretrained(model_id))
            model = load_model(
                model_id, device=self.device, dtype=self.dtype, device_map=self.device_map, **extra
            )
            setattr(self, role, model)
            setattr(self, f"{role}_codec", RopeCodec.from_model(model))
        return getattr(self, role)

    def unload(self, role: str) -> None:
        setattr(self, role, None)
        setattr(self, f"{role}_codec", None)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def spec(self, role: str) -> ModelSpec:
        model = self.load(role)
        return model_spec(model, self.src_slug if role == "src" else self.tgt_slug)

    @property
    def n_layers(self) -> tuple[int, int]:
        return self.spec("src").n_layers, self.spec("tgt").n_layers

    # ---- tokens ------------------------------------------------------------------------------

    def encode(self, text_or_messages, max_len: int | None = None) -> list[int]:
        """Tokenize a raw string or a chat message list with the target tokenizer."""
        if isinstance(text_or_messages, str):
            ids = self.tok(text_or_messages)["input_ids"]
        else:
            ids = chat_token_ids(self.tok, text_or_messages)
        return ids[:max_len] if max_len else ids

    def assert_same_tokens(self, texts, max_len: int | None = None) -> str:
        """Both tokenizers must produce identical ids on every calibration text.

        This is the assertion the plan asks for. A pair that fails it cannot be translated at all:
        the two caches would not describe the same positions, so the ridge would be fitted across
        misaligned tokens and every downstream number would be meaningless.
        """
        for i, t in enumerate(texts):
            a = self.encode(t, max_len)
            # A chat is rendered ONCE, with the target's template, and that one string is tokenized by
            # both tokenizers. Rendering with each model's own template would compare templates, not
            # tokenizers: Llama 3.2's stamps today's date into the system header, 3.1's a fixed one.
            # Translation uses the target's rendering for both models (labels/run.py does too).
            s = t if isinstance(t, str) else self.tok.apply_chat_template(t, tokenize=False)
            b = self.tok_src(s, add_special_tokens=isinstance(t, str))["input_ids"][: max_len or None]
            if list(a) != list(b):
                where = next(
                    (j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
                )
                raise AssertionError(
                    f"{self.src_slug} and {self.tgt_slug} tokenize calibration text {i} differently "
                    f"(first difference at position {where}: "
                    f"{a[where : where + 4]} vs {b[where : where + 4]}; "
                    f"lengths {len(a)} vs {len(b)}). Translation requires identical tokens at identical "
                    f"positions. Llama 3 and Llama 3.1 are the usual cause -- check the pair before "
                    f"changing anything else."
                )
        return tokenizer_compatibility(self.tok_src, self.tok)

    # ---- compatibility -----------------------------------------------------------------------

    def compat_report(self) -> CompatReport:
        src, tgt = _spec_dict(self.load("src"), self.src_slug), _spec_dict(self.load("tgt"), self.tgt_slug)
        matched = (src["n_kv"], src["head_dim"]) == (tgt["n_kv"], tgt["head_dim"])
        rope_mismatch = (
            src["rope_theta"] != tgt["rope_theta"]
            or bool(src["rope_scaling"]) != bool(tgt["rope_scaling"])
            or src["attention_scaling"] != tgt["attention_scaling"]
        )
        notes = []
        if not matched:
            notes.append(
                f"not a matched-KV pair: n_kv {src['n_kv']} vs {tgt['n_kv']}, head_dim "
                f"{src['head_dim']} vs {tgt['head_dim']}. Each target head is regressed on the full "
                f"source width, so the fit is still well defined, but Heo et al. and our Exp 3a numbers "
                f"do not transfer. No pair in MODEL_PAIRS is mismatched, so from a named pair "
                f"this means the registry and the checkpoint have drifted. See MATCHED_KV_NOTE."
            )
        if rope_mismatch:
            notes.append(
                f"RoPE differs (theta {src['rope_theta']} vs {tgt['rope_theta']}, scaling "
                f"{src['rope_scaling']} vs {tgt['rope_scaling']}, attention_scaling "
                f"{src['attention_scaling']} vs {tgt['attention_scaling']}). Handled exactly by the "
                f"content-space map (strip with the source's rotary module, re-apply with the "
                f"target's), but it must be stated wherever this pair's numbers appear."
            )
        return CompatReport(
            src, tgt, matched, tokenizer_compatibility(self.tok_src, self.tok), rope_mismatch, notes
        )

    def warn_rope_mismatch(self) -> CompatReport:
        rep = self.compat_report()
        for n in rep.notes:
            warnings.warn(f"[{self.src_slug} -> {self.tgt_slug}] {n}", stacklevel=2)
        if rep.tokenizer != "identical":
            warnings.warn(
                f"[{self.src_slug} -> {self.tgt_slug}] tokenizers are {rep.tokenizer!r}, not identical; "
                f"assert_same_tokens() still has to pass on the real calibration texts",
                stacklevel=2,
            )
        return rep

    # ---- caches ------------------------------------------------------------------------------

    @torch.no_grad()
    def content_kv(self, role: str, ids: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Run one model on ids [1, T]; return per-layer (K_content, V) as [T, width] fp32.

        Keys are RoPE-stripped so the fit happens in content space (Heo et al. Sec. 3.3).
        """
        model = self.load(role)
        codec = self.src_codec if role == "src" else self.tgt_codec
        n_layers = model.config.num_hidden_layers
        out = model(input_ids=ids.to(self.device), use_cache=True, logits_to_keep=1)
        pos = torch.arange(ids.shape[1], device=self.device)
        feats = []
        for li in range(n_layers):
            k, v = cache_layer(out.past_key_values, li)
            feats.append((_flatten(codec.strip(k.float(), pos)), _flatten(v.float())))
        del out
        return feats


def _flatten(t: torch.Tensor) -> torch.Tensor:
    """[1, n_kv, T, d] -> [T, n_kv * d] fp32."""
    return t[0].permute(1, 0, 2).reshape(t.shape[2], -1).float()


def unflatten(x: torch.Tensor, n_kv: int) -> torch.Tensor:
    """[T, n_kv * d] -> [1, n_kv, T, d]."""
    return x.reshape(x.shape[0], n_kv, -1).permute(1, 0, 2).unsqueeze(0)
