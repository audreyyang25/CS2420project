"""Exp 3 core: model loading, conversation prep, KV capture, ridge mapper (streaming stats), translated caches, NLL.

RoPE handling, calibration statistics, layer selection and the ridge solve come from the vendored kvtransfer
repo (third_party_kvtransfer, commit in common.KVTRANSFER_COMMIT), which implements Heo et al. §3: per target
layer, the top-k source layers by head-averaged single-source R^2 (mean of K and V), then a centered ridge
(lambda=0.01) from the concatenated k x 1024 source features to the 1024 target features, K RoPE-stripped.

Design choice: position 0 (BOS) is excluded from fitting, and the translated cache uses the 8B's own BOS KV
at position 0. That KV is a constant (position 0 attends only to itself), so it costs nothing at switch time.
"""
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party_kvtransfer" / "src"))
from common import SRC_3B, TGT_8B, chat_ids  # noqa: E402
from kvtransfer.hf import cache_layer, forward_with_cache, list_to_cache, load_model, load_tokenizer  # noqa: E402
from kvtransfer.rope import RopeCodec  # noqa: E402

DEV = "cuda"


# ----------------------------------------------------------------------------------------- models

class Pair:
    def __init__(self, src_id=SRC_3B, tgt_id=TGT_8B):
        self.tok = load_tokenizer(tgt_id)
        tok_src = load_tokenizer(src_id)
        assert tok_src.get_vocab() == self.tok.get_vocab(), "3B and 8B tokenizers differ"
        self.src = load_model(src_id, device=DEV)
        self.tgt = load_model(tgt_id, device=DEV)
        self.src_codec = RopeCodec.from_model(self.src)
        self.tgt_codec = RopeCodec.from_model(self.tgt)
        self.Ls = self.src.config.num_hidden_layers
        self.Lt = self.tgt.config.num_hidden_layers
        bos = torch.tensor([[self.tok.bos_token_id]], device=DEV)
        self.tgt_bos_kv = kv_list(self.tgt(input_ids=bos, use_cache=True).past_key_values, self.Lt)

    def config_report(self):
        rep = {}
        for name, m in (("src", self.src), ("tgt", self.tgt)):
            c = m.config
            rep[name] = dict(name=c._name_or_path, layers=c.num_hidden_layers, heads=c.num_attention_heads,
                             kv_heads=c.num_key_value_heads,
                             head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
                             hidden=c.hidden_size, rope_theta=getattr(c, "rope_theta", None),
                             rope_scaling=getattr(c, "rope_scaling", None) or getattr(c, "rope_parameters", None),
                             attention_scaling=RopeCodec.from_model(m).attention_scaling)
        return rep


def kv_list(cache, n):
    return [tuple(t.detach() for t in cache_layer(cache, l)) for l in range(n)]


def to_feat(t):
    """[1, H, T, D] -> [T, H*D] fp32"""
    return t[0].permute(1, 0, 2).reshape(t.shape[2], -1).float()


def from_feat(x, n_kv=8):
    """[T, H*D] -> [1, H, T, D]"""
    T = x.shape[0]
    return x.reshape(T, n_kv, -1).permute(1, 0, 2).unsqueeze(0)


@torch.no_grad()
def content_kv(model, codec, ids, n_layers, want_logits=False):
    """Run model on ids [1, T]; return per-layer (K_content [T,1024], V [T,1024]) fp32, and logits if asked."""
    out = model(input_ids=ids, use_cache=True, logits_to_keep=0 if want_logits else 1)
    pos = torch.arange(ids.shape[1], device=ids.device)
    kvs = []
    for l in range(n_layers):
        k, v = cache_layer(out.past_key_values, l)
        kvs.append((to_feat(codec.strip(k.float(), pos)), to_feat(v)))
    return kvs, (out.logits if want_logits else None)


# ----------------------------------------------------------------------------------------- conversations

def split_conv(tok, msgs, max_target=512):
    """history = everything before the last assistant turn (+ its header); target = last assistant turn."""
    assert msgs[-1]["role"] == "assistant"
    full = chat_ids(tok, msgs)
    hist = chat_ids(tok, msgs[:-1], add_generation_prompt=True)
    assert full[:len(hist)] == hist, "chat template is not prefix-stable"
    tgt = full[len(hist):][:max_target]
    last_user = chat_ids(tok, msgs[-2:-1], add_generation_prompt=True)
    return hist, tgt, last_user


CODE_RE = re.compile(r"```|[{}\[\]<>;=]|\bdef\b|\bclass\b|\breturn\b|\bfunction\b")


def simple_features(msgs_hist, hist_ids):
    text = "\n".join(m["content"] for m in msgs_hist)
    n = max(len(text), 1)
    code_chars = sum(len(m.group(0)) for m in CODE_RE.finditer(text))
    return dict(hist_len=len(hist_ids), n_turns=sum(m["role"] == "user" for m in msgs_hist),
                frac_code=code_chars / n, frac_digits=sum(ch.isdigit() for ch in text) / n,
                frac_json=text.count('":') / max(text.count(" "), 1))


# ----------------------------------------------------------------------------------------- mapper

class LinearKVMapper:
    """Content-space view of a kvtransfer ``Mapper`` (Heo et al. §3: top-k source layers per target layer,
    centered ridge on the concatenated k x 1024 features, K RoPE-stripped). Works on [T, 1024] feats so the
    eval code can compare translated and recomputed KV before any RoPE is applied."""

    def __init__(self, selected, W, b, meta=None):
        self.selected = [list(map(int, s)) for s in selected]  # [Lt][k] source layers
        self.W, self.b = W, b                                  # W[kind][t]: [k*1024, 1024], b[kind][t]: [1024]
        self.meta = meta or {}

    @property
    def k(self):
        return len(self.selected[0])

    @classmethod
    def from_kvtransfer(cls, m):
        return cls(m.selected.tolist(), {"K": [w.to(DEV) for w in m.W_K], "V": [w.to(DEV) for w in m.W_V]},
                   {"K": [x.to(DEV) for x in m.b_K], "V": [x.to(DEV) for x in m.b_V]},
                   {"lam": m.lam, "fit_r2": m.fit_r2, **m.meta})

    def map_content(self, src_kvs, sl=slice(None)):
        """per-layer source (Kc, V) feats -> per-target-layer predicted (Kc, V) feats (content space)."""
        out = []
        for t, layers in enumerate(self.selected):
            xk = torch.cat([src_kvs[s][0][sl] for s in layers], -1)
            xv = torch.cat([src_kvs[s][1][sl] for s in layers], -1)
            out.append((xk @ self.W["K"][t] + self.b["K"][t], xv @ self.W["V"][t] + self.b["V"][t]))
        return out

    def save(self, path):
        torch.save({"selected": self.selected, "W": self.W, "b": self.b, "meta": self.meta}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location=DEV, weights_only=False)
        return cls(d["selected"], d["W"], d["b"], d.get("meta"))


def r2_cos(pred, true):
    """pooled R^2 over all dims (SST around held-out mean) and mean per-head cosine; both [T, 1024]."""
    sse = ((pred - true) ** 2).sum()
    sst = ((true - true.mean(0)) ** 2).sum()
    cos = F.cosine_similarity(pred.reshape(-1, 8, 128), true.reshape(-1, 8, 128), dim=-1).mean()
    return float(1 - sse / sst), float(cos)


# ----------------------------------------------------------------------------------------- translated caches

def build_cache(pair, mapped_content, n_tokens, positions=None, use_tgt_bos=True):
    """mapped content feats (first n_tokens positions) -> DynamicCache for the 8B, re-applying 8B RoPE."""
    if positions is None:
        positions = torch.arange(n_tokens, device=DEV)
    dtype = next(pair.tgt.parameters()).dtype
    kvs = []
    for t, (k, v) in enumerate(mapped_content):
        K = pair.tgt_codec.apply(from_feat(k[:n_tokens]).float(), positions).to(dtype)
        V = from_feat(v[:n_tokens]).to(dtype)
        if use_tgt_bos:
            K[:, :, :1], V[:, :, :1] = pair.tgt_bos_kv[t][0], pair.tgt_bos_kv[t][1]
        kvs.append((K.contiguous(), V.contiguous()))
    return list_to_cache(kvs, pair.tgt)


class KVHook:
    """Capture k_proj / v_proj outputs (pre-RoPE K, V) of every layer of a model during one forward."""

    def __init__(self, model):
        self.handles, self.k, self.v = [], {}, {}
        for l, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.k_proj.register_forward_hook(self._mk(self.k, l)))
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(self._mk(self.v, l)))

    @staticmethod
    def _mk(store, l):
        def fn(mod, inp, out):
            store[l] = out[0].detach().float()  # [T, 1024]
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def nll_with_cache(pair, cache, past_len, tail_ids, n_target, hook=False, return_logp=False):
    """8B runs tail_ids on top of cache (positions past_len..). Returns (target NLL per token [n_target],
    per-position NLL of the tail's own next tokens [len(tail)-n_target-1] , hook or None), plus the
    target positions' log-probs [n_target, vocab] when return_logp."""
    h = KVHook(pair.tgt) if hook else None
    try:
        ids = torch.tensor([tail_ids], device=DEV)
        if cache is None:
            out = pair.tgt(input_ids=ids, use_cache=False)
        else:
            out = forward_with_cache(pair.tgt, cache, ids, past_len=past_len)
    finally:
        if h:
            h.remove()
    logp = torch.log_softmax(out.logits[0].float(), -1)
    nxt = ids[0, 1:]
    tok_nll = -logp[:-1].gather(1, nxt[:, None])[:, 0]
    n_ctx = len(tail_ids) - n_target
    if return_logp:
        return tok_nll[n_ctx - 1:], tok_nll[:n_ctx - 1], h, logp[n_ctx - 1:-1].clone()
    return tok_nll[n_ctx - 1:], tok_nll[:n_ctx - 1], h


def kl_agree(ref_logp, logp):
    """mean over target tokens of KL(ref || cond) and top-1 agreement with ref."""
    kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1).mean()
    agree = (logp.argmax(-1) == ref_logp.argmax(-1)).float().mean()
    return float(kl), float(agree)


@torch.no_grad()
def greedy(pair, cache, past_len, tail_ids, n_new=64):
    ids = torch.tensor([tail_ids], device=DEV)
    out_tokens = []
    if cache is None:
        out = pair.tgt(input_ids=ids, use_cache=True)
    else:
        out = forward_with_cache(pair.tgt, cache, ids, past_len=past_len)
    pos = past_len + len(tail_ids)
    cache = out.past_key_values
    for _ in range(n_new):
        nt = int(out.logits[0, -1].argmax())
        out_tokens.append(nt)
        if nt in (pair.tok.eos_token_id, pair.tok.convert_tokens_to_ids("<|eot_id|>")):
            break
        out = forward_with_cache(pair.tgt, cache, torch.tensor([[nt]], device=DEV), past_len=pos)
        cache = out.past_key_values
        pos += 1
    return pair.tok.decode(out_tokens)
