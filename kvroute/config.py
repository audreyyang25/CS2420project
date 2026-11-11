"""Experiment-config loading: `defaults: base` merge, `{...}` interpolation, and the sha256 that
RunMeta records.

CLAUDE.md > Conventions: one YAML per experiment, each starting from base.yaml, each declaring
where it writes. The sha256 is of the *resolved* config so a change to base.yaml shows up in the
provenance of every experiment that inherits it.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REPO = Path(__file__).resolve().parents[1]
_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_.]+)\}")


class Config(dict):
    """A resolved config. Dotted access reads nested keys: cfg.get_path('translator.k')."""

    def __init__(self, data: dict, name: str):
        super().__init__(data)
        self.name = name

    @property
    def sha256(self) -> str:
        """Of the resolved config, canonically serialised. Goes in RunMeta.config_sha256."""
        return hashlib.sha256(
            json.dumps(dict(self), sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def require(self, dotted: str) -> Any:
        sentinel = object()
        got = self.get_path(dotted, sentinel)
        if got is sentinel:
            raise KeyError(f"{self.name}: missing required key {dotted!r}")
        return got

    def format(self, template: str, **extra: Any) -> str:
        """Expand `{dotted.key}` against this config, with `extra` taking precedence.

        `out: kvroute/data/translators/{pair}_ridge_k{translator.k}.pt` is resolved this way.
        """
        def sub(m: re.Match[str]) -> str:
            key = m.group(1)
            if key in extra:
                return str(extra[key])
            got = self.get_path(key, None)
            if got is None:
                raise KeyError(f"{self.name}: cannot expand {{{key}}} in {template!r}")
            return str(got)

        return _PLACEHOLDER.sub(sub, template)

    def out_path(self, **extra: Any) -> Path:
        """The config's `out:`, expanded and made absolute against the repo root."""
        p = Path(self.format(str(self.require("out")), **extra))
        return p if p.is_absolute() else REPO / p


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(name_or_path: str | Path, overrides: dict | None = None) -> Config:
    """Load `configs/<name>.yaml`, merge the `defaults:` chain under it, apply `overrides`.

    `defaults` is resolved recursively, so a config may inherit from one that itself inherits
    from base. A cycle raises instead of hanging.
    """
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{path.name}.yaml"
    if not path.is_absolute():
        path = path if path.exists() else CONFIG_DIR / path.name
    data = yaml.safe_load(path.read_text()) or {}

    seen = {path.stem}
    merged: dict = {}
    chain: list[dict] = [data]
    cur = data
    while "defaults" in cur:
        parent_name = cur["defaults"]
        if parent_name in seen:
            raise ValueError(f"circular defaults: {parent_name!r} already in {sorted(seen)}")
        seen.add(parent_name)
        cur = yaml.safe_load((CONFIG_DIR / f"{parent_name}.yaml").read_text()) or {}
        chain.append(cur)
    for layer in reversed(chain):          # base first, the named config last
        merged = _deep_merge(merged, layer)
    merged.pop("defaults", None)
    if overrides:
        merged = _deep_merge(merged, {k: v for k, v in overrides.items() if v is not None})
    return Config(merged, path.stem)
