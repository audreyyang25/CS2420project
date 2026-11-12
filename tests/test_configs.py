"""Every experiment config must parse and obey the project conventions."""

from pathlib import Path

import pytest
import yaml

from kvroute.schema import MODEL_PAIRS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = sorted(p for p in CONFIG_DIR.glob("*.yaml") if p.name != "base.yaml")


def test_configs_exist():
    assert CONFIGS, f"no experiment configs found in {CONFIG_DIR}"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_parses(path):
    assert isinstance(yaml.safe_load(path.read_text()), dict)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_inherits_base(path):
    cfg = yaml.safe_load(path.read_text())
    assert cfg.get("defaults") == "base", "every experiment config must start from base.yaml"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_declares_an_output(path):
    cfg = yaml.safe_load(path.read_text())
    assert "out" in cfg, "every experiment must say where it writes"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_pair_is_a_known_pair(path):
    cfg = yaml.safe_load(path.read_text())
    if "pair" in cfg:
        assert cfg["pair"] in MODEL_PAIRS


def test_base_pins_a_seed():
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    assert isinstance(base["seed"], int), "the master seed must be pinned in base.yaml"


def test_base_conditions_are_valid():
    from kvroute.schema import CONDITION_RE

    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    for cond in base["conditions"]:
        assert CONDITION_RE.match(cond), cond


def test_gitignored_data_dir_is_not_committed():
    repo = CONFIG_DIR.parent
    ignore = (repo / ".gitignore").read_text()
    assert "kvroute/data/*" in ignore
