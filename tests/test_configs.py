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


# labels_primary covers all four benchmarks on purpose and waits for the scienceworld/tau2 adapters;
# every other labelling config must be runnable today.
WAITING_FOR_ADAPTERS = {"labels_primary.yaml"}
LABEL_CONFIGS = [p for p in CONFIGS if p.name.startswith("labels_")]


@pytest.mark.parametrize("path", LABEL_CONFIGS, ids=lambda p: p.name)
def test_labels_config_only_names_implemented_benchmarks(path):
    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import available_adapters
    from kvroute.config import load_config

    if path.name in WAITING_FOR_ADAPTERS:
        pytest.skip("waits for the scienceworld / tau2 adapters")
    missing = set(load_config(path.stem)["benchmarks"]) - set(available_adapters())
    assert not missing, f"{path.name} would raise NotImplementedError on {sorted(missing)}"


@pytest.mark.parametrize("path", LABEL_CONFIGS, ids=lambda p: p.name)
def test_every_labelled_pair_has_a_translator_fit(path):
    cfg = yaml.safe_load(path.read_text())
    fits = {yaml.safe_load(p.read_text()).get("pair") for p in CONFIGS if p.name.startswith("translate_fit_")}
    assert cfg["pair"] in fits, f"nothing fits the {cfg['pair']} translator that {path.name} loads"
    assert cfg["translator_ckpt"] == f"kvroute/data/translators/{cfg['pair']}_ridge_k8"


def test_fulldev_configs_run_the_ten_conditions_on_all_of_dev():
    from kvroute.config import load_config

    want = [
        "cold",
        "translated",
        "recompute_evidence",
        "recompute_tail",
        "recompute_predicted",
        "recompute_split25",
        "recompute_attn",
        "recompute_xenc",
        "recompute_precisexenc",
        "recompute_precisetrees",
    ]
    for name, benches in (
        ("labels_fulldev_convfinqa", ["convfinqa"]),
        ("labels_fulldev_convqa", ["coqa", "quac"]),
    ):
        cfg = load_config(name)
        assert cfg["conditions"] == want and cfg["benchmarks"] == benches
        assert cfg["splits"] == ["dev"] and cfg.get_path("selector.fraction") == 0.2
        assert cfg.get_path("rebuild.single_pass") is True and cfg.get_path("timing.include_selector") is True
        assert cfg.get_path("precise.top_units") == 2 and cfg.get_path("precise.recent_tokens") == 64
        assert cfg["date_string"] == "26 Jul 2024"


def test_fulltest_configs_run_the_dev_winners_on_all_of_test():
    """Same settings as fulldev (test checks dev's choices); attn and xenc@20% out, RaReCache in."""
    from kvroute.config import load_config

    want = [
        "cold",
        "translated",
        "recompute_evidence",
        "recompute_tail",
        "recompute_predicted",
        "recompute_split25",
        "recompute_rare",
        "recompute_precisexenc",
        "recompute_precisetrees",
    ]
    keys = (
        "selector", "rebuild", "precise", "timing", "date_string", "kl_tokens", "gold_tokens",
        "shared_prefix_resident", "evidence_model", "xenc_ranker", "decode", "translator_ckpt",
    )  # fmt: skip
    for b in ("convfinqa", "convqa"):
        test, dev = load_config(f"labels_fulltest_{b}"), load_config(f"labels_fulldev_{b}")
        assert test["conditions"] == want and test["benchmarks"] == dev["benchmarks"]
        assert test["splits"] == ["test"]
        assert test["out"] == f"kvroute/data/recompute/labels_fulltest_{b}.jsonl"
        for k in keys:
            assert test[k] == dev[k], k
        assert test.get_path("rare.calib") == "task" and test.get_path("rare.r") == 128
