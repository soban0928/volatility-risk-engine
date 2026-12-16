from __future__ import annotations

import copy
from datetime import date

import pytest
from pydantic import ValidationError

from volengine.config import Config, ConfigError, load_config


def _flatten(d: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


# --- loading the two shipped experiment files -------------------------------------


def test_experiment_a_loads(config_a_path):
    cfg = load_config(config_a_path)
    assert cfg.experiment == "A"
    assert cfg.data.window_years == 10
    assert cfg.data.start_date is None


def test_experiment_b_loads(config_b_path):
    cfg = load_config(config_b_path)
    assert cfg.experiment == "B"
    assert cfg.data.start_date == date(2005, 1, 3)
    assert cfg.data.window_years is None


def test_experiments_differ_only_in_permitted_keys(config_a_path, config_b_path):
    """A and B must share every frozen assumption (specification, section 5.2)."""
    a = _flatten(load_config(config_a_path).to_dict())
    b = _flatten(load_config(config_b_path).to_dict())
    assert a.keys() == b.keys()
    differing = {key for key in a if a[key] != b[key]}
    assert differing == {"experiment", "description", "data.start_date", "data.window_years"}


def test_shipped_values_match_frozen_specification(config_a_path):
    """Guards against a config edit silently departing from docs/SPECIFICATION.md."""
    cfg = load_config(config_a_path)
    assert cfg.data.tickers == (
        "SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC",
    )  # fmt: skip
    assert len(cfg.data.cross_section_tickers) == 9
    assert not {"XLRE", "XLC"} & set(cfg.data.cross_section_tickers)
    assert cfg.data.holdout_years == 2
    assert (cfg.target.horizon, cfg.target.annualisation) == (5, 252)
    assert cfg.validation.refit_every == 21
    assert cfg.validation.min_train_rows == 756
    assert cfg.validation.validation_tail == 252
    assert cfg.validation.window == "expanding"
    assert cfg.models.ewma_lambda == 0.94
    assert cfg.models.xgb.max_depth == (2, 3, 4)
    assert cfg.models.xgb.min_child_weight == (10, 50)
    assert cfg.models.xgb.learning_rate == (0.03, 0.1)
    assert cfg.strategy.asset == "SPY"
    assert cfg.strategy.target_vol == 0.10
    assert cfg.strategy.max_leverage == 1.5
    assert cfg.strategy.execution_lag == 1
    assert cfg.strategy.cost_bps == 1.0
    assert cfg.strategy.borrow_spread_bps == 50.0
    assert cfg.var.level == 0.95
    assert cfg.var.min_history == 250
    assert (cfg.bootstrap.mean_block, cfg.bootstrap.n_resamples) == (21, 10_000)


# --- immutability and strictness --------------------------------------------------


def test_config_is_immutable(config_a_path):
    cfg = load_config(config_a_path)
    with pytest.raises(ValidationError):
        cfg.seed = 1
    with pytest.raises(ValidationError):
        cfg.strategy.target_vol = 0.2


@pytest.mark.parametrize("section", [None, "data", "strategy", "models.xgb"])
def test_unknown_key_is_rejected(raw_config_a, section):
    target = raw_config_a
    if section is not None:
        for part in section.split("."):
            target = target[part]
    target["not_a_real_key"] = 1
    with pytest.raises(ValidationError, match="not_a_real_key"):
        Config.model_validate(raw_config_a)


def test_missing_key_is_rejected(raw_config_a):
    """There are no defaults in code: every assumption must be written in the YAML."""
    del raw_config_a["strategy"]["target_vol"]
    with pytest.raises(ValidationError, match="target_vol"):
        Config.model_validate(raw_config_a)


# --- cross-field validation -------------------------------------------------------


@pytest.mark.parametrize(
    ("start_date", "window_years"),
    [(None, None), ("2005-01-03", 10)],
    ids=["neither", "both"],
)
def test_exactly_one_start_rule(raw_config_a, start_date, window_years):
    raw_config_a["data"]["start_date"] = start_date
    raw_config_a["data"]["window_years"] = window_years
    with pytest.raises(ValidationError, match="exactly one"):
        Config.model_validate(raw_config_a)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("data.market_ticker", "QQQ", "market_ticker"),
        ("data.cross_section_tickers", ["XLB", "QQQ"], "cross_section_tickers"),
        ("data.tickers", ["SPY", "SPY"], "duplicates"),
        ("data.cross_section_tickers", ["XLB", "XLB"], "duplicates"),
        ("data.window_years", 2, "window_years"),
        ("strategy.asset", "QQQ", "strategy.asset"),
        ("validation.validation_tail", 756, "validation_tail"),
        ("validation.rolling_rows", 100, "rolling_rows"),
        ("validation.window", "sliding", "window"),
        ("target.horizon", 0, "horizon"),
        ("strategy.cost_bps", -1.0, "cost_bps"),
        ("var.level", 1.0, "level"),
        ("models.ewma_lambda", 1.0, "ewma_lambda"),
        ("models.xgb.max_depth", [], "max_depth"),
        ("experiment", "C", "experiment"),
    ],
)
def test_invalid_values_are_rejected(raw_config_a, path, value, message):
    raw = copy.deepcopy(raw_config_a)
    *parents, leaf = path.split(".")
    target = raw
    for part in parents:
        target = target[part]
    target[leaf] = value
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(raw)


# --- hashing ----------------------------------------------------------------------


def test_hash_is_sha256_hex_and_stable(config_a_path):
    first = load_config(config_a_path).config_hash()
    second = load_config(config_a_path).config_hash()
    assert first == second
    assert len(first) == 64
    assert set(first) <= set("0123456789abcdef")


def test_hash_ignores_key_order_and_formatting(raw_config_a, write_config):
    reordered = dict(reversed(list(raw_config_a.items())))
    reordered["data"] = dict(reversed(list(raw_config_a["data"].items())))
    original = load_config(write_config(raw_config_a, "a.yaml"))
    shuffled = load_config(write_config(reordered, "b.yaml"))
    assert original.config_hash() == shuffled.config_hash()


def test_hash_changes_when_any_value_changes(raw_config_a):
    base = Config.model_validate(raw_config_a).config_hash()
    raw_config_a["strategy"]["target_vol"] = 0.12
    assert Config.model_validate(raw_config_a).config_hash() != base


def test_experiment_hashes_differ(config_a_path, config_b_path):
    assert load_config(config_a_path).config_hash() != load_config(config_b_path).config_hash()


def test_to_dict_is_json_compatible(config_b_path):
    d = load_config(config_b_path).to_dict()
    assert d["data"]["start_date"] == "2005-01-03"
    assert d["paths"]["artifacts_dir"] == "artifacts"
    assert isinstance(d["data"]["tickers"], list)


# --- load_config error handling ---------------------------------------------------


def test_missing_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")


def test_malformed_yaml_raises_config_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("experiment: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_non_mapping_yaml_raises_config_error(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_schema_violation_raises_config_error(raw_config_a, write_config):
    raw_config_a["strategy"]["max_leverage"] = -1
    with pytest.raises(ConfigError, match="max_leverage"):
        load_config(write_config(raw_config_a))
