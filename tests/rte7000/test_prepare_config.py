"""The rte7000: block of a config is validated before anything is downloaded or run."""

import pytest

from gridfm_datakit.rte7000.prepare import PrepareConfig


def test_defaults_with_a_date():
    config = PrepareConfig.from_dict(
        {"snapshot": {"date": "2023-12-31", "time": "2355"}},
    )
    assert config.connect is True
    assert config.base_case.load_fraction == 0.2
    assert config.base_case.vlimits == (0.9, 1.1)


def test_values_are_read():
    config = PrepareConfig.from_dict(
        {
            "snapshot": {"file": "x.xiidm.bz2"},
            "connect": False,
            "base_case": {"load_fraction": 0.3, "vlimits": [0.95, 1.05]},
            "relax": {"q_tolerance": 10},
        },
    )
    assert config.connect is False
    assert config.base_case.vlimits == (0.95, 1.05)
    assert config.relax.q_tolerance == 10


@pytest.mark.parametrize(
    "raw, message",
    [
        ({}, "exactly one of"),
        ({"snapshot": {"file": "a", "date": "2023-01-01"}}, "exactly one of"),
        ({"snapshot": {"date": "2023-01-01"}, "conect": True}, "unknown key"),
        (
            {"snapshot": {"date": "2023-01-01"}, "base_case": {"load_fractoin": 1}},
            "unknown key",
        ),
        ({"snapshot": {"date": "2023-01-01", "variant": "x"}}, "variant"),
        ({"snapshot": {"date": "2023-01-01"}, "connect": "yes"}, "true or false"),
        (
            {"snapshot": {"date": "2023-01-01"}, "base_case": {"load_fraction": 0}},
            "load_fraction",
        ),
    ],
)
def test_invalid_config_is_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        PrepareConfig.from_dict(raw)


def test_shipped_prepare_config_is_valid():
    """The example in scripts/rte7000_example must stay loadable."""
    import yaml

    with open("scripts/rte7000_example/prepare.yaml") as f:
        config = PrepareConfig.from_dict(yaml.safe_load(f)["rte7000"])
    assert config.snapshot.date == "2023-12-31"
    assert config.connect is True


def test_shipped_generate_config_is_valid():
    """The generation example must pass the static configuration validation."""
    import yaml

    from gridfm_datakit.config import validate_static_config

    with open("scripts/rte7000_example/generate.yaml") as f:
        config = yaml.safe_load(f)
    validated = validate_static_config(config)
    assert validated["network"]["reader"] == "powsybl"
