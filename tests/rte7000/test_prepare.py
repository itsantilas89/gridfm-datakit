"""The whole preparation and its CLI on a local file (no download)."""

import json

import pytest
import yaml

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.cli import _run_rte7000_prepare

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[rte7000]",
)


@pytest.fixture()
def snapshot(tmp_path):
    """A small network with every load at 0 MW, like the RTE7000 snapshots."""
    import numpy as np
    import pypowsybl as pp

    net = pp.network.create_eurostag_tutorial_example1_network()
    zeros = np.zeros(len(net.get_loads()))
    net.update_loads(id=net.get_loads().index, p0=zeros, q0=zeros)
    path = tmp_path / "2023-01-01-0000.xiidm"
    net.save(str(path), format="XIIDM")
    return path


@pytest.mark.parametrize("connect", [True, False])
def test_prepare_snapshot_writes_a_ready_file(snapshot, tmp_path, connect):
    from gridfm_datakit.rte7000 import PrepareConfig, prepare_snapshot

    config = PrepareConfig.from_dict(
        {
            "snapshot": {"file": str(snapshot)},
            "output_dir": str(tmp_path / "out"),
            "connect": connect,
        },
    )

    result = prepare_snapshot(config)

    assert result.ready, result.problems
    assert result.prepared.is_file()
    assert ("-unconnected" in result.prepared.name) is (not connect)
    report = json.loads(result.report.read_text())
    assert report["synthetic"].startswith("operating point")
    assert ("connect" in report) is connect
    assert report["check"]["problems"] == []


def test_cli_reports_a_bad_config(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {"rte7000": {"snapshot": {"date": "2023-01-01"}, "conect": True}},
        ),
    )
    assert _run_rte7000_prepare(str(path)) == 1
    assert "unknown key" in capsys.readouterr().out


def test_cli_needs_an_rte7000_block(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"network": {}}))
    assert _run_rte7000_prepare(str(path)) == 1
    assert "no rte7000: block" in capsys.readouterr().out
