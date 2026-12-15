"""Readiness checks on the tables datakit reads."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.rte7000.check import check_network
from gridfm_datakit.utils.idx_bus import BUS_TYPE, PD, PQ

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[rte7000]",
)


@pytest.fixture()
def network():
    import pypowsybl as pp

    return powsybl.from_powsybl(pp.network.create_ieee14())


def test_ready_network_has_no_problem(network):
    result = check_network(network)
    assert result["problems"] == []
    assert result["components"] == 1 and result["ref_buses"] == 1


def test_zero_load_is_reported(network):
    network.buses[:, PD] = 0.0
    assert any("total load is 0 MW" in p for p in check_network(network)["problems"])


def test_generator_on_pq_bus_is_reported(network):
    gen_bus = int(network.gens[1, 0])
    row = int(np.flatnonzero(network.buses[:, 0] == gen_bus)[0])
    network.buses[row, BUS_TYPE] = PQ
    assert any("PQ buses" in p for p in check_network(network)["problems"])


def test_nan_is_reported(network):
    network.buses[0, PD] = np.nan
    assert any("NaN" in p for p in check_network(network)["problems"])
