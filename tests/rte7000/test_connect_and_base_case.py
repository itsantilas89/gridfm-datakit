"""Connect and base-case steps on a small node-breaker network."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[rte7000]",
)


@pytest.fixture()
def net():
    import pypowsybl as pp

    return pp.network.create_four_substations_node_breaker_network()


def test_connect_reconnects_every_element(net):
    from gridfm_datakit.rte7000.connect import connect_network, disconnected_terminals

    net.disconnect("GH1")
    net.disconnect("LD1")
    assert len(disconnected_terminals(net)) == 2

    report = connect_network(net)

    assert disconnected_terminals(net) == []
    assert net.get_generators().connected.all() and net.get_loads().connected.all()
    assert report["disconnected_terminals_before"] == 2
    assert report["disconnected_terminals_after"] == 0
    assert report["switches_closed"] >= 2


def test_base_case_sets_loads_regulation_and_slack(net):
    from gridfm_datakit.rte7000.base_case import BaseCaseParams, make_base_case

    zeros = np.zeros(len(net.get_loads()))
    net.update_loads(id=net.get_loads().index, p0=zeros, q0=zeros)
    params = BaseCaseParams(load_fraction=0.25, seed=1)

    report = make_base_case(net, params)

    gens = net.get_generators(attributes=["max_p", "voltage_regulator_on", "target_p"])
    loads = net.get_loads(attributes=["p0", "q0"])
    assert np.isclose(loads.p0.sum(), 0.25 * gens.max_p.sum())
    assert (loads.q0 > 0).all()
    assert gens.voltage_regulator_on.all()
    assert (gens.target_p == 0).all()  # datakit's OPF solves Pg itself
    slack = net.get_extensions("slackTerminal")
    assert list(slack.element_id) == ["GTH2"]  # the largest generator
    low = net.get_voltage_levels(
        attributes=["nominal_v", "low_voltage_limit", "high_voltage_limit"],
    )
    assert np.allclose(low.low_voltage_limit / low.nominal_v, 0.9)
    assert np.allclose(low.high_voltage_limit / low.nominal_v, 1.1)
    assert report["regulation"]["generators_switched_on"] == 1  # GTH1
    assert report["params"]["load_fraction"] == 0.25


def test_base_case_is_reproducible(net):
    import pypowsybl as pp

    from gridfm_datakit.rte7000.base_case import BaseCaseParams, make_base_case

    other = pp.network.create_four_substations_node_breaker_network()
    make_base_case(net, BaseCaseParams(seed=3))
    make_base_case(other, BaseCaseParams(seed=3))
    assert np.allclose(net.get_loads().p0, other.get_loads().p0)


def test_base_case_needs_generators_and_loads(net):
    from gridfm_datakit.rte7000.base_case import BaseCaseParams, make_base_case

    for load in net.get_loads().index:
        net.disconnect(load)
    with pytest.raises(ValueError, match="no connected generators or loads"):
        make_base_case(net, BaseCaseParams())
