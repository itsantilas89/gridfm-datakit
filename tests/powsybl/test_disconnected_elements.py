"""Elements the MATPOWER export leaves out or writes out of service."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.powsybl.convert import update_powsybl
from gridfm_datakit.utils.idx_brch import BR_STATUS, F_BUS, T_BUS
from gridfm_datakit.utils.idx_gen import GEN_BUS, GEN_STATUS

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)

_DISCONNECTED_GEN = "B3-G"
_DISCONNECTED_LINE = "L6-11-1"
_DISCONNECTED_LOAD = "B4-L"


@pytest.fixture
def case14_with_disconnections():
    """IEEE 14-bus network with a generator, a line and a load disconnected."""
    import pypowsybl as pp

    pp_net = pp.network.create_ieee14()
    for element_id in (_DISCONNECTED_GEN, _DISCONNECTED_LINE, _DISCONNECTED_LOAD):
        pp_net.disconnect(element_id)
    net = powsybl.from_powsybl(pp_net)
    return net, pp_net, powsybl.build_p2g_maps(net, pp_net)


class TestDisconnectedElements:
    """The maps follow the export, whether it keeps disconnected elements or not."""

    def test_maps_cover_every_row(self, case14_with_disconnections):
        net, _, mapping = case14_with_disconnections
        assert sorted(mapping.gen.values()) == list(range(net.gens.shape[0]))
        assert sorted(mapping.branch.values()) == list(range(net.branches.shape[0]))

    def test_disconnected_rows_are_out_of_service(self, case14_with_disconnections):
        net, _, mapping = case14_with_disconnections
        if _DISCONNECTED_GEN in mapping.gen:
            assert net.gens[mapping.gen[_DISCONNECTED_GEN], GEN_STATUS] == 0
        if _DISCONNECTED_LINE in mapping.branch:
            assert net.branches[mapping.branch[_DISCONNECTED_LINE], BR_STATUS] == 0

    def test_gen_map_follows_gen_buses(self, case14_with_disconnections):
        net, pp_net, mapping = case14_with_disconnections
        bus_id = pp_net.get_generators()["bus_id"]
        for pp_gen_id, row in mapping.gen.items():
            if pp_gen_id != _DISCONNECTED_GEN:
                assert int(mapping.bus[bus_id[pp_gen_id]]) == int(
                    net.gens[row, GEN_BUS],
                )

    def test_branch_map_follows_end_buses(self, case14_with_disconnections):
        net, pp_net, mapping = case14_with_disconnections
        ends = pp_net.get_branches()[["bus1_id", "bus2_id"]]
        for pp_branch_id, row in mapping.branch.items():
            if pp_branch_id != _DISCONNECTED_LINE:
                bus1, bus2 = ends.loc[pp_branch_id]
                assert int(mapping.bus[bus1]) == int(net.branches[row, F_BUS])
                assert int(mapping.bus[bus2]) == int(net.branches[row, T_BUS])

    def test_power_flow_round_trip(self, case14_with_disconnections):
        import pypowsybl as pp

        net, pp_net, mapping = case14_with_disconnections
        update_powsybl(pp_net, net, mapping)
        assert not pp_net.get_generators()["connected"][_DISCONNECTED_GEN]
        assert not pp_net.get_loads()["connected"][_DISCONNECTED_LOAD]
        assert not pp_net.get_lines()["connected1"][_DISCONNECTED_LINE]
        pf_metadata = pp.loadflow.run_ac(pp_net)
        res = powsybl.get_pf_res(pp_net, 0.0, pf_metadata, mapping)
        assert len(res["solution"]["gen"]) == int(net.gens[:, GEN_STATUS].sum())
        assert len(res["solution"]["branch"]) == net.branches.shape[0]


def test_disconnected_line_next_to_three_winding_transformer():
    """Rows the export writes after the 2-winding transformers shift no branch."""
    import pypowsybl as pp

    pp_net = pp.network.create_micro_grid_be_network()
    line = pp_net.get_lines().index[0]
    pp_net.disconnect(line)
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    ends = pp_net.get_branches()[["bus1_id", "bus2_id"]]
    for pp_branch_id, row in mapping.branch.items():
        if pp_branch_id != line:
            bus1, bus2 = ends.loc[pp_branch_id]
            assert int(mapping.bus[bus1]) == int(net.branches[row, F_BUS])
            assert int(mapping.bus[bus2]) == int(net.branches[row, T_BUS])
    if line in mapping.branch:
        assert net.branches[mapping.branch[line], BR_STATUS] == 0


def test_update_keeps_the_loads_next_to_skipped_buses():
    """A network whose LCC line leads to buses the export skips round-trips."""
    import pypowsybl as pp

    pp_net = pp.network.create_four_substations_node_breaker_network()
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    pp_net.per_unit = False
    before = pp_net.get_loads()[["p0", "q0"]].copy()
    update_powsybl(pp_net, net, mapping)
    pp_net.per_unit = False
    assert np.allclose(pp_net.get_loads()[["p0", "q0"]], before)


def test_branch_row_of_another_branch_raises():
    """A branch row with other end buses is refused."""
    import pypowsybl as pp

    pp_net = pp.network.create_ieee14()
    net = powsybl.from_powsybl(pp_net)
    net.branches[[0, 5]] = net.branches[[5, 0]]
    with pytest.raises(ValueError, match="does not describe pypowsybl branch"):
        powsybl.build_p2g_maps(net, pp_net)



def _node_breaker_pair_of_lines(open_sides):
    """Two substations joined by lines LA and LB; LA is opened at ``open_sides`` (1, 2 or both)."""
    import pandas as pd
    import pypowsybl as pp

    net = pp.network.create_empty()
    net.create_substations(id=["S1", "S2"])
    net.create_voltage_levels(
        id=["VL1", "VL2"],
        substation_id=["S1", "S2"],
        topology_kind=["NODE_BREAKER"] * 2,
        nominal_v=[225.0, 225.0],
        low_voltage_limit=[200.0, 200.0],
        high_voltage_limit=[250.0, 250.0],
    )
    net.create_busbar_sections(id=["BB1", "BB2"], voltage_level_id=["VL1", "VL2"], node=[0, 0])
    switches = []
    for vl in ("VL1", "VL2"):
        for k in (1, 2, 3):  # chains to nodes 21 (injection), 22 (LA) and 23 (LB)
            switches.append(dict(id=f"{vl}-D{k}", voltage_level_id=vl, node1=0, node2=10 + k, kind="DISCONNECTOR", open=False))
            switches.append(dict(id=f"{vl}-B{k}", voltage_level_id=vl, node1=10 + k, node2=20 + k, kind="BREAKER", open=False))
    net.create_switches(pd.DataFrame(switches).set_index("id"))
    net.create_generators(id="G", voltage_level_id="VL1", node=21, max_p=100.0, min_p=0.0, target_p=50.0, voltage_regulator_on=True, target_v=225.0)
    net.create_loads(id="LD", voltage_level_id="VL2", node=21, p0=40.0, q0=5.0)
    for line, node in (("LA", 22), ("LB", 23)):
        net.create_lines(id=line, voltage_level1_id="VL1", node1=node, voltage_level2_id="VL2", node2=node, r=1.0, x=10.0, g1=0.0, b1=0.0, g2=0.0, b2=0.0)
    for side in open_sides:
        net.update_switches(id=f"VL{side}-B2", open=True)
    return net


@pytest.mark.parametrize("open_sides", [[], [1], [2], [1, 2]])
def test_line_open_at_one_or_both_ends_in_node_breaker(open_sides):
    """The export writes an open line out of service; the next line must not take its row."""
    pp_net = _node_breaker_pair_of_lines(open_sides)
    net = powsybl.from_powsybl(pp_net)

    mapping = powsybl.build_p2g_maps(net, pp_net)

    assert mapping.branch == {"LA": 0, "LB": 1}
    assert net.branches[0, BR_STATUS] == (0 if open_sides else 1)
    assert net.branches[1, BR_STATUS] == 1
