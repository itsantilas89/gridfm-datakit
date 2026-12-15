"""OPF-limit relaxation on IEEE 14 with permanent current limits that are too tight."""

import pandas as pd
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.utils.idx_brch import RATE_A

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[rte7000]",
)


def _ieee14_file(path, current_limit):
    """Save IEEE 14 with a permanent current limit (A) on every line, or none if None."""
    import pypowsybl as pp

    net = pp.network.create_ieee14()
    if current_limit is not None:
        rows = [
            {
                "element_id": line,
                "side": side,
                "name": "permanent_limit",
                "type": "CURRENT",
                "value": current_limit,
                "acceptable_duration": -1,
                "fictitious": False,
            }
            for line in net.get_lines().index
            for side in ("ONE", "TWO")
        ]
        net.create_operational_limits(
            pd.DataFrame(rows).set_index(["element_id", "side", "name"]),
        )
    net.save(str(path), format="XIIDM")
    return path


def test_tight_thermal_limits_are_raised_and_the_result_solves(tmp_path):
    from gridfm_datakit.rte7000.check import check_file
    from gridfm_datakit.rte7000.relax import SOLVED, relax_to_opf_feasible

    src = _ieee14_file(tmp_path / "tight.xiidm", 50.0)
    out = tmp_path / "tight-opf.xiidm.bz2"

    report = relax_to_opf_feasible(src, out)

    assert report["opf_status_input"] != SOLVED
    assert report["opf_status_output"] == SOLVED
    assert report["relaxed_classes"] == "thermal"
    assert report["branches_with_raised_limit"] > 0
    assert out.is_file()
    assert (tmp_path / "tight-opf.relaxed_branches.csv").is_file()
    # only limits that bind are raised
    before = powsybl.load_net(str(src)).gfm_net.branches[:, RATE_A]
    after = powsybl.load_net(str(out)).gfm_net.branches[:, RATE_A]
    assert (after >= before - 1e-9).all()
    assert report["branches_with_raised_limit"] == int((after > before + 1e-9).sum())
    assert check_file(out)["problems"] == []


def test_feasible_case_is_left_alone(tmp_path):
    from gridfm_datakit.rte7000.relax import relax_to_opf_feasible

    src = _ieee14_file(tmp_path / "free.xiidm", None)
    out = tmp_path / "free-opf.xiidm.bz2"

    report = relax_to_opf_feasible(src, out)

    assert report["written"] is False
    assert not out.exists()


def test_output_must_not_overwrite_input(tmp_path):
    from gridfm_datakit.rte7000.relax import relax_to_opf_feasible

    src = _ieee14_file(tmp_path / "a.xiidm", None)
    with pytest.raises(ValueError, match="overwrite"):
        relax_to_opf_feasible(src, src)
