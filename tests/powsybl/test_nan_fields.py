"""Fields that pypowsybl leaves undefined (NaN) in its MATPOWER export become 0."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.utils.idx_bus import PD, QD
from gridfm_datakit.utils.idx_gen import QG

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)


def test_nan_in_export_becomes_zero(monkeypatch):
    """Pd/Qd of a bus and Qg of a generator come out of the export as NaN."""
    import pypowsybl as pp
    import scipy.io

    real_loadmat = scipy.io.loadmat

    def loadmat_with_nan(*args, **kwargs):
        data = real_loadmat(*args, **kwargs)
        mpc = data["mpc"][0, 0]
        mpc["bus"][0, [PD, QD]] = np.nan
        mpc["gen"][0, QG] = np.nan
        return data

    monkeypatch.setattr(scipy.io, "loadmat", loadmat_with_nan)
    net = powsybl.from_powsybl(pp.network.create_ieee14())
    assert not np.isnan(net.buses).any()
    assert not np.isnan(net.gens).any()
    assert not np.isnan(net.branches).any()
    assert net.buses[0, PD] == 0 and net.buses[0, QD] == 0
    assert net.gens[0, QG] == 0
