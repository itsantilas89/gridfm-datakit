"""Check that a prepared RTE7000 file has what gridfm-datakit's OPF and PF need."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from gridfm_datakit.network import Network
from gridfm_datakit.utils.idx_brch import BR_STATUS, F_BUS, T_BUS
from gridfm_datakit.utils.idx_bus import BUS_I, BUS_TYPE, PD, PQ, REF
from gridfm_datakit.utils.idx_gen import GEN_BUS, GEN_STATUS


def check_network(network: Network) -> Dict[str, Any]:
    """Check the tables datakit reads for the properties its solvers need.

    The checks are the ones whose failure made generation fail on the raw
    snapshots: a single connected component, one REF bus that has an in-service
    generator, no in-service generator on a PQ bus, non-zero total load, no NaN.
    OPF feasibility is not checked here (see :mod:`gridfm_datakit.rte7000.relax`).

    Args:
        network: The network as read by ``reader: powsybl``.

    Returns:
        A dict with the counts checked and ``problems``, a list of failures
        (empty if the network is ready).
    """
    buses, gens, branches = network.buses, network.gens, network.branches
    index = {int(b): i for i, b in enumerate(buses[:, BUS_I])}
    on = branches[:, BR_STATUS] > 0
    f = np.array([index[int(x)] for x in branches[on, F_BUS]])
    t = np.array([index[int(x)] for x in branches[on, T_BUS]])
    n = len(buses)
    adjacency = sp.coo_matrix((np.ones(len(f)), (f, t)), shape=(n, n))
    n_components, _ = connected_components(adjacency, directed=False)

    ref = np.flatnonzero(buses[:, BUS_TYPE] == REF)
    in_service = gens[:, GEN_STATUS] > 0
    gen_rows = np.array([index[int(x)] for x in gens[in_service, GEN_BUS]], dtype=int)
    ref_gens = int((buses[gen_rows, BUS_TYPE] == REF).sum())
    on_pq = int((buses[gen_rows, BUS_TYPE] == PQ).sum())
    total_load = float(buses[:, PD].sum())
    n_nan = int(sum(np.isnan(m).sum() for m in (buses, gens, branches)))

    problems: List[str] = []
    if n_components != 1:
        problems.append(f"{n_components} connected components (need 1)")
    if len(ref) != 1:
        problems.append(f"{len(ref)} REF buses (need 1)")
    elif ref_gens == 0:
        problems.append(
            "the REF bus has no in-service generator (the PF has nothing to balance on)",
        )
    if on_pq:
        problems.append(f"{on_pq} in-service generators on PQ buses (the PF asserts)")
    if total_load <= 0:
        problems.append("total load is 0 MW (datakit scales the existing loads)")
    if n_nan:
        problems.append(f"{n_nan} NaN values in the bus, generator and branch tables")
    return {
        "buses": n,
        "generators_in_service": int(in_service.sum()),
        "generators_total": len(gens),
        "branches_in_service": int(on.sum()),
        "branches_total": len(branches),
        "components": int(n_components),
        "ref_buses": len(ref),
        "total_load_mw": total_load,
        "problems": problems,
    }


def check_file(path: Path) -> Dict[str, Any]:
    """Load ``path`` with the powsybl reader and run :func:`check_network` on it."""
    from gridfm_datakit.powsybl import load_net

    return check_network(load_net(str(path)).gfm_net)
