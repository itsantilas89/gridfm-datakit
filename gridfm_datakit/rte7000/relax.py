"""Make an RTE7000 base case AC-OPF-feasible by widening only the limits that bind.

gridfm-datakit runs an OPF for every scenario, also in ``mode: pf`` (the OPF gives
the generator setpoints), so the base case must be OPF-feasible. With the synthetic
load of :mod:`gridfm_datakit.rte7000.base_case` it is not, because some limits are
too tight for the load level. Instead of scaling every limit, this module

1. solves the OPF on the input (nothing to do if it is already feasible);
2. solves it with the thermal limits switched off. If that works, only thermal
   limits are relaxed. Otherwise it solves with thermal limits off, voltage
   limits widened to 0.5-1.5 pu and generator Q limits removed; if that is still
   infeasible the cause is elsewhere and :class:`RelaxationError` is raised;
3. takes every limit the relaxed solution violates (branch rating, bus voltage
   bound, generator Q limit) and widens just that limit to the solution value
   plus a margin (the margin grows until the OPF with the widened limits is
   solved). Generator Q limits are widened only for large excesses (tolerances of
   50, 30, 10 and then 0 MVAr are tried in turn);
4. writes the new limits back to the PowSyBl network (permanent current limits,
   voltage-level limits, generator ``min_q``/``max_q``) and saves it;
5. reloads the saved file, checks every written limit against the intended one,
   and re-solves the OPF to confirm that it is feasible.

The row-to-element mapping used in step 4 comes from
:func:`gridfm_datakit.powsybl.mapping.build_p2g_maps`; step 5 catches any mapping
error before a file is kept.
"""

import bz2
import json
import logging
import os
import shutil
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from gridfm_datakit.rte7000.snapshots import sibling
from gridfm_datakit.utils.idx_brch import F_BUS, RATE_A, T_BUS
from gridfm_datakit.utils.idx_bus import VMAX, VMIN
from gridfm_datakit.utils.idx_gen import QMAX, QMIN

logger = logging.getLogger(__name__)

SOLVED = "LOCALLY_SOLVED"
V_WIDE = (0.5, 1.5)


class RelaxationError(RuntimeError):
    """The base case could not be made OPF-feasible, or the written file is not."""


@dataclass
class RelaxParams:
    """Parameters of :func:`relax_to_opf_feasible`.

    Attributes:
        margin: New rating or Q limit = OPF value * margin. Grows by
            ``margin_step`` until the OPF is solved.
        margin_step: Increment of the margin between attempts.
        max_attempts: Attempts per Q tolerance (the last tolerance gets all of them).
        max_iter: Ipopt iteration limit.
        q_tolerance: MVAr; only widen generator Q limits that the relaxed solution
            exceeds by more than this. None tries 50, 30, 10 and then 0.
    """

    margin: float = 1.05
    margin_step: float = 0.05
    max_attempts: int = 6
    max_iter: int = 200
    q_tolerance: Optional[float] = None


def solve(net, jl) -> Any:
    """Solve the AC OPF through the same PowerModels call datakit uses; return the raw result."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".m",
        delete=False,
    ) as t:
        path = t.name
    try:
        net.to_mpc(path)
        return jl.run_opf(path)
    finally:
        os.unlink(path)


def solution_values(net, res) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(branch flow MVA, bus vm, generator qg MVAr)`` per row of ``net``.

    Flow is 0 and qg NaN for out-of-service elements: PowerModels keys every
    element by its 1-based row and leaves out-of-service branches and generators out.
    """
    sol = res["solution"]
    base = float(sol["baseMVA"]) if "baseMVA" in sol else 100.0
    flow = np.zeros(net.branches.shape[0])
    for i in range(flow.size):
        br = sol["branch"][str(i + 1)] if str(i + 1) in sol["branch"] else None
        if br is not None:
            flow[i] = base * max(
                np.hypot(float(br["pf"]), float(br["qf"])),
                np.hypot(float(br["pt"]), float(br["qt"])),
            )
    vm = np.array(
        [float(sol["bus"][str(i + 1)]["vm"]) for i in range(net.buses.shape[0])],
    )
    qg = np.full(net.gens.shape[0], np.nan)
    for j in range(qg.size):
        if str(j + 1) in sol["gen"]:
            qg[j] = base * float(sol["gen"][str(j + 1)]["qg"])
    return flow, vm, qg


def _relaxed_copy(net, voltage_and_q: bool):
    n = deepcopy(net)
    n.branches[:, RATE_A] = 0.0
    if voltage_and_q:
        n.buses[:, VMIN], n.buses[:, VMAX] = V_WIDE
        n.gens[:, QMAX], n.gens[:, QMIN] = 9999.0, -9999.0
    return n


def save_xiidm_bz2(pp_net, out: Path) -> None:
    """Save a pypowsybl network as a bz2-compressed XIIDM file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "net.xiidm"
        pp_net.save(str(tmp), format="XIIDM")
        with open(tmp, "rb") as fi, bz2.open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)


def relax_to_opf_feasible(
    input_path: Path,
    output_path: Path,
    params: Optional[RelaxParams] = None,
) -> Dict[str, Any]:
    """Widen the limits that make the OPF of ``input_path`` infeasible.

    Args:
        input_path: Base case (``.xiidm`` or ``.xiidm.bz2``).
        output_path: Where to write the relaxed case. Not written if the input is
            already OPF-feasible.
        params: Relaxation parameters.

    Returns:
        A report with the OPF statuses and the number of limits changed. Next to
        ``output_path`` the changed limits are listed in
        ``<stem>.relaxed_branches.csv``, ``<stem>.relaxed_voltage_levels.csv`` and
        ``<stem>.relaxed_generators.csv``.

    Raises:
        RelaxationError: If the case is infeasible even with every limit relaxed,
            if no margin makes it feasible, if the written limits differ from the
            intended ones (the output is then removed), or if the written file is
            not OPF-feasible.
    """
    from gridfm_datakit.powsybl import load_net
    from gridfm_datakit.process.process_network import init_julia

    a = params or RelaxParams()
    if output_path.resolve() == input_path.resolve():
        raise ValueError("output would overwrite the input")

    loaded = load_net(str(input_path))
    net, pp_net, maps = loaded.gfm_net, loaded.pp_net, loaded.mapping_p2g
    rates0 = net.branches[:, RATE_A].copy()
    vmin0, vmax0 = net.buses[:, VMIN].copy(), net.buses[:, VMAX].copy()
    qmin0, qmax0 = net.gens[:, QMIN].copy(), net.gens[:, QMAX].copy()
    jl = init_julia(max_iter=a.max_iter, solver_log_dir=None, coinhsl=None)

    report: Dict[str, Any] = {"params": asdict(a)}
    status = str(solve(net, jl)["termination_status"])
    report["opf_status_input"] = status
    logger.info("OPF on the input: %s", status)
    if status == SOLVED:
        report["relaxed_classes"] = "none"
        report["written"] = False
        return report

    free = solve(_relaxed_copy(net, False), jl)
    free_status = str(free["termination_status"])
    logger.info("OPF without thermal limits: %s", free_status)
    wide = free_status != SOLVED
    if wide:
        free = solve(_relaxed_copy(net, True), jl)
        free_status = str(free["termination_status"])
        logger.info(
            "OPF without thermal limits, voltage limits 0.5-1.5 pu and generator Q limits: %s",
            free_status,
        )
        if free_status != SOLVED:
            raise RelaxationError(
                "infeasible even with thermal, voltage and Q limits relaxed: the cause is elsewhere",
            )
    flow, vm, qg = solution_values(net, free)

    pp_buses = pp_net.get_buses()
    over = (rates0 > 0) & (flow > rates0 * 1.0001)
    v_lo = wide & (vm < vmin0 - 1e-6)
    v_hi = wide & (vm > vmax0 + 1e-6)
    q_viol = wide & ~np.isnan(qg) & ((qg > qmax0 + 1e-6) | (qg < qmin0 - 1e-6))
    q_excess = np.where(np.isnan(qg), 0.0, np.maximum(qg - qmax0, qmin0 - qg))
    writable = np.zeros(vm.size, dtype=bool)
    writable[
        [
            r
            for b in pp_buses.index
            if (r := maps.bus.get(b)) is not None and r < vm.size
        ]
    ] = True
    unwritable = int(((v_lo | v_hi) & ~writable).sum())
    v_lo, v_hi = v_lo & writable, v_hi & writable
    logger.info(
        "Limits violated in the relaxed solution: branches %d of %d, bus voltage %d low + %d high of %d, generator Q %d of %d",
        over.sum(),
        rates0.size,
        v_lo.sum(),
        v_hi.sum(),
        vm.size,
        q_viol.sum(),
        qg.size,
    )

    # ---- row -> element maps, needed to write the limits back
    id_of_branch = {row: pid for pid, row in maps.branch.items()}
    id_of_gen = {row: pid for pid, row in maps.gen.items()}
    vl_of_row = {
        maps.bus[b]: pp_buses.voltage_level_id[b]
        for b in pp_buses.index
        if b in maps.bus
    }
    vls = pp_net.get_voltage_levels()
    nominal = vls.nominal_v

    # Most generators the relaxed solution pushes past their Q limit do so only
    # slightly (the relaxed OPF has no cost on Q), so first widen only the large
    # excesses and fall back to smaller tolerances if needed.
    tolerances = (
        [a.q_tolerance] if a.q_tolerance is not None else [50.0, 30.0, 10.0, 0.0]
    )
    solved_trial = False
    margin, trial_status, tol = a.margin, "not run", tolerances[0]
    for tol in tolerances:
        q_out = q_viol & (q_excess > tol)
        attempts = a.max_attempts if tol == tolerances[-1] else 2
        margin, trial_status = a.margin, "not run"
        for _ in range(attempts):
            delta_v = 0.01 + 0.2 * (margin - 1.05)
            rates1, vmin1, vmax1 = rates0.copy(), vmin0.copy(), vmax0.copy()
            qmin1, qmax1 = qmin0.copy(), qmax0.copy()
            rates1[over] = flow[over] * margin
            vmin1[v_lo] = vm[v_lo] - delta_v
            vmax1[v_hi] = vm[v_hi] + delta_v
            # a voltage level has one pair of limits: give every bus in it the widest bounds of the group
            for vl in {
                vl_of_row[r] for r in np.flatnonzero(v_lo | v_hi) if r in vl_of_row
            }:
                rows = [r for r, v in vl_of_row.items() if v == vl]
                vmin1[rows], vmax1[rows] = vmin1[rows].min(), vmax1[rows].max()
            qmax1[q_out] = np.maximum(qmax0[q_out], qg[q_out] * margin + 1.0)
            qmin1[q_out] = np.minimum(qmin0[q_out], qg[q_out] * margin - 1.0)
            trial = deepcopy(net)
            trial.branches[:, RATE_A] = rates1
            trial.buses[:, VMIN], trial.buses[:, VMAX] = vmin1, vmax1
            trial.gens[:, QMIN], trial.gens[:, QMAX] = qmin1, qmax1
            trial_status = str(solve(trial, jl)["termination_status"])
            logger.info(
                "Q tolerance %g MVAr (%d generators), margin %.2f: OPF %s",
                tol,
                q_out.sum(),
                margin,
                trial_status,
            )
            if trial_status == SOLVED:
                solved_trial = True
                break
            margin += a.margin_step
        if solved_trial:
            break
    if not solved_trial:
        raise RelaxationError(
            f"OPF still {trial_status} after the attempts; try a larger margin",
        )

    # ---- write the new limits back to the PowSyBl network
    # thermal: scaled permanent current limits
    factor_of = {id_of_branch[i]: rates1[i] / rates0[i] for i in np.flatnonzero(over)}
    scaled_ids = set()
    if factor_of:
        lim = pp_net.get_operational_limits()
        ix = lim.index
        keep = (ix.get_level_values("type") == "CURRENT") & (
            ix.get_level_values("acceptable_duration") == -1
        )
        keep &= (lim.value < 1e300).to_numpy()
        keep &= ix.get_level_values("element_id").isin(list(factor_of))
        sel = lim[keep]
        factors = np.array(
            [factor_of[e] for e in sel.index.get_level_values("element_id")],
        )
        pp_net.update_operational_limits(
            pd.DataFrame({"value": sel.value.to_numpy() * factors}, index=sel.index),
        )
        scaled_ids = set(sel.index.get_level_values("element_id"))

    # voltage levels: new limits in kV
    changed_vl = {
        vl_of_row[r]: (vmin1[r], vmax1[r])
        for r in sorted(np.flatnonzero(v_lo | v_hi))
        if r in vl_of_row
    }
    if changed_vl:
        ids = list(changed_vl)
        pp_net.update_voltage_levels(
            id=ids,
            low_voltage_limit=[changed_vl[i][0] * nominal[i] for i in ids],
            high_voltage_limit=[changed_vl[i][1] * nominal[i] for i in ids],
        )

    # generators: min_q / max_q. Generators without min/max reactive limits in the
    # network (e.g. Pmax = 0 units) cannot be updated and are left as they are.
    lims = pp_net.get_generators(attributes=["min_q", "max_q"])
    has_q_limits = lims.notna().all(axis=1) & (lims.max_q > lims.min_q)
    q_rows = [
        r
        for r in np.flatnonzero(q_out)
        if r in id_of_gen and has_q_limits[id_of_gen[r]]
    ]
    q_skipped = np.setdiff1d(np.flatnonzero(q_out), q_rows)
    qmin1[q_skipped], qmax1[q_skipped] = qmin0[q_skipped], qmax0[q_skipped]
    if q_rows:
        pp_net.update_generators(
            id=[id_of_gen[r] for r in q_rows],
            min_q=qmin1[q_rows],
            max_q=qmax1[q_rows],
        )
    logger.info(
        "Written: current limits raised on %d of %d branches, voltage limits widened on %d voltage levels, reactive limits widened on %d of %d generators",
        len(scaled_ids),
        len(factor_of),
        len(changed_vl),
        len(q_rows),
        int(q_out.sum()),
    )
    save_xiidm_bz2(pp_net, output_path)

    # ---- verify on the file as written
    check = load_net(str(output_path)).gfm_net
    problems = {
        "branch ratings": ~np.isclose(
            check.branches[:, RATE_A],
            rates1,
            rtol=1e-4,
            atol=1e-6,
        ),
        # buses that are not PowSyBl buses take the limits of their voltage level, so they may only get wider
        "bus voltage bounds": np.where(
            writable,
            ~(
                np.isclose(check.buses[:, VMIN], vmin1, atol=1e-5)
                & np.isclose(check.buses[:, VMAX], vmax1, atol=1e-5)
            ),
            (check.buses[:, VMIN] > vmin0 + 1e-5)
            | (check.buses[:, VMAX] < vmax0 - 1e-5),
        ),
        "generator Q limits": ~(
            np.isclose(check.gens[:, QMIN], qmin1, rtol=1e-4, atol=1e-3)
            & np.isclose(check.gens[:, QMAX], qmax1, rtol=1e-4, atol=1e-3)
        ),
    }
    bad = {k: int(v.sum()) for k, v in problems.items() if v.any()}
    if bad:
        output_path.unlink()
        raise RelaxationError(
            f"limits in the written file differ from the intended ones ({bad}): the element mapping is off. Nothing was kept.",
        )
    final = str(solve(check, jl)["termination_status"])
    logger.info("OPF on the written file: %s", final)
    if final != SOLVED:
        raise RelaxationError(
            f"the written file is not OPF-feasible ({final}): round-trip through XIIDM changed the case",
        )

    # ---- lists of every change
    rows = np.flatnonzero(over)
    csv_paths: Dict[str, Optional[str]] = {}
    path = sibling(output_path, ".relaxed_branches.csv")
    pd.DataFrame(
        {
            "element_id": [id_of_branch[i] for i in rows],
            "from_bus": net.branches[rows, F_BUS].astype(int),
            "to_bus": net.branches[rows, T_BUS].astype(int),
            "rating_mva_before": rates0[rows],
            "rating_mva_after": rates1[rows],
            "factor": rates1[rows] / rates0[rows],
            "flow_mva_in_unconstrained_opf": flow[rows],
            "current_limit_written": [id_of_branch[i] in scaled_ids for i in rows],
        },
    ).sort_values("factor", ascending=False).to_csv(path, index=False)
    csv_paths["branches"] = str(path)
    if changed_vl:
        path = sibling(output_path, ".relaxed_voltage_levels.csv")
        pd.DataFrame(
            {
                "voltage_level_id": list(changed_vl),
                "nominal_kv": [nominal[i] for i in changed_vl],
                "vmin_pu_before": [
                    vls.low_voltage_limit[i] / nominal[i] for i in changed_vl
                ],
                "vmax_pu_before": [
                    vls.high_voltage_limit[i] / nominal[i] for i in changed_vl
                ],
                "vmin_pu_after": [changed_vl[i][0] for i in changed_vl],
                "vmax_pu_after": [changed_vl[i][1] for i in changed_vl],
            },
        ).to_csv(path, index=False)
        csv_paths["voltage_levels"] = str(path)
    if q_rows:
        path = sibling(output_path, ".relaxed_generators.csv")
        pd.DataFrame(
            {
                "generator_id": [id_of_gen[r] for r in q_rows],
                "qmin_mvar_before": qmin0[q_rows],
                "qmax_mvar_before": qmax0[q_rows],
                "qmin_mvar_after": qmin1[q_rows],
                "qmax_mvar_after": qmax1[q_rows],
                "qg_mvar_in_relaxed_opf": qg[q_rows],
            },
        ).to_csv(path, index=False)
        csv_paths["generators"] = str(path)

    report.update(
        {
            "relaxed_classes": "thermal, voltage, reactive" if wide else "thermal",
            "opf_status_relaxed": free_status,
            "opf_status_output": final,
            "written": True,
            "margin": margin,
            "q_tolerance_mvar": tol,
            "branches_total": int(rates0.size),
            "branches_with_raised_limit": int(over.sum()),
            "max_factor": float((rates1[rows] / rates0[rows]).max())
            if len(rows)
            else 1.0,
            "voltage_levels_widened": len(changed_vl),
            "voltage_violations_not_written": unwritable,
            "generators_q_widened": len(q_rows),
            "generators_total": int(qg.size),
            "csv": csv_paths,
        },
    )
    return report


def write_json(path: Path, content: Dict[str, Any]) -> None:
    """Write ``content`` as indented JSON."""
    path.write_text(json.dumps(content, indent=2, default=str))
