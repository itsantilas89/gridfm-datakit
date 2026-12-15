"""Give an RTE7000 snapshot a synthetic nominal operating state.

gridfm-datakit scales the *existing* per-bus loads, so the network needs non-zero
nominal loads, and the raw snapshots have all loads at 0 MW. Generator setpoints
are not needed: datakit's OPF solves Pg itself (and in ``mode: pf`` overwrites it
with the OPF result), and the load is sized from the sum of Pmax, not from a
dispatch. The base case keeps only the main connected component (optionally only
voltage levels at or above ``min_kv``) and sets:

* load ``p0``/``q0``: total load = ``load_fraction`` * sum of Pmax of the
  connected generators, split over the connected loads (lognormal weights with
  ``weight_sigma``, uniform for 0), ``q`` from ``power_factor``;
* connected generators with Pmax = 0 are disconnected (they cannot produce and
  would sit on a PQ bus);
* voltage regulation on every connected generator with Pmax > 0 (datakit's PF
  needs each in-service generator on a PV bus; the snapshots mark most as
  non-regulating), target voltage = nominal kV * ``vm_setpoint``;
* the slack terminal on the generator with the largest Pmax (the snapshot's own sits
  on a busbar without a generator, which leaves the PF nothing to balance on);
* symmetric reactive limits for generators that have none, and the capability
  curves collapsed to min/max (PowSyBl's MATPOWER export drops curves);
* voltage limits ``vlimits`` on every voltage level, boundary and battery
  injections at 0.

The operating point is **synthetic, not real RTE data**.
"""

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BaseCaseParams:
    """Parameters of :func:`make_base_case`.

    Attributes:
        load_fraction: Total load / sum of Pmax of connected generators. 0.2 works
            on the whole grid; the 225/380 kV subgrid also takes 0.5.
        power_factor: Power factor of every load.
        weight_sigma: Lognormal sigma of the per-load weights (0 = uniform).
        vm_setpoint: Per-unit voltage target of the regulating generators.
        q_limit_ratio: ``Qmax = -Qmin = ratio * Pmax`` for generators without
            reactive limits (0 = skip).
        vlimits: Per-unit voltage bounds written to every voltage level
            (``(0, 0)`` keeps the file's own limits).
        min_kv: Keep only voltage levels with ``nominal_v`` at or above this (kV);
            0 keeps the whole grid, 200 the 225/380 kV grid.
        seed: Seed of the load weights.
    """

    load_fraction: float = 0.2
    power_factor: float = 0.98
    weight_sigma: float = 0.5
    vm_setpoint: float = 1.0
    q_limit_ratio: float = 0.4
    vlimits: Tuple[float, float] = (0.9, 1.1)
    min_kv: float = 0.0
    seed: int = 0


def remove_voltage_levels(net, vl_ids: Iterable[str]) -> None:
    """Remove voltage levels together with every branch that touches them."""
    vl = set(vl_ids)
    if not vl:
        return
    doomed = []
    for getter, cols in (
        (net.get_lines, ("voltage_level1_id", "voltage_level2_id")),
        (net.get_2_windings_transformers, ("voltage_level1_id", "voltage_level2_id")),
        (
            net.get_3_windings_transformers,
            ("voltage_level1_id", "voltage_level2_id", "voltage_level3_id"),
        ),
        (net.get_dangling_lines, ("voltage_level_id",)),
        (net.get_hvdc_lines, ("converter_station1_id", "converter_station2_id")),
    ):
        df = getter()
        if len(df) and all(c in df for c in cols):
            doomed += df.index[df[list(cols)].isin(vl).any(axis=1)].tolist()
    if doomed:
        net.remove_elements(doomed)
    net.remove_elements(sorted(vl))


def keep_main_component(net) -> int:
    """Drop everything outside the largest connected component.

    Returns:
        The number of voltage levels removed.
    """
    b = net.get_buses()
    comp = b.connected_component
    main = comp.value_counts().idxmax()
    vls = set(b.voltage_level_id[comp != main]) - set(b.voltage_level_id[comp == main])
    remove_voltage_levels(net, vls)
    return len(vls)


def _counts(net) -> Dict[str, int]:
    return {
        "voltage_levels": len(net.get_voltage_levels()),
        "buses": len(net.get_buses()),
        "loads": len(net.get_loads()),
        "generators": len(net.get_generators()),
    }


def make_base_case(net, params: BaseCaseParams) -> Dict[str, Any]:
    """Turn an injection-free RTE7000 network into a datakit-ready base case.

    Args:
        net: A pypowsybl network, modified in place.
        params: The parameters of the base case.

    Returns:
        A report with the parameters and everything that was changed.

    Raises:
        ValueError: If there is no connected generator or load left.
    """
    rng = np.random.default_rng(params.seed)
    report: Dict[str, Any] = {
        "synthetic": "operating point and limits are NOT real RTE data",
        "params": asdict(params),
    }

    before = _counts(net)
    if params.min_kv > 0:
        vls = net.get_voltage_levels(attributes=["nominal_v"])
        remove_voltage_levels(net, vls.index[vls.nominal_v < params.min_kv])
    dropped = keep_main_component(net)  # datakit needs a single connected component
    report["pruning"] = {
        "min_kv": params.min_kv,
        "before": before,
        "disconnected_levels_dropped": dropped,
        "after": _counts(net),
    }
    logger.info("Kept %s (from %s)", report["pruning"]["after"], before)

    gens = net.get_generators(
        attributes=[
            "max_p",
            "min_p",
            "voltage_regulator_on",
            "voltage_level_id",
            "connected",
        ],
    )
    # a connected unit with Pmax = 0 produces nothing but would sit on a PQ bus,
    # which datakit's PF rejects
    idle = gens.index[gens.connected & (gens.max_p <= 0)]
    if len(idle):
        net.update_generators(id=idle, connected=[False] * len(idle))
    report["idle_generators_disconnected"] = list(idle)
    logger.info("%d connected generators with Pmax = 0 disconnected", len(idle))
    gens = gens[gens.connected & (gens.max_p > 0)]
    loads = net.get_loads(attributes=["connected"])
    loads = loads[loads.connected]
    if gens.empty or loads.empty:
        raise ValueError("no connected generators or loads left in the main component")

    # ---- loads
    total_load = params.load_fraction * gens.max_p.sum()
    w = (
        rng.lognormal(0.0, params.weight_sigma, len(loads))
        if params.weight_sigma > 0
        else np.ones(len(loads))
    )
    p0 = total_load * w / w.sum()
    q0 = p0 * np.tan(np.arccos(params.power_factor))
    all_loads = net.get_loads(attributes=[])
    z = np.zeros(len(all_loads))
    net.update_loads(
        id=all_loads.index,
        p0=z,
        q0=z,
    )  # disconnected loads: defined, zero
    net.update_loads(id=loads.index, p0=p0, q0=q0)

    # ---- generators: no dispatch (datakit's OPF solves Pg), regulation on
    pmax = gens.max_p.to_numpy()
    vls = net.get_voltage_levels(attributes=["nominal_v"])
    nom = vls.nominal_v.reindex(gens.voltage_level_id).to_numpy()
    reg = gens.voltage_regulator_on.to_numpy()
    all_gens = net.get_generators(attributes=[])
    z = np.zeros(len(all_gens))
    net.update_generators(id=all_gens.index, target_p=z, target_q=z)
    # PowerModels' PF asserts that every in-service generator sits on a PV/slack
    # bus, and the MATPOWER export types buses from voltage regulation.
    off = gens.index[~reg]
    net.update_generators(
        id=off,
        voltage_regulator_on=np.ones(len(off), dtype=bool),
        target_v=nom[~reg] * params.vm_setpoint,
    )
    report["regulation"] = {
        "generators_switched_on": int(len(off)),
        "vm_setpoint": params.vm_setpoint,
    }
    logger.info(
        "Voltage regulation switched on for %d of %d generators",
        len(off),
        len(gens),
    )

    # ---- slack on the largest generator: the snapshots' own slack terminal sits on
    # a busbar without a generator, which the MATPOWER export turns into a REF bus
    # that has nothing to balance on.
    old_slack = net.get_extensions("slackTerminal")
    if len(old_slack):
        net.remove_extensions("slackTerminal", list(old_slack.index))
    top = gens.index[int(np.argmax(pmax))]
    top_vl = gens.voltage_level_id[top]
    net.create_extensions(
        "slackTerminal",
        pd.DataFrame(
            {"element_id": [top]},
            index=pd.Index([top_vl], name="voltage_level_id"),
        ),
    )
    report["slack"] = {
        "generator": top,
        "voltage_level": top_vl,
        "pmax_mw": float(pmax.max()),
        "replaced": old_slack.reset_index().to_dict("records"),
    }
    logger.info("Slack terminal moved to generator %s (Pmax %.0f MW)", top, pmax.max())

    # voltage targets for every regulating generator, also disconnected or Pmax = 0
    # ones, otherwise PowSyBl validation rejects a regulator that is on without one
    allg = net.get_generators(attributes=["voltage_regulator_on", "voltage_level_id"])
    allg = allg[allg.voltage_regulator_on]
    nom_all = vls.nominal_v.reindex(allg.voltage_level_id).to_numpy()
    net.update_generators(id=allg.index, target_v=nom_all * params.vm_setpoint)

    # ---- reactive limits: collapse capability curves, then fill degenerate limits
    curves = net.get_reactive_capability_curve_points()
    if len(curves):
        rng_q = curves.groupby(level=0).agg(
            min_q=("min_q", "min"),
            max_q=("max_q", "max"),
        )
        rng_q = rng_q[rng_q.index.isin(gens.index)]
        net.create_minmax_reactive_limits(
            id=rng_q.index,
            min_q=rng_q.min_q,
            max_q=rng_q.max_q,
        )
        logger.info(
            "Capability curves collapsed to min/max for %d generators",
            len(rng_q),
        )
    if params.q_limit_ratio > 0:
        full = net.get_generators(
            attributes=["reactive_limits_kind", "min_q", "max_q", "max_p"],
        )
        bad = full[
            (full.reactive_limits_kind == "MIN_MAX")
            & ((full.max_q - full.min_q) <= 0)
            & full.index.isin(gens.index)
        ]
        if len(bad):
            q = params.q_limit_ratio * bad.max_p
            net.create_minmax_reactive_limits(id=bad.index, min_q=-q, max_q=q)
        report["degenerate_reactive_limits_replaced"] = int(len(bad))
        logger.info("Degenerate reactive limits replaced for %d generators", len(bad))

    # ---- other injections that need a defined state
    bat = net.get_batteries(attributes=[])
    if len(bat):
        z = np.zeros(len(bat))
        net.update_batteries(id=bat.index, target_p=z, target_q=z)
    dl = net.get_dangling_lines(attributes=[])
    if len(dl):
        z = np.zeros(len(dl))
        net.update_dangling_lines(id=dl.index, p0=z, q0=z)

    # ---- voltage bounds (datakit takes VMIN/VMAX from the voltage levels)
    if tuple(params.vlimits) != (0.0, 0.0):
        vl = net.get_voltage_levels(attributes=["nominal_v"])
        net.update_voltage_levels(
            id=vl.index,
            low_voltage_limit=vl.nominal_v * params.vlimits[0],
            high_voltage_limit=vl.nominal_v * params.vlimits[1],
        )

    try:
        net.validate()
    except Exception as e:  # noqa: BLE001
        logger.warning("validate(): %s", e)
    report["totals_mw"] = {"load": float(p0.sum()), "pmax": float(pmax.sum())}
    logger.info(
        "Load total %.0f MW, Pmax %.0f MW, %d generators",
        p0.sum(),
        pmax.sum(),
        len(gens),
    )
    return report
