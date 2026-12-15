"""Reconnect the disconnected elements of an RTE7000 snapshot.

The snapshots are node-breaker networks in which many elements have an open
terminal (about half of the generators, many lines) and in which busbars are
split by open couplers, leaving about a hundred islands. This step closes
switches so that no element is left disconnected, and joins islands that sit in
the same voltage level as the main grid. It does not invent equipment: islands
without any equipment linking them to the main grid stay separate (and are dropped
later by :func:`gridfm_datakit.rte7000.base_case.keep_main_component`).

How it works:

1. ``network.connect()`` on every element with a disconnected terminal; this may
   operate breakers, disconnectors and fictitious switches.
2. ``connect()`` refuses other switch kinds (e.g. open load-break switches), so for
   terminals that are still disconnected, the open switches on the cheapest path
   to a busbar section are closed, preferring busbars of the main component.
3. Islands that sit next to the main grid in the same voltage level (busbars split
   by an open coupler) are joined by closing the cheapest switch path between them.
"""

import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)

# getter name on the Network -> elements that can have disconnected terminals.
# Terminal columns are discovered from the "connected*" columns of each table.
ELEMENT_GETTERS = [
    "get_lines",
    "get_2_windings_transformers",
    "get_3_windings_transformers",
    "get_generators",
    "get_loads",
    "get_shunt_compensators",
    "get_dangling_lines",
    "get_static_var_compensators",
    "get_batteries",
    "get_vsc_converter_stations",
    "get_lcc_converter_stations",
]

Terminal = Tuple[str, str, str, int]  # kind, element id, voltage level id, node


def terminal_columns(df: pd.DataFrame) -> List[Tuple[str, str, str]]:
    """Return ``(connected column, voltage level column, node column)`` per terminal of a table."""
    cols = []
    for c in df.columns:
        if c == "connected" or (
            c.startswith("connected") and c[len("connected") :].isdigit()
        ):
            s = c[len("connected") :]
            cols.append(
                (c, f"voltage_level{s}_id" if s else "voltage_level_id", f"node{s}"),
            )
    return cols


def disconnected_terminals(net) -> List[Terminal]:
    """List every disconnected terminal of a node-breaker network.

    Args:
        net: A pypowsybl network.

    Returns:
        ``(element kind, element id, voltage level id, node)`` for each terminal.
    """
    out = []
    for getter in ELEMENT_GETTERS:
        df = getattr(net, getter)(all_attributes=True)
        for c, vl, node in terminal_columns(df):
            if node not in df.columns:  # e.g. bus-breaker voltage levels
                continue
            for i in df.index[~df[c].astype(bool)]:
                out.append((getter[4:], i, df.at[i, vl], int(df.at[i, node])))
    return out


def component_sizes(net) -> List[int]:
    """Return the number of buses of each connected component, largest first."""
    return net.get_buses()["connected_component"].value_counts().tolist()


def _vl_graph(net, vl_id: str):
    """Graph of one voltage level: edge weight 0 = closed/internal, 1 = open switch."""
    topo = net.get_node_breaker_topology(vl_id)
    g = nx.Graph()
    for sid, r in topo.switches.iterrows():
        w = 1 if r["open"] else 0
        a, b = int(r["node1"]), int(r["node2"])
        if g.has_edge(a, b) and g[a][b]["w"] <= w:
            continue  # keep the cheapest of parallel switches
        g.add_edge(a, b, w=w, switch=sid)
    for r in topo.internal_connections.itertuples():
        g.add_edge(int(r.node1), int(r.node2), w=0, switch=None)
    busbars = set(
        topo.nodes.index[topo.nodes["connectable_type"] == "BUSBAR_SECTION"],
    )
    node_to_busbar = topo.nodes.loc[list(busbars), "connectable_id"].to_dict()
    return g, node_to_busbar


def _close(net, switch_ids: Iterable[str]) -> None:
    ids = list(switch_ids)
    if ids:
        net.update_switches(
            pd.DataFrame({"open": False}, index=pd.Index(ids, name="id")),
        )


def _close_path_to_busbar(net, g, node_to_busbar, node, preferred_busbars) -> List[str]:
    """Close the open switches on the cheapest path from ``node`` to a busbar; return their ids."""
    if node not in g:
        return []
    dist, paths = nx.single_source_dijkstra(g, node, weight="w")
    reachable = [n for n in node_to_busbar if n in dist]
    if not reachable:
        return []
    preferred = [n for n in reachable if node_to_busbar[n] in preferred_busbars]
    target = min(preferred or reachable, key=lambda n: dist[n])
    path = paths[target]
    to_close = []
    for a, b in zip(path, path[1:]):
        edge = g[a][b]
        if edge["w"] == 1:
            to_close.append(edge["switch"])
            edge["w"] = 0  # later terminals in this voltage level see it as closed
    _close(net, to_close)
    return to_close


def _close_remaining_paths(net, terminals: List[Terminal]) -> Tuple[int, int]:
    """Fallback for terminals ``connect()`` could not handle; return ``(fixed, skipped)``."""
    buses = net.get_buses()
    main = buses["connected_component"].value_counts().idxmax()
    main_buses = set(buses.index[buses["connected_component"] == main])
    bbs = net.get_busbar_sections()
    preferred = set(bbs.index[bbs["bus_id"].isin(main_buses)])

    graphs: Dict[str, Any] = {}
    fixed, skipped = 0, 0
    for _kind, _eid, vl, node in terminals:
        try:
            if vl not in graphs:
                graphs[vl] = _vl_graph(net, vl)
        except Exception:  # not a node-breaker voltage level
            skipped += 1
            continue
        g, node_to_busbar = graphs[vl]
        if _close_path_to_busbar(net, g, node_to_busbar, node, preferred):
            fixed += 1
        else:
            skipped += 1
    return fixed, skipped


def _node_bus_table(net) -> Dict[Tuple[str, int], str]:
    """Map ``(voltage level, node)`` to a bus id, from every element terminal that sits on a bus."""
    table = {}
    for getter in ELEMENT_GETTERS:
        df = getattr(net, getter)(all_attributes=True)
        for c, vl, node in terminal_columns(df):
            bus = f"bus{c[len('connected') :]}_id"
            if node in df.columns and bus in df.columns:
                for v, nd, b in zip(df[vl], df[node], df[bus]):
                    if b:
                        table[(v, int(nd))] = b
    return table


def merge_islands(net, max_rounds: int = 10) -> int:
    """Join islands to the main grid by closing switches inside voltage levels.

    Typical case: a substation whose busbars are split by an open coupler, so one
    busbar (with its lines) forms an island next to the main grid. Per round,
    every island gets the cheapest (fewest open switches) path to a main-grid node
    in one of its voltage levels closed.

    Args:
        net: A pypowsybl network, modified in place.
        max_rounds: Upper bound on the number of rounds.

    Returns:
        The number of switches closed.
    """
    total = 0
    for _ in range(max_rounds):
        buses = net.get_buses()
        vc = buses["connected_component"].value_counts()
        if len(vc) < 2:
            break
        main = vc.index[0]
        comp_of_bus = buses["connected_component"].to_dict()
        bbs = net.get_busbar_sections()
        table = _node_bus_table(net)
        nodes_of_vl: Dict[str, Dict[int, str]] = {}
        for (v, node), bus in table.items():
            nodes_of_vl.setdefault(v, {})[node] = bus
        touched, closed_this_round = set(), 0

        for comp in vc.index[1:]:
            for vl in sorted(
                set(
                    buses.loc[buses["connected_component"] == comp, "voltage_level_id"],
                ),
            ):
                if vl in touched:
                    continue
                try:
                    g, node_to_busbar = _vl_graph(net, vl)
                except Exception:  # not node-breaker
                    continue
                known = dict(nodes_of_vl.get(vl, {}))
                for node, bb in node_to_busbar.items():
                    bus = bbs.at[bb, "bus_id"]
                    if bus:
                        known[node] = bus
                zero = nx.Graph()
                zero.add_nodes_from(g.nodes)
                zero.add_edges_from(
                    (a, b) for a, b, d in g.edges(data=True) if d["w"] == 0
                )
                src: List[int] = []
                dst: List[int] = []
                for cluster in nx.connected_components(zero):
                    comps = {
                        comp_of_bus[known[n]]
                        for n in cluster
                        if n in known and known[n] in comp_of_bus
                    }
                    if comp in comps:
                        src += cluster
                    elif main in comps:
                        dst += cluster
                if not src or not dst:
                    continue
                dist, paths = nx.multi_source_dijkstra(g, src, weight="w")
                reachable = [n for n in dst if n in dist]
                if not reachable:
                    continue
                path = paths[min(reachable, key=lambda n: dist[n])]
                to_close = [
                    g[a][b]["switch"]
                    for a, b in zip(path, path[1:])
                    if g[a][b]["w"] == 1
                ]
                if to_close:
                    _close(net, to_close)
                    closed_this_round += len(to_close)
                    touched.add(vl)
                    break  # island handled for this round
        total += closed_this_round
        if not closed_this_round:
            break
    return total


def connect_network(net, merge_buses: bool = True) -> Dict[str, Any]:
    """Reconnect every disconnected element of ``net`` and join islands to the main grid.

    Args:
        net: A pypowsybl node-breaker network, modified in place.
        merge_buses: Also close couplers to join islands to the main grid (step 3).

    Returns:
        A report with the component sizes and disconnected terminals before and
        after, the switches closed and the islands that remain.
    """
    switches_before = net.get_switches()["open"].copy()
    sizes_before = component_sizes(net)
    terms = disconnected_terminals(net)
    report: Dict[str, Any] = {
        "components_before": len(sizes_before),
        "main_component_buses_before": sizes_before[0],
        "disconnected_terminals_before": len(terms),
        "disconnected_terminals_by_kind": dict(Counter(t[0] for t in terms)),
    }
    logger.info(
        "Connected components: %d (main: %d buses); disconnected terminals: %d",
        len(sizes_before),
        sizes_before[0],
        len(terms),
    )

    if terms:
        for i in sorted({t[1] for t in terms}):
            net.connect(i, operate_disconnectors=True, operate_fictitious=True)
        terms = disconnected_terminals(net)
        logger.info("After connect(): %d terminals still disconnected", len(terms))
    if terms:
        fixed, skipped = _close_remaining_paths(net, terms)
        terms = disconnected_terminals(net)
        logger.info(
            "Closed switch paths to busbars: fixed %d, skipped %d, still disconnected %d",
            fixed,
            skipped,
            len(terms),
        )
    if merge_buses and len(component_sizes(net)) > 1:
        n_merged = merge_islands(net)
        report["switches_closed_to_join_islands"] = n_merged
        logger.info(
            "Joined islands: closed %d switches, %d components left",
            n_merged,
            len(component_sizes(net)),
        )

    switches_after = net.get_switches()["open"]
    closed = switches_before[
        switches_before & ~switches_after.reindex(switches_before.index)
    ]
    sizes_after = component_sizes(net)
    report.update(
        {
            "switches_closed": len(closed),
            "switches_closed_by_kind": net.get_switches()
            .loc[closed.index, "kind"]
            .value_counts()
            .to_dict(),
            "components_after": len(sizes_after),
            "main_component_buses_after": sizes_after[0],
            "disconnected_terminals_after": len(terms),
            "unreconnected_terminals": [list(t) for t in terms[:50]],
            "remaining_island_sizes": dict(Counter(sizes_after[1:])),
        },
    )
    logger.info(
        "Switches closed: %d; components %d -> %d (main grid %d -> %d buses)",
        len(closed),
        len(sizes_before),
        len(sizes_after),
        sizes_before[0],
        sizes_after[0],
    )
    return report
