"""Preparation of OpenSynth RTE7000 grid snapshots for gridfm-datakit.

Scope
-----
This package is written for the **OpenSynth D-GITT-RTE7000** datasets
(``OpenSynth/D-GITT-RTE7000-2021``, ``-2022`` and ``-2023`` on Hugging Face), and
for nothing else. It works around properties these node-breaker XIIDM snapshots
have (all loads at 0 MW, no generator setpoints, about a hundred islands, mostly
non-regulating generators, a slack terminal on a busbar without generator, limits
too tight for an OPF). It is **not** a general reader for OpenSynth data: if
OpenSynth publishes other datasets, re-assess this code against them before using
it. Other grids, in XIIDM or any other format, are read by the regular readers and
are not affected by this package.

The result is a *synthetic* operating point on the RTE7000 topology, not real RTE
data. Every step records what it changed in a report next to its output.

Nothing in this package is imported by the rest of datakit; it needs the optional
dependencies installed with ``pip install gridfm-datakit[rte7000]``.
"""

from gridfm_datakit.rte7000.prepare import (
    PrepareConfig,
    PrepareResult,
    prepare_snapshot,
)

__all__ = ["PrepareConfig", "PrepareResult", "prepare_snapshot"]
