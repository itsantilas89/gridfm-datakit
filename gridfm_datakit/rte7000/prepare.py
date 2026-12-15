"""Prepare an RTE7000 snapshot for gridfm-datakit: download, connect, base case, OPF limits.

The steps, each of which writes its output and a report next to it:

1. **download** the snapshot of ``snapshot.date`` / ``time`` / ``variant`` from
   Hugging Face (MD5 verified), or use ``snapshot.file``;
2. **connect** (``connect: true``) every disconnected element and join islands,
   see :mod:`gridfm_datakit.rte7000.connect`;
3. **base case**: keep the main component and set a synthetic operating point, see
   :mod:`gridfm_datakit.rte7000.base_case`;
4. **relax** the limits that make the OPF infeasible, see
   :mod:`gridfm_datakit.rte7000.relax`;
5. **check** that the result has what datakit needs, see
   :mod:`gridfm_datakit.rte7000.check`.

The result is a file for a datakit config with ``network.reader: powsybl``.
"""

import logging
import shutil
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from gridfm_datakit.rte7000.base_case import BaseCaseParams, make_base_case
from gridfm_datakit.rte7000.check import check_file
from gridfm_datakit.rte7000.relax import (
    RelaxParams,
    relax_to_opf_feasible,
    save_xiidm_bz2,
    write_json,
)
from gridfm_datakit.rte7000.snapshots import (
    DEFAULT_VARIANT,
    VARIANTS,
    download_snapshot,
    sibling,
    stem_of,
)

logger = logging.getLogger(__name__)


@dataclass
class SnapshotSelection:
    """Which snapshot to prepare.

    Either ``file`` (a local ``.xiidm`` or ``.xiidm.bz2``) or ``date`` is given.

    Attributes:
        file: Path of a snapshot already on disk.
        date: ``YYYY-MM-DD`` of the snapshot to download (the year selects the dataset).
        time: ``HHMM``; None takes the first snapshot of the day.
        variant: ``enrichi`` or ``brut``.
    """

    file: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    variant: str = DEFAULT_VARIANT


@dataclass
class PrepareConfig:
    """Configuration of :func:`prepare_snapshot`; the ``rte7000:`` block of a YAML file.

    Attributes:
        snapshot: Which snapshot to prepare.
        output_dir: Folder for ``raw/``, ``connected/``, ``base/`` and ``prepared/``.
        connect: Reconnect every disconnected element first (recommended). With
            False the other fixes are applied to the snapshot as it is, see the
            RTE7000 manual page for what that costs.
        base_case: Parameters of the synthetic operating point.
        relax: Parameters of the OPF-limit relaxation.
    """

    snapshot: SnapshotSelection = field(default_factory=SnapshotSelection)
    output_dir: str = "scripts/grids/private_data/opensynth_rte7k"
    connect: bool = True
    base_case: BaseCaseParams = field(default_factory=BaseCaseParams)
    relax: RelaxParams = field(default_factory=RelaxParams)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PrepareConfig":
        """Build a config from a parsed YAML dict, rejecting unknown keys.

        Args:
            raw: The content of the ``rte7000:`` block.

        Returns:
            The config, with defaults for every missing key.

        Raises:
            ValueError: On an unknown key, an invalid value, or if neither
                ``snapshot.file`` nor ``snapshot.date`` is given.
        """

        def build(kind, values, where):
            values = dict(values or {})
            known = {f.name for f in fields(kind)}
            unknown = set(values) - known
            if unknown:
                raise ValueError(
                    f"unknown key(s) {sorted(unknown)} in {where}; valid: {sorted(known)}",
                )
            return kind(**values)

        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"unknown key(s) {sorted(unknown)} in rte7000; valid: {sorted(known)}",
            )
        base = build(BaseCaseParams, raw.get("base_case"), "rte7000.base_case")
        base.vlimits = tuple(base.vlimits)
        config = cls(
            snapshot=build(SnapshotSelection, raw.get("snapshot"), "rte7000.snapshot"),
            output_dir=raw.get("output_dir", cls.output_dir),
            connect=raw.get("connect", True),
            base_case=base,
            relax=build(RelaxParams, raw.get("relax"), "rte7000.relax"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Check the values; raise ``ValueError`` on the first problem."""
        s = self.snapshot
        if bool(s.file) == bool(s.date):
            raise ValueError("rte7000.snapshot needs exactly one of 'file' and 'date'")
        if s.variant not in VARIANTS:
            raise ValueError(f"rte7000.snapshot.variant must be one of {VARIANTS}")
        if not isinstance(self.connect, bool):
            raise ValueError("rte7000.connect must be true or false")
        b = self.base_case
        if not 0 < b.load_fraction <= 1:
            raise ValueError("rte7000.base_case.load_fraction must be in (0, 1]")
        if not 0 < b.power_factor <= 1:
            raise ValueError("rte7000.base_case.power_factor must be in (0, 1]")


@dataclass
class PrepareResult:
    """What :func:`prepare_snapshot` produced.

    Attributes:
        prepared: The file to use as ``network.file`` with ``reader: powsybl``.
        report: Path of the JSON report of the whole preparation.
        ready: True if the final checks found no problem.
        problems: The failed checks, if any.
    """

    prepared: Path
    report: Path
    ready: bool
    problems: list


def prepare_snapshot(config: PrepareConfig) -> PrepareResult:
    """Run the preparation described in the module docstring.

    Args:
        config: What to prepare and how.

    Returns:
        The path of the prepared file, the report and the outcome of the checks.

    Raises:
        gridfm_datakit.rte7000.relax.RelaxationError: If the OPF cannot be made feasible.
        FileNotFoundError: If ``snapshot.file`` does not exist or no snapshot matches.
    """
    import pypowsybl as pp

    config.validate()
    out = Path(config.output_dir)
    s = config.snapshot
    report: Dict[str, Any] = {
        "tool": "gridfm_datakit rte7000 prepare",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": "operating point and limits are NOT real RTE data",
        "config": asdict(config),
    }

    # 1. snapshot
    if s.file:
        raw_path = Path(s.file)
        if not raw_path.is_file():
            raise FileNotFoundError(raw_path)
    else:
        raw_path = download_snapshot(out / "raw", s.date, s.time, s.variant)
    stem = stem_of(raw_path)
    tag = stem if config.connect else f"{stem}-unconnected"
    report["input"] = str(raw_path)

    net = pp.network.load(str(raw_path))

    # 2. connect
    if config.connect:
        from gridfm_datakit.rte7000.connect import connect_network

        report["connect"] = connect_network(net)
        connected_path = out / "connected" / f"{stem}.xiidm.bz2"
        save_xiidm_bz2(net, connected_path)
        logger.info("Wrote %s", connected_path)
    else:
        logger.warning(
            "connect: false - the snapshot is used as it is: about half of its generators "
            "stay disconnected and it has many islands",
        )

    # 3. base case
    base_path = out / "base" / f"{tag}-base.xiidm.bz2"
    report["base_case"] = make_base_case(net, config.base_case)
    save_xiidm_bz2(net, base_path)
    write_json(sibling(base_path, ".report.json"), report["base_case"])
    logger.info("Wrote %s", base_path)

    # 4. relax
    prepared = out / "prepared" / f"{tag}.xiidm.bz2"
    relax_report = relax_to_opf_feasible(base_path, prepared, config.relax)
    if not relax_report["written"]:  # already OPF-feasible: the base case is the result
        prepared.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_path, prepared)
    report["relax"] = relax_report
    logger.info("Wrote %s", prepared)

    # 5. check
    check = check_file(prepared)
    report["check"] = check
    report["prepared"] = str(prepared)
    report_path = sibling(prepared, ".report.json")
    write_json(report_path, report)
    logger.info("Wrote %s", report_path)

    problems = check["problems"]
    for p in problems:
        logger.error("Not ready for datakit: %s", p)
    return PrepareResult(prepared, report_path, not problems, problems)
