"""Locating, downloading and naming OpenSynth RTE7000 snapshots."""

import hashlib
import logging
import re
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

REPO_ID_TEMPLATE = "OpenSynth/D-GITT-RTE7000-{year}"
REPO_TYPE = "dataset"
YEARS = (2021, 2022, 2023)
VARIANTS = ("enrichi", "brut")
DEFAULT_VARIANT = "enrichi"

EXTENSIONS = (".xiidm.bz2", ".xiidm")

# recollement-auto-20210103-0000-enrichi.xiidm.bz2 -> date, time, variant
_REPO_NAME = re.compile(r"-(\d{4})(\d{2})(\d{2})-(\d{4})(?:-(\w+))?\.xiidm")


def _hf():
    """Import ``huggingface_hub`` or explain how to install it."""
    try:
        import huggingface_hub
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "huggingface_hub is required to download RTE7000 snapshots. "
            "Install with: pip install gridfm-datakit[rte7000]",
        ) from e
    return huggingface_hub


def repo_id(year: int) -> str:
    """Return the Hugging Face dataset repository of ``year``.

    Args:
        year: One of :data:`YEARS`.

    Returns:
        The repository id, e.g. ``OpenSynth/D-GITT-RTE7000-2023``.

    Raises:
        ValueError: If ``year`` is not a published RTE7000 year.
    """
    if year not in YEARS:
        raise ValueError(f"No RTE7000 dataset for {year}; published years: {YEARS}")
    return REPO_ID_TEMPLATE.format(year=year)


def snapshot_stem(repo_path: str) -> str:
    """Return the local file stem of a repository path.

    Args:
        repo_path: Path in the dataset repository, e.g.
            ``2021/01/03/recollement-auto-20210103-0000-enrichi.xiidm.bz2``.

    Returns:
        ``YYYY-MM-DD-HHMM``, with ``-<variant>`` appended for any variant other
        than :data:`DEFAULT_VARIANT` so that variants never overwrite each other.

    Raises:
        ValueError: If no date and time can be read from the name.
    """
    m = _REPO_NAME.search(Path(repo_path).name)
    if not m:
        raise ValueError(f"Cannot read date/time from {repo_path!r}")
    y, mo, d, hhmm, variant = m.groups()
    stem = f"{y}-{mo}-{d}-{hhmm}"
    return stem if variant in (None, DEFAULT_VARIANT) else f"{stem}-{variant}"


def extension_of(path: Path) -> str:
    """Return the snapshot extension of ``path`` (``.xiidm.bz2`` or ``.xiidm``)."""
    return next((e for e in EXTENSIONS if path.name.endswith(e)), path.suffix)


def stem_of(path: Path) -> str:
    """Return the file name of ``path`` without its snapshot extension."""
    return path.name[: -len(extension_of(path))]


def sibling(path: Path, tail: str) -> Path:
    """Return the path next to ``path`` with the same stem and ``tail`` appended.

    Args:
        path: A snapshot file.
        tail: New ending, e.g. ``".report.json"``.
    """
    return path.with_name(stem_of(path) + tail)


def md5sum(path: Path) -> str:
    """Return the MD5 hex digest of a file."""
    h = hashlib.md5()  # noqa: S324 - integrity check against the dataset's sidecar, not security
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_path(date: str, time: Optional[str], variant: Optional[str]) -> str:
    """Find the repository path of a snapshot.

    Args:
        date: ``YYYY-MM-DD``; the year selects the dataset repository.
        time: ``HHMM``, or None for the first snapshot of the day.
        variant: ``enrichi`` or ``brut``, or None for any.

    Returns:
        The path inside the dataset repository of ``date``'s year.

    Raises:
        FileNotFoundError: If no snapshot matches (it may be in the dataset's
            list of missing files).
    """
    y, m, d = date.split("-")
    api = _hf().HfApi()
    files = sorted(
        e.path
        for e in api.list_repo_tree(
            repo_id(int(y)),
            repo_type=REPO_TYPE,
            path_in_repo=f"{y}/{m}/{d}",
        )
        if e.path.endswith(".xiidm.bz2")
    )
    if time:
        files = [f for f in files if f"-{y}{m}{d}-{time}-" in f]
    if variant:
        files = [f for f in files if f.endswith(f"-{variant}.xiidm.bz2")]
    if not files:
        raise FileNotFoundError(
            f"No .xiidm.bz2 for {date} (time={time}, variant={variant}). "
            "The snapshot may be listed in the dataset's missing-files list.",
        )
    return files[0]


def download_snapshot(
    out_dir: Path,
    date: str,
    time: Optional[str] = None,
    variant: Optional[str] = DEFAULT_VARIANT,
) -> Path:
    """Download one snapshot, verify its MD5 and store it as ``<out_dir>/<stem>.xiidm.bz2``.

    A file already present with a matching MD5 is not downloaded again.

    Args:
        out_dir: Folder for the raw snapshot.
        date: ``YYYY-MM-DD``.
        time: ``HHMM``, or None for the first snapshot of the day.
        variant: ``enrichi`` or ``brut``, or None for any.

    Returns:
        Path of the verified snapshot.

    Raises:
        ValueError: If the MD5 of the downloaded file differs from the dataset's.
    """
    hf = _hf()
    path = pick_path(date, time, variant)
    rid = repo_id(int(date.split("-")[0]))
    final = out_dir / f"{snapshot_stem(path)}.xiidm.bz2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # hf_hub_download mirrors the repo's folder layout: fetch into a scratch
    # folder and move the verified file to its flat name.
    scratch = out_dir / ".download"
    try:
        expected = None
        try:
            md5_file = Path(
                hf.hf_hub_download(
                    rid,
                    path + ".md5",
                    repo_type=REPO_TYPE,
                    local_dir=scratch,
                ),
            )
            expected = md5_file.read_text().split()[0].strip().lower()
        except Exception as e:  # sidecar absent or unreadable
            logger.warning("No MD5 sidecar for %s, integrity not verified: %s", path, e)

        if final.exists() and expected and md5sum(final) == expected:
            logger.info("%s already downloaded, MD5 OK", final.name)
            return final

        logger.info("Downloading %s/%s", rid, path)
        local = Path(
            hf.hf_hub_download(rid, path, repo_type=REPO_TYPE, local_dir=scratch),
        )
        if expected:
            actual = md5sum(local)
            if actual != expected:
                raise ValueError(
                    f"MD5 mismatch for {path}: expected {expected}, got {actual}",
                )
            logger.info("MD5 OK (%s)", actual)
        shutil.move(str(local), final)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    logger.info("Saved %s (%.2f MB)", final, final.stat().st_size / 1e6)
    return final
