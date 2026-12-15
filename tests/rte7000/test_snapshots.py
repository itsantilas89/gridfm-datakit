"""File naming and dataset selection for RTE7000 snapshots (no network access)."""

from pathlib import Path

import pytest

from gridfm_datakit.rte7000.snapshots import (
    repo_id,
    sibling,
    snapshot_stem,
    stem_of,
)


def test_snapshot_stem_default_variant():
    path = "2021/01/03/recollement-auto-20210103-0000-enrichi.xiidm.bz2"
    assert snapshot_stem(path) == "2021-01-03-0000"


def test_snapshot_stem_other_variant_does_not_collide():
    path = "2021/01/03/recollement-auto-20210103-0000-brut.xiidm.bz2"
    assert snapshot_stem(path) == "2021-01-03-0000-brut"


def test_snapshot_stem_unknown_name_fails():
    with pytest.raises(ValueError, match="Cannot read date/time"):
        snapshot_stem("2021/01/03/something-else.xiidm.bz2")


@pytest.mark.parametrize("name", ["a.xiidm.bz2", "a.xiidm"])
def test_stem_and_sibling(name):
    assert stem_of(Path("dir") / name) == "a"
    assert sibling(Path("dir") / name, ".report.json") == Path("dir/a.report.json")


def test_repo_id_per_year():
    assert repo_id(2023) == "OpenSynth/D-GITT-RTE7000-2023"
    with pytest.raises(ValueError, match="No RTE7000 dataset"):
        repo_id(2019)
