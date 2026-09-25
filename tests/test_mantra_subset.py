"""Tests for MANTRA subset sharding."""

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "topobench"
    / "data"
    / "utils"
    / "mantra_subset.py"
)
SPEC = importlib.util.spec_from_file_location("mantra_subset", MODULE_PATH)
mantra_subset = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(mantra_subset)


def test_select_mantra_subset_returns_deterministic_shards():
    data = [{"id": index} for index in range(10)]

    first = mantra_subset.select_mantra_subset(
        data, subset_size=3, subset_seed=7, subset_index=0
    )
    second = mantra_subset.select_mantra_subset(
        data, subset_size=3, subset_seed=7, subset_index=1
    )
    repeated = mantra_subset.select_mantra_subset(
        data, subset_size=3, subset_seed=7, subset_index=0
    )

    assert first == repeated
    assert len(first) == 3
    assert len(second) == 3
    assert {item["id"] for item in first}.isdisjoint(
        {item["id"] for item in second}
    )


def test_select_mantra_subset_rejects_out_of_range_part():
    with pytest.raises(ValueError, match="outside a dataset"):
        mantra_subset.select_mantra_subset(
            [{"id": 0}], subset_size=2, subset_index=1
        )
