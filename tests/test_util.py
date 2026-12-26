"""Tests for Region.__repr__ and CacheMiss.__repr__ / default message."""

import pytest
import zarr

from malariagen_data.util import CacheMiss, Region, SafeStore


# ---------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------


def test_region_repr_contig_only():
    r = Region("2L")
    assert repr(r) == "Region('2L', None, None)"
    assert str(r) == "2L"


def test_region_repr_with_coords():
    r = Region("2L", 100_000, 200_000)
    assert repr(r) == "Region('2L', 100000, 200000)"
    assert str(r) == "2L:100,000-200,000"


def test_region_repr_in_list():
    regions = [Region("2L", 10, 20), Region("3R", 30, 40)]
    assert repr(regions) == "[Region('2L', 10, 20), Region('3R', 30, 40)]"


def test_region_repr_start_only():
    r = Region("X", start=500, end=None)
    assert repr(r) == "Region('X', 500, None)"
    assert str(r) == "X:500-"


# ---------------------------------------------------------------------------
# CacheMiss
# ---------------------------------------------------------------------------


def test_cache_miss_no_key():
    cm = CacheMiss()
    assert repr(cm) == "CacheMiss()"
    assert "Cache miss" in str(cm)


def test_cache_miss_string_key():
    cm = CacheMiss("my_key")
    assert repr(cm) == "CacheMiss('my_key')"
    assert "my_key" in str(cm)


def test_cache_miss_tuple_key():
    cm = CacheMiss(("contig", 100))
    assert repr(cm) == "CacheMiss(('contig', 100))"
    assert "('contig', 100)" in str(cm)


def test_cache_miss_is_exception():
    with pytest.raises(CacheMiss) as exc_info:
        raise CacheMiss("lookup_key")
    assert "lookup_key" in str(exc_info.value)
    assert repr(exc_info.value) == "CacheMiss('lookup_key')"

# ---------------------------------------------------------------------------
# SafeStore
# ---------------------------------------------------------------------------


class _CountingStore(dict):
    """Store that records every chunk read."""

    def __init__(self):
        super().__init__()
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def test_safe_store_reads_each_chunk_once():
    store = _CountingStore()
    zarr.open_array(store, mode="w", shape=(10,), chunks=(5,), dtype="i1")[:] = 1
    array = zarr.open_array(SafeStore(store), mode="r")
    store.reads.clear()

    data = array[:]

    assert int(data.sum()) == 10
    # zarr's getitems checks membership before reading, so a missing
    # __contains__ makes every chunk download twice.
    assert store.reads == ["0", "1"]


def test_safe_store_contains_does_not_read():
    store = _CountingStore()
    store["a"] = b"x"
    safe = SafeStore(store)

    assert "a" in safe
    assert "b" not in safe
    assert store.reads == []
