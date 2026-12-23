"""Tests for SafeStore."""

import numpy as np
import pytest
import zarr

from malariagen_data.util import SafeStore


class CountingStore(dict):
    """In-memory store that records every key read through __getitem__."""

    def __init__(self):
        super().__init__()
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def _make_array(store):
    z = zarr.open_array(store, mode="w", shape=(10,), chunks=(5,), dtype="i1")
    z[:] = np.arange(10, dtype="i1")


def test_safe_store_reads_each_chunk_once():
    store = CountingStore()
    _make_array(store)
    array = zarr.open_array(SafeStore(store), mode="r")

    store.reads.clear()
    data = array[:]

    np.testing.assert_array_equal(data, np.arange(10, dtype="i1"))
    assert sorted(store.reads) == ["0", "1"]


def test_safe_store_missing_chunk_raises():
    store = CountingStore()
    _make_array(store)
    del store["1"]
    array = zarr.open_array(SafeStore(store), mode="r")

    # A missing chunk must raise rather than be silently filled.
    with pytest.raises(FileNotFoundError):
        array[:]
