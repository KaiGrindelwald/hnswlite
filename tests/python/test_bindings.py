"""Python-level checks for the pybind11 module (run after `pip install .`)."""
import numpy as np
import pytest

import hnswlite


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((3000, 32), dtype=np.float32)
    idx = hnswlite.Index(dim=32, M=16, ef_construction=200)
    idx.add_items(data)
    return idx, data


def brute_force(data, queries, k):
    d = ((queries[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    return np.argsort(d, axis=1)[:, :k]


def test_self_query_returns_self(built):
    idx, data = built
    ids, dists = idx.search(data[:20], k=1, ef_search=64)
    assert (ids[:, 0] == np.arange(20)).all()
    assert np.allclose(dists[:, 0], 0.0)


def test_recall_against_brute_force(built):
    idx, data = built
    queries = np.random.default_rng(1).standard_normal((50, 32), dtype=np.float32)
    ids, _ = idx.search(queries, k=10, ef_search=128)
    truth = brute_force(data, queries, 10)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])
    assert recall >= 0.85, recall


def test_len_and_dim(built):
    idx, _ = built
    assert len(idx) == 3000 == idx.size
    assert idx.dim == 32


def test_shape_and_k_validation(built):
    idx, _ = built
    with pytest.raises(ValueError):
        idx.search(np.zeros((2, 31), dtype=np.float32), k=5)
    with pytest.raises(ValueError):
        idx.search(np.zeros((2, 32), dtype=np.float32), k=0)


def test_float64_input_is_cast(built):
    idx, data = built
    ids, _ = idx.search(data[:3].astype(np.float64), k=1)
    assert (ids[:, 0] == np.arange(3)).all()


def test_fewer_items_than_k_pads_with_sentinel():
    idx = hnswlite.Index(dim=4)
    idx.add_items(np.eye(4, dtype=np.float32)[:2])
    ids, dists = idx.search(np.eye(4, dtype=np.float32)[:1], k=5)
    assert ids[0, 0] == 0
    assert (ids[0, 2:] == np.iinfo(np.uint32).max).all()
    assert np.isinf(dists[0, 2:]).all()


def test_save_load_roundtrip(tmp_path, built):
    idx, data = built
    path = str(tmp_path / "index.bin")
    idx.save(path)
    loaded = hnswlite.Index.load(path)
    a, _ = idx.search(data[:10], k=10)
    b, _ = loaded.search(data[:10], k=10)
    assert (a == b).all()


def test_load_garbage_raises(tmp_path):
    path = tmp_path / "junk.bin"
    path.write_bytes(b"\x00" * 128)
    with pytest.raises(RuntimeError):
        hnswlite.Index.load(str(path))


def test_rejects_degenerate_parameters():
    import pytest
    from hnswlite import Index

    with pytest.raises(ValueError):
        Index(8, M=1)
    with pytest.raises(ValueError):
        Index(0)
