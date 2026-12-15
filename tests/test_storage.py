"""持久化测试：落盘 → 加载 → 结果必须逐条一致，且大数组是 mmap 而不是拷贝。"""

import json

import numpy as np
import pytest

from vs.hnsw import HnswIndex
from vs.ivf import IvfIndex
from vs.ivfpq import IvfPqIndex
from vs.storage import CsrAdjacency, load_index, save_index


def make_data(n_per_cluster: int, dim: int, n_centers: int, seed: int):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=5.0, size=(n_centers, dim)).astype(np.float32)
    parts = [c + rng.normal(scale=0.5, size=(n_per_cluster, dim)) for c in centers]
    return np.vstack(parts).astype(np.float32)


def build_ivfpq(**kwargs):
    x = make_data(40, 32, 4, seed=1)
    index = IvfPqIndex(dim=32, nlist=4, nprobe=2, nsubq=8, nbits=4, seed=0, **kwargs)
    index.add(x).build()
    return index, x


def build_ivf():
    x = make_data(40, 16, 4, seed=2)
    index = IvfIndex(dim=16, nlist=4, nprobe=2, seed=0)
    index.add(x).build()
    return index, x


def build_hnsw():
    x = make_data(40, 16, 4, seed=3)
    index = HnswIndex(dim=16, M=8, ef_construction=32, ef_search=32)
    index.add(x)
    return index, x


# ------------------------------------------------------------------ IVF-PQ

def test_ivfpq_roundtrip_identical_results(tmp_path):
    index, x = build_ivfpq()
    queries = x[:15].copy()
    d0, i0 = index.search(queries, k=5)

    path = index.save(tmp_path / "ivfpq")
    loaded = IvfPqIndex.load(path)
    d1, i1 = loaded.search(queries, k=5)

    assert np.array_equal(i0, i1)
    assert np.allclose(d0, d1)
    assert loaded.size == index.size
    assert loaded.nsubq == index.nsubq and loaded.nprobe == index.nprobe
    assert loaded.memory_bytes == index.memory_bytes


def test_ivfpq_loaded_arrays_are_mmap(tmp_path):
    index, _ = build_ivfpq()
    loaded = IvfPqIndex.load(index.save(tmp_path / "ivfpq"))
    for arr in (loaded._codes, loaded._codebooks, loaded._centroids, loaded._offsets, loaded._orig_ids):
        assert isinstance(arr, np.memmap), f"{type(arr)} 不是 memmap"
    assert loaded.memory_bytes < 200_000            # 小数据下确认没有把原向量带回来


def test_ivfpq_meta_and_dispatch(tmp_path):
    index, _ = build_ivfpq()
    path = save_index(index, tmp_path / "nested" / "deep")
    assert (path / "meta.json").exists()
    assert isinstance(load_index(path), IvfPqIndex)


def test_ivfpq_keep_vectors_roundtrip_with_refine(tmp_path):
    index, x = build_ivfpq(keep_vectors=True, refine=20)
    queries = x[:5].copy()
    d0, i0 = index.search(queries, k=5)

    loaded = IvfPqIndex.load(index.save(tmp_path / "ivfpq_refine"))
    d1, i1 = loaded.search(queries, k=5)
    assert np.array_equal(i0, i1)
    assert np.allclose(d0, d1)
    assert loaded.keep_vectors and loaded._vecs is not None


def test_ivfpq_without_vectors_blocks_add(tmp_path):
    index, _ = build_ivfpq()
    loaded = IvfPqIndex.load(index.save(tmp_path / "ivfpq"))
    with pytest.raises(RuntimeError):
        loaded.add(np.zeros((1, 32), dtype=np.float32))


# ------------------------------------------------------------------ IVF

def test_ivf_roundtrip_identical_results(tmp_path):
    index, x = build_ivf()
    queries = x[:12].copy()
    d0, i0 = index.search(queries, k=5)

    loaded = IvfIndex.load(index.save(tmp_path / "ivf"))
    d1, i1 = loaded.search(queries, k=5)
    assert np.array_equal(i0, i1)
    assert np.allclose(d0, d1)
    assert loaded.nlist == index.nlist and loaded.nprobe == index.nprobe


def test_ivf_loaded_can_still_append(tmp_path):
    index, x = build_ivf()
    loaded = IvfIndex.load(index.save(tmp_path / "ivf"))
    extra = x[:3] + 0.01
    loaded.add(extra)
    assert loaded.size == len(x) + 3
    assert not loaded._built             # 追加后倒排表失效，查询会重建
    dists, ids = loaded.search(x[:1], k=5)
    assert dists.shape == (1, 5)


def test_ivf_save_before_build_rejected(tmp_path):
    index = IvfIndex(dim=8, nlist=2)
    index.add(np.zeros((10, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        index.save(tmp_path / "ivf")


# ------------------------------------------------------------------ HNSW

def test_hnsw_roundtrip_identical_results(tmp_path):
    index, x = build_hnsw()
    queries = x[:12].copy()
    d0, i0 = index.search(queries, k=5)

    loaded = HnswIndex.load(index.save(tmp_path / "hnsw"))
    d1, i1 = loaded.search(queries, k=5)
    assert np.array_equal(i0, i1)
    assert np.allclose(d0, d1)
    assert loaded.size == index.size
    assert loaded.entry_point == index.entry_point
    assert loaded.average_degree == pytest.approx(index.average_degree)
    assert loaded.ef_search == index.ef_search and loaded.M == index.M


def test_hnsw_loaded_adjacency_is_csr_mmap(tmp_path):
    index, _ = build_hnsw()
    loaded = HnswIndex.load(index.save(tmp_path / "hnsw"))
    assert isinstance(loaded._adj, CsrAdjacency)
    assert isinstance(loaded._adj.neighbors, np.memmap)
    assert isinstance(loaded._vecs, np.memmap)
    assert len(loaded._adj) == index.size
    # CSR 视图读出来和内存版逐节点一致
    for i in range(index.size):
        assert list(loaded._adj[i]) == list(index._adj[i])


def test_hnsw_loaded_upper_layers_match(tmp_path):
    index, _ = build_hnsw()
    loaded = HnswIndex.load(index.save(tmp_path / "hnsw"))
    assert loaded.max_level == index.max_level
    assert loaded.layer_sizes == index.layer_sizes
    for layer in range(index.max_level):
        assert set(loaded._adj_upper[layer].keys()) == set(index._adj_upper[layer].keys())
        for node in index._adj_upper[layer]:
            assert list(loaded._adj_upper[layer][node]) == list(index._adj_upper[layer][node])


def test_hnsw_loaded_can_still_insert(tmp_path):
    index, x = build_hnsw()
    loaded = HnswIndex.load(index.save(tmp_path / "hnsw"))
    loaded.add(x[:2] + 0.01)            # 触发 CSR → list 物化
    assert isinstance(loaded._adj, list)
    assert loaded.size == len(x) + 2
    dists, ids = loaded.search(x[:1], k=5)
    assert dists.shape == (1, 5)


def test_hnsw_save_empty_rejected(tmp_path):
    with pytest.raises(ValueError):
        HnswIndex(dim=8).save(tmp_path / "empty")


# ------------------------------------------------------------------ 错误处理

def test_load_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "not_here")


def test_load_corrupt_meta_raises(tmp_path):
    index, _ = build_ivf()
    path = index.save(tmp_path / "ivf")
    (path / "meta.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(path)


def test_load_wrong_version_raises(tmp_path):
    index, _ = build_ivf()
    path = index.save(tmp_path / "ivf")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    meta["format_version"] = 999
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(path)


def test_load_unknown_type_raises(tmp_path):
    index, _ = build_ivf()
    path = index.save(tmp_path / "ivf")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    meta["type"] = "bogus"
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(path)


def test_save_unsupported_type_raises(tmp_path):
    with pytest.raises(TypeError):
        save_index(object(), tmp_path / "x")
