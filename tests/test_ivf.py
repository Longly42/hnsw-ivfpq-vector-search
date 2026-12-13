"""IVF 粗聚类与 k-means 的测试。

验收分两层：
1. k-means 本身能不能把成簇的数据分开；
2. IVF 在 nprobe 覆盖全部簇时必须与暴力扫描完全一致 —— 这是剪枝逻辑没写错的硬证据。
"""

import numpy as np
import pytest

from vs.distance import BruteForceIndex
from vs.ivf import IvfIndex, kmeans


def make_blobs(n_per_cluster: int, dim: int, centers: np.ndarray, spread: float, seed: int):
    rng = np.random.default_rng(seed)
    parts = [c + rng.normal(scale=spread, size=(n_per_cluster, dim)) for c in centers]
    return np.vstack(parts).astype(np.float32)


def make_centers(n_centers: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=5.0, size=(n_centers, dim)).astype(np.float32)


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


# ------------------------------------------------------------------ k-means

def test_kmeans_recovers_blob_centers():
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
    x = make_blobs(50, 2, centers, spread=0.3, seed=1)
    got, labels, inertia = kmeans(x, nlist=3, n_iter=20, seed=0)

    assert got.shape == (3, 2)
    # 每个真实中心都该有一个训练中心落在附近（顺序无关）
    for c in centers:
        assert np.min(np.linalg.norm(got - c, axis=1)) < 0.5
    assert len(np.unique(labels)) == 3
    assert inertia < 50.0


def test_kmeans_inertia_decreases_with_iterations():
    centers = make_centers(4, 8, seed=2)
    x = make_blobs(60, 8, centers, spread=1.0, seed=3)
    _, _, few = kmeans(x, nlist=4, n_iter=1, seed=0)
    _, _, many = kmeans(x, nlist=4, n_iter=20, seed=0)
    assert many <= few + 1e-3


def test_kmeans_no_empty_or_nan_centroids():
    # 两个远离的簇 + 少量噪声点，容易出现空簇
    x = make_blobs(20, 4, make_centers(2, 4, seed=4), spread=0.1, seed=5)
    got, _, _ = kmeans(x, nlist=8, n_iter=10, seed=0)
    assert np.all(np.isfinite(got))
    # 空簇会被重播种成某个真实样本，不该出现重复的全零中心
    assert not np.any(np.all(got == 0, axis=1))


def test_kmeans_nlist_capped_by_samples():
    x = np.random.default_rng(6).normal(size=(5, 3)).astype(np.float32)
    got, _, _ = kmeans(x, nlist=100)
    assert got.shape[0] == 5


# ------------------------------------------------------------------ 索引行为

def test_empty_search_raises():
    with pytest.raises(RuntimeError):
        IvfIndex(dim=4).search(np.zeros((1, 4), dtype=np.float32))


def test_dim_mismatch_rejected():
    index = IvfIndex(dim=4, nlist=2)
    with pytest.raises(ValueError):
        index.add(np.zeros((3, 5), dtype=np.float32))
    index.add(np.zeros((10, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        index.search(np.zeros((1, 5), dtype=np.float32))


def test_add_invalidates_and_search_rebuilds():
    index = IvfIndex(dim=4, nlist=4)
    index.add(np.random.default_rng(7).normal(size=(20, 4)).astype(np.float32))
    index.search(np.zeros((1, 4), dtype=np.float32), k=3)
    assert index._built

    index.add(np.random.default_rng(8).normal(size=(5, 4)).astype(np.float32))
    assert not index._built                   # 新增后倒排表失效
    index.search(np.zeros((1, 4), dtype=np.float32), k=3)
    assert index._built and index.size == 25  # 再次查询时自动重建


def test_full_probe_matches_brute_force_exactly():
    """nprobe = nlist 时等于全量扫描，结果必须和暴力索引逐条一致。"""
    centers = make_centers(6, 16, seed=9)
    vecs = make_blobs(80, 16, centers, spread=1.0, seed=10)
    rng = np.random.default_rng(11)
    queries = rng.normal(scale=5.0, size=(10, 16)).astype(np.float32)

    _, want = BruteForceIndex(dim=16).add(vecs).build().search(queries, k=10)

    index = IvfIndex(dim=16, nlist=6, nprobe=1000, seed=0).add(vecs).build()
    _, got = index.search(queries, k=10)
    assert np.array_equal(got, want)


def test_recall_improves_with_more_probes():
    centers = make_centers(8, 16, seed=12)
    vecs = make_blobs(60, 16, centers, spread=1.0, seed=13)
    rng = np.random.default_rng(14)
    queries = rng.normal(scale=5.0, size=(20, 16)).astype(np.float32)

    _, want = BruteForceIndex(dim=16).add(vecs).build().search(queries, k=5)

    scores = {}
    for nprobe in (1, 2, 4, 8):
        index = IvfIndex(dim=16, nlist=8, nprobe=nprobe, seed=0).add(vecs).build()
        _, got = index.search(queries, k=5)
        scores[nprobe] = recall_at_k(got, want, 5)

    assert scores[8] == pytest.approx(1.0, abs=1e-9)
    assert scores[4] >= scores[1] - 1e-9


def test_distances_sorted_and_k_clamped():
    centers = make_centers(4, 8, seed=15)
    vecs = make_blobs(10, 8, centers, spread=0.5, seed=16)
    index = IvfIndex(dim=8, nlist=4, nprobe=4).add(vecs).build()
    dists, ids = index.search(vecs[:3], k=100)
    assert dists.shape == (3, 40)
    assert np.all(np.diff(dists, axis=1) >= 0)
    assert ids.min() >= 0 and ids.max() < 40


def test_small_probe_falls_back_to_full_scan():
    """选中的簇装不下 k 条时必须退化，而不是返回不足 k 列。"""
    centers = make_centers(2, 8, seed=17)
    vecs = make_blobs(10, 8, centers, spread=0.2, seed=18)
    index = IvfIndex(dim=8, nlist=20, nprobe=1).add(vecs).build()
    dists, ids = index.search(vecs[:1], k=15)
    assert dists.shape == (1, 15)
    assert index.last_probed == index.nlist   # 记录了兜底行为


def test_scanned_is_less_than_full_when_probing_subset():
    centers = make_centers(10, 16, seed=19)
    vecs = make_blobs(100, 16, centers, spread=0.5, seed=20)
    index = IvfIndex(dim=16, nlist=10, nprobe=2).add(vecs).build()
    index.search(vecs[:5], k=5)
    assert 0 < index.last_scanned < index.size
