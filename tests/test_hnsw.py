"""单层 HNSW 图的正确性测试。

验收逻辑：所有检索结果都拿 BruteForceIndex 的 Top-K 当标准答案，
算 Recall@K。图结构本身则检查入度可达性和出度上限。
"""

import numpy as np
import pytest

from vs.distance import BruteForceIndex
from vs.hnsw import HnswIndex


def make_vectors(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    """逐行算交集占比，再取平均。"""
    hits = 0
    for a, b in zip(found, reference):
        hits += len(set(a[:k]) & set(b[:k]))
    return hits / (len(found) * k)


def reachable_from_entry(index: HnswIndex) -> set[int]:
    """从入口点沿出边做 BFS，返回可达节点集合。"""
    assert index.entry_point is not None
    seen = {index.entry_point}
    queue = [index.entry_point]
    while queue:
        node = queue.pop()
        for nb in index._adj[node]:
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return seen


# ------------------------------------------------------------------ 基本行为

def test_empty_search_raises():
    index = HnswIndex(dim=4)
    with pytest.raises(RuntimeError):
        index.search(np.zeros((1, 4), dtype=np.float32))


def test_single_node():
    index = HnswIndex(dim=4, M=4, ef_construction=8)
    v = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    index.add(v)
    assert index.size == 1
    assert index.entry_point == 0
    dists, ids = index.search(v, k=10)
    assert dists.shape == (1, 1)
    assert ids[0, 0] == 0
    assert dists[0, 0] == pytest.approx(0.0, abs=1e-5)


def test_capacity_and_size_growth():
    index = HnswIndex(dim=8, M=4, ef_construction=16)
    for _ in range(5):
        index.add(make_vectors(37, 8, seed=1))
    assert index.size == 185
    assert index._vecs.shape[0] >= 185


def test_dim_mismatch_rejected():
    index = HnswIndex(dim=4)
    with pytest.raises(ValueError):
        index.add(np.zeros((3, 5), dtype=np.float32))
    index.add(np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        index.search(np.zeros((1, 5), dtype=np.float32))


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        HnswIndex(dim=4, M=0)
    with pytest.raises(ValueError):
        HnswIndex(dim=4, M=8, ef_construction=4)   # ef_construction < M


# ------------------------------------------------------------------ 图结构

def test_graph_reachable_from_entry():
    vecs = make_vectors(300, 16, seed=2)
    index = HnswIndex(dim=16, M=8, ef_construction=32).build()
    index.add(vecs)
    seen = reachable_from_entry(index)
    # 每个新节点都至少连向一条来自"已可达节点"的边，应当全图可达
    assert len(seen) == index.size


def test_degree_bounded_by_M():
    vecs = make_vectors(300, 16, seed=3)
    index = HnswIndex(dim=16, M=8, ef_construction=32)
    index.add(vecs)
    degrees = [len(index._adj[i]) for i in range(index.size)]
    assert max(degrees) <= 8
    assert index.average_degree > 1.0            # 不能退化成链


def test_search_visits_fewer_than_full_scan():
    vecs = make_vectors(500, 16, seed=4)
    index = HnswIndex(dim=16, M=8, ef_construction=32, ef_search=16)
    index.add(vecs)
    index.search(vecs[:3], k=10)
    assert 0 < index.last_visited < index.size  # 不是暴力扫描


# ------------------------------------------------------------------ 召回

def test_search_matches_brute_force_on_small_set():
    vecs = make_vectors(400, 16, seed=5)
    queries = make_vectors(20, 16, seed=6)

    flat = BruteForceIndex(dim=16).add(vecs).build()
    _, want = flat.search(queries, k=10)

    index = HnswIndex(dim=16, M=16, ef_construction=64, ef_search=128)
    index.add(vecs)
    _, got = index.search(queries, k=10)

    score = recall_at_k(got, want, 10)
    assert score >= 0.90, f"Recall@10 只有 {score:.3f}"


def test_larger_ef_gives_better_recall():
    vecs = make_vectors(800, 16, seed=7)
    queries = make_vectors(30, 16, seed=8)

    _, want = BruteForceIndex(dim=16).add(vecs).search(queries, k=10)

    scores = {}
    for ef in (8, 32, 128):
        index = HnswIndex(dim=16, M=16, ef_construction=64, ef_search=ef)
        index.add(vecs)
        _, got = index.search(queries, k=10)
        scores[ef] = recall_at_k(got, want, 10)

    assert scores[128] >= scores[8] - 1e-9
    assert scores[128] >= 0.90, f"ef=128 时 Recall@10 仅 {scores[128]:.3f}"


def test_repeated_search_is_deterministic():
    vecs = make_vectors(200, 8, seed=9)
    index = HnswIndex(dim=8, M=8, ef_construction=32, ef_search=32)
    index.add(vecs)
    q = make_vectors(1, 8, seed=10)
    assert np.array_equal(index.search(q, k=10)[1], index.search(q, k=10)[1])


def test_k_limited_by_size_and_ef():
    vecs = make_vectors(20, 8, seed=11)
    index = HnswIndex(dim=8, M=4, ef_construction=16, ef_search=2)
    index.add(vecs)
    dists, ids = index.search(vecs[:2], k=50)
    assert dists.shape == (2, 20)
    assert ids.shape == (2, 20)


# ------------------------------------------------------------------ 多层结构

def test_layer_sizes_decay_and_nest():
    vecs = make_vectors(800, 16, seed=21)
    index = HnswIndex(dim=16, M=8, ef_construction=32, seed=0)
    index.add(vecs)

    sizes = index.layer_sizes
    assert sizes[0] == index.size
    assert index.max_level >= 1                       # 800 个节点肯定不止一层
    assert all(sizes[i + 1] <= sizes[i] for i in range(len(sizes) - 1))
    assert sizes[-1] >= 1

    # 第 l 层的节点集合必须是第 l-1 层的子集
    for layer in range(1, len(sizes)):
        upper = set(index._adj_upper[layer - 1].keys())
        lower = (set(range(index.size)) if layer == 1
                 else set(index._adj_upper[layer - 2].keys()))
        assert upper <= lower


def test_entry_point_lives_on_top_layer():
    vecs = make_vectors(500, 16, seed=22)
    index = HnswIndex(dim=16, M=8, ef_construction=32, seed=0)
    index.add(vecs)
    assert index.max_level >= 1
    assert index.entry_point in index._adj_upper[index.max_level - 1]


def test_multi_layer_recall_still_good():
    vecs = make_vectors(600, 16, seed=23)
    queries = make_vectors(20, 16, seed=24)
    _, want = BruteForceIndex(dim=16).add(vecs).search(queries, k=10)

    index = HnswIndex(dim=16, M=8, ef_construction=48, ef_search=64, seed=0)
    index.add(vecs)
    _, got = index.search(queries, k=10)
    assert recall_at_k(got, want, 10) >= 0.95


def test_same_seed_reproducible():
    vecs = make_vectors(300, 16, seed=25)
    a = HnswIndex(dim=16, M=8, ef_construction=32, seed=7).add(vecs)
    b = HnswIndex(dim=16, M=8, ef_construction=32, seed=7).add(vecs)
    assert a.layer_sizes == b.layer_sizes
    assert np.array_equal(a.search(vecs[:5], k=10)[1], b.search(vecs[:5], k=10)[1])


def test_search_does_not_mutate_structure():
    vecs = make_vectors(300, 16, seed=26)
    index = HnswIndex(dim=16, M=8, ef_construction=32, seed=0).add(vecs)
    before = index.layer_sizes
    index.search(vecs[:5], k=10)
    assert index.layer_sizes == before
