"""距离度量与暴力扫描的正确性测试。

原则：每一处都用「朴素实现」当裁判。展开式优化出来的东西，如果和逐元素
相减的结果对不上，那就是错的——哪怕它快十倍。
"""

import numpy as np
import pytest

from vs.distance import (
    BruteForceIndex,
    as_matrix,
    l2_sq,
    l2_sq_single,
    topk_from_dist,
)


def naive_l2_sq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """裁判：老老实实逐对相减再平方求和，不做任何展开。"""
    out = np.empty((len(x), len(y)), dtype=np.float64)
    for i in range(len(x)):
        diff = y - x[i]
        out[i] = np.einsum("ij,ij->i", diff, diff)
    return out


# ---------------------------------------------------------------- 形状与输入

def test_1d_input_treated_as_single_vector():
    assert as_matrix(np.arange(5)).shape == (1, 5)


def test_bad_ndim_rejected():
    with pytest.raises(ValueError):
        as_matrix(np.zeros((2, 2, 2)))


def test_dim_mismatch_rejected():
    with pytest.raises(ValueError):
        l2_sq(np.zeros((3, 4)), np.zeros((5, 8)))


# ---------------------------------------------------------------- 手算小例子

def test_hand_computed_case():
    x = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    d = l2_sq(x, x)
    assert d.shape == (2, 2)
    # 自己到自己距离 0；3-4-5 直角三角形的平方距离是 25
    assert d[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert d[1, 1] == pytest.approx(0.0, abs=1e-6)
    assert d[0, 1] == pytest.approx(25.0, abs=1e-6)
    assert d[1, 0] == pytest.approx(25.0, abs=1e-6)


def test_matches_naive_on_random():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 16)).astype(np.float32)
    y = rng.normal(size=(30, 16)).astype(np.float32)
    got = l2_sq(x, y)
    want = naive_l2_sq(x, y)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-4)


def test_self_distance_matrix_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 32)).astype(np.float32)
    d = l2_sq(x)
    assert np.allclose(d, d.T, atol=1e-4)
    assert np.all(np.diag(d) < 1e-4)
    assert d.min() >= 0.0          # clip 生效，没有负距离


def test_single_matches_matrix_version():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(64, 24)).astype(np.float32)
    q = rng.normal(size=24).astype(np.float32)
    got = l2_sq_single(q, x)
    want = l2_sq(q, x)[0]
    assert np.allclose(got, want, rtol=1e-4, atol=1e-4)


def test_float64_input_accepted():
    x = np.random.default_rng(3).normal(size=(10, 8))     # 默认 float64
    assert l2_sq(x).shape == (10, 10)


# ---------------------------------------------------------------- Top-K

def test_topk_sorted_and_matches_full_sort():
    rng = np.random.default_rng(4)
    d = rng.random(500).astype(np.float32)
    got_d, got_i = topk_from_dist(d, 10)
    want_i = np.argsort(d)[:10]
    assert np.array_equal(got_i, want_i)
    assert np.all(np.diff(got_d) >= 0)          # 升序


def test_topk_with_k_larger_than_n():
    d = np.array([3.0, 1.0, 2.0], dtype=np.float32)
    got_d, got_i = topk_from_dist(d, 5)
    assert np.array_equal(got_i, np.array([1, 2, 0]))
    assert np.allclose(got_d, [1.0, 2.0, 3.0])


def test_topk_rejects_non_positive_k():
    with pytest.raises(ValueError):
        topk_from_dist(np.zeros(10, dtype=np.float32), 0)


# ---------------------------------------------------------------- 索引行为

def test_index_search_matches_naive_ranking():
    rng = np.random.default_rng(5)
    vecs = rng.normal(size=(200, 32)).astype(np.float32)
    queries = rng.normal(size=(5, 32)).astype(np.float32)

    index = BruteForceIndex(dim=32).build()
    index.add(vecs)
    dists, ids = index.search(queries, k=10)

    assert dists.shape == (5, 10) and ids.shape == (5, 10)
    reference = naive_l2_sq(queries, vecs)
    for i in range(len(queries)):
        assert np.array_equal(ids[i], np.argsort(reference[i])[:10])


def test_index_incremental_add_keeps_capacity_consistent():
    rng = np.random.default_rng(6)
    index = BruteForceIndex(dim=8)
    added = 0
    for _ in range(5):
        block = rng.normal(size=(37, 8)).astype(np.float32)
        index.add(block)
        added += len(block)
        assert index.size == added
    assert index._vecs.shape[0] >= 185          # 容量只增不减


def test_index_empty_search_raises():
    with pytest.raises(RuntimeError):
        BruteForceIndex(dim=4).search(np.zeros((1, 4), dtype=np.float32))


def test_index_dim_mismatch_rejected():
    index = BruteForceIndex(dim=4)
    with pytest.raises(ValueError):
        index.add(np.zeros((3, 5), dtype=np.float32))


def test_index_k_clamped_to_size():
    index = BruteForceIndex(dim=4)
    index.add(np.eye(3, 4, dtype=np.float32))      # 3 条 4 维向量
    dists, ids = index.search(np.ones((1, 4), dtype=np.float32), k=10)
    assert dists.shape == (1, 3)
