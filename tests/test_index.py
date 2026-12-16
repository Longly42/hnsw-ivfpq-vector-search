"""统一入口 vs.index 的测试。

只验证「入口层」的契约：
1. 四种 kind 都能创建 / 一步构建，并返回对应类型；
2. 未知 kind 报错信息里列全可选项；
3. 走统一入口建出来的索引行为与直接 new 一致（精确/穷举时逐条等于暴力扫描）；
4. 落盘再 load_index 能自动还原类型、结果不变；
5. cosine_from_l2 的换算对单位向量成立。
"""

import numpy as np
import pytest

from vs.distance import BruteForceIndex, l2_sq
from vs.hnsw import HnswIndex
from vs.ivf import IvfIndex
from vs.ivfpq import IvfPqIndex
from vs.index import (
    INDEX_KINDS,
    build_index,
    cosine_from_l2,
    create_index,
    load_index,
    save_index,
)

# 四种索引的最小可用参数（小数据上跑得快）
PARAMS = {
    "flat": ({}, BruteForceIndex),
    "hnsw": ({"M": 4, "ef_construction": 16, "ef_search": 32}, HnswIndex),
    "ivf": ({"nlist": 8, "nprobe": 8, "kmeans_iters": 8}, IvfIndex),
    "ivfpq": (
        {"nlist": 8, "nprobe": 8, "nsubq": 4, "nbits": 4,
         "pq_iters": 4, "kmeans_iters": 8},
        IvfPqIndex,
    ),
}


def make_data(n_per_cluster: int = 40, dim: int = 16, n_centers: int = 6, seed: int = 0):
    """成簇数据：IVF / IVF-PQ / HNSW 在成簇分布上才有意义。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=5.0, size=(n_centers, dim)).astype(np.float32)
    parts = [c + rng.normal(scale=0.4, size=(n_per_cluster, dim)) for c in centers]
    vecs = np.vstack(parts).astype(np.float32)
    queries = vecs[rng.choice(len(vecs), size=12, replace=False)]
    return vecs, queries


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


def test_index_kinds_tuple():
    assert INDEX_KINDS == ("flat", "hnsw", "ivf", "ivfpq")


def test_unknown_kind_lists_options():
    with pytest.raises(ValueError) as exc:
        create_index("pq_only", dim=16)
    msg = str(exc.value)
    for kind in INDEX_KINDS:
        assert kind in msg


@pytest.mark.parametrize("kind", INDEX_KINDS)
def test_build_and_search(kind):
    vecs, queries = make_data()
    params, cls = PARAMS[kind]

    index = build_index(kind, vecs, **params)
    assert isinstance(index, cls)
    assert index.size == len(vecs)

    dists, ids = index.search(queries, k=5)
    assert dists.shape == (len(queries), 5)
    assert ids.shape == (len(queries), 5)
    assert ids.min() >= 0 and ids.max() < len(vecs)
    # 每个查询返回的距离必须按升序排列
    assert np.all(np.diff(dists, axis=1) >= -1e-5)


@pytest.mark.parametrize("kind", ["flat", "ivf"])
def test_exhaustive_matches_bruteforce(kind):
    """flat 本来就精确；ivf 在 nprobe=nlist 时应与暴力逐条一致。"""
    vecs, queries = make_data()
    params, _ = PARAMS[kind]
    index = build_index(kind, vecs, **params)
    _, want = BruteForceIndex(dim=vecs.shape[1]).add(vecs).build().search(queries, k=5)
    _, got = index.search(queries, k=5)
    assert np.array_equal(got, want)


def test_hnsw_unified_entry_recall():
    vecs, queries = make_data()
    params, _ = PARAMS["hnsw"]
    index = build_index("hnsw", vecs, **params)
    _, want = BruteForceIndex(dim=vecs.shape[1]).add(vecs).build().search(queries, k=5)
    _, got = index.search(queries, k=5)
    assert recall_at_k(got, want, 5) >= 0.9


def test_save_and_load_roundtrip(tmp_path):
    vecs, queries = make_data()
    params, _ = PARAMS["hnsw"]
    index = build_index("hnsw", vecs, **params)
    save_index(index, tmp_path / "hnsw")

    reloaded = load_index(tmp_path / "hnsw")
    assert isinstance(reloaded, HnswIndex)
    assert reloaded.size == index.size
    assert np.array_equal(reloaded.search(queries, k=5)[1], index.search(queries, k=5)[1])


def test_cosine_from_l2_unit_vectors():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(20, 8)).astype(np.float32)
    b = rng.normal(size=(20, 8)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)

    d2 = np.array([l2_sq(a[i : i + 1], b[i : i + 1])[0, 0] for i in range(20)])
    cos = cosine_from_l2(d2)
    expect = np.einsum("ij,ij->i", a, b)
    assert np.allclose(cos, expect, atol=1e-5)
    # 自己到自己是 1，正交向量是 0
    assert cosine_from_l2(np.array([0.0], dtype=np.float32))[0] == pytest.approx(1.0)
    assert cosine_from_l2(np.array([2.0], dtype=np.float32))[0] == pytest.approx(0.0)
