"""IVF-PQ 的测试。

PQ 是有损压缩，所以不能像前几步那样要求"和暴力扫描逐条一致"。
验收改成三条：
1. 编码/解码的结构正确（形状、dtype、码值范围）；
2. 子空间越多，重建误差越小 —— 说明码本确实在起作用；
3. 全簇扫描 + 足够多的子空间时，Recall@10 能到可用水平；
   加上 refine 重排后要明显更好。
"""

import numpy as np
import pytest

from vs.distance import BruteForceIndex
from vs.ivfpq import IvfPqIndex, adc_lut, encode_pq, train_pq


def make_blobs(n_per_cluster: int, dim: int, n_centers: int, spread: float, seed: int):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=5.0, size=(n_centers, dim)).astype(np.float32)
    parts = [c + rng.normal(scale=spread, size=(n_per_cluster, dim)) for c in centers]
    return np.vstack(parts).astype(np.float32)


def decode(codes: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    n, nsubq = codes.shape
    _, ksub, dsub = codebooks.shape
    out = np.empty((n, nsubq * dsub), dtype=np.float32)
    for j in range(nsubq):
        out[:, j * dsub : (j + 1) * dsub] = codebooks[j][codes[:, j]]
    return out


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


# ------------------------------------------------------------------ 码本与编码

def test_nsubq_must_divide_dim():
    with pytest.raises(ValueError):
        train_pq(np.zeros((10, 30), dtype=np.float32), nsubq=7)


def test_codebook_and_code_shapes():
    x = make_blobs(40, 32, 3, 0.5, seed=1)
    books = train_pq(x, nsubq=8, nbits=4, n_iter=5, seed=0)
    assert books.shape == (8, 16, 4)          # ksub = 2^4 = 16, dsub = 32/8

    codes = encode_pq(x, books)
    assert codes.shape == (len(x), 8)
    assert codes.dtype == np.uint8
    assert codes.max() < 16


def test_more_subspaces_reduces_reconstruction_error():
    x = make_blobs(60, 32, 4, 0.4, seed=2)
    errors = {}
    for nsubq in (4, 8, 16):
        books = train_pq(x, nsubq=nsubq, nbits=4, n_iter=15, seed=0)
        codes = encode_pq(x, books)
        recon = decode(codes, books)
        errors[nsubq] = float(np.mean((recon - x) ** 2))
    assert errors[16] < errors[8] < errors[4]


def test_adc_lut_shape_and_values():
    x = make_blobs(40, 32, 3, 0.3, seed=3)
    books = train_pq(x, nsubq=8, nbits=4, n_iter=10, seed=0)
    lut = adc_lut(x[0], books)
    assert lut.shape == (8, 16)
    assert np.all(lut >= 0)
    # 查询与自己的码字距离应当是该子空间里最小的之一
    code = encode_pq(x[0:1], books)[0]
    for j in range(8):
        assert lut[j, code[j]] <= np.min(lut[j]) + 1e-5


# ------------------------------------------------------------------ 索引行为

def test_empty_search_raises():
    with pytest.raises(RuntimeError):
        IvfPqIndex(dim=32, nsubq=8).search(np.zeros((1, 32), dtype=np.float32))


def test_dim_mismatch_rejected():
    index = IvfPqIndex(dim=32, nsubq=8)
    with pytest.raises(ValueError):
        index.add(np.zeros((3, 16), dtype=np.float32))


def test_default_drops_original_vectors_and_blocks_add():
    x = make_blobs(50, 32, 3, 0.5, seed=4)
    index = IvfPqIndex(dim=32, nlist=4, nsubq=8, nbits=4, keep_vectors=False)
    index.add(x)
    index.build()
    assert index._vecs is None                    # 原始向量确实被释放
    with pytest.raises(RuntimeError):
        index.add(x[:1])


def test_memory_far_below_float32_matrix():
    x = make_blobs(400, 32, 4, 0.5, seed=5)
    index = IvfPqIndex(dim=32, nlist=8, nsubq=8, nbits=4, keep_vectors=False)
    index.add(x).build()
    raw = x.nbytes
    assert index.memory_bytes < raw / 2
    assert index.compression_ratio > 2.0


def test_search_returns_sorted_k_results():
    x = make_blobs(100, 32, 4, 0.4, seed=6)
    index = IvfPqIndex(dim=32, nlist=8, nprobe=8, nsubq=8, nbits=6, seed=0)
    index.add(x).build()
    dists, ids = index.search(x[:5], k=10)
    assert dists.shape == (5, 10)
    assert np.all(np.diff(dists, axis=1) >= 0)
    assert ids.min() >= 0 and ids.max() < len(x)


def test_full_probe_recall_is_usable():
    x = make_blobs(100, 32, 6, 0.4, seed=7)
    rng = np.random.default_rng(8)
    queries = rng.normal(scale=5.0, size=(20, 32)).astype(np.float32)
    _, want = BruteForceIndex(dim=32).add(x).build().search(queries, k=10)

    # nsubq=16 → 每维 2 个数一组，压缩 8 倍（32 float → 16 字节）
    index = IvfPqIndex(dim=32, nlist=8, nprobe=100, nsubq=16, nbits=6, seed=0)
    index.add(x).build()
    _, got = index.search(queries, k=10)
    assert recall_at_k(got, want, 10) >= 0.70


def test_refine_improves_recall():
    x = make_blobs(150, 32, 6, 0.5, seed=9)
    rng = np.random.default_rng(10)
    queries = rng.normal(scale=5.0, size=(20, 32)).astype(np.float32)
    _, want = BruteForceIndex(dim=32).add(x).build().search(queries, k=10)

    scores = {}
    for refine in (0, 100):
        index = IvfPqIndex(
            dim=32, nlist=8, nprobe=100, nsubq=8, nbits=6,
            seed=0, keep_vectors=(refine > 0), refine=refine,
        )
        index.add(x).build()
        _, got = index.search(queries, k=10)
        scores[refine] = recall_at_k(got, want, 10)

    assert scores[100] > scores[0]


def test_keep_vectors_memory_reflects_storage():
    x = make_blobs(200, 32, 4, 0.5, seed=11)
    tight = IvfPqIndex(dim=32, nlist=8, nsubq=8, nbits=4, keep_vectors=False)
    tight.add(x).build()
    loose = IvfPqIndex(dim=32, nlist=8, nsubq=8, nbits=4, keep_vectors=True)
    loose.add(x).build()
    assert loose.memory_bytes > tight.memory_bytes
    assert loose.compression_ratio < tight.compression_ratio
