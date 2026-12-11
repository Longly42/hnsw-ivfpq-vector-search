"""暴力扫描基线基准：16,869 x 768，与 RAG 主项目语料同尺寸。

产出三组数据，作为后续 HNSW / IVF-PQ 的对照基准：

1. 构建耗时与内存占用（float32 原始矩阵）
2. 单条查询延迟（P50 / P95），热态
3. 与朴素逐元素实现的加速比，以及 Top-10 结果一致性自检

运行：
    ./.venv/Scripts/python.exe benchmarks/bench_flat.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vs.distance import BruteForceIndex  # noqa: E402

N_VECTORS = 16_869          # 与 RAG 项目的 chunk 数一致
DIM = 768                   # bge-base-zh-v1.5 输出维度
N_QUERIES = 100
K = 10
SEED = 42


def human_mb(n_bytes: int) -> str:
    return f"{n_bytes / 1024 / 1024:.1f} MB"


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p))


def naive_topk(query: np.ndarray, vecs: np.ndarray, k: int) -> np.ndarray:
    """朴素实现：逐条相减、平方、求和。用来验证展开式结果没算错。"""
    dists = np.empty(len(vecs), dtype=np.float32)
    for i in range(len(vecs)):
        diff = vecs[i] - query
        dists[i] = np.dot(diff, diff)
    return np.argsort(dists)[:k]


def main() -> None:
    rng = np.random.default_rng(SEED)
    # 真实语料是 bge 输出的归一化向量，这里用同分布的随机单位向量近似
    vecs = rng.normal(size=(N_VECTORS, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = rng.normal(size=(N_QUERIES, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    print("=" * 62)
    print(f"暴力扫描基线  {N_VECTORS:,} x {DIM}  float32  Top-{K}")
    print("=" * 62)

    # ---- 构建 ----
    index = BruteForceIndex(dim=DIM)
    t0 = time.perf_counter()
    index.add(vecs)
    index.build()
    build_ms = (time.perf_counter() - t0) * 1000
    print(f"构建（含模长预计算） : {build_ms:8.1f} ms")
    print(f"原始向量矩阵占用     : {human_mb(vecs.nbytes):>10}")

    # ---- 正确性自检 ----
    sample_q = queries[0]
    got_ids = index.search(sample_q, k=K)[1][0]
    want_ids = naive_topk(sample_q, vecs, K)
    consistent = np.array_equal(got_ids, want_ids)
    print(f"展开式 vs 朴素实现   : {'一致' if consistent else '不一致（有 bug）'}")
    if not consistent:
        raise SystemExit("Top-K 结果与朴素实现不一致，先修 bug 再谈性能")

    # ---- 热态延迟 ----
    for i in range(min(5, N_QUERIES)):        # 预热，避开首次 BLAS 初始化
        index.search(queries[i], k=K)

    latencies = []
    for i in range(N_QUERIES):
        t0 = time.perf_counter()
        index.search(queries[i], k=K)
        latencies.append((time.perf_counter() - t0) * 1000)

    print(f"单条查询 P50         : {percentile(latencies, 50):8.2f} ms")
    print(f"单条查询 P95         : {percentile(latencies, 95):8.2f} ms")
    print(f"单条查询均值         : {np.mean(latencies):8.2f} ms")

    # ---- 批量吞吐 ----
    t0 = time.perf_counter()
    index.search(queries, k=K)
    batch_ms = (time.perf_counter() - t0) * 1000
    print(f"批量 {N_QUERIES} 条总耗时   : {batch_ms:8.1f} ms"
          f"（{N_QUERIES / batch_ms * 1000:.0f} QPS）")

    # ---- 与纯 Python 循环的加速比（用子集，避免等太久） ----
    subset = 2000
    q = queries[0]
    t0 = time.perf_counter()
    naive_topk(q, vecs[:subset], K)
    naive_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    index.search(q, k=K)
    fast_ms = (time.perf_counter() - t0) * 1000
    print(f"朴素循环 {subset} 条      : {naive_ms:8.2f} ms")
    print(f"展开式全量 {N_VECTORS:,} 条 : {fast_ms:8.2f} ms"
          f"（数据量 {N_VECTORS / subset:.1f} 倍，耗时 {naive_ms / fast_ms:.0f} 倍之差）")
    print("=" * 62)


if __name__ == "__main__":
    main()
