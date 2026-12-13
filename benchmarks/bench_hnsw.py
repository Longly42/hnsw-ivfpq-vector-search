"""HNSW 单层图基准：构建 / 召回 / 延迟 / ef 扫描曲线。

默认用 RAG 项目的真实 bge 向量（16,869 × 768，各向异性、成簇），
查询直接取语料里的 100 条向量；暴力扫描算参照答案。

运行：
    python benchmarks/bench_hnsw.py              # 真实语料
    python benchmarks/bench_hnsw.py --random     # 各向同性随机向量（压力测试）
    python benchmarks/bench_hnsw.py --random 2000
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
from vs.hnsw import HnswIndex  # noqa: E402

REAL_VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
N_QUERIES = 100
SEED = 42


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


def main() -> None:
    args = sys.argv[1:]
    random_mode = "--random" in args
    positional = [a for a in args if a.isdigit()]
    n = int(positional[0]) if positional else None

    rng = np.random.default_rng(SEED)
    if random_mode:
        n = n or 16_869
        vecs = rng.normal(size=(n, 768)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        source = f"随机各向同性向量 {n:,} × 768"
    else:
        if not REAL_VECTORS.exists():
            raise SystemExit(f"找不到真实向量矩阵：{REAL_VECTORS}")
        vecs = np.load(REAL_VECTORS)
        source = f"真实 bge 向量 {len(vecs):,} × {vecs.shape[1]}"

    n_queries = min(N_QUERIES, len(vecs))
    query_ids = rng.choice(len(vecs), size=n_queries, replace=False)
    queries = vecs[query_ids]
    dim = vecs.shape[1]

    print("=" * 72)
    print(f"HNSW 单层图基准  {source}  Top-10")
    print("=" * 72)

    # 暴力扫描参照 + 基线延迟
    flat = BruteForceIndex(dim=dim).add(vecs).build()
    flat_lat: list[float] = []
    reference = []
    for q in queries:
        t0 = time.perf_counter()
        _, got = flat.search(q, k=10)
        flat_lat.append((time.perf_counter() - t0) * 1000)
        reference.append(got[0])
    want = np.asarray(reference)
    print(f"暴力扫描 P50         : {np.percentile(flat_lat, 50):.2f} ms（参照）")

    # 高维随机向量需要 M=48，真实语料 M=16 就够
    M = 48 if random_mode else 16
    index = HnswIndex(dim=dim, M=M, ef_construction=64, ef_search=64)
    t0 = time.perf_counter()
    index.add(vecs)
    build_s = time.perf_counter() - t0
    print(f"构建耗时             : {build_s:.1f} s（{len(vecs) / build_s:.0f} 条/s）")
    print(f"平均出度 / 上限      : {index.average_degree:.1f} / {M}")

    print("-" * 72)
    print(f"{'efSearch':>8}  {'Recall@10':>10}  {'P50(ms)':>9}  {'P95(ms)':>9}  {'访问节点':>9}")
    print("-" * 72)
    for ef in (16, 32, 64, 128, 256):
        index.ef_search = ef
        for i in range(3):
            index.search(queries[i], k=10)

        latencies: list[float] = []
        visits: list[int] = []
        found = []
        for q in queries:
            t0 = time.perf_counter()
            _, got = index.search(q, k=10)
            latencies.append((time.perf_counter() - t0) * 1000)
            visits.append(index.last_visited)
            found.append(got[0])
        rec = recall_at_k(np.asarray(found), want, 10)
        print(f"{ef:>8}  {rec:>10.3f}  {np.percentile(latencies, 50):>9.2f}  "
              f"{np.percentile(latencies, 95):>9.2f}  {np.mean(visits):>9.0f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
