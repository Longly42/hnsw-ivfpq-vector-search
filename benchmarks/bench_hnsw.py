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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchutil import evaluate, recall_at_k  # noqa: E402
from vs.distance import BruteForceIndex  # noqa: E402
from vs.hnsw import HnswIndex  # noqa: E402

REAL_VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
N_QUERIES = 100
SEED = 42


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

    flat = BruteForceIndex(dim=dim).add(vecs).build()
    flat_eval = evaluate(flat.search, queries, k=10)
    want = flat_eval["found"]
    print(f"暴力扫描 P50         : {flat_eval['p50']:.2f} ms（参照）")

    # 高维随机向量需要 M=48，真实语料 M=16 就够
    M = 48 if random_mode else 16
    index = HnswIndex(dim=dim, M=M, ef_construction=64, ef_search=64)
    t0 = time.perf_counter()
    index.add(vecs)
    build_s = time.perf_counter() - t0
    print(f"构建耗时             : {build_s:.1f} s（{len(vecs) / build_s:.0f} 条/s）")
    print(f"平均出度 / 上限      : {index.average_degree:.1f} / {M}")
    print(f"层数 / 每层节点数    : {index.max_level + 1} 层 {index.layer_sizes}")

    print("-" * 80)
    print(f"{'efSearch':>8}  {'Recall@10':>10}  {'P50(ms)':>9}  {'P95(ms)':>9}  "
          f"{'访问节点':>9}  {'vs 暴力':>8}")
    print("-" * 80)
    for ef in (16, 32, 64, 128, 256):
        index.ef_search = ef
        res = evaluate(index.search, queries, k=10)
        rec = recall_at_k(res["found"], want, 10)
        print(f"{ef:>8}  {rec:>10.3f}  {res['p50']:>9.2f}  {res['p95']:>9.2f}  "
              f"{index.last_visited:>9}  {flat_eval['p50'] / res['p50']:>7.1f}×")
    print("=" * 80)


if __name__ == "__main__":
    main()
