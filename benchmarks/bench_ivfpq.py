"""IVF-PQ 基准：内存压缩、召回损失、延迟，以及 refine 重排的回收效果。

默认读 RAG 项目的真实 bge 向量。

运行：
    python benchmarks/bench_ivfpq.py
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
from vs.ivf import IvfIndex  # noqa: E402
from vs.ivfpq import IvfPqIndex  # noqa: E402

REAL_VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
N_QUERIES = 100
SEED = 42
NLIST = 256
NPROBES = (8, 16, 32)
NSUBQS = (48, 96, 192)
PQ_ITERS = 8


def human_mb(n_bytes: float) -> str:
    return f"{n_bytes / 1024 / 1024:.2f} MB"


def main() -> None:
    vecs = np.load(REAL_VECTORS)
    n, dim = vecs.shape
    rng = np.random.default_rng(SEED)
    query_ids = rng.choice(n, size=N_QUERIES, replace=False)
    queries = vecs[query_ids]

    print("=" * 74)
    print(f"IVF-PQ 基准  真实 bge 向量 {n:,} × {dim}  Top-10  nlist={NLIST}")
    print("=" * 74)

    flat = BruteForceIndex(dim=dim).add(vecs).build()
    flat_eval = evaluate(flat.search, queries, k=10)
    want = flat_eval["found"]
    raw_bytes = vecs.nbytes
    print(f"暴力扫描 P50 {flat_eval['p50']:.2f} ms，原始矩阵 {human_mb(raw_bytes)}")
    print()

    exact = IvfIndex(dim=dim, nlist=NLIST, nprobe=8, seed=SEED).add(vecs).build()
    print("IVF 精确版（保留原向量，仅作参照）")
    for nprobe in NPROBES:
        exact.nprobe = nprobe
        res = evaluate(exact.search, queries, k=10)
        print(f"  nprobe={nprobe:<3} Recall@10 {recall_at_k(res['found'], want, 10):.3f}"
              f"   P50 {res['p50']:.2f} ms   扫描 {exact.last_scanned} 条")
    print()

    for nsubq in NSUBQS:
        index = IvfPqIndex(
            dim=dim, nlist=NLIST, nprobe=8, nsubq=nsubq,
            pq_iters=PQ_ITERS, seed=SEED, keep_vectors=False,
        )
        index.add(vecs)
        t0 = time.perf_counter()
        index.build()
        build_s = time.perf_counter() - t0

        print(f"nsubq={nsubq}（dsub={dim // nsubq}，每条 {nsubq} 字节）  "
              f"构建 {build_s:.1f} s  内存 {human_mb(index.memory_bytes)}  "
              f"压缩 {index.compression_ratio:.1f}×")
        print(f"{'nprobe':>7}  {'Recall@10':>10}  {'P50(ms)':>9}  {'P95(ms)':>9}  "
              f"{'扫描条数':>9}  {'vs 暴力':>8}")
        for nprobe in NPROBES:
            index.nprobe = nprobe
            res = evaluate(index.search, queries, k=10)
            print(f"{nprobe:>7}  {recall_at_k(res['found'], want, 10):>10.3f}  "
                  f"{res['p50']:>9.2f}  {res['p95']:>9.2f}  {index.last_scanned:>9}  "
                  f"{flat_eval['p50'] / res['p50']:>7.1f}×")
        print("-" * 74)

    print("refine 重排（nsubq=96, nprobe=16）")
    for refine in (0, 100):
        index = IvfPqIndex(
            dim=dim, nlist=NLIST, nprobe=16, nsubq=96, pq_iters=PQ_ITERS,
            seed=SEED, keep_vectors=(refine > 0), refine=refine,
        )
        index.add(vecs)
        index.build()
        res = evaluate(index.search, queries, k=10)
        print(f"  refine={refine:<4} Recall@10 {recall_at_k(res['found'], want, 10):.3f}"
              f"   P50 {res['p50']:.2f} ms   内存 {human_mb(index.memory_bytes)}")
    print("=" * 74)


if __name__ == "__main__":
    main()
