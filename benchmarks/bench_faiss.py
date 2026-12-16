"""三方基准：自研索引 vs 暴力扫描 vs faiss。

前四份基准只回答了「自研索引相对暴力扫描怎么样」，这一份补上第三个参照物：
同一份真实 bge 向量、同一批查询、同一套测量口径下，faiss（C++/SIMD 实现）
的召回和延迟是多少。比对的目的不是赢过 faiss，而是：

1. **正确性互证**：两个独立实现算出来的 Top-10 重合度有多高；
   如果自研召回明显低于 faiss，说明是算法/实现有 bug，不是"纯 Python 慢"能解释的。
2. **量化性能差距**：纯 NumPy 实现比 C++ 慢多少倍、慢在哪（构建 vs 查询）。
3. **参数对齐**：M / efConstruction / efSearch / nlist / nprobe / nsubq 完全一致，
   k-means 迭代轮数也对齐（自研 kmeans_iters=16、pq_iters=8）。

运行：
    python benchmarks/bench_faiss.py

注意：faiss 仅用于离线比对，不进入项目依赖（requirements.txt 保持零向量库依赖）。
运行前需在虚拟环境里单独安装：
    pip install faiss-cpu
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

try:
    import faiss
except ImportError:  # pragma: no cover - 仅影响基准脚本
    raise SystemExit("缺少 faiss：请先在虚拟环境执行 pip install faiss-cpu（仅比对用）")

from benchutil import evaluate, recall_at_k  # noqa: E402
from vs.distance import BruteForceIndex  # noqa: E402
from vs.hnsw import HnswIndex  # noqa: E402
from vs.ivf import IvfIndex  # noqa: E402
from vs.ivfpq import IvfPqIndex  # noqa: E402

REAL_VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
N_QUERIES = 100
SEED = 42

M = 16
EF_CONSTRUCTION = 64
EF_SEARCHES = (16, 32, 64)

NLIST = 256
NPROBES = (8, 16)
KMEANS_ITERS = 16

NSUBQ = 96
PQ_ITERS = 8


def human_mb(n_bytes: float) -> str:
    return f"{n_bytes / 1024 / 1024:.2f} MB"


def overlap(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    """两个结果集的 Top-K 平均重合率（与 recall_at_k 同一算法，换语义而已）。"""
    return recall_at_k(a, b, k)


def faiss_search_fn(index):
    """把 faiss 的批量接口包成与自研索引一致的 (单条 q, k) -> (dists, ids)。"""
    def fn(q: np.ndarray, k: int):
        q1 = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        return index.search(q1, k)
    return fn


def section(title: str) -> None:
    print()
    print("=" * 84)
    print(title)
    print("=" * 84)


def main() -> None:
    if not REAL_VECTORS.exists():
        raise SystemExit(f"找不到真实向量矩阵：{REAL_VECTORS}")
    vecs = np.load(REAL_VECTORS)
    n, dim = vecs.shape

    # 与 bench_hnsw / bench_ivf / bench_ivfpq 完全相同的查询抽样
    rng = np.random.default_rng(SEED)
    query_ids = rng.choice(n, size=N_QUERIES, replace=False)
    queries = vecs[query_ids]

    # faiss 默认吃满多核；自研实现是单线程 NumPy，比对时限制成单线程才公平
    faiss.omp_set_num_threads(1)

    print("=" * 84)
    print(f"三方比对  真实 bge 向量 {n:,} × {dim}  Top-10  "
          f"（faiss {faiss.__version__} 单线程 / NumPy 默认 BLAS 线程）")
    print("=" * 84)

    # ------------------------------------------------------------ 0. 暴力基线
    section("0. 精确基线：自研 BruteForceIndex vs faiss IndexFlatL2")
    flat = BruteForceIndex(dim=dim).add(vecs).build()
    vs_flat = evaluate(flat.search, queries, k=10)
    want = vs_flat["found"]
    flat_p50 = vs_flat["p50"]

    t0 = time.perf_counter()
    f_flat = faiss.IndexFlatL2(dim)
    f_flat.add(vecs)
    f_flat_build_ms = (time.perf_counter() - t0) * 1000
    fa_flat = evaluate(faiss_search_fn(f_flat), queries, k=10)

    print(f"{'实现':<26}{'构建(ms)':>10}{'P50(ms)':>10}{'P95(ms)':>10}"
          f"{'Top-10 与暴力一致':>18}")
    print(f"{'自研 BruteForceIndex':<26}{'—':>10}{vs_flat['p50']:>10.2f}"
          f"{vs_flat['p95']:>10.2f}{overlap(vs_flat['found'], want):>18.3f}")
    print(f"{'faiss IndexFlatL2':<26}{f_flat_build_ms:>10.2f}{fa_flat['p50']:>10.2f}"
          f"{fa_flat['p95']:>10.2f}{overlap(fa_flat['found'], want):>18.3f}")
    print(f"自研 / faiss 结果重合率: {overlap(vs_flat['found'], fa_flat['found']):.3f}"
          f"（两边都是精确扫描，理论应为 1.000）")

    # ------------------------------------------------------------ 1. HNSW
    section(f"1. HNSW  M={M}  efConstruction={EF_CONSTRUCTION}")
    vs_hnsw = HnswIndex(dim=dim, M=M, ef_construction=EF_CONSTRUCTION, seed=0)
    t0 = time.perf_counter()
    vs_hnsw.add(vecs)
    vs_hnsw_build = time.perf_counter() - t0

    f_hnsw = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
    f_hnsw.hnsw.efConstruction = EF_CONSTRUCTION
    t0 = time.perf_counter()
    f_hnsw.add(vecs)
    f_hnsw_build = time.perf_counter() - t0

    print(f"构建耗时  自研 {vs_hnsw_build:.1f} s  /  faiss {f_hnsw_build:.2f} s"
          f"（自研慢 {vs_hnsw_build / f_hnsw_build:.1f}×）")
    print(f"层数      自研 {vs_hnsw.max_level + 1} 层 {vs_hnsw.layer_sizes}")
    print(f"{'实现':<18}{'efSearch':>9}{'Recall@10':>11}{'P50(ms)':>10}"
          f"{'P95(ms)':>10}{'vs 暴力':>9}{'与对方重合':>12}")
    print("-" * 84)
    for ef in EF_SEARCHES:
        vs_hnsw.ef_search = ef
        r_vs = evaluate(vs_hnsw.search, queries, k=10)

        f_hnsw.hnsw.efSearch = ef
        r_fa = evaluate(faiss_search_fn(f_hnsw), queries, k=10)

        agree = overlap(r_vs["found"], r_fa["found"])
        print(f"{'自研 HnswIndex':<18}{ef:>9}{recall_at_k(r_vs['found'], want):>11.3f}"
              f"{r_vs['p50']:>10.2f}{r_vs['p95']:>10.2f}"
              f"{flat_p50 / r_vs['p50']:>8.1f}×{agree:>12.3f}")
        print(f"{'faiss IndexHNSWFlat':<18}{ef:>9}{recall_at_k(r_fa['found'], want):>11.3f}"
              f"{r_fa['p50']:>10.2f}{r_fa['p95']:>10.2f}"
              f"{flat_p50 / r_fa['p50']:>8.1f}×{'':>12}")
        print("-" * 84)

    # ------------------------------------------------------------ 2. IVF
    section(f"2. IVF  nlist={NLIST}")
    vs_ivf = IvfIndex(dim=dim, nlist=NLIST, nprobe=8, kmeans_iters=KMEANS_ITERS, seed=SEED)
    vs_ivf.add(vecs)
    t0 = time.perf_counter()
    vs_ivf.build()
    vs_ivf_build = time.perf_counter() - t0

    f_ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, NLIST, faiss.METRIC_L2)
    f_ivf.cp.niter = KMEANS_ITERS
    t0 = time.perf_counter()
    f_ivf.train(vecs)
    f_ivf.add(vecs)
    f_ivf_build = time.perf_counter() - t0

    print(f"训练+构建  自研 {vs_ivf_build:.2f} s  /  faiss {f_ivf_build:.2f} s"
          f"（自研慢 {vs_ivf_build / f_ivf_build:.1f}×）")
    print(f"{'实现':<18}{'nprobe':>8}{'Recall@10':>11}{'P50(ms)':>10}"
          f"{'P95(ms)':>10}{'vs 暴力':>9}{'与对方重合':>12}")
    print("-" * 84)
    for nprobe in NPROBES:
        vs_ivf.nprobe = nprobe
        r_vs = evaluate(vs_ivf.search, queries, k=10)

        f_ivf.nprobe = nprobe
        r_fa = evaluate(faiss_search_fn(f_ivf), queries, k=10)

        agree = overlap(r_vs["found"], r_fa["found"])
        print(f"{'自研 IvfIndex':<18}{nprobe:>8}{recall_at_k(r_vs['found'], want):>11.3f}"
              f"{r_vs['p50']:>10.2f}{r_vs['p95']:>10.2f}"
              f"{flat_p50 / r_vs['p50']:>8.1f}×{agree:>12.3f}")
        print(f"{'faiss IndexIVFFlat':<18}{nprobe:>8}{recall_at_k(r_fa['found'], want):>11.3f}"
              f"{r_fa['p50']:>10.2f}{r_fa['p95']:>10.2f}"
              f"{flat_p50 / r_fa['p50']:>8.1f}×{'':>12}")
        print("-" * 84)

    # 穷举校验：nprobe = nlist 时两种实现都应退化成精确扫描
    vs_ivf.nprobe = vs_ivf.nlist
    r_vs = evaluate(vs_ivf.search, queries, k=10)
    f_ivf.nprobe = NLIST
    r_fa = evaluate(faiss_search_fn(f_ivf), queries, k=10)
    print(f"穷举校验 nprobe={NLIST}: 自研 Recall {recall_at_k(r_vs['found'], want):.3f}"
          f" / faiss Recall {recall_at_k(r_fa['found'], want):.3f}"
          f"（都应与暴力扫描 1.000 一致）")

    # ------------------------------------------------------------ 3. IVF-PQ
    section(f"3. IVF-PQ  nlist={NLIST}  nsubq={NSUBQ}（每条 {NSUBQ} B）")
    vs_pq = IvfPqIndex(
        dim=dim, nlist=NLIST, nprobe=8, nsubq=NSUBQ, pq_iters=PQ_ITERS,
        kmeans_iters=KMEANS_ITERS, seed=SEED, keep_vectors=False,
    )
    vs_pq.add(vecs)
    t0 = time.perf_counter()
    vs_pq.build()
    vs_pq_build = time.perf_counter() - t0

    f_pq = faiss.IndexIVFPQ(
        faiss.IndexFlatL2(dim), dim, NLIST, NSUBQ, 8, faiss.METRIC_L2
    )
    f_pq.cp.niter = KMEANS_ITERS
    f_pq.pq.cp.niter = PQ_ITERS
    t0 = time.perf_counter()
    f_pq.train(vecs)
    f_pq.add(vecs)
    f_pq_build = time.perf_counter() - t0

    raw_bytes = vecs.nbytes
    faiss_pq_bytes = len(faiss.serialize_index(f_pq))
    print(f"训练+构建  自研 {vs_pq_build:.1f} s  /  faiss {f_pq_build:.1f} s"
          f"（自研慢 {vs_pq_build / f_pq_build:.1f}×）")
    print(f"索引内存   原始矩阵 {human_mb(raw_bytes)}  →  自研 {human_mb(vs_pq.memory_bytes)}"
          f"（{vs_pq.compression_ratio:.1f}×） /  faiss {human_mb(faiss_pq_bytes)}"
          f"（{raw_bytes / faiss_pq_bytes:.1f}×）")
    print(f"{'实现':<18}{'nprobe':>8}{'Recall@10':>11}{'P50(ms)':>10}"
          f"{'P95(ms)':>10}{'vs 暴力':>9}{'与对方重合':>12}")
    print("-" * 84)
    for nprobe in NPROBES:
        vs_pq.nprobe = nprobe
        r_vs = evaluate(vs_pq.search, queries, k=10)

        f_pq.nprobe = nprobe
        r_fa = evaluate(faiss_search_fn(f_pq), queries, k=10)

        agree = overlap(r_vs["found"], r_fa["found"])
        print(f"{'自研 IvfPqIndex':<18}{nprobe:>8}{recall_at_k(r_vs['found'], want):>11.3f}"
              f"{r_vs['p50']:>10.2f}{r_vs['p95']:>10.2f}"
              f"{flat_p50 / r_vs['p50']:>8.1f}×{agree:>12.3f}")
        print(f"{'faiss IndexIVFPQ':<18}{nprobe:>8}{recall_at_k(r_fa['found'], want):>11.3f}"
              f"{r_fa['p50']:>10.2f}{r_fa['p95']:>10.2f}"
              f"{flat_p50 / r_fa['p50']:>8.1f}×{'':>12}")
        print("-" * 84)

    print()
    print("=" * 84)
    print("口径说明：faiss 统一限制 omp_set_num_threads(1)（单条查询本身并行度也有限）；")
    print("自研 NumPy 走 BLAS 默认线程（本机 OpenBLAS 最多 24 线程），所以 Flat 一行自研反而")
    print("更快——单线程 NumPy 矩阵向量乘约 1.65 ms，与 faiss 单线程 2.5 ms 同量级。")
    print("faiss 索引内存取 serialize_index 字节数；自研 IVF-PQ 取 memory_bytes。")
    print("=" * 84)


if __name__ == "__main__":
    main()
