"""IVF 粗聚类基准：nlist × nprobe 网格下的召回、延迟与扫描量。

默认用 RAG 项目的真实 bge 向量；--random 切各向同性随机向量做对照。

运行：
    python benchmarks/bench_ivf.py
    python benchmarks/bench_ivf.py --random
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
from vs.ivf import IvfIndex  # noqa: E402

REAL_VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
N_QUERIES = 100
SEED = 42
NLISTS = (64, 128, 256)
NPROBES = (1, 2, 4, 8, 16, 32)


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int) -> float:
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


def main() -> None:
    args = sys.argv[1:]
    random_mode = "--random" in args
    rng = np.random.default_rng(SEED)

    if random_mode:
        vecs = rng.normal(size=(16_869, 768)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        source = "随机各向同性向量 16,869 × 768"
    else:
        if not REAL_VECTORS.exists():
            raise SystemExit(f"找不到真实向量矩阵：{REAL_VECTORS}")
        vecs = np.load(REAL_VECTORS)
        source = f"真实 bge 向量 {len(vecs):,} × {vecs.shape[1]}"

    n_queries = min(N_QUERIES, len(vecs))
    query_ids = rng.choice(len(vecs), size=n_queries, replace=False)
    queries = vecs[query_ids]
    dim = vecs.shape[1]

    print("=" * 78)
    print(f"IVF 粗聚类基准  {source}  Top-10")
    print("=" * 78)

    flat = BruteForceIndex(dim=dim).add(vecs).build()
    flat_lat: list[float] = []
    reference = []
    for q in queries:
        t0 = time.perf_counter()
        _, got = flat.search(q, k=10)
        flat_lat.append((time.perf_counter() - t0) * 1000)
        reference.append(got[0])
    want = np.asarray(reference)
    flat_p50 = float(np.percentile(flat_lat, 50))
    print(f"暴力扫描 P50 : {flat_p50:.2f} ms（参照）")
    print()

    for nlist in NLISTS:
        index = IvfIndex(dim=dim, nlist=nlist, nprobe=8, seed=SEED)
        index.add(vecs)
        t0 = time.perf_counter()
        index.build()
        train_s = time.perf_counter() - t0
        print(f"nlist={nlist}  训练耗时 {train_s:.1f} s  "
              f"惯性 {index.inertia:.0f}  实际簇数 {index.nlist}")
        print(f"{'nprobe':>7}  {'Recall@10':>10}  {'P50(ms)':>9}  {'扫描条数':>9}  {'扫描比例':>9}")
        for nprobe in NPROBES:
            if nprobe > index.nlist:
                continue
            index.nprobe = nprobe
            for i in range(3):
                index.search(queries[i], k=10)

            lat: list[float] = []
            found = []
            for q in queries:
                t0 = time.perf_counter()
                _, got = index.search(q, k=10)
                lat.append((time.perf_counter() - t0) * 1000)
                found.append(got[0])
            rec = recall_at_k(np.asarray(found), want, 10)
            scanned = index.last_scanned
            print(f"{nprobe:>7}  {rec:>10.3f}  {np.percentile(lat, 50):>9.2f}  "
                  f"{scanned:>9}  {scanned / index.size:>8.1%}")
        print("-" * 78)

    print("=" * 78)


if __name__ == "__main__":
    main()
