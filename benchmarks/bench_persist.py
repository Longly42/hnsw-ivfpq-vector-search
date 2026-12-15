"""持久化基准：落盘大小、加载耗时、加载后检索结果是否与内存版逐条一致。

运行：
    python benchmarks/bench_persist.py
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from benchutil import evaluate, recall_at_k  # noqa: E402
from vs.distance import BruteForceIndex  # noqa: E402
from vs.hnsw import HnswIndex  # noqa: E402
from vs.ivf import IvfIndex  # noqa: E402
from vs.ivfpq import IvfPqIndex  # noqa: E402

VECTORS = Path(r"E:\workcode\rag-hybrid-retrieval-qa\data\index\embeddings.npy")
INDEX_DIR = ROOT / "indexes"
SEED = 42
N_QUERIES = 100


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def human(n: float) -> str:
    if n >= 1024 * 1024:
        return f"{n / 1024 / 1024:.2f} MB"
    return f"{n / 1024:.1f} KB"


def check_and_report(name: str, index, queries, path: Path) -> None:
    t0 = time.perf_counter()
    index.save(path)
    save_s = time.perf_counter() - t0
    size = dir_size(path)

    t0 = time.perf_counter()
    loaded = type(index).load(path)
    load_s = time.perf_counter() - t0

    mem_d, mem_i = index.search(queries, k=10)
    new_d, new_i = loaded.search(queries, k=10)
    same = bool(np.array_equal(mem_i, new_i) and np.allclose(mem_d, new_d))

    print(f"{name:8s} {human(size):>9s}  保存 {save_s:5.2f}s  加载 {load_s * 1000:7.1f} ms  "
          f"结果一致 {'是' if same else '否'}")
    if not same:
        raise SystemExit(f"{name} 加载后结果与内存版不一致")
    for f in sorted(path.iterdir()):
        print(f"         └─ {f.name:18s} {human(f.stat().st_size):>10s}")


def main() -> None:
    vecs = np.load(VECTORS)
    n, dim = vecs.shape
    rng = np.random.default_rng(SEED)
    query_ids = rng.choice(n, size=min(N_QUERIES, n), replace=False)
    queries = vecs[query_ids]

    print("=" * 78)
    print(f"持久化基准  真实 bge 向量 {n:,} × {dim}")
    print("=" * 78)

    flat = BruteForceIndex(dim=dim).add(vecs).build()
    flat_eval = evaluate(flat.search, queries, k=10)
    want = flat_eval["found"]
    print(f"暴力扫描 P50 : {flat_eval['p50']:.2f} ms，原始矩阵 {human(vecs.nbytes)}")
    print()

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # --- IVF-PQ（不保留原向量）---
    pq = IvfPqIndex(dim=dim, nlist=256, nprobe=8, nsubq=96, pq_iters=8, seed=SEED)
    pq.add(vecs)
    t0 = time.perf_counter()
    pq.build()
    print(f"[构建 IVF-PQ] {time.perf_counter() - t0:.1f} s")
    check_and_report("IVF-PQ", pq, queries, INDEX_DIR / "ivfpq_96")

    # --- IVF 精确版 ---
    ivf = IvfIndex(dim=dim, nlist=256, nprobe=8, seed=SEED)
    ivf.add(vecs)
    t0 = time.perf_counter()
    ivf.build()
    print(f"[构建 IVF]    {time.perf_counter() - t0:.1f} s")
    check_and_report("IVF", ivf, queries, INDEX_DIR / "ivf_256")

    # --- HNSW ---
    hnsw = HnswIndex(dim=dim, M=16, ef_construction=64, ef_search=64)
    t0 = time.perf_counter()
    hnsw.add(vecs)
    print(f"[构建 HNSW]   {time.perf_counter() - t0:.1f} s")
    check_and_report("HNSW", hnsw, queries, INDEX_DIR / "hnsw_m16")

    print()
    print("加载后延迟与召回（确认 mmap 加载不改变行为）")
    for name, path, ef in (("IVF-PQ", INDEX_DIR / "ivfpq_96", None), ("HNSW", INDEX_DIR / "hnsw_m16", 64)):
        loaded = load_by_name(name, path)
        if ef is not None:
            loaded.ef_search = ef
        res = evaluate(loaded.search, queries, k=10)
        print(f"  {name:8s} P50 {res['p50']:.2f} ms  Recall@10 "
              f"{recall_at_k(res['found'], want, 10):.3f}")
    print("=" * 78)


def load_by_name(name: str, path: Path):
    if name == "IVF-PQ":
        return IvfPqIndex.load(path)
    return HnswIndex.load(path)


if __name__ == "__main__":
    main()
