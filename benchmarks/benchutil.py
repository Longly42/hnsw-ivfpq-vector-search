"""基准测试公共件：统一的召回计算与延迟测量口径。

为什么需要这个模块
------------------
同一份暴力扫描基线，在不同时间跑出过 0.67 / 0.84 / 1.56 ms——机器负载、
CPU 降频都会让单次测量偏掉几倍。三个基准各写一套测量代码，数字根本没法横向比。

统一口径：
1. 先预热，避开首次 BLAS 初始化和页缓存未命中；
2. 跑 `rounds` 轮，每轮取该轮的中位数；
3. 再对各轮中位数取中位数作为最终 P50。

这样单轮的尖刺不会被当成常态，跨进程比较也有意义。
"""

from __future__ import annotations

import time

import numpy as np

__all__ = ["recall_at_k", "evaluate"]


def recall_at_k(found: np.ndarray, reference: np.ndarray, k: int = 10) -> float:
    """逐行算 Top-K 交集占比再取平均。"""
    hits = sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(found, reference))
    return hits / (len(found) * k)


def evaluate(
    search_fn,
    queries: np.ndarray,
    k: int = 10,
    rounds: int = 3,
    warmup: int = 3,
) -> dict:
    """测一个检索函数的延迟与结果。

    search_fn(q, k) -> (dists, ids)，q 为单条向量。
    返回 {"p50": ms, "p95": ms, "found": ndarray}，found 取最后一轮。
    """
    for q in queries[:warmup]:
        search_fn(q, k)

    p50_rounds: list[float] = []
    p95_rounds: list[float] = []
    found = np.empty((0, k), dtype=np.int64)

    for _ in range(rounds):
        latencies: list[float] = []
        rows = []
        for q in queries:
            t0 = time.perf_counter()
            _, got = search_fn(q, k)
            latencies.append((time.perf_counter() - t0) * 1000)
            rows.append(got[0])
        p50_rounds.append(float(np.median(latencies)))
        p95_rounds.append(float(np.percentile(latencies, 95)))
        found = np.asarray(rows)

    return {
        "p50": float(np.median(p50_rounds)),
        "p95": float(np.median(p95_rounds)),
        "found": found,
    }
