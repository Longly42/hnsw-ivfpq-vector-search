"""IVF 粗聚类索引 —— step 3。

思路很朴素：先把语料聚成 `nlist` 个簇，查询时只扫离它最近的 `nprobe` 个簇，
簇内仍然做精确距离计算。代价是牺牲一点召回（正确答案可能落在没扫的簇里），
换来的是把"扫全量"变成"扫 1/nlist 左右"。

这一层本身不省内存——原始向量还得留着做簇内精算。真正的内存压缩在下一步
PQ：把 768 维 float32 压成 nsubq 个字节，那时簇内距离才能用查表代替浮点乘加。

三个实现要点
------------
**倒排表按簇物理重排**
    build() 时把向量本身按簇号稳定排序，每个簇在数组里是一段连续内存。
    检索取簇内成员就是一次切片视图，不需要 fancy indexing 拷贝。
    这点很关键：早期版本用 `vecs[cand]` 收集候选，扫 4.5% 的向量却和全量
    扫描一样慢，时间全花在拷贝 2 MB 候选矩阵上了。

**空簇重播种**
    Lloyd 迭代中偶尔会有簇一个成员都分不到，中心点停在原地会成为"死簇"。
    这时用随机样本重置该中心，下一轮它就有机会重新分到点。

**原 id 单独记录**
    物理位置 ≠ 逻辑 id。`_orig_ids[i]` 记录物理位置 i 上的向量是第几条插入的，
    对外返回的 id 始终是插入顺序，和 BruteForceIndex / HnswIndex 保持一致。
"""

from __future__ import annotations

import numpy as np

from .distance import as_matrix, l2_sq, l2_sq_single, topk_from_dist

__all__ = ["kmeans", "probe_ranges", "IvfIndex"]


def probe_ranges(
    centroids: np.ndarray,
    offsets: np.ndarray,
    size: int,
    nprobe: int,
    q: np.ndarray,
    k: int,
) -> tuple[list[tuple[int, int]], int]:
    """选出离查询最近的 nprobe 个簇，返回 (连续区间列表, 实际探测簇数)。

    超过簇数上限时退化为全量区间；选中的簇装不下 k 条时同样退化。
    IVF 与 IVF-PQ 共用这段剪枝逻辑，保证两者行为一致。
    """
    nlist = len(centroids)
    if nprobe >= nlist:
        return [(0, size)], nlist

    d_cent = l2_sq_single(q, centroids)
    probe = np.argpartition(d_cent, nprobe)[:nprobe]

    ranges: list[tuple[int, int]] = []
    total = 0
    for c in probe:
        lo, hi = int(offsets[c]), int(offsets[c + 1])
        if hi > lo:
            ranges.append((lo, hi))
            total += hi - lo

    if total < k:
        return [(0, size)], nlist
    return ranges, nprobe


def _assign(x: np.ndarray, centroids: np.ndarray, block_size: int = 4096):
    """把每条向量分到最近的中心，返回 (簇号, 到中心的平方距离)。"""
    n = x.shape[0]
    labels = np.empty(n, dtype=np.int32)
    dists = np.empty(n, dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        d = l2_sq(x[start:end], centroids)            # (block, nlist)
        idx = d.argmin(axis=1)
        labels[start:end] = idx
        dists[start:end] = d[np.arange(end - start), idx]
    return labels, dists


def kmeans(
    x: np.ndarray,
    nlist: int,
    n_iter: int = 16,
    seed: int = 0,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lloyd 迭代的 k-means，返回 (中心点, 每条向量的簇号, 最终惯性)。

    初始化直接从样本里随机抽 nlist 个点（Forgy 法）：在成簇的真实语料上
    效果够用，而且比 k-means++ 的 O(n·k·d) 初始化快得多。
    """
    x = as_matrix(x)
    n, dim = x.shape
    if nlist <= 0:
        raise ValueError("nlist 必须为正整数")
    nlist = min(nlist, n)

    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(n, size=nlist, replace=False)].copy()

    for _ in range(n_iter):
        labels, _ = _assign(x, centroids)

        # 按簇号稳定排序，一次性算出每个簇的向量和与成员数
        order = np.argsort(labels, kind="stable")
        sorted_x = x[order]
        sorted_labels = labels[order]
        bounds = np.searchsorted(sorted_labels, np.arange(nlist + 1))
        counts = np.diff(bounds).astype(np.float64)
        sums = np.zeros((nlist, dim), dtype=np.float64)
        for c in range(nlist):
            if bounds[c + 1] > bounds[c]:
                sums[c] = sorted_x[bounds[c] : bounds[c + 1]].sum(axis=0, dtype=np.float64)

        new_centroids = centroids.copy()
        occupied = counts > 0
        new_centroids[occupied] = (sums[occupied] / counts[occupied, None]).astype(np.float32)
        # 空簇：随机挑一个样本当新中心，避免死簇
        for c in np.flatnonzero(~occupied):
            new_centroids[c] = x[rng.integers(n)]

        shift = float(np.linalg.norm(new_centroids - centroids, axis=1).max())
        centroids = new_centroids
        if shift < tol:
            break

    labels, dists = _assign(x, centroids)
    return centroids, labels, float(dists.sum())


class IvfIndex:
    """倒排簇索引，接口与 BruteForceIndex / HnswIndex 对齐。

    参数
    ----
    dim : 向量维度
    nlist : 簇数，越大每个簇越短、剪枝越狠，但训练更慢、边界效应更明显
    nprobe : 查询时扫描的簇数，召回–延迟的主旋钮
    kmeans_iters : k-means 迭代轮数
    """

    def __init__(
        self,
        dim: int,
        nlist: int = 256,
        nprobe: int = 8,
        kmeans_iters: int = 16,
        seed: int = 0,
    ):
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        if nlist <= 0 or nprobe <= 0 or kmeans_iters <= 0:
            raise ValueError("nlist / nprobe / kmeans_iters 必须为正整数")

        self.dim = int(dim)
        self.nlist_requested = int(nlist)
        self.nprobe = int(nprobe)
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)

        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._norms = np.empty(0, dtype=np.float32)
        self._orig_ids = np.empty(0, dtype=np.int64)
        self._size = 0

        self._centroids: np.ndarray | None = None
        self._offsets: np.ndarray | None = None
        self._built = False
        self.inertia = float("nan")

        # 调试用
        self.last_probed = 0
        self.last_scanned = 0

    # ------------------------------------------------------------------ 基础

    @property
    def size(self) -> int:
        return self._size

    @property
    def nlist(self) -> int:
        """实际生效的簇数（训练时会被样本数截断）。"""
        return 0 if self._centroids is None else int(self._centroids.shape[0])

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> "IvfIndex":
        """追加向量。新增后必须重新 build()，倒排表才会更新。"""
        vecs = as_matrix(vectors, dtype=np.float32)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {vecs.shape[1]}")
        if ids is not None and len(ids) != vecs.shape[0]:
            raise ValueError("ids 数量与向量条数不一致")

        need = self._size + vecs.shape[0]
        if need > self._vecs.shape[0]:
            capacity = max(need, max(1024, self._vecs.shape[0] * 2))
            grown = np.empty((capacity, self.dim), dtype=np.float32)
            grown[: self._size] = self._vecs[: self._size]
            self._vecs = grown
            norm_grown = np.empty(capacity, dtype=np.float32)
            norm_grown[: self._size] = self._norms[: self._size]
            self._norms = norm_grown
            id_grown = np.empty(capacity, dtype=np.int64)
            id_grown[: self._size] = self._orig_ids[: self._size]
            self._orig_ids = id_grown

        self._vecs[self._size : need] = vecs
        self._norms[self._size : need] = np.einsum("ij,ij->i", vecs, vecs)
        self._orig_ids[self._size : need] = np.arange(self._size, need)
        self._size = need
        self._built = False
        return self

    def build(self) -> "IvfIndex":
        """训练 k-means，并按簇号物理重排向量（每个簇一段连续内存）。"""
        if self._size == 0:
            raise RuntimeError("索引为空，先调用 add()")

        n = self._size
        active = self._vecs[:n]
        centroids, labels, inertia = kmeans(
            active, self.nlist_requested, self.kmeans_iters, self.seed
        )

        order = np.argsort(labels, kind="stable")
        # 先 fancy indexing 生成副本再赋回，避免重叠写入踩数据
        self._vecs[:n] = self._vecs[order]
        self._norms[:n] = self._norms[order]
        self._orig_ids[:n] = self._orig_ids[order]

        counts = np.bincount(labels, minlength=centroids.shape[0])
        self._centroids = centroids
        self._offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.inertia = inertia
        self._built = True
        return self

    # ------------------------------------------------------------------ 检索

    def _probe_ranges(self, q: np.ndarray, k: int) -> list[tuple[int, int]]:
        """返回要扫描的簇的连续区间列表 [(lo, hi), ...]。"""
        assert self._centroids is not None and self._offsets is not None
        ranges, probed = probe_ranges(
            self._centroids, self._offsets, self._size, self.nprobe, q, k
        )
        self.last_probed = probed
        return ranges

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """批量查询，返回 (dists, ids)，形状 (n_queries, min(k, size))，距离升序。"""
        if self._size == 0:
            raise RuntimeError("索引为空，先调用 add()")
        if not self._built:
            self.build()

        q = as_matrix(queries, dtype=np.float32)
        if q.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {q.shape[1]}")

        k = min(k, self._size)
        dists = np.empty((q.shape[0], k), dtype=np.float32)
        ids = np.empty((q.shape[0], k), dtype=np.int64)
        scanned: list[int] = []

        for i in range(q.shape[0]):
            qv = q[i]
            ranges = self._probe_ranges(qv, k)
            d_parts = []
            pos_parts = []
            for lo, hi in ranges:
                # 连续视图，不产生候选矩阵拷贝
                d_parts.append(l2_sq_single(qv, self._vecs[lo:hi], x_norm_sq=self._norms[lo:hi]))
                pos_parts.append(np.arange(lo, hi))
            d_all = np.concatenate(d_parts) if len(d_parts) > 1 else d_parts[0]
            pos_all = np.concatenate(pos_parts) if len(pos_parts) > 1 else pos_parts[0]
            scanned.append(len(d_all))

            dd, idx = topk_from_dist(d_all, k)
            dists[i] = dd
            ids[i] = self._orig_ids[pos_all[idx]]

        self.last_scanned = int(np.mean(scanned))
        return dists, ids

    # ------------------------------------------------------------------ 持久化

    def save(self, path):
        """落盘到目录，之后可用 IvfIndex.load(path) 以 mmap 方式加载。"""
        from .storage import save_index
        return save_index(self, path)

    @classmethod
    def load(cls, path) -> "IvfIndex":
        from .storage import load_index
        return load_index(path)
