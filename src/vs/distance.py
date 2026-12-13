"""距离度量与暴力扫描基线。

这个模块有两个角色：

1. **工具层**：提供批量 L2 距离、Top-K 选择，供后面的 HNSW / IVF-PQ 复用。
2. **基线层**：``BruteForceIndex`` 是全量精确扫描的实现，作为召回率的
   参照标准——HNSW、IVF-PQ 检索出来的结果，都要拿它算 Recall@K。

三个关键设计
------------
**展开式代替逐元素减法**
    (a - b)² = a² + b² - 2ab
    把 O(n·m·d) 的减法与平方转成一次矩阵乘，交给 BLAS 处理。即使单线程，
    也比 Python 里逐对相减快三个数量级以上。

**为什么结果要 clip 到 0**
    展开式在浮点上有抵消误差：当 a² + b² 与 2ab 数量级接近时（向量本身
    和它自己最明显），结果可能算出 -1e-6 这类负数。数学上距离不可能为负，
    所以统一 ``np.maximum(d, 0)``，否则后面的对数、开方会直接出 nan。

**argpartition 而不是 argsort**
    只需要前 K 个时，argpartition 是 O(n) 的，全排序是 O(n log n)。
    先在粗候选集里切出 K 个，再对这 K 个做小排序，K << n 时收益很大。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "as_matrix",
    "l2_sq",
    "l2_sq_single",
    "topk_from_dist",
    "BruteForceIndex",
]


def as_matrix(x: np.ndarray, dtype=np.float32) -> np.ndarray:
    """把向量统一成二维 (n, d) 数组；一维输入视作单条向量。"""
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"期望 1 维或 2 维数组，收到 {arr.ndim} 维")
    return arr


def l2_sq(x: np.ndarray, y: np.ndarray | None = None, block_size: int = 8192) -> np.ndarray:
    """批量平方 L2 距离矩阵，形状 (len(x), len(y))。

    参数
    ----
    x, y : 一维或二维数组。``y`` 省略时计算 x 与自身的距离矩阵。
    block_size : 分块大小。按列切块可以避免一次分配巨大的中间矩阵，
        16869 × 768 的语料做 100 条查询就是 6.7 MB，不分块也能扛，
        但接上百万级数据时会吃光内存。

    返回
    ----
    float32 数组，元素为平方 L2 距离（不是欧氏距离，省一次开方）。
    """
    x = as_matrix(x)
    y = x if y is None else as_matrix(y)

    if x.shape[1] != y.shape[1]:
        raise ValueError(f"维度不一致：{x.shape[1]} vs {y.shape[1]}")

    xn = np.einsum("ij,ij->i", x, x)          # (n,)
    yn = np.einsum("ij,ij->i", y, y)          # (m,)

    out = np.empty((x.shape[0], y.shape[0]), dtype=np.float32)
    for start in range(0, y.shape[0], block_size):
        end = min(start + block_size, y.shape[0])
        block = out[:, start:end]             # 基本切片，是视图，可以原地改
        block[...] = x @ y[start:end].T       # -2ab 里的 2ab，先算矩阵乘
        block *= -2.0
        block += xn[:, None]
        block += yn[None, start:end]
        np.maximum(block, 0.0, out=block)     # 抵消误差可能算出负数
    return out


def l2_sq_single(q: np.ndarray, x: np.ndarray, x_norm_sq: np.ndarray | None = None) -> np.ndarray:
    """单条查询向量到矩阵中所有向量的平方距离，形状 (len(x),)。

    单条查询是检索的热路径，单独实现可以省掉一次 (n, m) 矩阵分配。
    ``x_norm_sq`` 允许调用方缓存 x 的模长平方（建索引时算一次即可）。
    """
    q = as_matrix(q)[0]
    x = as_matrix(x)
    if q.shape[0] != x.shape[1]:
        raise ValueError(f"维度不一致：{q.shape[0]} vs {x.shape[1]}")

    d = x @ q                                 # 2ab
    d *= -2.0
    d += float(np.dot(q, q))                  # a²
    d += np.einsum("ij,ij->i", x, x) if x_norm_sq is None else x_norm_sq
    np.maximum(d, 0.0, out=d)
    return d


def topk_from_dist(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """从距离数组里取最小的 k 个，返回 (距离, 下标)，均按距离升序。"""
    n = dist.shape[0]
    if k <= 0:
        raise ValueError("k 必须为正整数")
    if k >= n:
        idx = np.argsort(dist)
        return dist[idx], idx

    part = np.argpartition(dist, k)[:k]       # O(n)：前 k 个最大的挪到后面
    order = np.argsort(dist[part])            # 只对这 k 个排序
    idx = part[order]
    return dist[idx], idx


class BruteForceIndex:
    """全量精确扫描索引——所有近似索引的召回率基准。

    接口与后续 HNSW / IVF-PQ 保持一致：

        index = BruteForceIndex(dim=768)
        index.add(vectors)          # 可多次追加
        index.build()               # 预计算模长
        dists, ids = index.search(queries, k=10)
    """

    def __init__(self, dim: int, dtype=np.float32):
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        self.dim = int(dim)
        self.dtype = dtype
        self._vecs = np.empty((0, self.dim), dtype=dtype)
        self._norms: np.ndarray | None = None
        self._size = 0

    @property
    def size(self) -> int:
        """已加入的向量条数。"""
        return self._size

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> "BruteForceIndex":
        """追加向量，返回 self 以便链式调用。内部按倍增扩容，避免每次整块拷贝。"""
        vecs = as_matrix(vectors, dtype=self.dtype)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {vecs.shape[1]}")
        if ids is not None and len(ids) != vecs.shape[0]:
            raise ValueError("ids 数量与向量条数不一致")

        need = self._size + vecs.shape[0]
        if need > self._vecs.shape[0]:
            capacity = max(need, max(1024, self._vecs.shape[0] * 2))
            grown = np.empty((capacity, self.dim), dtype=self.dtype)
            grown[: self._size] = self._vecs[: self._size]
            self._vecs = grown

        self._vecs[self._size : need] = vecs
        self._size = need
        self._norms = None                     # 模长缓存失效
        return self

    def build(self) -> "BruteForceIndex":
        """预计算每条向量的模长平方，检索时直接复用。"""
        active = self._vecs[: self._size]
        self._norms = np.einsum("ij,ij->i", active, active)
        return self

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """批量查询，返回 (dists, ids)，均为 (n_queries, k)，按距离升序。

        距离是平方 L2，越小越近。
        """
        if self._size == 0:
            raise RuntimeError("索引为空，先调用 add()")
        if self._norms is None:
            self.build()

        q = as_matrix(queries, dtype=self.dtype)
        if q.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {q.shape[1]}")

        k = min(k, self._size)
        vecs = self._vecs[: self._size]
        dists = np.empty((q.shape[0], k), dtype=np.float32)
        ids = np.empty((q.shape[0], k), dtype=np.int64)
        for i in range(q.shape[0]):
            d = l2_sq_single(q[i], vecs, x_norm_sq=self._norms)
            dists[i], ids[i] = topk_from_dist(d, k)
        return dists, ids
