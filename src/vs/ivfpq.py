"""IVF-PQ：粗聚类 + 乘积量化 —— step 4。

前三步一直在做"少扫一点"：HNSW 少走一些节点，IVF 少扫几个簇。
但向量本身始终是 768 个 float32，49.4 MB 一分没省。PQ 换的是另一条路：
**不再压缩搜索范围，而是压缩向量本身**。

乘积量化的核心思路
------------------
768 维直接量化成 256 个码字是不现实的（码本要 256^768 个中心）。
但可以把 768 维切成 `nsubq` 段（每段 8 维，nsubq=96），每段单独训练一个
256 码字的码本。于是一条向量从 `768 × 4 = 3072` 字节变成 `96 × 1 = 96` 字节，
压缩 32 倍，而码本只有 `96 × 256 × 8 × 4 = 786 KB`。

代价是精度：每段 8 维的信息被压成 1 个字节，重建出来的向量必然有误差。
所以 PQ 检索是**近似距离**，只有粗筛价值；要精确结果得拿原始向量重排。

ADC（非对称距离计算）
---------------------
不把查询向量也量化（那会引入二次误差），而是拿查询的每个子向量去和对应
码本的 256 个码字算距离，得到一张 `(nsubq, 256)` 的查找表。
之后候选码字的距离就是 `sum(lut[j, code[j]] for j)`，一次花式索引 + 求和搞定。

这一步是纯 NumPy 最擅长的东西：没有逐节点 Python 循环，
一次算几千条候选的距离只花几十微秒。
"""

from __future__ import annotations

import numpy as np

from .distance import as_matrix, l2_sq, l2_sq_single, topk_from_dist
from .ivf import kmeans, probe_ranges

__all__ = ["train_pq", "encode_pq", "adc_lut", "IvfPqIndex"]


def train_pq(
    x: np.ndarray,
    nsubq: int,
    nbits: int = 8,
    n_iter: int = 12,
    seed: int = 0,
    train_size: int = 10_000,
) -> np.ndarray:
    """为每个子空间独立训练码本，返回 (nsubq, ksub, dsub) 的 float32 数组。

    训练集不必用全量：一万条样本足够把 256 个码字的位置定下来，
    再多的边际收益很低，但训练时间线性上涨。
    """
    x = as_matrix(x)
    n, dim = x.shape
    if nsubq <= 0:
        raise ValueError("nsubq 必须为正整数")
    if dim % nsubq != 0:
        raise ValueError(f"nsubq={nsubq} 不能整除维度 {dim}")
    dsub = dim // nsubq
    ksub = 1 << nbits

    rng = np.random.default_rng(seed)
    if n > train_size:
        train = x[rng.choice(n, size=train_size, replace=False)]
    else:
        train = x

    codebooks = np.empty((nsubq, ksub, dsub), dtype=np.float32)
    for j in range(nsubq):
        sub = train[:, j * dsub : (j + 1) * dsub]
        centres, _, _ = kmeans(sub, ksub, n_iter, seed + j)
        codebooks[j] = centres
    return codebooks


def encode_pq(x: np.ndarray, codebooks: np.ndarray, block_size: int = 4096) -> np.ndarray:
    """把向量编码成 uint8 码字，形状 (n, nsubq)。"""
    x = as_matrix(x)
    n = x.shape[0]
    nsubq, _, dsub = codebooks.shape
    if x.shape[1] != nsubq * dsub:
        raise ValueError(f"维度不一致：{x.shape[1]} vs {nsubq * dsub}")

    codes = np.empty((n, nsubq), dtype=np.uint8)
    for j in range(nsubq):
        centre = codebooks[j]
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            sub = x[start:end, j * dsub : (j + 1) * dsub]
            d = l2_sq(sub, centre)
            codes[start:end, j] = d.argmin(axis=1).astype(np.uint8)
    return codes


def adc_lut(
    q: np.ndarray,
    codebooks: np.ndarray,
    book_norms: np.ndarray | None = None,
) -> np.ndarray:
    """为单条查询构造查找表，形状 (nsubq, ksub)。

    用展开式 ‖q‖² + ‖c‖² - 2·q·c 而不是逐元素相减：
    后者会真的分配一个 (nsubq, ksub, dsub) 的中间数组（786 KB），
    实测单这一项就要 0.7 ms；展开式只做一次小的批量点积。
    """
    q = np.asarray(q, dtype=np.float32)
    nsubq, ksub, dsub = codebooks.shape
    q2 = q.reshape(nsubq, dsub)
    q_norms = np.einsum("jd,jd->j", q2, q2)                   # (nsubq,)
    if book_norms is None:
        book_norms = np.einsum("jkd,jkd->jk", codebooks, codebooks)
    lut = q_norms[:, None] + book_norms
    lut -= 2.0 * np.einsum("jkd,jd->jk", codebooks, q2)
    np.maximum(lut, 0.0, out=lut)                             # 抵消误差可能产生负值
    return lut


class IvfPqIndex:
    """IVF 粗筛 + PQ 量化，接口与 BruteForceIndex / HnswIndex / IvfIndex 对齐。

    参数
    ----
    nsubq : 子空间数，必须整除 dim；越大越准、内存越大（每条 nsubq 字节）
    refine : 用 ADC 取前 refine 个候选后，再回原始向量精确重排；
        需要 keep_vectors=True，否则自动跳过
    keep_vectors : 是否保留原始向量。关掉才能真正把内存降下来
    """

    def __init__(
        self,
        dim: int,
        nlist: int = 256,
        nprobe: int = 8,
        nsubq: int = 96,
        nbits: int = 8,
        pq_iters: int = 12,
        kmeans_iters: int = 16,
        seed: int = 0,
        keep_vectors: bool = False,
        refine: int = 0,
    ):
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        if dim % nsubq != 0:
            raise ValueError(f"nsubq={nsubq} 不能整除维度 {dim}")
        if nlist <= 0 or nprobe <= 0:
            raise ValueError("nlist / nprobe 必须为正整数")
        if refine < 0:
            raise ValueError("refine 不能为负")

        self.dim = int(dim)
        self.nlist_requested = int(nlist)
        self.nprobe = int(nprobe)
        self.nsubq = int(nsubq)
        self.nbits = int(nbits)
        self.pq_iters = int(pq_iters)
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)
        self.keep_vectors = bool(keep_vectors)
        self.refine = int(refine)

        self._vecs: np.ndarray | None = np.empty((0, self.dim), dtype=np.float32)
        self._norms = np.empty(0, dtype=np.float32)
        self._orig_ids = np.empty(0, dtype=np.int64)
        self._size = 0

        self._centroids: np.ndarray | None = None
        self._offsets: np.ndarray | None = None
        self._codes: np.ndarray | None = None
        self._codebooks: np.ndarray | None = None
        self._book_norms: np.ndarray | None = None
        self._built = False
        self.inertia = float("nan")

        self.last_probed = 0
        self.last_scanned = 0

    # ------------------------------------------------------------------ 基础

    @property
    def size(self) -> int:
        return self._size

    @property
    def nlist(self) -> int:
        return 0 if self._centroids is None else int(self._centroids.shape[0])

    @property
    def memory_bytes(self) -> int:
        """索引实际占用：码字 + 码本 + 簇心 + id 表（保留原向量时也算进来）。"""
        if not self._built:
            return int(self._vecs.nbytes) if self._vecs is not None else 0
        total = (
            self._codes.nbytes
            + self._codebooks.nbytes
            + self._centroids.nbytes
            + self._orig_ids[: self._size].nbytes
        )
        if self.keep_vectors and self._vecs is not None:
            total += self._vecs[: self._size].nbytes + self._norms[: self._size].nbytes
        return int(total)

    @property
    def compression_ratio(self) -> float:
        """相对 float32 原始矩阵的压缩比。"""
        if self._size == 0:
            return 1.0
        return self._size * self.dim * 4 / self.memory_bytes

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> "IvfPqIndex":
        """追加向量。build() 之后若已释放原向量，则不允许再追加。"""
        if self._vecs is None:
            raise RuntimeError(
                "索引里没有原始向量（build 时已释放，或从磁盘加载），无法继续追加；请新建索引"
            )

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

    def build(self) -> "IvfPqIndex":
        """聚类 → 按簇重排 → 训练码本 → 编码；默认释放原始向量。"""
        if self._size == 0:
            raise RuntimeError("索引为空，先调用 add()")

        n = self._size
        active = self._vecs[:n]
        centroids, labels, inertia = kmeans(
            active, self.nlist_requested, self.kmeans_iters, self.seed
        )

        order = np.argsort(labels, kind="stable")
        packed = active[order]                        # 按簇号物理重排（副本）
        self._orig_ids[:n] = self._orig_ids[order]

        self._codebooks = train_pq(
            packed, self.nsubq, self.nbits, self.pq_iters, self.seed
        )
        self._book_norms = np.einsum("jkd,jkd->jk", self._codebooks, self._codebooks)
        self._codes = encode_pq(packed, self._codebooks)

        counts = np.bincount(labels, minlength=centroids.shape[0])
        self._centroids = centroids
        self._offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.inertia = inertia
        self._built = True

        if self.keep_vectors:
            self._vecs[:n] = packed
            self._norms[:n] = np.einsum("ij,ij->i", packed, packed)
        else:
            # 真正释放：这一步之后内存占用只剩码字和码本
            self._vecs = None
            self._norms = np.empty(0, dtype=np.float32)
        return self

    # ------------------------------------------------------------------ 检索

    def _candidate_positions(self, q: np.ndarray, k: int) -> np.ndarray:
        """返回候选向量在打包数组里的物理位置（连续区间拼起来）。"""
        assert self._centroids is not None and self._offsets is not None
        ranges, probed = probe_ranges(
            self._centroids, self._offsets, self._size, self.nprobe, q, k
        )
        self.last_probed = probed
        parts = [np.arange(lo, hi) for lo, hi in ranges]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """批量查询，返回 (dists, ids)，距离为 ADC 近似平方 L2，升序。"""
        if self._size == 0:
            raise RuntimeError("索引为空，先调用 add()")
        if not self._built:
            self.build()

        q = as_matrix(queries, dtype=np.float32)
        if q.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {q.shape[1]}")

        k = min(k, self._size)
        assert self._codes is not None and self._codebooks is not None
        dists = np.empty((q.shape[0], k), dtype=np.float32)
        ids = np.empty((q.shape[0], k), dtype=np.int64)
        scanned: list[int] = []
        sub_index = np.arange(self.nsubq)[None, :]

        for i in range(q.shape[0]):
            qv = q[i]
            pos = self._candidate_positions(qv, k)
            scanned.append(len(pos))

            codes = self._codes[pos]                     # (m, nsubq) uint8
            lut = adc_lut(qv, self._codebooks, self._book_norms)   # (nsubq, ksub)
            approx = lut[sub_index, codes].sum(axis=1)   # 查表累加，无浮点乘加

            if self.refine > k and self._vecs is not None:
                _, cand_idx = topk_from_dist(approx, self.refine)
                cand_pos = pos[cand_idx]
                exact = l2_sq_single(
                    qv, self._vecs[cand_pos], x_norm_sq=self._norms[cand_pos]
                )
                keep = np.argsort(exact)[:k]
                dists[i] = exact[keep]
                ids[i] = self._orig_ids[cand_pos[keep]]
            else:
                dd, idx = topk_from_dist(approx, k)
                dists[i] = dd
                ids[i] = self._orig_ids[pos[idx]]

        self.last_scanned = int(np.mean(scanned))
        return dists, ids

    # ------------------------------------------------------------------ 持久化

    def save(self, path):
        """落盘到目录，之后可用 IvfPqIndex.load(path) 以 mmap 方式加载。"""
        from .storage import save_index
        return save_index(self, path)

    @classmethod
    def load(cls, path) -> "IvfPqIndex":
        from .storage import load_index
        return load_index(path)
