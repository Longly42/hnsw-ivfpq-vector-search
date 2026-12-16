"""对外统一接口：用一个入口创建 / 构建 / 加载四种索引 —— step 8。

前四步分别做了 ``BruteForceIndex`` / ``HnswIndex`` / ``IvfIndex`` /
``IvfPqIndex``，它们的 ``add / build / search / save / load`` 签名早就是
对齐的，但调用方每次还得自己决定 ``from vs.hnsw import HnswIndex``、
自己拼参数。接入上层（比如 RAG 项目）时，这些差别应该收敛到一个入口：

    from vs.index import build_index, load_index, cosine_from_l2

    index = build_index("hnsw", vecs, M=16, ef_construction=64, ef_search=64)
    dists, ids = index.search(query, k=10)
    index.save("indexes/hnsw_m16")

    index = load_index("indexes/hnsw_m16")      # 按 meta.json 自动还原成对应类型

约定
----
* ``kind`` 取 ``flat / hnsw / ivf / ivfpq``，其余参数原样透传给对应类；
* 所有索引的距离都是**平方 L2**（越小越近），id 是插入顺序的整型下标；
* 若上层用的是归一化向量（内积即余弦，比如 RAG 的 bge 向量），
  用 :func:`cosine_from_l2` 把平方 L2 换回余弦相似度：
  ``d² = ‖a‖² + ‖b‖² - 2a·b = 2 - 2·cos`` → ``cos = 1 - d² / 2``。
"""

from __future__ import annotations

import numpy as np

from .distance import BruteForceIndex, as_matrix
from .hnsw import HnswIndex
from .ivf import IvfIndex
from .ivfpq import IvfPqIndex
from .storage import load_index as _storage_load_index
from .storage import save_index as _storage_save_index

__all__ = [
    "INDEX_KINDS",
    "create_index",
    "build_index",
    "save_index",
    "load_index",
    "cosine_from_l2",
]

INDEX_KINDS = ("flat", "hnsw", "ivf", "ivfpq")

_CLASSES = {
    "flat": BruteForceIndex,
    "hnsw": HnswIndex,
    "ivf": IvfIndex,
    "ivfpq": IvfPqIndex,
}


def create_index(kind: str, dim: int, **params):
    """按类型名创建空索引，``params`` 透传给对应类的构造函数。"""
    try:
        cls = _CLASSES[kind]
    except KeyError:
        raise ValueError(
            f"未知索引类型 {kind!r}，可选：{', '.join(INDEX_KINDS)}"
        ) from None
    return cls(dim=dim, **params)


def build_index(kind: str, vectors: np.ndarray, **params):
    """一步完成「创建 → add → build」，返回可检索的索引。

    ``params`` 里同时可以有构造参数（M、nlist、nsubq…）。
    维数直接从 ``vectors`` 推断，不需要调用方再传一次。
    """
    vecs = as_matrix(vectors)
    index = create_index(kind, vecs.shape[1], **params)
    index.add(vecs)
    return index.build()


def save_index(index, path):
    """落盘到目录，按索引类型分发（等价于 ``index.save(path)``）。"""
    return _storage_save_index(index, path)


def load_index(path):
    """从目录加载索引，读取 ``meta.json`` 自动还原类型（mmap 只读映射）。"""
    return _storage_load_index(path)


def cosine_from_l2(dist: np.ndarray) -> np.ndarray:
    """把**单位向量**之间的平方 L2 距离换算成余弦相似度。

    仅当两个向量都已 L2 归一化时成立：``d² = 2 - 2·cos``。
    非归一化向量请先归一化，或者直接用内积/余弦，不要套这个公式。
    """
    return 1.0 - 0.5 * np.asarray(dist, dtype=np.float32)
