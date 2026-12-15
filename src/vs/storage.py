"""索引持久化：落盘 + mmap 只读加载 —— step 5。

为什么需要它
------------
HNSW 构建 16–60 s，IVF-PQ 构建 25 s，进程一重启全白干。把索引落盘后用
`np.load(mmap_mode="r")` 映射回来，加载只是打开几个文件、读一小段 meta，毫秒级完成；
而且向量/码字留在磁盘上按页调入，**不占常驻内存**，只有真正被访问到的页才会进页缓存。

目录布局
--------
一个索引就是一个目录，大数组各自一个 `.npy`，参数放 `meta.json`：

    indexes/ivfpq_96/
    ├── meta.json          # 类型、维度、参数、大小、entry_point 等
    ├── codes.npy          # (n, nsubq) uint8  —— 码字
    ├── codebooks.npy      # (nsubq, 256, dsub) float32
    ├── centroids.npy      # (nlist, dim) float32
    ├── offsets.npy        # (nlist+1,) int64   —— 倒排表偏移
    ├── orig_ids.npy       # (n,) int64         —— 物理位置 → 插入顺序 id
    └── vecs.npy / norms.npy   # 仅 IVF 或 keep_vectors=True 的 IVF-PQ 才有

为什么用 .npy 而不是 pickle
---------------------------
pickle 会把整个对象反序列化进内存，加载完 49 MB 就真占 49 MB；`.npy` 能按偏移
直接 mmap，零拷贝。而 `np.save` 是 NumPy 自带格式，不需要额外依赖。

HNSW 的邻接表
-------------
内存里是 `list[list[int]]`（插入时方便改），落盘时压成 CSR：
`adj_offsets.npy` (n+1,) + `adj_neighbors.npy` (nnz,)。加载后不还原成 list，
而是包一层 `CsrAdjacency` 只读视图——`_adj[node]` 切片就是从 mmap 上取，零拷贝。
需要继续插入时，`add()` 会自动把它物化成 list。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["CsrAdjacency", "save_index", "load_index", "FORMAT_VERSION"]

FORMAT_VERSION = 2
META_FILE = "meta.json"


class CsrAdjacency:
    """HNSW 邻接表的只读 CSR 视图，接口兼容 `list[list[int]]` 的读取方式。"""

    __slots__ = ("offsets", "neighbors")

    def __init__(self, offsets: np.ndarray, neighbors: np.ndarray):
        self.offsets = offsets
        self.neighbors = neighbors

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, node: int):
        return self.neighbors[self.offsets[node] : self.offsets[node + 1]]


def _write_meta(path: Path, meta: dict) -> None:
    (path / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _save_array(path: Path, name: str, arr: np.ndarray) -> None:
    np.save(path / f"{name}.npy", np.ascontiguousarray(arr))


def _load_array(path: Path, name: str, mmap: bool = True) -> np.ndarray:
    return np.load(path / f"{name}.npy", mmap_mode="r" if mmap else None)


# --------------------------------------------------------------------- 保存

def _save_hnsw(index, path: Path) -> dict:
    n = index._size
    # 第 0 层：CSR
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        offsets[i + 1] = offsets[i] + len(index._adj[i])
    neighbors = np.empty(offsets[-1], dtype=np.int32)
    for i in range(n):
        neighbors[offsets[i] : offsets[i + 1]] = index._adj[i]

    # 上层（稀疏）：按层把节点和它们的邻接表拼成一套扁平数组
    #   upper_nodes[k]        第 k 条记录属于哪个节点
    #   upper_offsets[k:k+2]  这条记录的邻居在 upper_neighbors 里的区间
    #   upper_layer_starts[l] 第 l 层从第几条记录开始
    upper_nodes: list[int] = []
    upper_offsets: list[int] = [0]
    upper_neighbors: list[int] = []
    layer_starts: list[int] = [0]
    for layer_dict in index._adj_upper:
        for node, nbrs in layer_dict.items():
            upper_nodes.append(int(node))
            upper_neighbors.extend(int(x) for x in nbrs)
            upper_offsets.append(len(upper_neighbors))
        layer_starts.append(len(upper_nodes))

    _save_array(path, "vecs", index._vecs[:n])
    _save_array(path, "norms", index._norms[:n])
    _save_array(path, "adj_offsets", offsets)
    _save_array(path, "adj_neighbors", neighbors)
    _save_array(path, "upper_nodes", np.asarray(upper_nodes, dtype=np.int32))
    _save_array(path, "upper_offsets", np.asarray(upper_offsets, dtype=np.int64))
    _save_array(path, "upper_neighbors", np.asarray(upper_neighbors, dtype=np.int32))
    _save_array(path, "upper_layer_starts", np.asarray(layer_starts, dtype=np.int64))
    return {
        "format_version": FORMAT_VERSION,
        "type": "hnsw",
        "dim": index.dim,
        "M": index.M,
        "ef_construction": index.ef_construction,
        "ef_search": index.ef_search,
        "seed": index.seed,
        "size": int(n),
        "max_level": int(index.max_level),
        "entry_point": None if index._entry_point is None else int(index._entry_point),
    }


def _save_ivf(index, path: Path) -> dict:
    n = index._size
    _save_array(path, "vecs", index._vecs[:n])
    _save_array(path, "norms", index._norms[:n])
    _save_array(path, "orig_ids", index._orig_ids[:n])
    _save_array(path, "centroids", index._centroids)
    _save_array(path, "offsets", index._offsets)
    return {
        "format_version": FORMAT_VERSION,
        "type": "ivf",
        "dim": index.dim,
        "nlist": int(index.nlist),
        "nlist_requested": index.nlist_requested,
        "nprobe": index.nprobe,
        "kmeans_iters": index.kmeans_iters,
        "seed": index.seed,
        "size": int(n),
        "inertia": float(index.inertia),
    }


def _save_ivfpq(index, path: Path) -> dict:
    n = index._size
    _save_array(path, "codes", index._codes)
    _save_array(path, "codebooks", index._codebooks)
    _save_array(path, "centroids", index._centroids)
    _save_array(path, "offsets", index._offsets)
    _save_array(path, "orig_ids", index._orig_ids[:n])
    if index.keep_vectors and index._vecs is not None:
        _save_array(path, "vecs", index._vecs[:n])
        _save_array(path, "norms", index._norms[:n])
    return {
        "format_version": FORMAT_VERSION,
        "type": "ivfpq",
        "dim": index.dim,
        "nlist": int(index.nlist),
        "nlist_requested": index.nlist_requested,
        "nprobe": index.nprobe,
        "nsubq": index.nsubq,
        "nbits": index.nbits,
        "pq_iters": index.pq_iters,
        "kmeans_iters": index.kmeans_iters,
        "seed": index.seed,
        "keep_vectors": index.keep_vectors,
        "refine": index.refine,
        "size": int(n),
        "inertia": float(index.inertia),
    }


def save_index(index, path) -> Path:
    """把索引写入目录（不存在则创建），返回目录路径。"""
    from .hnsw import HnswIndex
    from .ivf import IvfIndex
    from .ivfpq import IvfPqIndex

    if isinstance(index, HnswIndex):
        if index.size == 0:
            raise ValueError("索引为空，无法保存")
        saver = _save_hnsw
    elif isinstance(index, IvfPqIndex):
        if not index._built:
            raise ValueError("索引尚未 build()，无法保存")
        saver = _save_ivfpq
    elif isinstance(index, IvfIndex):
        if not index._built:
            raise ValueError("索引尚未 build()，无法保存")
        saver = _save_ivf
    else:
        raise TypeError(f"不支持保存的索引类型：{type(index).__name__}")

    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    meta = saver(index, out)
    _write_meta(out, meta)
    return out


# --------------------------------------------------------------------- 加载

def _load_hnsw(path: Path, meta: dict):
    from .hnsw import HnswIndex

    index = HnswIndex(
        dim=meta["dim"],
        M=meta["M"],
        ef_construction=meta["ef_construction"],
        ef_search=meta["ef_search"],
        seed=meta.get("seed", 0),
    )
    index._vecs = _load_array(path, "vecs")
    index._norms = _load_array(path, "norms")
    index._adj = CsrAdjacency(_load_array(path, "adj_offsets"), _load_array(path, "adj_neighbors"))

    # 上层：还原成 list[dict[node, neighbors slice]]
    max_level = int(meta.get("max_level", 0))
    adj_upper = []
    if max_level > 0:
        nodes = _load_array(path, "upper_nodes")
        offsets = _load_array(path, "upper_offsets")
        neighbors = _load_array(path, "upper_neighbors")
        starts = _load_array(path, "upper_layer_starts")
        for li in range(max_level):
            lo, hi = int(starts[li]), int(starts[li + 1])
            layer: dict[int, np.ndarray] = {}
            for i in range(lo, hi):
                layer[int(nodes[i])] = neighbors[int(offsets[i]) : int(offsets[i + 1])]
            adj_upper.append(layer)
    index._adj_upper = adj_upper
    index._max_level = max_level
    index._size = int(meta["size"])
    index._entry_point = meta["entry_point"]
    return index


def _load_ivf(path: Path, meta: dict):
    from .ivf import IvfIndex

    index = IvfIndex(
        dim=meta["dim"],
        nlist=meta["nlist_requested"],
        nprobe=meta["nprobe"],
        kmeans_iters=meta["kmeans_iters"],
        seed=meta["seed"],
    )
    index._vecs = _load_array(path, "vecs")
    index._norms = _load_array(path, "norms")
    index._orig_ids = _load_array(path, "orig_ids")
    index._centroids = _load_array(path, "centroids")
    index._offsets = _load_array(path, "offsets")
    index._size = int(meta["size"])
    index.inertia = float(meta.get("inertia", float("nan")))
    index._built = True
    return index


def _load_ivfpq(path: Path, meta: dict):
    from .ivfpq import IvfPqIndex

    index = IvfPqIndex(
        dim=meta["dim"],
        nlist=meta["nlist_requested"],
        nprobe=meta["nprobe"],
        nsubq=meta["nsubq"],
        nbits=meta["nbits"],
        pq_iters=meta["pq_iters"],
        kmeans_iters=meta["kmeans_iters"],
        seed=meta["seed"],
        keep_vectors=meta["keep_vectors"],
        refine=meta["refine"],
    )
    index._codes = _load_array(path, "codes")
    index._codebooks = _load_array(path, "codebooks")
    index._book_norms = np.einsum("jkd,jkd->jk", index._codebooks, index._codebooks)
    index._centroids = _load_array(path, "centroids")
    index._offsets = _load_array(path, "offsets")
    index._orig_ids = _load_array(path, "orig_ids")
    if meta["keep_vectors"] and (path / "vecs.npy").exists():
        index._vecs = _load_array(path, "vecs")
        index._norms = _load_array(path, "norms")
    else:
        index._vecs = None
        index._norms = np.empty(0, dtype=np.float32)
    index._size = int(meta["size"])
    index.inertia = float(meta.get("inertia", float("nan")))
    index._built = True
    return index


_LOADERS = {"hnsw": _load_hnsw, "ivf": _load_ivf, "ivfpq": _load_ivfpq}


def load_index(path):
    """从目录加载索引；大数组以 mmap 只读方式映射，不做整块拷贝。"""
    src = Path(path)
    meta_path = src / META_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到索引目录或 meta.json：{src}")

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"meta.json 损坏：{meta_path}") from exc

    version = meta.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"不支持的索引格式版本：{version}（当前 {FORMAT_VERSION}）")

    kind = meta.get("type")
    if kind not in _LOADERS:
        raise ValueError(f"未知的索引类型：{kind!r}")

    return _LOADERS[kind](src, meta)
