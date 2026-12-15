"""HNSW 多层可导航小世界图。

结构
----
每个节点被随机分到一个层级 `level >= 0`，层级按指数衰减：`level = floor(-ln(U) * mL)`，
`mL = 1 / ln(M)`。于是第 l 层大约有 `n / M^l` 个节点——上层稀疏、下层稠密。
第 l 层的节点集合严格是第 l-1 层的子集：只有 level >= l 的节点才会出现在第 l 层。

搜索
----
从最高层的入口点出发：每层先做贪心下降（ef=1，只往更近的邻居走），
到达第 0 层后再做束宽为 `efSearch` 的束搜索：

    候选堆 C（小顶堆）：下一步可能访问的节点，按到查询点的距离从小到大
    结果堆 W（大顶堆）：当前最好的 ef 个节点，堆顶是这 ef 个里最差的

上层图的作用是"跳远"：先用少量长边迅速靠近目标区域，再在下层密集图里精修。
它不改变最终结果，只减少要访问的节点数。

插入
----
新节点先抽层级，从顶层贪心下到 `level+1` 层，然后在 `level..0` 每一层用
`efConstruction` 做束搜索、选出邻居、双向连边并裁剪出度。

启发式邻居选择
--------------
不是取最近的 M 个，而是"候选 c 到查询 q 的距离必须小于 c 到任何已选邻居的距离"
才保留 c。这条规则让邻居在方向上分散，防止图退化成一坨局部团簇。

邻接表存储
----------
第 0 层节点多，用 `list[list[int]]`；第 1 层以上节点稀疏，用 `dict[int, list[int]]`。
从磁盘加载时第 0 层是 CSR 只读视图，插入前 `add()` 会自动物化回 list。
"""

from __future__ import annotations

import heapq

import numpy as np

from .distance import as_matrix, l2_sq

__all__ = ["HnswIndex"]


class HnswIndex:
    """多层可导航小世界图，接口与 BruteForceIndex 对齐。

    参数
    ----
    dim : 向量维度
    M : 每个节点保留的最大邻居数（双向连边后还会再裁剪）
    ef_construction : 插入时的搜索束宽，越大图质量越高、构建越慢
    ef_search : 查询时的搜索束宽，越大召回越高、延迟越高
    seed : 随机层级分配的种子，固定后构建结果可复现
    """

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 64,
        ef_search: int = 64,
        seed: int = 0,
    ):
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        if M <= 0 or ef_construction <= 0 or ef_search <= 0:
            raise ValueError("M / ef_construction / ef_search 必须为正整数")
        if ef_construction < M:
            raise ValueError("ef_construction 不能小于 M，否则候选集不足以做启发式筛选")

        self.dim = int(dim)
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = int(seed)

        self._rng = np.random.default_rng(self.seed)
        self.mL = 1.0 / np.log(self.M)            # 层级衰减系数

        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._norms = np.empty(0, dtype=np.float32)
        self._adj: list[list[int]] = []           # 第 0 层：所有节点
        self._adj_upper: list[dict[int, list[int]]] = []  # 第 l 层（l>=1）→ {节点: 邻居}
        self._size = 0
        self._entry_point: int | None = None
        self._max_level = -1

        # 调试用：记录最近一次查询的访问量，画召回-延迟曲线时能解释延迟来源
        self.last_visited = 0
        self.last_hops = 0

    # ------------------------------------------------------------------ 属性

    @property
    def size(self) -> int:
        return self._size

    @property
    def entry_point(self) -> int | None:
        return self._entry_point

    @property
    def max_level(self) -> int:
        return self._max_level

    @property
    def layer_sizes(self) -> list[int]:
        """每一层的节点数，下标就是层级。上层应严格是下层的子集且逐层变小。"""
        if self._size == 0:
            return []
        return [self._size] + [len(d) for d in self._adj_upper]

    @property
    def average_degree(self) -> float:
        """第 0 层的平均出度，用来确认连边没有退化成链或完全体。"""
        if self._size == 0:
            return 0.0
        return float(np.mean([len(self._adj[i]) for i in range(self._size)]))

    # ------------------------------------------------------------------ 距离

    def _dist(self, q: np.ndarray, q_norm: float, node: int) -> float:
        """查询点到某个已存节点的平方 L2 距离。

        热路径，所以不走 l2_sq 的矩阵分配，直接展开式逐节点算。
        """
        d = q_norm + self._norms[node] - 2.0 * float(np.dot(q, self._vecs[node]))
        return d if d > 0.0 else 0.0     # 浮点抵消可能产生极小负值

    def _neighbors(self, node: int, layer: int):
        if layer == 0:
            return self._adj[node]
        return self._adj_upper[layer - 1].get(node, ())

    # --------------------------------------------------------- 启发式邻居选择

    def _select_neighbors(self, q: np.ndarray, q_norm: float, candidates: list[int], m: int) -> list[int]:
        """从候选里挑最多 m 个方向分散的邻居。

        判断规则：候选 c 若比某个"已选邻居 s"更靠近 q（即 d(c,q) < d(c,s)），
        说明 c 和 s 在同一个方向上，s 已经覆盖了那片区域，丢掉 c。
        """
        if len(candidates) <= m:
            return list(candidates)

        cands = np.asarray(list(dict.fromkeys(candidates)), dtype=np.int64)
        vecs = self._vecs[cands]                  # (c, dim)
        d_q = l2_sq(q, vecs)[0]                   # 候选到查询点的距离
        d_pair = l2_sq(vecs)                      # 候选两两距离

        selected_pos: list[int] = []
        for pos in np.argsort(d_q):               # 离查询点近的优先
            if any(d_pair[pos, s] < d_q[pos] for s in selected_pos):
                continue                          # 方向被已选邻居覆盖，跳过
            selected_pos.append(int(pos))
            if len(selected_pos) >= m:
                break
        return [int(cands[p]) for p in selected_pos]

    # ------------------------------------------------------------ 分层图搜索

    def _greedy_layer(self, q: np.ndarray, q_norm: float, entry: int, layer: int) -> int:
        """在某一层做贪心下降（ef=1），返回该层里能走到的最优节点。"""
        cur = entry
        cur_d = self._dist(q, q_norm, cur)
        while True:
            improved = False
            for nb in self._neighbors(cur, layer):
                d = self._dist(q, q_norm, nb)
                if d < cur_d:
                    cur, cur_d = int(nb), d
                    improved = True
            if not improved:
                return cur

    def _search_layer(
        self, q: np.ndarray, q_norm: float, entry: int, ef: int, layer: int = 0
    ) -> list[tuple[float, int]]:
        """从 entry 出发在 layer 层做束宽为 ef 的贪心遍历，返回升序的 (距离, 节点)。"""
        visited = np.zeros(self._size, dtype=bool)
        visited[entry] = True
        d_entry = self._dist(q, q_norm, entry)

        candidates: list[tuple[float, int]] = [(d_entry, entry)]          # 小顶堆
        results: list[tuple[float, int]] = [(-d_entry, entry)]            # 大顶堆（存负距离）
        if layer == 0:
            self.last_visited = 0
            self.last_hops = 0

        while candidates:
            d, node = heapq.heappop(candidates)
            if layer == 0:
                self.last_hops += 1
            # W 已满且当前候选比 W 里最差的还差 → 后面只会更差，可以停了
            if len(results) >= ef and d > -results[0][0]:
                break

            for nb in self._neighbors(node, layer):
                nb = int(nb)
                if visited[nb]:
                    continue
                visited[nb] = True
                if layer == 0:
                    self.last_visited += 1
                d_nb = self._dist(q, q_norm, nb)
                if len(results) < ef or d_nb < -results[0][0]:
                    heapq.heappush(candidates, (d_nb, nb))
                    heapq.heappush(results, (-d_nb, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted((-neg_d, node) for neg_d, node in results)

    # ------------------------------------------------------------------ 插入

    def _ensure_capacity(self, need: int) -> None:
        if need > self._vecs.shape[0]:
            capacity = max(need, max(1024, self._vecs.shape[0] * 2))
            grown = np.empty((capacity, self.dim), dtype=np.float32)
            grown[: self._size] = self._vecs[: self._size]
            self._vecs = grown
            norm_grown = np.empty(capacity, dtype=np.float32)
            norm_grown[: self._size] = self._norms[: self._size]
            self._norms = norm_grown

    def _random_level(self) -> int:
        """指数衰减抽层级：P(level >= l) = M^(-l)，上限 32 防止极端值。"""
        u = max(float(self._rng.random()), 1e-12)
        return min(int(-np.log(u) * self.mL), 32)

    def _link(self, new_id: int, chosen: list[int], layer: int) -> None:
        """把新节点连向 chosen，并反向连边、裁剪对方出度。

        关键：给新节点留一个保留位。否则启发式可能把刚插入的边裁掉，
        导致新节点没有入边，从入口点出发永远走不到它。
        """
        if layer == 0:
            self._adj[new_id] = list(chosen)
            lookup = self._adj.__getitem__
        else:
            upper = self._adj_upper[layer - 1]
            upper[new_id] = list(chosen)
            lookup = lambda node: upper.get(node, ())   # noqa: E731

        for nb in chosen:
            others = [x for x in lookup(nb) if x != new_id]
            chosen_nb = self._select_neighbors(
                self._vecs[nb], float(self._norms[nb]), others, self.M - 1
            ) + [new_id]
            self._set_neighbors(nb, chosen_nb, layer)

    def _set_neighbors(self, node: int, neighbors: list[int], layer: int) -> None:
        if layer == 0:
            self._adj[node] = neighbors
        else:
            self._adj_upper[layer - 1][node] = neighbors

    def _insert_one(self, vec: np.ndarray) -> None:
        new_id = self._size
        self._ensure_capacity(new_id + 1)
        self._vecs[new_id] = vec
        self._norms[new_id] = float(np.dot(vec, vec))
        self._adj.append([])
        self._size += 1

        level = self._random_level()
        q_norm = float(self._norms[new_id])

        if self._entry_point is None:
            self._entry_point = new_id
            self._max_level = level
            self._grow_layers(level)
            for l in range(1, level + 1):
                self._adj_upper[l - 1][new_id] = []
            return

        q = vec
        ep = self._entry_point

        # 1) 从最高层贪心下降到 level+1 层，找一个好的入口
        for lc in range(self._max_level, level, -1):
            ep = self._greedy_layer(q, q_norm, ep, lc)

        # 2) 从 min(level, max_level) 层逐层向下：搜索 → 选邻居 → 连边
        for lc in range(min(level, self._max_level), -1, -1):
            nearby = self._search_layer(q, q_norm, ep, self.ef_construction, lc)
            if not nearby:
                continue
            ep = nearby[0][1]
            chosen = self._select_neighbors(q, q_norm, [n for _, n in nearby], self.M)
            self._link(new_id, chosen, lc)

        # 3) 新节点层级高于原最高层：成为新入口点，并补齐上层登记
        if level > self._max_level:
            self._max_level = level
            self._entry_point = new_id
        self._grow_layers(self._max_level)
        for l in range(1, level + 1):
            self._adj_upper[l - 1].setdefault(new_id, [])

    def _grow_layers(self, level: int) -> None:
        while len(self._adj_upper) < level:
            self._adj_upper.append({})

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> "HnswIndex":
        """逐条插入，返回 self 以便链式调用。图是增量构建的，build() 不重建。"""
        if not isinstance(self._adj, list):
            # 从磁盘加载的 CSR 邻接表是只读视图；要追加就先物化成 list
            self._adj = [list(self._adj[i]) for i in range(self._size)]
            for layer_dict in self._adj_upper:
                for node in list(layer_dict.keys()):
                    layer_dict[node] = list(layer_dict[node])
        vecs = as_matrix(vectors, dtype=np.float32)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {vecs.shape[1]}")
        if ids is not None and len(ids) != vecs.shape[0]:
            raise ValueError("ids 数量与向量条数不一致")
        for vec in vecs:
            self._insert_one(vec)
        return self

    def build(self) -> "HnswIndex":
        """预留接口：图已经在 add() 时增量构建完成。"""
        return self

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """批量查询，返回 (dists, ids)，形状 (n_queries, min(k, size))，按距离升序。"""
        if self._size == 0 or self._entry_point is None:
            raise RuntimeError("索引为空，先调用 add()")

        q = as_matrix(queries, dtype=np.float32)
        if q.shape[1] != self.dim:
            raise ValueError(f"维度不一致：期望 {self.dim}，收到 {q.shape[1]}")

        k = min(k, self._size)
        ef = max(k, self.ef_search)               # ef 至少要能装下 k 个结果
        dists = np.empty((q.shape[0], k), dtype=np.float32)
        ids = np.empty((q.shape[0], k), dtype=np.int64)

        for i in range(q.shape[0]):
            vec = q[i]
            q_norm = float(np.dot(vec, vec))
            ep = self._entry_point
            # 上层贪心下降，越走越接近查询点
            for lc in range(self._max_level, 0, -1):
                ep = self._greedy_layer(vec, q_norm, ep, lc)
            found = self._search_layer(vec, q_norm, ep, ef, 0)[:k]
            dists[i] = [d for d, _ in found]
            ids[i] = [node for _, node in found]
        return dists, ids

    # ------------------------------------------------------------------ 持久化

    def save(self, path):
        """落盘到目录，之后可用 HnswIndex.load(path) 以 mmap 方式加载。"""
        from .storage import save_index
        return save_index(self, path)

    @classmethod
    def load(cls, path) -> "HnswIndex":
        from .storage import load_index
        return load_index(path)
