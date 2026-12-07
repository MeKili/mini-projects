"""Minimum spanning tree using Kruskal's algorithm with Union-Find."""

from __future__ import annotations


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent: list[int] = list(range(n))
        self.rank: list[int] = [0] * n

    def find(self, x: int) -> int:
        """Find the root of the set containing x with path compression."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        """Union the sets containing x and y. Return True if they were separate."""
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return False
        if self.rank[root_x] < self.rank[root_y]:
            root_x, root_y = root_y, root_x
        self.parent[root_y] = root_x
        if self.rank[root_x] == self.rank[root_y]:
            self.rank[root_x] += 1
        return True


def kruskal(
    num_nodes: int, edges: list[tuple[int, int, float]]
) -> tuple[list[tuple[int, int, float]], float]:
    """Compute minimum spanning tree using Kruskal's algorithm.

    Args:
        num_nodes: Number of nodes in the graph (0 to num_nodes-1).
        edges: List of (u, v, weight) tuples representing edges.

    Returns:
        Tuple of (mst_edges, total_weight) where mst_edges is a sorted list of
        edges in the MST and total_weight is their sum.

    Raises:
        ValueError: If the graph is not connected or has invalid input.
    """
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    if num_nodes == 0 and edges:
        raise ValueError("cannot have edges with zero nodes")

    for u, v, w in edges:
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"edge ({u}, {v}) out of range [0, {num_nodes})")
        if w < 0:
            raise ValueError(f"edge weight {w} is negative")

    sorted_edges = sorted(edges, key=lambda e: e[2])
    uf = UnionFind(num_nodes)
    mst_edges: list[tuple[int, int, float]] = []
    total_weight = 0.0

    for u, v, w in sorted_edges:
        if uf.union(u, v):
            mst_edges.append((u, v, w))
            total_weight += w

    if len(mst_edges) != num_nodes - 1 and num_nodes > 0:
        raise ValueError("graph is not connected")

    return mst_edges, total_weight
