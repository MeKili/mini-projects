"""Tests for minimum spanning tree and union-find."""

import pytest

from mst import UnionFind, kruskal


class TestUnionFind:
    """Tests for UnionFind data structure."""

    def test_find_initial(self) -> None:
        uf = UnionFind(5)
        assert uf.find(0) == 0
        assert uf.find(4) == 4

    def test_union_different_sets(self) -> None:
        uf = UnionFind(5)
        assert uf.union(0, 1) is True
        assert uf.find(0) == uf.find(1)

    def test_union_same_set(self) -> None:
        uf = UnionFind(5)
        uf.union(0, 1)
        assert uf.union(0, 1) is False

    def test_path_compression(self) -> None:
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(2, 3)
        root = uf.find(0)
        assert uf.find(3) == root
        assert uf.parent[3] == root

    def test_union_by_rank(self) -> None:
        uf = UnionFind(4)
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(2, 3)
        assert uf.find(0) == uf.find(3)


class TestKruskal:
    """Tests for Kruskal's MST algorithm."""

    def test_single_node(self) -> None:
        mst_edges, weight = kruskal(1, [])
        assert mst_edges == []
        assert weight == 0.0

    def test_two_nodes_one_edge(self) -> None:
        edges = [(0, 1, 5.0)]
        mst_edges, weight = kruskal(2, edges)
        assert mst_edges == [(0, 1, 5.0)]
        assert weight == 5.0

    def test_simple_triangle(self) -> None:
        edges = [(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)]
        mst_edges, weight = kruskal(3, edges)
        assert len(mst_edges) == 2
        assert weight == 3.0
        assert (0, 1, 1.0) in mst_edges
        assert (1, 2, 2.0) in mst_edges

    def test_complete_graph_4_nodes(self) -> None:
        edges = [
            (0, 1, 1.0),
            (0, 2, 4.0),
            (0, 3, 3.0),
            (1, 2, 2.0),
            (1, 3, 5.0),
            (2, 3, 1.0),
        ]
        mst_edges, weight = kruskal(4, edges)
        assert len(mst_edges) == 3
        assert weight == 4.0

    def test_duplicate_edges_same_weight(self) -> None:
        edges = [(0, 1, 1.0), (0, 1, 1.0), (1, 2, 2.0)]
        mst_edges, weight = kruskal(3, edges)
        assert len(mst_edges) == 2
        assert weight == 3.0

    def test_isolated_node_raises(self) -> None:
        edges = [(0, 1, 1.0)]
        with pytest.raises(ValueError, match="not connected"):
            kruskal(3, edges)

    def test_disconnected_graph_raises(self) -> None:
        edges = [(0, 1, 1.0), (2, 3, 2.0)]
        with pytest.raises(ValueError, match="not connected"):
            kruskal(4, edges)

    def test_self_loop_included_in_mst(self) -> None:
        edges = [(0, 0, 1.0), (0, 1, 2.0)]
        mst_edges, weight = kruskal(2, edges)
        assert len(mst_edges) == 1
        assert (0, 1, 2.0) in mst_edges

    def test_negative_weight_raises(self) -> None:
        edges = [(0, 1, -1.0)]
        with pytest.raises(ValueError, match="negative"):
            kruskal(2, edges)

    def test_invalid_node_index_raises(self) -> None:
        edges = [(0, 2, 1.0)]
        with pytest.raises(ValueError, match="out of range"):
            kruskal(2, edges)

    def test_negative_num_nodes_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            kruskal(-1, [])

    def test_zero_nodes_with_edges_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot have edges"):
            kruskal(0, [(0, 1, 1.0)])

    def test_linear_chain(self) -> None:
        edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)]
        mst_edges, weight = kruskal(4, edges)
        assert len(mst_edges) == 3
        assert weight == 6.0

    def test_star_topology(self) -> None:
        edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)]
        mst_edges, weight = kruskal(4, edges)
        assert len(mst_edges) == 3
        assert weight == 3.0

    def test_multiple_msts_possible(self) -> None:
        edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (0, 3, 2.0)]
        mst_edges, weight = kruskal(4, edges)
        assert len(mst_edges) == 3
        assert weight == 4.0
        assert 2.0 <= weight <= 5.0

    def test_large_weights(self) -> None:
        edges = [(0, 1, 1e9), (1, 2, 1e9), (0, 2, 2e9)]
        mst_edges, weight = kruskal(3, edges)
        assert len(mst_edges) == 2
        assert weight == 2e9

    def test_floating_point_weights(self) -> None:
        edges = [(0, 1, 0.1), (1, 2, 0.2), (0, 2, 0.4)]
        mst_edges, weight = kruskal(3, edges)
        assert len(mst_edges) == 2
        assert abs(weight - 0.3) < 1e-10
