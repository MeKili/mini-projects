"""Tests for bitset implementation."""

import pytest

from bitset import Bitset


class TestBasicOperations:
    """Test basic add, remove, contains operations."""

    def test_add_and_contains(self) -> None:
        """Test adding bits and checking membership."""
        bs = Bitset()
        assert not bs.contains(5)
        bs.add(5)
        assert bs.contains(5)
        assert bs.contains(5) is True

    def test_add_multiple(self) -> None:
        """Test adding multiple bits."""
        bs = Bitset()
        for i in [0, 10, 100, 1000]:
            bs.add(i)
        for i in [0, 10, 100, 1000]:
            assert bs.contains(i)

    def test_remove(self) -> None:
        """Test removing bits."""
        bs = Bitset()
        bs.add(5)
        assert bs.contains(5)
        bs.remove(5)
        assert not bs.contains(5)

    def test_remove_nonexistent(self) -> None:
        """Test removing a bit that doesn't exist (should not error)."""
        bs = Bitset()
        bs.remove(100)
        assert not bs.contains(100)

    def test_negative_index_raises(self) -> None:
        """Test that negative indices raise ValueError."""
        bs = Bitset()
        with pytest.raises(ValueError):
            bs.add(-1)
        with pytest.raises(ValueError):
            bs.remove(-1)

    def test_contains_out_of_range(self) -> None:
        """Test contains on out-of-range bits (should return False)."""
        bs = Bitset(10)
        assert not bs.contains(1000)


class TestExpansion:
    """Test automatic capacity expansion."""

    def test_expansion_on_add(self) -> None:
        """Test that bitset expands when adding beyond capacity."""
        bs = Bitset(10)
        bs.add(100)
        assert bs.contains(100)
        assert bs.popcount() == 1

    def test_many_sparse_bits(self) -> None:
        """Test adding sparse bits across large range."""
        bs = Bitset()
        indices = [0, 64, 128, 1000, 10000]
        for idx in indices:
            bs.add(idx)
        for idx in indices:
            assert bs.contains(idx)
        assert bs.popcount() == len(indices)


class TestSetOperations:
    """Test union, intersection, difference operations."""

    def test_union(self) -> None:
        """Test union of two bitsets."""
        bs1 = Bitset()
        bs2 = Bitset()
        for i in [1, 3, 5]:
            bs1.add(i)
        for i in [2, 3, 4]:
            bs2.add(i)
        union = bs1.union(bs2)
        for i in [1, 2, 3, 4, 5]:
            assert union.contains(i)
        assert union.popcount() == 5

    def test_union_operator(self) -> None:
        """Test union using | operator."""
        bs1 = Bitset()
        bs2 = Bitset()
        bs1.add(1)
        bs1.add(2)
        bs2.add(2)
        bs2.add(3)
        union = bs1 | bs2
        assert union.popcount() == 3
        assert 1 in union
        assert 2 in union
        assert 3 in union

    def test_intersection(self) -> None:
        """Test intersection of two bitsets."""
        bs1 = Bitset()
        bs2 = Bitset()
        for i in [1, 3, 5]:
            bs1.add(i)
        for i in [2, 3, 4]:
            bs2.add(i)
        inter = bs1.intersection(bs2)
        assert inter.popcount() == 1
        assert inter.contains(3)
        assert not inter.contains(1)
        assert not inter.contains(2)

    def test_intersection_operator(self) -> None:
        """Test intersection using & operator."""
        bs1 = Bitset()
        bs2 = Bitset()
        bs1.add(1)
        bs1.add(2)
        bs1.add(3)
        bs2.add(2)
        bs2.add(3)
        bs2.add(4)
        inter = bs1 & bs2
        assert inter.popcount() == 2
        assert 2 in inter
        assert 3 in inter

    def test_difference(self) -> None:
        """Test difference of two bitsets."""
        bs1 = Bitset()
        bs2 = Bitset()
        for i in [1, 2, 3]:
            bs1.add(i)
        for i in [2, 3, 4]:
            bs2.add(i)
        diff = bs1.difference(bs2)
        assert diff.popcount() == 1
        assert diff.contains(1)
        assert not diff.contains(2)
        assert not diff.contains(3)

    def test_difference_operator(self) -> None:
        """Test difference using - operator."""
        bs1 = Bitset()
        bs2 = Bitset()
        bs1.add(1)
        bs1.add(2)
        bs1.add(3)
        bs2.add(2)
        diff = bs1 - bs2
        assert diff.popcount() == 2
        assert 1 in diff
        assert 3 in diff
        assert 2 not in diff


class TestPopcount:
    """Test bit counting."""

    def test_empty_popcount(self) -> None:
        """Test popcount on empty bitset."""
        bs = Bitset()
        assert bs.popcount() == 0
        assert len(bs) == 0

    def test_popcount(self) -> None:
        """Test popcount returns correct count."""
        bs = Bitset()
        for i in range(10):
            bs.add(i * 2)
        assert bs.popcount() == 10
        assert len(bs) == 10

    def test_popcount_after_remove(self) -> None:
        """Test popcount after removing bits."""
        bs = Bitset()
        for i in range(5):
            bs.add(i)
        assert bs.popcount() == 5
        bs.remove(0)
        bs.remove(1)
        assert bs.popcount() == 3


class TestEquality:
    """Test equality comparison."""

    def test_equal_bitsets(self) -> None:
        """Test two bitsets with same bits are equal."""
        bs1 = Bitset()
        bs2 = Bitset()
        for i in [1, 3, 5]:
            bs1.add(i)
            bs2.add(i)
        assert bs1 == bs2

    def test_unequal_bitsets(self) -> None:
        """Test two bitsets with different bits are not equal."""
        bs1 = Bitset()
        bs2 = Bitset()
        bs1.add(1)
        bs2.add(2)
        assert bs1 != bs2

    def test_empty_bitsets_equal(self) -> None:
        """Test empty bitsets are equal."""
        bs1 = Bitset()
        bs2 = Bitset()
        assert bs1 == bs2

    def test_equality_with_different_capacity(self) -> None:
        """Test equality ignores unused capacity."""
        bs1 = Bitset(10)
        bs2 = Bitset(1000)
        bs1.add(5)
        bs2.add(5)
        assert bs1 == bs2


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_index(self) -> None:
        """Test working with bit 0."""
        bs = Bitset()
        assert not bs.contains(0)
        bs.add(0)
        assert bs.contains(0)
        assert bs.popcount() == 1

    def test_large_index(self) -> None:
        """Test working with very large indices."""
        bs = Bitset()
        large_idx = 1_000_000
        bs.add(large_idx)
        assert bs.contains(large_idx)
        assert bs.popcount() == 1

    def test_multiple_large_gaps(self) -> None:
        """Test with bits spread far apart."""
        bs = Bitset()
        indices = [0, 100, 10000, 1_000_000]
        for idx in indices:
            bs.add(idx)
        assert bs.popcount() == len(indices)
        for idx in indices:
            assert idx in bs

    def test_contains_operator(self) -> None:
        """Test 'in' operator for membership."""
        bs = Bitset()
        bs.add(42)
        assert 42 in bs
        assert 43 not in bs

    def test_repr(self) -> None:
        """Test string representation."""
        bs = Bitset()
        bs.add(1)
        bs.add(5)
        repr_str = repr(bs)
        assert "Bitset" in repr_str
        assert "popcount=2" in repr_str
