"""Tests for heap sort algorithm."""

import random

from heap_sort import heapsort


class TestHeapSortBasics:
    """Test basic heap sort functionality."""

    def test_empty_list(self) -> None:
        """Test sorting an empty list."""
        assert heapsort([]) == []

    def test_single_element(self) -> None:
        """Test sorting a single element."""
        assert heapsort([42]) == [42]

    def test_two_elements(self) -> None:
        """Test sorting two elements."""
        assert heapsort([2, 1]) == [1, 2]
        assert heapsort([1, 2]) == [1, 2]

    def test_already_sorted(self) -> None:
        """Test sorting an already sorted list."""
        arr = [1, 2, 3, 4, 5]
        assert heapsort(arr) == [1, 2, 3, 4, 5]

    def test_reverse_sorted(self) -> None:
        """Test sorting a reverse sorted list."""
        arr = [5, 4, 3, 2, 1]
        assert heapsort(arr) == [1, 2, 3, 4, 5]

    def test_basic_unsorted(self) -> None:
        """Test sorting an unsorted list."""
        arr = [3, 1, 4, 1, 5, 9, 2, 6]
        assert heapsort(arr) == [1, 1, 2, 3, 4, 5, 6, 9]

    def test_does_not_modify_input(self) -> None:
        """Test that heapsort does not modify the input list."""
        original = [3, 1, 4, 1, 5]
        arr = original[:]
        result = heapsort(arr)
        assert arr == original
        assert result == [1, 1, 3, 4, 5]


class TestHeapSortDuplicates:
    """Test heap sort with duplicate elements."""

    def test_all_duplicates(self) -> None:
        """Test sorting when all elements are identical."""
        assert heapsort([5, 5, 5, 5]) == [5, 5, 5, 5]

    def test_many_duplicates(self) -> None:
        """Test sorting with many duplicate values."""
        arr = [3, 1, 2, 1, 3, 2, 1, 3]
        assert heapsort(arr) == [1, 1, 1, 2, 2, 3, 3, 3]

    def test_mostly_duplicates(self) -> None:
        """Test sorting when most elements are duplicates."""
        arr = [5, 5, 5, 1, 5, 5]
        assert heapsort(arr) == [1, 5, 5, 5, 5, 5]


class TestHeapSortTypes:
    """Test heap sort with different data types."""

    def test_integers(self) -> None:
        """Test sorting integers."""
        arr = [9, 3, 7, 1, 4, 6, 2, 8, 5]
        assert heapsort(arr) == sorted(arr)

    def test_floats(self) -> None:
        """Test sorting floats."""
        arr = [3.14, 2.71, 1.41, 1.73]
        expected = sorted(arr)
        result = heapsort(arr)
        assert len(result) == len(expected)
        for r, e in zip(result, expected, strict=False):
            assert abs(r - e) < 1e-9

    def test_strings(self) -> None:
        """Test sorting strings."""
        arr = ["dog", "apple", "cat", "banana", "elephant"]
        assert heapsort(arr) == sorted(arr)

    def test_tuples(self) -> None:
        """Test sorting tuples."""
        arr = [(2, "b"), (1, "a"), (3, "c")]
        assert heapsort(arr) == sorted(arr)

    def test_mixed_int_float(self) -> None:
        """Test sorting mixed int and float."""
        arr = [5, 2.5, 10, 1.5, 3]
        result = heapsort(arr)
        expected = sorted(arr)
        assert result == expected


class TestHeapSortNegatives:
    """Test heap sort with negative numbers."""

    def test_all_negative(self) -> None:
        """Test sorting all negative numbers."""
        arr = [-5, -1, -10, -3]
        assert heapsort(arr) == sorted(arr)

    def test_mixed_positive_negative(self) -> None:
        """Test sorting mixed positive and negative."""
        arr = [5, -3, 0, -10, 8, -1, 10]
        assert heapsort(arr) == sorted(arr)

    def test_with_zero(self) -> None:
        """Test sorting with zero."""
        arr = [5, 0, -3, 0, 2]
        assert heapsort(arr) == sorted(arr)


class TestHeapSortSize:
    """Test heap sort with various input sizes."""

    def test_small_list(self) -> None:
        """Test sorting a small list."""
        arr = list(range(10, 0, -1))
        assert heapsort(arr) == list(range(1, 11))

    def test_medium_list(self) -> None:
        """Test sorting a medium-sized list."""
        arr = list(range(100, 0, -1))
        assert heapsort(arr) == list(range(1, 101))

    def test_large_list(self) -> None:
        """Test sorting a large list."""
        arr = list(range(1000, 0, -1))
        assert heapsort(arr) == list(range(1, 1001))

    def test_random_small(self) -> None:
        """Test sorting randomly generated small list."""
        random.seed(42)
        arr = [random.randint(1, 100) for _ in range(50)]
        assert heapsort(arr) == sorted(arr)

    def test_random_medium(self) -> None:
        """Test sorting randomly generated medium list."""
        random.seed(42)
        arr = [random.randint(1, 10000) for _ in range(500)]
        assert heapsort(arr) == sorted(arr)

    def test_random_large(self) -> None:
        """Test sorting randomly generated large list."""
        random.seed(42)
        arr = [random.randint(1, 100000) for _ in range(5000)]
        assert heapsort(arr) == sorted(arr)


class TestHeapSortStability:
    """Test heap sort stability properties."""

    def test_stability_with_tuples(self) -> None:
        """Test that equal elements maintain relative order (stable sort)."""
        arr = [(1, "a"), (1, "b"), (1, "c")]
        result = heapsort(arr)
        assert len(result) == 3
        assert result[0][0] == result[1][0] == result[2][0] == 1

    def test_multiple_equal_elements(self) -> None:
        """Test sorting with multiple groups of equal elements."""
        arr = [3, 1, 3, 1, 2, 1, 2, 3]
        result = heapsort(arr)
        assert result == [1, 1, 1, 2, 2, 3, 3, 3]


class TestHeapSortEdgeCases:
    """Test edge cases."""

    def test_very_large_values(self) -> None:
        """Test sorting very large numbers."""
        arr = [10**15, 10**14, 10**16, 10**13]
        assert heapsort(arr) == sorted(arr)

    def test_very_small_values(self) -> None:
        """Test sorting very small decimal numbers."""
        arr = [1e-10, 1e-15, 1e-5, 1e-20]
        result = heapsort(arr)
        expected = sorted(arr)
        assert len(result) == len(expected)
        for r, e in zip(result, expected, strict=False):
            assert abs(r - e) < 1e-25

    def test_unicode_strings(self) -> None:
        """Test sorting unicode strings."""
        arr = ["zebra", "apple", "α", "ω", "beta"]
        result = heapsort(arr)
        assert result == sorted(arr)
