"""Tests for sliding window maximum algorithm."""

import pytest

from sliding_window_max import sliding_window_max


def test_basic_window():
    """Test basic sliding window case."""
    arr = [1, 3, 1, 2, 0, 5]
    assert sliding_window_max(arr, 3) == [3, 3, 2, 5]


def test_window_size_one():
    """Test window size of 1 (all elements returned)."""
    arr = [5, 2, 8, 1, 9]
    assert sliding_window_max(arr, 1) == [5, 2, 8, 1, 9]


def test_window_size_full_array():
    """Test window size equal to array length."""
    arr = [3, 1, 4, 1, 5, 9]
    assert sliding_window_max(arr, 6) == [9]


def test_decreasing_array():
    """Test array in decreasing order."""
    arr = [5, 4, 3, 2, 1]
    assert sliding_window_max(arr, 2) == [5, 4, 3, 2]


def test_increasing_array():
    """Test array in increasing order."""
    arr = [1, 2, 3, 4, 5]
    assert sliding_window_max(arr, 2) == [2, 3, 4, 5]


def test_all_same_elements():
    """Test array with all identical elements."""
    arr = [7, 7, 7, 7]
    assert sliding_window_max(arr, 2) == [7, 7, 7]


def test_negative_numbers():
    """Test array with negative numbers."""
    arr = [-5, -2, -8, -1, -3]
    assert sliding_window_max(arr, 2) == [-2, -2, -1, -1]


def test_mixed_positive_negative():
    """Test array with mixed positive and negative."""
    arr = [5, -3, 8, -1, 2]
    assert sliding_window_max(arr, 2) == [5, 8, 8, 2]


def test_duplicates_in_window():
    """Test window with duplicate maximum values."""
    arr = [3, 3, 1, 3, 3]
    assert sliding_window_max(arr, 2) == [3, 3, 3, 3]


def test_large_window():
    """Test with larger window in longer array."""
    arr = list(range(10, 0, -1))  # [10, 9, 8, ..., 1]
    assert sliding_window_max(arr, 4) == [10, 9, 8, 7, 6, 5, 4]


def test_spike_pattern():
    """Test with spike pattern."""
    arr = [1, 100, 1, 1, 100, 1]
    assert sliding_window_max(arr, 3) == [100, 100, 100, 100]


def test_error_window_too_large():
    """Test error when window larger than array."""
    arr = [1, 2, 3]
    with pytest.raises(ValueError, match="invalid"):
        sliding_window_max(arr, 4)


def test_error_zero_window():
    """Test error with zero window size."""
    arr = [1, 2, 3]
    with pytest.raises(ValueError, match="invalid"):
        sliding_window_max(arr, 0)


def test_error_negative_window():
    """Test error with negative window size."""
    arr = [1, 2, 3]
    with pytest.raises(ValueError, match="invalid"):
        sliding_window_max(arr, -1)


def test_single_element():
    """Test array with single element."""
    arr = [42]
    assert sliding_window_max(arr, 1) == [42]


def test_two_elements():
    """Test array with two elements."""
    arr = [3, 7]
    assert sliding_window_max(arr, 2) == [7]


def test_extreme_values():
    """Test with large integer values."""
    arr = [1000000, 999999, 1000001, 999998]
    assert sliding_window_max(arr, 2) == [1000000, 1000001, 1000001]
