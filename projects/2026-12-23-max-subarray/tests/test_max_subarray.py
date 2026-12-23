"""Comprehensive tests for max_subarray implementations."""

import pytest

from max_subarray import (
    SubarrayResult,
    all_max_subarrays,
    max_subarray,
    max_subarray_with_indices,
)


class TestMaxSubarray:
    """Test max_subarray basic functionality."""

    def test_basic_positive_numbers(self) -> None:
        """Test with all positive numbers."""
        assert max_subarray([1, 2, 3, 4]) == 10

    def test_basic_mixed_numbers(self) -> None:
        """Test with mixed positive and negative numbers."""
        assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6

    def test_all_negative_numbers(self) -> None:
        """Test with all negative numbers returns the least negative."""
        assert max_subarray([-5, -2, -8, -1, -4]) == -1

    def test_single_element(self) -> None:
        """Test with single element."""
        assert max_subarray([42]) == 42
        assert max_subarray([-42]) == -42

    def test_empty_array(self) -> None:
        """Test with empty array."""
        assert max_subarray([]) == 0

    def test_array_with_zeros(self) -> None:
        """Test with zeros."""
        assert max_subarray([0, 0, 0]) == 0
        assert max_subarray([-1, 0, -2]) == 0

    def test_two_elements(self) -> None:
        """Test with two elements."""
        assert max_subarray([5, -3]) == 5
        assert max_subarray([-5, -3]) == -3

    def test_float_numbers(self) -> None:
        """Test with floating point numbers."""
        assert max_subarray([-2.5, 1.5, -3.5, 4.5]) == 4.5
        result = max_subarray([1.1, 2.2, 3.3])
        assert abs(result - 6.6) < 1e-9


class TestMaxSubarrayWithIndices:
    """Test max_subarray_with_indices functionality."""

    def test_basic_with_indices(self) -> None:
        """Test retrieving indices."""
        result = max_subarray_with_indices([1, 2, 3, 4])
        assert result == SubarrayResult(10, 0, 3)

    def test_mixed_with_indices(self) -> None:
        """Test with mixed numbers."""
        result = max_subarray_with_indices([-2, 1, -3, 4, -1, 2, 1, -5, 4])
        assert result.max_sum == 6
        assert result.start == 3
        assert result.end == 6

    def test_single_element_with_indices(self) -> None:
        """Test single element with indices."""
        result = max_subarray_with_indices([42])
        assert result == SubarrayResult(42, 0, 0)

    def test_all_negative_with_indices(self) -> None:
        """Test all negative with indices."""
        result = max_subarray_with_indices([-5, -2, -8, -1, -4])
        assert result.max_sum == -1
        assert result.start == 3
        assert result.end == 3

    def test_empty_array_raises(self) -> None:
        """Test that empty array raises ValueError."""
        with pytest.raises(ValueError, match="Array cannot be empty"):
            max_subarray_with_indices([])

    def test_indices_match_sum(self) -> None:
        """Verify that indices correctly identify the subarray."""
        arr = [5, -10, 8, -2, 3]
        result = max_subarray_with_indices(arr)
        subarray_sum = sum(arr[result.start : result.end + 1])
        assert subarray_sum == result.max_sum

    def test_zero_subarray_with_indices(self) -> None:
        """Test zero sum subarray."""
        result = max_subarray_with_indices([1, -1, 2])
        assert result.max_sum == 2
        # Kadane's algorithm finds the whole array [1, -1, 2] which sums to 2
        assert result.start == 0
        assert result.end == 2


class TestAllMaxSubarrays:
    """Test all_max_subarrays functionality."""

    def test_single_max(self) -> None:
        """Test when there's only one maximum."""
        result = all_max_subarrays([1, 2, 3])
        assert len(result) == 1
        assert result[0].max_sum == 6

    def test_multiple_max_subarrays(self) -> None:
        """Test with multiple subarrays of same max sum."""
        result = all_max_subarrays([2, 2, 2])
        assert len(result) >= 1
        assert all(r.max_sum == 6 for r in result)

    def test_empty_array_all_max(self) -> None:
        """Test empty array."""
        result = all_max_subarrays([])
        assert result == []

    def test_negative_numbers_all_max(self) -> None:
        """Test with all negative numbers."""
        result = all_max_subarrays([-1, -2, -1])
        assert len(result) >= 1
        assert result[0].max_sum == -1

    def test_all_subarrays_sum_verified(self) -> None:
        """Verify that all returned subarrays sum to the max."""
        arr = [1, -1, 2, -2, 3]
        results = all_max_subarrays(arr)
        for r in results:
            subarray_sum = sum(arr[r.start : r.end + 1])
            assert subarray_sum == r.max_sum


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_very_large_numbers(self) -> None:
        """Test with very large numbers."""
        assert max_subarray([10**9, -(10**9) + 1]) == 10**9

    def test_very_small_numbers(self) -> None:
        """Test with very small negative numbers."""
        assert max_subarray([-(10**9), 10**9 - 1]) == 10**9 - 1

    def test_many_elements(self) -> None:
        """Test with many elements."""
        arr = list(range(-500, 500))
        result = max_subarray(arr)
        assert result > 0

    def test_alternating_positive_negative(self) -> None:
        """Test with alternating positive and negative."""
        arr = [5, -4, 5, -4, 5]
        assert max_subarray(arr) == 7

    def test_single_spike(self) -> None:
        """Test single positive spike in negative array."""
        assert max_subarray([-10, -10, 100, -10, -10]) == 100

    def test_subarray_at_start(self) -> None:
        """Test when max subarray is at the start."""
        result = max_subarray_with_indices([10, 5, -20, -10])
        assert result.start == 0

    def test_subarray_at_end(self) -> None:
        """Test when max subarray is at the end."""
        result = max_subarray_with_indices([-20, -10, 10, 5])
        assert result.end == 3

    def test_subarray_in_middle(self) -> None:
        """Test when max subarray is in the middle."""
        result = max_subarray_with_indices([-5, -5, 10, 5, -5, -5])
        assert result.start == 2
        assert result.end == 3
