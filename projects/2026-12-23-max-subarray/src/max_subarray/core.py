"""Kadane's algorithm for finding the maximum sum contiguous subarray.

Finds the contiguous subarray with the largest sum. Returns the max sum and optionally
the indices (start, end) of the subarray. Handles empty arrays and all-negative sequences.
"""

from typing import NamedTuple


class SubarrayResult(NamedTuple):
    """Result containing max sum and subarray indices."""

    max_sum: int | float
    start: int
    end: int


def max_subarray(arr: list[int | float]) -> int | float:
    """Return the maximum sum of any contiguous subarray.

    Uses Kadane's algorithm with O(n) time and O(1) space complexity.
    Returns 0 for an empty array, and handles all-negative sequences correctly.

    Args:
        arr: List of integers or floats.

    Returns:
        The maximum sum found, or 0 if the array is empty.
    """
    if not arr:
        return 0

    max_current = arr[0]
    max_global = arr[0]

    for num in arr[1:]:
        max_current = max(num, max_current + num)
        max_global = max(max_global, max_current)

    return max_global


def max_subarray_with_indices(
    arr: list[int | float],
) -> SubarrayResult:
    """Return the maximum sum and indices of the subarray containing it.

    Uses Kadane's algorithm variant that tracks start and end indices.
    Time: O(n), Space: O(1).

    Args:
        arr: List of integers or floats.

    Returns:
        SubarrayResult with max_sum and 0-indexed start/end (inclusive).
        For empty array, returns (0, 0, -1).

    Raises:
        ValueError: If array is empty.
    """
    if not arr:
        raise ValueError("Array cannot be empty")

    max_current = arr[0]
    max_global = arr[0]
    start = 0
    end = 0
    temp_start = 0

    for i in range(1, len(arr)):
        if arr[i] > max_current + arr[i]:
            max_current = arr[i]
            temp_start = i
        else:
            max_current = max_current + arr[i]

        if max_current > max_global:
            max_global = max_current
            start = temp_start
            end = i

    return SubarrayResult(max_global, start, end)


def all_max_subarrays(arr: list[int | float]) -> list[SubarrayResult]:
    """Return all maximum sum subarrays of the same maximum value.

    If multiple non-overlapping subarrays share the global maximum sum,
    returns all of them. Time: O(n), Space: O(k) where k is result count.

    Args:
        arr: List of integers or floats.

    Returns:
        List of SubarrayResult objects with the maximum sum value.
        Empty list if array is empty.
    """
    if not arr:
        return []

    max_sum = max_subarray(arr)
    results = []
    current_sum: int | float = 0
    start = 0

    for i in range(len(arr)):
        current_sum = current_sum + arr[i]

        if current_sum == max_sum:
            results.append(SubarrayResult(max_sum, start, i))
            current_sum = 0
            start = i + 1
        elif current_sum > max_sum:
            current_sum = arr[i]
            start = i

    return results
