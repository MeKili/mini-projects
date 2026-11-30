"""Sliding window maximum using deque with O(n) time complexity.

Efficiently find the maximum value in every k-sized window of an array using a
monotonic deque. Useful for time-series analysis, streaming data, and competitive
programming.
"""

from collections import deque
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def sliding_window_max(arr: Sequence[int], k: int) -> list[int]:
    """Find maximum in each sliding window of size k.

    Uses a deque to maintain indices of decreasing values, achieving O(n) time.

    Args:
        arr: Input array of integers.
        k: Window size (must be positive and <= len(arr)).

    Returns:
        List of maximums, one per window position.

    Raises:
        ValueError: If k <= 0 or k > len(arr).
    """
    if k <= 0 or k > len(arr):
        raise ValueError(f"Window size k={k} invalid for array length {len(arr)}")

    result: list[int] = []
    dq: deque[int] = deque()

    for i, val in enumerate(arr):
        # Remove indices outside current window from front
        while dq and dq[0] < i - k + 1:
            dq.popleft()

        # Remove smaller elements from back (maintain decreasing order)
        while dq and arr[dq[-1]] <= val:
            dq.pop()

        dq.append(i)

        # First max appears when window is full
        if i >= k - 1:
            result.append(arr[dq[0]])

    return result
