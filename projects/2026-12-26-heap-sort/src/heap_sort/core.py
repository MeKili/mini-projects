"""Heap sort implementation with O(n log n) time complexity."""

from __future__ import annotations


def heapsort[T](arr: list[T]) -> list[T]:
    """Sort a list using heap sort algorithm.

    Heap sort builds a max-heap from the input array, then repeatedly extracts
    the maximum element and places it at the end of the array. This results in
    a sorted array with guaranteed O(n log n) time complexity and O(1) extra
    space (in-place sorting).

    Args:
        arr: List of comparable elements to sort.

    Returns:
        A new sorted list in ascending order.
    """
    if len(arr) <= 1:
        return arr[:]

    result = arr[:]
    n = len(result)

    _heapify(result, n)
    for i in range(n - 1, 0, -1):
        result[0], result[i] = result[i], result[0]
        _sift_down(result, 0, i)

    return result


def _heapify[T](arr: list[T], n: int) -> None:
    """Build a max-heap from the array in-place.

    Starting from the last non-leaf node and working backwards, ensures
    each subtree satisfies the max-heap property.
    """
    for i in range(n // 2 - 1, -1, -1):
        _sift_down(arr, i, n)


def _sift_down[T](arr: list[T], idx: int, heap_size: int) -> None:
    """Move element at idx down the max-heap until heap property is satisfied.

    Compares with both children and swaps with the larger child if needed,
    then recursively continues until the heap property is satisfied.
    """
    while True:
        largest = idx
        left_idx = 2 * idx + 1
        right_idx = 2 * idx + 2

        if (
            left_idx < heap_size and arr[left_idx] > arr[largest]  # type: ignore[operator]
        ):
            largest = left_idx
        if (
            right_idx < heap_size and arr[right_idx] > arr[largest]  # type: ignore[operator]
        ):
            largest = right_idx

        if largest != idx:
            arr[idx], arr[largest] = arr[largest], arr[idx]
            idx = largest
        else:
            break
