"""Merge sort implementation with stable sorting and O(n log n) guaranteed complexity."""

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def merge_sort[T](
    arr: list[T],
    *,
    key: Callable[[T], Any] | None = None,
    reverse: bool = False,
) -> list[T]:
    """Sort a list using merge sort algorithm.

    Guarantees O(n log n) time complexity and stable sorting (equal elements
    preserve their relative order). Uses O(n) additional space for merging.

    Args:
        arr: List to sort (original list is not modified).
        key: Optional function to extract comparison key from each element.
        reverse: If True, sort in descending order.

    Returns:
        Sorted list (new list, original unchanged).
    """
    if len(arr) <= 1:
        return arr[:]

    def get_key(elem: T) -> Any:
        """Get the sort key for an element."""
        return key(elem) if key else elem

    def compare_less(a: T, b: T) -> bool:
        """Return True if a < b (for stable merge, prefer left when equal)."""
        ka = get_key(a)
        kb = get_key(b)
        return ka < kb if not reverse else ka > kb  # type: ignore[no-any-return]

    def merge(left: list[T], right: list[T]) -> list[T]:
        """Merge two sorted lists into one sorted list (stable)."""
        result: list[T] = []
        i = j = 0
        while i < len(left) and j < len(right):
            # Prefer left when equal (for stability)
            if not compare_less(right[j], left[i]):
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        result.extend(left[i:])
        result.extend(right[j:])
        return result

    def sort_impl(lst: list[T]) -> list[T]:
        """Recursive merge sort implementation."""
        if len(lst) <= 1:
            return lst
        mid = len(lst) // 2
        left = sort_impl(lst[:mid])
        right = sort_impl(lst[mid:])
        return merge(left, right)

    return sort_impl(arr)
