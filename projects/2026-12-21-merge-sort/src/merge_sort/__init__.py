"""merge-sort — a stable divide-and-conquer sorting algorithm.

Merge sort guarantees O(n log n) time complexity and is stable (preserves
the relative order of equal elements). Uses O(n) extra space for merging.
"""

from merge_sort.core import merge_sort

__all__ = ["merge_sort"]
__version__ = "0.1.0"
