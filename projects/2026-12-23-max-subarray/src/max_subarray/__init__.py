"""max-subarray — Kadane's algorithm for maximum sum contiguous subarray.

Finds the contiguous subarray with the largest sum. Pure Python, no dependencies.
"""

from max_subarray.core import (
    SubarrayResult,
    all_max_subarrays,
    max_subarray,
    max_subarray_with_indices,
)

__all__ = [
    "SubarrayResult",
    "max_subarray",
    "max_subarray_with_indices",
    "all_max_subarrays",
]
__version__ = "0.1.0"
