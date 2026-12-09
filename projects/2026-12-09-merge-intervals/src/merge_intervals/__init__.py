"""merge-intervals — merge overlapping intervals efficiently.

Provides utilities for merging overlapping intervals, inserting intervals into
sorted lists, and handling variable gap thresholds. Useful for scheduling,
resource allocation, and data deduplication problems.
"""

from merge_intervals.core import insert_interval, merge, merge_with_gaps

__all__ = ["merge", "merge_with_gaps", "insert_interval"]
__version__ = "0.1.0"
