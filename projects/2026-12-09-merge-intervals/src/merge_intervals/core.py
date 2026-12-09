"""Core interval merging algorithms.

Provides efficient merging of overlapping intervals using sorting and linear sweep.
Two intervals [a, b] and [c, d] are considered overlapping if they share any point,
including endpoints. For example, [1, 2] and [2, 3] overlap and merge to [1, 3].
"""


def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping intervals using sorting and linear sweep.

    Given a list of intervals [start, end], returns a new list with overlapping
    intervals merged together. Intervals are sorted by start position, then merged
    by extending the end of the current interval if the next interval overlaps.

    Time: O(n log n) for sorting
    Space: O(n) for the output

    Args:
        intervals: List of (start, end) tuples where start <= end

    Returns:
        Sorted list of non-overlapping merged intervals
    """
    if not intervals:
        return []

    sorted_intervals = sorted(intervals)
    merged: list[tuple[int, int]] = [sorted_intervals[0]]

    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        # Overlapping if start <= last_end (including touching intervals)
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


def merge_with_gaps(
    intervals: list[tuple[int, int]], gap_threshold: int = 0
) -> list[tuple[int, int]]:
    """Merge overlapping intervals with optional gap threshold.

    Similar to merge(), but allows specifying a gap threshold. Intervals within
    gap_threshold distance are merged even if they don't touch. For example,
    with gap_threshold=1, [1, 3] and [4, 6] merge to [1, 6] (gap of 1).

    Time: O(n log n) for sorting
    Space: O(n) for the output

    Args:
        intervals: List of (start, end) tuples where start <= end
        gap_threshold: Maximum gap allowed between intervals before merging

    Returns:
        Sorted list of merged intervals
    """
    if not intervals:
        return []

    sorted_intervals = sorted(intervals)
    merged: list[tuple[int, int]] = [sorted_intervals[0]]

    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        # Merge if gap between intervals is <= gap_threshold
        if start <= last_end + gap_threshold:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


def insert_interval(
    intervals: list[tuple[int, int]], new_interval: tuple[int, int]
) -> list[tuple[int, int]]:
    """Insert a new interval into a sorted list of non-overlapping intervals.

    More efficient than appending and re-merging when dealing with pre-sorted
    non-overlapping intervals. Only processes affected intervals instead of
    sorting the entire list.

    Time: O(n) linear scan
    Space: O(n) for the output

    Args:
        intervals: Pre-sorted list of non-overlapping intervals
        new_interval: (start, end) to insert

    Returns:
        Updated sorted list with the new interval merged
    """
    result: list[tuple[int, int]] = []
    new_start, new_end = new_interval
    i = 0

    # Add all intervals that end before new_interval starts
    while i < len(intervals) and intervals[i][1] < new_start:
        result.append(intervals[i])
        i += 1

    # Merge overlapping intervals with new_interval
    while i < len(intervals) and intervals[i][0] <= new_end:
        new_start = min(new_start, intervals[i][0])
        new_end = max(new_end, intervals[i][1])
        i += 1

    result.append((new_start, new_end))

    # Add remaining intervals
    while i < len(intervals):
        result.append(intervals[i])
        i += 1

    return result
