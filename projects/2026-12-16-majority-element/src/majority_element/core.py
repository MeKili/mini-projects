"""Boyer-Moore majority voting algorithm for finding dominant elements in a sequence."""

from __future__ import annotations

from collections.abc import Sequence


def find_majority_element[T](seq: Sequence[T]) -> T | None:
    """Find the element appearing more than n/2 times, or None if none exists.

    Uses Boyer-Moore majority voting algorithm: O(n) time, O(1) space.
    If no element appears more than half the time, returns None.
    """
    if not seq:
        return None

    candidate: T | None = None
    count = 0

    for item in seq:
        if count == 0:
            candidate = item
            count = 1
        elif item == candidate:
            count += 1
        else:
            count -= 1

    if candidate is None:
        return None

    count = sum(1 for item in seq if item == candidate)
    return candidate if count > len(seq) // 2 else None


def find_majority_elements[T](seq: Sequence[T], threshold: int = 3) -> list[T]:
    """Find all elements appearing more than n/threshold times.

    For threshold=2: majority (>n/2).
    For threshold=3: plurality (>n/3), etc.

    Uses generalized Boyer-Moore algorithm: O(n*threshold) time, O(threshold) space.
    Returns elements in order of first appearance.
    """
    if not seq or threshold < 2:
        return []

    min_count = len(seq) // threshold
    candidates: dict[T, int] = {}

    for item in seq:
        if item in candidates:
            candidates[item] += 1
        elif len(candidates) < threshold - 1:
            candidates[item] = 1
        else:
            for key in list(candidates.keys()):
                candidates[key] -= 1
                if candidates[key] == 0:
                    del candidates[key]

    for key in list(candidates.keys()):
        candidates[key] = sum(1 for item in seq if item == key)
        if candidates[key] <= min_count:
            del candidates[key]

    seen = set()
    result = []
    for item in seq:
        if item in candidates and item not in seen:
            result.append(item)
            seen.add(item)

    return result
