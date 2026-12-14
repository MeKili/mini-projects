"""Sliding window algorithm to find minimum window substring."""

from __future__ import annotations

from collections import Counter


def find_min_window(s: str, t: str) -> str:
    """Return the minimum window substring of s that contains all characters in t.

    If no such window exists, return an empty string. When multiple windows of the
    same minimum length exist, return the leftmost one.
    """
    if not s or not t:
        return ""

    t_count = Counter(t)
    window_count: dict[str, int] = {}
    have = 0
    need = len(t_count)
    left = 0
    result = ""
    result_len = float("inf")

    for right in range(len(s)):
        char = s[right]
        window_count[char] = window_count.get(char, 0) + 1

        if char in t_count and window_count[char] == t_count[char]:
            have += 1

        while have == need:
            if right - left + 1 < result_len:
                result_len = right - left + 1
                result = s[left : right + 1]

            left_char = s[left]
            window_count[left_char] -= 1
            if left_char in t_count and window_count[left_char] < t_count[left_char]:
                have -= 1

            left += 1

    return result
