"""Tests for interval merging algorithms."""

from merge_intervals.core import insert_interval, merge, merge_with_gaps


class TestMerge:
    """Tests for the basic merge() function."""

    def test_empty_list(self) -> None:
        assert merge([]) == []

    def test_single_interval(self) -> None:
        assert merge([(1, 3)]) == [(1, 3)]

    def test_no_overlap(self) -> None:
        result = merge([(1, 2), (3, 4)])
        assert result == [(1, 2), (3, 4)]

    def test_complete_overlap(self) -> None:
        result = merge([(1, 5), (2, 3)])
        assert result == [(1, 5)]

    def test_partial_overlap(self) -> None:
        result = merge([(1, 3), (2, 5)])
        assert result == [(1, 5)]

    def test_touching_intervals(self) -> None:
        # [1, 2] and [2, 3] should merge (share endpoint 2)
        result = merge([(1, 2), (2, 3)])
        assert result == [(1, 3)]

    def test_touching_intervals_reverse_order(self) -> None:
        result = merge([(2, 3), (1, 2)])
        assert result == [(1, 3)]

    def test_multiple_overlaps(self) -> None:
        result = merge([(1, 2), (2, 3), (3, 4)])
        assert result == [(1, 4)]

    def test_unsorted_input(self) -> None:
        result = merge([(2, 3), (1, 2), (4, 5)])
        assert result == [(1, 3), (4, 5)]

    def test_nested_intervals(self) -> None:
        result = merge([(1, 10), (2, 3), (4, 5), (6, 7)])
        assert result == [(1, 10)]

    def test_multiple_groups(self) -> None:
        result = merge([(1, 2), (3, 4), (5, 6), (1.5, 3.5)])
        assert result == [(1, 4), (5, 6)]

    def test_duplicates(self) -> None:
        result = merge([(1, 3), (1, 3), (1, 3)])
        assert result == [(1, 3)]

    def test_zero_width_intervals(self) -> None:
        result = merge([(1, 1), (1, 1), (2, 2)])
        assert result == [(1, 1), (2, 2)]

    def test_negative_coordinates(self) -> None:
        result = merge([(-5, -2), (-3, 0), (1, 2)])
        assert result == [(-5, 0), (1, 2)]

    def test_large_gaps(self) -> None:
        result = merge([(1, 2), (100, 200), (1000, 1100)])
        assert result == [(1, 2), (100, 200), (1000, 1100)]

    def test_adjacent_non_overlapping(self) -> None:
        # [1, 2] and [3, 4] don't touch - no merge
        result = merge([(1, 2), (3, 4)])
        assert result == [(1, 2), (3, 4)]


class TestMergeWithGaps:
    """Tests for merge_with_gaps() with configurable gap threshold."""

    def test_empty_list(self) -> None:
        assert merge_with_gaps([]) == []

    def test_no_gap_threshold(self) -> None:
        # Default gap_threshold=0 behaves like merge()
        result = merge_with_gaps([(1, 2), (3, 4)])
        assert result == [(1, 2), (3, 4)]

    def test_gap_threshold_1(self) -> None:
        # Gap of 1 means [1, 2] and [3, 4] should merge (gap=1)
        result = merge_with_gaps([(1, 2), (3, 4)], gap_threshold=1)
        assert result == [(1, 4)]

    def test_gap_threshold_allows_touching(self) -> None:
        # [1, 3] and [4, 6] have gap=1, should merge with gap_threshold=1
        result = merge_with_gaps([(1, 3), (4, 6)], gap_threshold=1)
        assert result == [(1, 6)]

    def test_gap_threshold_rejects_large_gap(self) -> None:
        # Gap of 2 is too large for gap_threshold=1
        result = merge_with_gaps([(1, 2), (4, 5)], gap_threshold=1)
        assert result == [(1, 2), (4, 5)]

    def test_gap_threshold_multiple_intervals(self) -> None:
        result = merge_with_gaps([(1, 2), (3, 4), (5, 6), (7, 8)], gap_threshold=1)
        assert result == [(1, 8)]

    def test_gap_threshold_large_value(self) -> None:
        # Gap of 98 (100 - 2) exceeds threshold of 50, no merge
        result = merge_with_gaps([(1, 2), (100, 200)], gap_threshold=50)
        assert result == [(1, 2), (100, 200)]

    def test_gap_threshold_negative_numbers(self) -> None:
        # Gap of 3 (0 - (-3)) exceeds threshold of 2, no merge
        result = merge_with_gaps([(-5, -3), (0, 2)], gap_threshold=2)
        assert result == [(-5, -3), (0, 2)]


class TestInsertInterval:
    """Tests for inserting an interval into a sorted non-overlapping list."""

    def test_empty_list(self) -> None:
        result = insert_interval([], (1, 3))
        assert result == [(1, 3)]

    def test_insert_no_overlap(self) -> None:
        result = insert_interval([(1, 2), (3, 4)], (5, 6))
        assert result == [(1, 2), (3, 4), (5, 6)]

    def test_insert_at_start(self) -> None:
        result = insert_interval([(3, 4), (5, 6)], (1, 2))
        assert result == [(1, 2), (3, 4), (5, 6)]

    def test_insert_overlaps_first(self) -> None:
        result = insert_interval([(3, 4), (5, 6)], (2, 3.5))
        assert result == [(2, 4), (5, 6)]

    def test_insert_overlaps_multiple(self) -> None:
        result = insert_interval([(1, 2), (3, 4), (5, 6)], (1.5, 5.5))
        assert result == [(1, 6)]

    def test_insert_contained(self) -> None:
        result = insert_interval([(1, 10)], (3, 5))
        assert result == [(1, 10)]

    def test_insert_contains_all(self) -> None:
        result = insert_interval([(1, 2), (3, 4), (5, 6)], (0, 10))
        assert result == [(0, 10)]

    def test_insert_touching_intervals(self) -> None:
        result = insert_interval([(1, 3), (5, 6)], (3, 5))
        assert result == [(1, 6)]

    def test_insert_in_middle(self) -> None:
        result = insert_interval([(1, 2), (5, 6)], (3, 4))
        assert result == [(1, 2), (3, 4), (5, 6)]

    def test_insert_negative_coordinates(self) -> None:
        result = insert_interval([(-5, -3), (0, 2)], (-4, 1))
        assert result == [(-5, 2)]

    def test_insert_duplicate_interval(self) -> None:
        result = insert_interval([(1, 3), (5, 6)], (1, 3))
        assert result == [(1, 3), (5, 6)]

    def test_insert_zero_width(self) -> None:
        result = insert_interval([(1, 2), (3, 4)], (2, 2))
        assert result == [(1, 2), (3, 4)]


class TestEdgeCases:
    """Edge cases and special scenarios."""

    def test_very_large_numbers(self) -> None:
        result = merge([(1_000_000, 2_000_000), (1_500_000, 3_000_000)])
        assert result == [(1_000_000, 3_000_000)]

    def test_many_small_intervals(self) -> None:
        intervals = [(i, i + 1) for i in range(100)]
        result = merge(intervals)
        assert result == [(0, 100)]

    def test_all_identical(self) -> None:
        result = merge([(5, 10), (5, 10), (5, 10)])
        assert result == [(5, 10)]

    def test_reverse_sorted_input(self) -> None:
        result = merge([(10, 15), (5, 10), (1, 5)])
        assert result == [(1, 15)]

    def test_single_point_intervals(self) -> None:
        result = merge([(1, 1), (2, 2), (3, 3)])
        assert result == [(1, 1), (2, 2), (3, 3)]

    def test_overlapping_at_boundary(self) -> None:
        # Test intervals that share exactly one endpoint
        result = merge([(0, 5), (5, 10)])
        assert result == [(0, 10)]
