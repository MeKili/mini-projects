"""Tests for Boyer-Moore majority voting algorithm."""

from majority_element.core import find_majority_element, find_majority_elements


class TestFindMajorityElement:
    """Tests for find_majority_element."""

    def test_empty_sequence(self) -> None:
        assert find_majority_element([]) is None

    def test_single_element(self) -> None:
        assert find_majority_element([1]) == 1

    def test_clear_majority(self) -> None:
        assert find_majority_element([1, 1, 1, 2, 2]) == 1

    def test_majority_at_end(self) -> None:
        assert find_majority_element([2, 2, 1, 1, 1]) == 1

    def test_majority_alternating(self) -> None:
        assert find_majority_element([1, 2, 1, 2, 1]) == 1

    def test_no_majority(self) -> None:
        assert find_majority_element([1, 1, 2, 2]) is None

    def test_exactly_half_no_majority(self) -> None:
        assert find_majority_element([1, 1, 2, 2, 3]) is None

    def test_majority_single_in_many(self) -> None:
        assert find_majority_element([5, 5, 5, 5, 1, 2, 3]) == 5

    def test_string_majority(self) -> None:
        assert find_majority_element(["a", "b", "a", "c", "a"]) == "a"

    def test_string_no_majority(self) -> None:
        assert find_majority_element(["a", "b", "c"]) is None

    def test_majority_negative_numbers(self) -> None:
        assert find_majority_element([-1, -1, -1, 1, 2]) == -1

    def test_majority_zero(self) -> None:
        assert find_majority_element([0, 0, 0, 1, 1]) == 0

    def test_all_same(self) -> None:
        assert find_majority_element([7, 7, 7]) == 7

    def test_two_elements_one_majority(self) -> None:
        assert find_majority_element([1, 2]) is None

    def test_majority_of_floats(self) -> None:
        result = find_majority_element([1.5, 1.5, 1.5, 2.5])
        assert result == 1.5

    def test_large_majority(self) -> None:
        seq = [1] * 1000 + [2] * 500
        assert find_majority_element(seq) == 1

    def test_majority_at_boundary(self) -> None:
        seq = [1] * 51 + [2] * 50
        assert find_majority_element(seq) == 1

    def test_no_majority_at_boundary(self) -> None:
        seq = [1] * 50 + [2] * 50
        assert find_majority_element(seq) is None


class TestFindMajorityElements:
    """Tests for find_majority_elements (generalized algorithm)."""

    def test_empty_sequence(self) -> None:
        assert find_majority_elements([]) == []

    def test_threshold_2_majority(self) -> None:
        result = find_majority_elements([1, 1, 1, 2, 2], threshold=2)
        assert result == [1]

    def test_threshold_3_plural(self) -> None:
        result = find_majority_elements([1, 1, 1, 2, 2, 2, 3], threshold=3)
        assert set(result) == {1, 2}

    def test_threshold_3_no_elements(self) -> None:
        result = find_majority_elements([1, 1, 2, 2, 3, 3], threshold=3)
        assert result == []

    def test_threshold_3_single_plural(self) -> None:
        result = find_majority_elements([1, 1, 1, 1, 2, 2, 3], threshold=3)
        assert result == [1]

    def test_threshold_4_quarter(self) -> None:
        seq = [1] * 4 + [2] * 4 + [3] * 4 + [4] * 1
        result = find_majority_elements(seq, threshold=4)
        assert set(result) == {1, 2, 3}

    def test_threshold_4_less_than_quarter(self) -> None:
        seq = [1] * 25 + [2] * 25 + [3] * 25 + [4] * 25
        result = find_majority_elements(seq, threshold=4)
        assert result == []

    def test_threshold_less_than_2(self) -> None:
        assert find_majority_elements([1, 2, 3], threshold=1) == []

    def test_order_preservation(self) -> None:
        seq = [3, 1, 3, 1, 1, 2, 2, 2]
        result = find_majority_elements(seq, threshold=3)
        assert result == [3, 1, 2] or result == [1, 2]

    def test_strings_threshold_3(self) -> None:
        seq = ["a"] * 3 + ["b"] * 3 + ["c"] * 2
        result = find_majority_elements(seq, threshold=3)
        assert set(result) == {"a", "b"}

    def test_all_same_threshold_3(self) -> None:
        result = find_majority_elements([1] * 10, threshold=3)
        assert result == [1]

    def test_all_different_threshold_3(self) -> None:
        seq = [1, 2, 3, 4, 5, 6]
        result = find_majority_elements(seq, threshold=3)
        assert result == []

    def test_large_sequence_threshold_3(self) -> None:
        seq = [1] * 1000 + [2] * 1000 + [3] * 999
        result = find_majority_elements(seq, threshold=3)
        assert set(result) == {1, 2}
