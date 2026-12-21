"""Tests for merge_sort implementation."""

from merge_sort.core import merge_sort


class TestMergeSort:
    """Test merge sort with various input types and cases."""

    def test_empty_list(self) -> None:
        assert merge_sort([]) == []

    def test_single_element(self) -> None:
        assert merge_sort([42]) == [42]

    def test_two_elements_sorted(self) -> None:
        assert merge_sort([1, 2]) == [1, 2]

    def test_two_elements_unsorted(self) -> None:
        assert merge_sort([2, 1]) == [1, 2]

    def test_already_sorted(self) -> None:
        arr = [1, 2, 3, 4, 5]
        assert merge_sort(arr) == [1, 2, 3, 4, 5]

    def test_reverse_sorted(self) -> None:
        arr = [5, 4, 3, 2, 1]
        assert merge_sort(arr) == [1, 2, 3, 4, 5]

    def test_random_order(self) -> None:
        arr = [3, 1, 4, 1, 5, 9, 2, 6]
        assert merge_sort(arr) == [1, 1, 2, 3, 4, 5, 6, 9]

    def test_duplicates(self) -> None:
        arr = [5, 2, 5, 2, 5]
        assert merge_sort(arr) == [2, 2, 5, 5, 5]

    def test_all_same(self) -> None:
        arr = [7, 7, 7, 7]
        assert merge_sort(arr) == [7, 7, 7, 7]

    def test_strings(self) -> None:
        arr = ["cherry", "apple", "banana"]
        assert merge_sort(arr) == ["apple", "banana", "cherry"]

    def test_floats(self) -> None:
        arr = [3.14, 2.71, 1.41, 0.5]
        assert merge_sort(arr) == [0.5, 1.41, 2.71, 3.14]

    def test_negative_numbers(self) -> None:
        arr = [-3, 1, -5, 0, 2, -1]
        assert merge_sort(arr) == [-5, -3, -1, 0, 1, 2]

    def test_mixed_negative_positive(self) -> None:
        arr = [10, -5, 3, -8, 0, 15]
        assert merge_sort(arr) == [-8, -5, 0, 3, 10, 15]

    def test_original_unchanged(self) -> None:
        arr = [3, 1, 2]
        result = merge_sort(arr)
        assert arr == [3, 1, 2]
        assert result == [1, 2, 3]

    def test_stability_with_tuples(self) -> None:
        arr = [(2, "b"), (1, "a"), (2, "a"), (1, "b")]
        result = merge_sort(arr)
        assert result == [(1, "a"), (1, "b"), (2, "a"), (2, "b")]

    def test_reverse_flag(self) -> None:
        arr = [3, 1, 4, 1, 5]
        assert merge_sort(arr, reverse=True) == [5, 4, 3, 1, 1]

    def test_key_function_strings(self) -> None:
        arr = ["apple", "pie", "zoo", "a"]
        result = merge_sort(arr, key=len)
        assert result == ["a", "pie", "zoo", "apple"]

    def test_key_function_dict_items(self) -> None:
        arr = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]
        result = merge_sort(arr, key=lambda x: x["age"])
        assert result[0]["age"] == 25
        assert result[1]["age"] == 30

    def test_key_function_with_reverse(self) -> None:
        arr = ["a", "apple", "pie", "zoo"]
        result = merge_sort(arr, key=len, reverse=True)
        assert result == ["apple", "pie", "zoo", "a"]

    def test_stability_important(self) -> None:
        arr = [(1, "first"), (2, "x"), (1, "second"), (2, "y")]
        result = merge_sort(arr, key=lambda x: x[0])
        assert result == [(1, "first"), (1, "second"), (2, "x"), (2, "y")]

    def test_large_list(self) -> None:
        arr = list(range(1000, 0, -1))
        result = merge_sort(arr)
        assert result == list(range(1, 1001))

    def test_large_list_duplicates(self) -> None:
        arr = [i % 10 for i in range(100)]
        result = merge_sort(arr)
        expected = sorted([i % 10 for i in range(100)])
        assert result == expected

    def test_bool_values(self) -> None:
        arr = [True, False, True, False, False]
        assert merge_sort(arr) == [False, False, False, True, True]
