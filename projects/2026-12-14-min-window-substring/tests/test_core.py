"""Tests for minimum window substring finder."""


from min_window_substring import find_min_window


class TestFindMinWindow:
    """Test cases for find_min_window function."""

    def test_basic_example(self) -> None:
        """Test basic example with common characters."""
        assert find_min_window("ADOBECODEBANC", "ABC") == "BANC"

    def test_single_char_pattern(self) -> None:
        """Test with single character pattern."""
        assert find_min_window("hello", "l") == "l"

    def test_exact_match(self) -> None:
        """Test when pattern exactly matches."""
        assert find_min_window("abc", "abc") == "abc"

    def test_no_match(self) -> None:
        """Test when no valid window exists."""
        assert find_min_window("abcde", "xyz") == ""

    def test_empty_string(self) -> None:
        """Test with empty string."""
        assert find_min_window("", "a") == ""

    def test_empty_pattern(self) -> None:
        """Test with empty pattern."""
        assert find_min_window("hello", "") == ""

    def test_both_empty(self) -> None:
        """Test with both strings empty."""
        assert find_min_window("", "") == ""

    def test_duplicate_chars_in_pattern(self) -> None:
        """Test when pattern has duplicate characters."""
        assert find_min_window("ADOBECODEBANC", "AAB") == "ADOBECODEBA"

    def test_longer_string_than_pattern(self) -> None:
        """Test with much longer string."""
        assert find_min_window("bbaa", "ab") == "ba"

    def test_leftmost_window_on_tie(self) -> None:
        """Test that leftmost window is returned on length tie."""
        result = find_min_window("abcdefghijklmnop", "bdf")
        assert result == "bcdef"

    def test_all_same_chars(self) -> None:
        """Test when string contains all same characters."""
        result = find_min_window("aaaa", "a")
        assert result == "a"

    def test_pattern_longer_than_string(self) -> None:
        """Test when pattern is longer than string."""
        assert find_min_window("ab", "abcd") == ""

    def test_case_sensitive(self) -> None:
        """Test that matching is case sensitive."""
        assert find_min_window("ADOBECODEBANC", "abc") == ""

    def test_multiple_valid_windows(self) -> None:
        """Test with multiple valid windows of different sizes."""
        result = find_min_window("aab", "b")
        assert result == "b"

    def test_window_with_extra_chars(self) -> None:
        """Test window containing extra characters not in pattern."""
        result = find_min_window("axbycz", "abc")
        assert result == "axbyc"

    def test_repeated_chars_in_string(self) -> None:
        """Test with repeated characters in source string."""
        result = find_min_window("aabbcc", "abc")
        assert result == "abbc"

    def test_pattern_at_end(self) -> None:
        """Test when minimum window is at the end."""
        result = find_min_window("zyxwvutsrqpabcd", "abc")
        assert result == "abc"

    def test_pattern_at_start(self) -> None:
        """Test when minimum window is at the start."""
        result = find_min_window("abcdefghijklmnop", "abc")
        assert result == "abc"

    def test_overlapping_patterns(self) -> None:
        """Test with overlapping character sets."""
        result = find_min_window("aaab", "ab")
        assert result == "ab"

    def test_single_char_string_match(self) -> None:
        """Test single character string matching pattern."""
        result = find_min_window("a", "a")
        assert result == "a"

    def test_single_char_string_no_match(self) -> None:
        """Test single character string not matching pattern."""
        result = find_min_window("a", "b")
        assert result == ""

    def test_complex_window(self) -> None:
        """Test complex window with many characters."""
        result = find_min_window("montypython", "typo")
        assert result == "ontyp"

    def test_requires_full_pattern_coverage(self) -> None:
        """Test that all pattern chars must be in window."""
        result = find_min_window("abc", "abcd")
        assert result == ""
