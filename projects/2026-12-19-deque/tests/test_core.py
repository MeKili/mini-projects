"""Tests for double-ended queue operations."""

import pytest

from deque.core import Deque


def test_push_left_and_pop_left() -> None:
    d = Deque()
    d.push_left(1)
    d.push_left(2)
    assert d.pop_left() == 2
    assert d.pop_left() == 1


def test_push_right_and_pop_right() -> None:
    d = Deque()
    d.push_right(1)
    d.push_right(2)
    assert d.pop_right() == 2
    assert d.pop_right() == 1


def test_push_left_pop_right() -> None:
    d = Deque()
    d.push_left(1)
    d.push_left(2)
    d.push_left(3)
    assert d.pop_right() == 1
    assert d.pop_right() == 2
    assert d.pop_right() == 3


def test_push_right_pop_left() -> None:
    d = Deque()
    d.push_right(1)
    d.push_right(2)
    d.push_right(3)
    assert d.pop_left() == 1
    assert d.pop_left() == 2
    assert d.pop_left() == 3


def test_mixed_push_operations() -> None:
    d = Deque()
    d.push_left(2)
    d.push_right(3)
    d.push_left(1)
    d.push_right(4)
    assert [d.pop_left() for _ in range(4)] == [1, 2, 3, 4]


def test_peek_left() -> None:
    d = Deque()
    d.push_left(1)
    d.push_left(2)
    assert d.peek_left() == 2
    assert d.peek_left() == 2
    assert len(d) == 2


def test_peek_right() -> None:
    d = Deque()
    d.push_right(1)
    d.push_right(2)
    assert d.peek_right() == 2
    assert d.peek_right() == 2
    assert len(d) == 2


def test_pop_left_empty() -> None:
    d = Deque()
    with pytest.raises(IndexError, match="pop from empty deque"):
        d.pop_left()


def test_pop_right_empty() -> None:
    d = Deque()
    with pytest.raises(IndexError, match="pop from empty deque"):
        d.pop_right()


def test_peek_left_empty() -> None:
    d = Deque()
    with pytest.raises(IndexError, match="peek from empty deque"):
        d.peek_left()


def test_peek_right_empty() -> None:
    d = Deque()
    with pytest.raises(IndexError, match="peek from empty deque"):
        d.peek_right()


def test_len() -> None:
    d = Deque()
    assert len(d) == 0
    d.push_left(1)
    assert len(d) == 1
    d.push_right(2)
    assert len(d) == 2
    d.pop_left()
    assert len(d) == 1
    d.pop_right()
    assert len(d) == 0


def test_bool() -> None:
    d = Deque()
    assert not d
    d.push_left(1)
    assert d
    d.pop_left()
    assert not d


def test_clear() -> None:
    d = Deque()
    d.push_left(1)
    d.push_right(2)
    d.push_left(3)
    assert len(d) == 3
    d.clear()
    assert len(d) == 0
    assert not d


def test_iteration_left_to_right() -> None:
    d = Deque()
    d.push_right(1)
    d.push_right(2)
    d.push_right(3)
    assert list(d) == [1, 2, 3]


def test_iteration_after_mixed_ops() -> None:
    d = Deque()
    d.push_left(2)
    d.push_right(3)
    d.push_left(1)
    d.push_right(4)
    assert list(d) == [1, 2, 3, 4]


def test_single_element() -> None:
    d = Deque()
    d.push_left(42)
    assert d.peek_left() == 42
    assert d.peek_right() == 42
    assert d.pop_left() == 42
    assert len(d) == 0


def test_string_values() -> None:
    d = Deque()
    d.push_left("world")
    d.push_left("hello")
    assert d.pop_left() == "hello"
    assert d.pop_right() == "world"
