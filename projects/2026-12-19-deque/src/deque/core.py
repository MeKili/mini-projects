"""Double-ended queue (deque) with O(1) operations on both ends."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


class _Node:
    """Internal node for the doubly-linked list."""

    __slots__ = ("value", "prev", "next")

    def __init__(self, value: Any) -> None:
        self.value = value
        self.prev: _Node | None = None
        self.next: _Node | None = None


class Deque:
    """Double-ended queue using a doubly-linked list.

    Provides O(1) push, pop, and peek on both left and right ends.
    """

    def __init__(self) -> None:
        """Initialize an empty deque."""
        self._left: _Node | None = None
        self._right: _Node | None = None
        self._len = 0

    def __len__(self) -> int:
        """Return the number of elements in the deque."""
        return self._len

    def __bool__(self) -> bool:
        """Return True if the deque is not empty."""
        return self._len > 0

    def push_left(self, value: Any) -> None:
        """Add an element to the left end."""
        node = _Node(value)
        if self._left is None:
            self._left = self._right = node
        else:
            node.next = self._left
            self._left.prev = node
            self._left = node
        self._len += 1

    def push_right(self, value: Any) -> None:
        """Add an element to the right end."""
        node = _Node(value)
        if self._right is None:
            self._left = self._right = node
        else:
            node.prev = self._right
            self._right.next = node
            self._right = node
        self._len += 1

    def pop_left(self) -> Any:
        """Remove and return the leftmost element."""
        if self._left is None:
            raise IndexError("pop from empty deque")
        value = self._left.value
        self._left = self._left.next
        if self._left is None:
            self._right = None
        else:
            self._left.prev = None
        self._len -= 1
        return value

    def pop_right(self) -> Any:
        """Remove and return the rightmost element."""
        if self._right is None:
            raise IndexError("pop from empty deque")
        value = self._right.value
        self._right = self._right.prev
        if self._right is None:
            self._left = None
        else:
            self._right.next = None
        self._len -= 1
        return value

    def peek_left(self) -> Any:
        """Return the leftmost element without removing it."""
        if self._left is None:
            raise IndexError("peek from empty deque")
        return self._left.value

    def peek_right(self) -> Any:
        """Return the rightmost element without removing it."""
        if self._right is None:
            raise IndexError("peek from empty deque")
        return self._right.value

    def clear(self) -> None:
        """Remove all elements from the deque."""
        self._left = self._right = None
        self._len = 0

    def __iter__(self) -> Iterator[Any]:
        """Iterate over elements from left to right."""
        node = self._left
        while node is not None:
            yield node.value
            node = node.next
