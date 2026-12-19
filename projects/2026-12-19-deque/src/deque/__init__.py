"""deque — a double-ended queue with O(1) operations on both ends.

A fast, typed deque implementation using a doubly-linked list. Push, pop, and
peek operations on both left and right ends are all O(1).
"""

from deque.core import Deque

__all__ = ["Deque"]
__version__ = "0.1.0"
