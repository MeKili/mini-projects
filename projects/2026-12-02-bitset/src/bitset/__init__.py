"""
Space-efficient bit vector for set operations and membership testing.

Bitset uses a compact array of integers to store bits, enabling O(1) membership
tests and O(n/w) union/intersection operations where w is the word size.
Ideal for large sparse sets or low-cardinality membership testing.
"""

from bitset.bitset import Bitset

__all__ = ["Bitset"]
