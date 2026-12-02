"""Bitset implementation using array of integers."""

import array


class Bitset:
    """Space-efficient bit vector for set operations and membership testing."""

    _WORD_SIZE = 64

    def __init__(self, capacity: int = 64) -> None:
        """Initialize a bitset with given capacity in bits.

        Args:
            capacity: Number of bits to allocate (rounded up to nearest word).
        """
        self._num_words = (capacity + self._WORD_SIZE - 1) // self._WORD_SIZE
        self._bits: array.array[int] = array.array("Q", [0] * self._num_words)
        self._capacity = self._num_words * self._WORD_SIZE

    def add(self, bit: int) -> None:
        """Add a bit (set it to 1). Expands capacity if needed."""
        if bit < 0:
            raise ValueError("bit index must be non-negative")
        while bit >= self._capacity:
            self._bits.append(0)
            self._num_words += 1
            self._capacity += self._WORD_SIZE
        word_idx = bit // self._WORD_SIZE
        bit_idx = bit % self._WORD_SIZE
        self._bits[word_idx] |= 1 << bit_idx

    def remove(self, bit: int) -> None:
        """Remove a bit (set it to 0). No error if bit is out of range."""
        if bit < 0:
            raise ValueError("bit index must be non-negative")
        if bit >= self._capacity:
            return
        word_idx = bit // self._WORD_SIZE
        bit_idx = bit % self._WORD_SIZE
        self._bits[word_idx] &= ~(1 << bit_idx)

    def contains(self, bit: int) -> bool:
        """Check if a bit is set (1)."""
        if bit < 0 or bit >= self._capacity:
            return False
        word_idx = bit // self._WORD_SIZE
        bit_idx = bit % self._WORD_SIZE
        return bool((self._bits[word_idx] >> bit_idx) & 1)

    def union(self, other: "Bitset") -> "Bitset":
        """Return a new bitset with the union of this and other."""
        result = Bitset(max(self._capacity, other._capacity))
        for i in range(min(self._num_words, other._num_words)):
            result._bits[i] = self._bits[i] | other._bits[i]
        for i in range(min(self._num_words, other._num_words), self._num_words):
            result._bits[i] = self._bits[i]
        for i in range(min(self._num_words, other._num_words), other._num_words):
            result._bits[i] = other._bits[i]
        return result

    def intersection(self, other: "Bitset") -> "Bitset":
        """Return a new bitset with the intersection of this and other."""
        min_capacity = min(self._capacity, other._capacity)
        result = Bitset(min_capacity)
        for i in range(result._num_words):
            result._bits[i] = self._bits[i] & other._bits[i]
        return result

    def difference(self, other: "Bitset") -> "Bitset":
        """Return a new bitset with bits in this but not in other."""
        result = Bitset(self._capacity)
        for i in range(self._num_words):
            other_word = other._bits[i] if i < other._num_words else 0
            result._bits[i] = self._bits[i] & ~other_word
        return result

    def popcount(self) -> int:
        """Return the number of set bits (Hamming weight)."""
        return sum(bin(word).count("1") for word in self._bits)

    def __or__(self, other: "Bitset") -> "Bitset":
        """Union using | operator."""
        return self.union(other)

    def __and__(self, other: "Bitset") -> "Bitset":
        """Intersection using & operator."""
        return self.intersection(other)

    def __sub__(self, other: "Bitset") -> "Bitset":
        """Difference using - operator."""
        return self.difference(other)

    def __len__(self) -> int:
        """Return the number of set bits."""
        return self.popcount()

    def __contains__(self, bit: int) -> bool:
        """Support 'in' operator."""
        return self.contains(bit)

    def __eq__(self, other: object) -> bool:
        """Check equality with another bitset."""
        if not isinstance(other, Bitset):
            return NotImplemented
        min_words = min(self._num_words, other._num_words)
        for i in range(min_words):
            if self._bits[i] != other._bits[i]:
                return False
        return all(self._bits[i] == 0 for i in range(min_words, self._num_words)) and all(
            other._bits[i] == 0 for i in range(min_words, other._num_words)
        )

    def __repr__(self) -> str:
        """String representation showing set bits."""
        bits = [str(i) for i in range(self._capacity) if self.contains(i)]
        return f"Bitset({{{', '.join(bits)}}}) | popcount={self.popcount()}"
