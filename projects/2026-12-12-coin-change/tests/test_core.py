"""Tests for minimum coin change solver."""

from coin_change.core import min_coins, min_coins_with_coins


def test_min_coins_basic() -> None:
    """Test basic coin change problem."""
    coins = [1, 2, 5]
    assert min_coins(coins, 5) == 1
    assert min_coins(coins, 7) == 2
    assert min_coins(coins, 11) == 3


def test_min_coins_zero_amount() -> None:
    """Test with zero amount."""
    coins = [1, 2, 5]
    assert min_coins(coins, 0) == 0


def test_min_coins_impossible() -> None:
    """Test impossible cases."""
    coins = [2, 5]
    assert min_coins(coins, 3) == -1
    assert min_coins(coins, 1) == -1


def test_min_coins_single_coin() -> None:
    """Test with single coin denomination."""
    coins = [3]
    assert min_coins(coins, 9) == 3
    assert min_coins(coins, 10) == -1


def test_min_coins_large_coins() -> None:
    """Test when only large coins work."""
    coins = [3, 4]
    assert min_coins(coins, 6) == 2
    assert min_coins(coins, 12) == 3


def test_min_coins_with_coins_basic() -> None:
    """Test coin change with backtracking."""
    coins = [1, 2, 5]
    count, used = min_coins_with_coins(coins, 5)
    assert count == 1
    assert 5 in used

    count, used = min_coins_with_coins(coins, 7)
    assert count == 2
    assert sum(used) == 7


def test_min_coins_with_coins_zero() -> None:
    """Test with zero amount."""
    coins = [1, 2, 5]
    count, used = min_coins_with_coins(coins, 0)
    assert count == 0
    assert used == []


def test_min_coins_with_coins_impossible() -> None:
    """Test impossible cases with backtracking."""
    coins = [2, 5]
    count, used = min_coins_with_coins(coins, 3)
    assert count == -1
    assert used == []


def test_min_coins_with_coins_reconstruction() -> None:
    """Test that reconstructed coins sum correctly."""
    coins = [1, 5, 10, 25]
    for amount in [11, 26, 41]:
        count, used = min_coins_with_coins(coins, amount)
        assert count >= 0
        assert sum(used) == amount
        assert len(used) == count


def test_min_coins_negative_amount() -> None:
    """Test error on negative amount."""
    import pytest

    coins = [1, 2, 5]
    with pytest.raises(ValueError):
        min_coins(coins, -1)


def test_min_coins_empty_coins() -> None:
    """Test error on empty coins."""
    import pytest

    with pytest.raises(ValueError):
        min_coins([], 5)


def test_min_coins_with_coins_empty_coins() -> None:
    """Test error on empty coins with backtracking."""
    import pytest

    with pytest.raises(ValueError):
        min_coins_with_coins([], 5)
