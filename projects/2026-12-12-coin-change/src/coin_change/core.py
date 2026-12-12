"""Minimum coin change solver using dynamic programming.

Solves the classic problem: given coin denominations and a target amount,
find the minimum number of coins needed to make that amount.
"""

from __future__ import annotations

import sys


def min_coins(coins: list[int], amount: int) -> int:
    """Return the minimum number of coins to make the given amount.

    Returns -1 if it's impossible to make the amount.
    Assumes coin supply is unbounded.
    """
    if amount == 0:
        return 0
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if not coins:
        raise ValueError("coins list cannot be empty")

    INF = sys.maxsize
    dp: list[int] = [INF] * (amount + 1)
    dp[0] = 0

    for curr_amount in range(1, amount + 1):
        for coin in coins:
            if coin <= curr_amount and dp[curr_amount - coin] != INF:
                dp[curr_amount] = min(dp[curr_amount], dp[curr_amount - coin] + 1)

    return dp[amount] if dp[amount] != INF else -1


def min_coins_with_coins(coins: list[int], amount: int) -> tuple[int, list[int]]:
    """Return the minimum coin count and the actual coins used.

    Returns (-1, []) if it's impossible to make the amount.
    Assumes coin supply is unbounded.
    """
    if amount == 0:
        return 0, []
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if not coins:
        raise ValueError("coins list cannot be empty")

    INF = sys.maxsize
    dp: list[int] = [INF] * (amount + 1)
    dp[0] = 0
    parent: list[int | None] = [None] * (amount + 1)

    for curr_amount in range(1, amount + 1):
        for coin in coins:
            if coin <= curr_amount and dp[curr_amount - coin] != INF:
                new_count = dp[curr_amount - coin] + 1
                if new_count < dp[curr_amount]:
                    dp[curr_amount] = new_count
                    parent[curr_amount] = coin

    if dp[amount] == INF:
        return -1, []

    result: list[int] = []
    curr = amount
    while curr > 0:
        coin_used = parent[curr]
        if coin_used is None:
            return -1, []
        result.append(coin_used)
        curr -= coin_used

    return dp[amount], result
