"""The one quartile estimator.

One, because two scripts with their own quartile disagree about the same session.

Interpolating is the right one to keep: at these sample sizes (n of 2 to 40)
the nearest-rank quartile jumps a whole order statistic at a time, so a single
serve appearing or disappearing moves the reported spread by more than the
session-to-session change anyone is looking for.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def quartiles(values: Sequence[float]) -> tuple[float, float]:
    """(q1, q3), linear-interpolating. Empty input is a caller error."""
    q1, q3 = np.percentile(np.asarray(values, dtype=float), [25, 75])
    return float(q1), float(q3)


def iqr(values: Sequence[float]) -> float:
    """q3 - q1. Always non-negative; 0.0 when every value is the same."""
    q1, q3 = quartiles(values)
    return q3 - q1


def margin(iqr: float, n: float, reading: float = 0.0) -> float:
    """How far a session's median may sit from the player's usual, 19 in 20.

    The spread between serves already holds both how much the player varies and
    how much a reading does. `reading` (tennis/readings.py) only matters when a
    few serves happen to agree better than they can be read.

    A median of `n` normal values has a standard error of 1.25 sd / sqrt(n),
    and an IQR is 1.35 sd, hence 1.82 IQR / sqrt(n). `n - 2` because an IQR
    over a handful of serves comes out too small: with it, two sessions with
    nothing changed between them differ by more than their margins 8% of the
    time at 5 serves each and 5 to 6% from 8 up. Half the wider IQR, the rule
    before this one, said so 40% of the time at 5 and 16% at 12.
    """
    if n <= 2:
        return float("inf")
    return max(1.82 * iqr / (n - 2) ** 0.5, 1.25 * reading / n ** 0.5)


def moved(a: dict, b: dict, floor: float = 0.0) -> bool:
    """Whether two sessions' rows (median, iqr, n, reading) differ for real."""
    both = np.hypot(margin(a["iqr"], a["n"], a.get("reading") or 0.0),
                    margin(b["iqr"], b["n"], b.get("reading") or 0.0))
    return abs(a["median"] - b["median"]) > max(floor, both)
