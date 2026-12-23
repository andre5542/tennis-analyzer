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
