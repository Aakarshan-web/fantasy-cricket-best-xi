"""Synthesize Dream11-style player 'credits' from a scoring signal.

CricSheet has no fantasy credit values, so we derive them: better-scoring players
cost more. We use RANK-based (percentile) scaling into a [7, 11] band rounded to
0.5 — mirroring Dream11, where most players sit ~7.5-9 and only stars hit 10-11.

Rank scaling (not min-max) matters: model predictions often cluster, and min-max
would then push almost everyone to the top of the band, making even the cheapest
XI exceed the 100-credit budget. Percentiles spread costs evenly so a valid team
always exists, while the best players remain genuinely expensive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CREDIT_LOW = 7.0
CREDIT_HIGH = 11.0
CREDIT_STEP = 0.5


def assign_credits(values: pd.Series,
                   low: float = CREDIT_LOW,
                   high: float = CREDIT_HIGH,
                   step: float = CREDIT_STEP) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce")
    v = v.fillna(v.median() if v.notna().any() else 0)
    if v.nunique() <= 1:
        scaled = pd.Series(np.full(len(v), (low + high) / 2), index=v.index)
    else:
        pct = v.rank(method="average", pct=True)        # even spread in (0, 1]
        scaled = low + pct * (high - low)
    return (scaled / step).round() * step
