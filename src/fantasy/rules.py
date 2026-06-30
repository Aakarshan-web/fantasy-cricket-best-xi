"""Editable fantasy scoring rules.

Every point value lives here so tuning the system never touches scoring logic.
Defaults follow the widely-used *standard* Dream11 T20 system. Dream11 adjusts
values from time to time and some platforms differ slightly (e.g. maiden 8 vs 12),
so treat these as a sensible, editable default — change a number here and the
whole engine updates. ODI/Test variants can be added later (Milestone 10).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BattingRules:
    run: float = 1
    four_bonus: float = 1
    six_bonus: float = 2
    bonus_30: float = 4          # awarded only if < 50 (single highest milestone)
    bonus_50: float = 8          # awarded only if < 100
    bonus_100: float = 16
    duck: float = -2             # dismissed for 0
    sr_min_balls: int = 10       # strike-rate points need at least this many balls
    # (low, high, points) — inclusive bounds, runs per 100 balls
    sr_tiers: tuple = (
        (170.01, float("inf"), 6),
        (150.01, 170.0, 4),
        (130.0, 150.0, 2),
        (60.0, 70.0, -2),
        (50.0, 59.99, -4),
        (0.0, 49.99, -6),
    )


@dataclass(frozen=True)
class BowlingRules:
    wicket: float = 25
    bonus_3w: float = 4          # single highest haul bonus
    bonus_4w: float = 8
    bonus_5w: float = 16
    maiden: float = 12
    # Per bowled/LBW wicket. Applied only if the dataset captures it
    # (column 'bowled_lbw_wickets'); the current ETL doesn't, so it defaults to 0.
    bowled_lbw_bonus: float = 8
    econ_min_balls: int = 12     # economy points need at least 2 overs
    econ_tiers: tuple = (
        (0.0, 4.999, 6),
        (5.0, 5.999, 4),
        (6.0, 7.0, 2),
        (10.0, 11.0, -2),
        (11.001, 12.0, -4),
        (12.001, float("inf"), -6),
    )


@dataclass(frozen=True)
class FieldingRules:
    catch: float = 8
    catch3_bonus: float = 4      # if catches >= 3
    stumping: float = 12
    run_out: float = 12          # treated as direct-hit value (data doesn't split)


@dataclass(frozen=True)
class FantasyRules:
    fmt: str = "T20"
    playing_xi: float = 4        # every player in the XI gets this
    include_playing_xi: bool = True
    batting: BattingRules = field(default_factory=BattingRules)
    bowling: BowlingRules = field(default_factory=BowlingRules)
    fielding: FieldingRules = field(default_factory=FieldingRules)


T20_RULES = FantasyRules()


def get_rules(fmt: str = "T20") -> FantasyRules:
    """Return the rule set for a format. Only T20 is defined today."""
    return T20_RULES
