"""Unit test for the CricSheet parser using a hand-built mini-match.

We construct a tiny 2-innings match whose every tally is known by hand, write it
to a temp YAML file, parse it, and assert exact values. This needs no downloaded
data, so it runs anywhere (including CI).
"""

import yaml

from src.etl.parse_match import parse_match


def _mini_match():
    return {
        "info": {
            "teams": ["A", "B"],
            "dates": ["2023-04-01"],
            "venue": "Test Stadium",
            "city": "Testville",
            "event": {"name": "Indian Premier League"},
            "toss": {"winner": "A", "decision": "bat"},
            "outcome": {"winner": "A"},
            "players": {"A": ["Bat1", "Bat2", "Bowl2", "Field1"],
                        "B": ["Bat3", "Bat4", "Bowl1"]},
        },
        "innings": [
            {"1st innings": {"team": "A", "deliveries": [
                {"0.1": {"batsman": "Bat1", "bowler": "Bowl1", "non_striker": "Bat2",
                         "runs": {"batsman": 4, "extras": 0, "total": 4}}},
                {"0.2": {"batsman": "Bat1", "bowler": "Bowl1", "non_striker": "Bat2",
                         "runs": {"batsman": 0, "extras": 0, "total": 0}}},
                {"0.3": {"batsman": "Bat1", "bowler": "Bowl1", "non_striker": "Bat2",
                         "runs": {"batsman": 6, "extras": 0, "total": 6}}},
                {"0.4": {"batsman": "Bat1", "bowler": "Bowl1", "non_striker": "Bat2",
                         "runs": {"batsman": 0, "extras": 0, "total": 0},
                         "wicket": {"kind": "bowled", "player_out": "Bat1"}}},
                {"0.5": {"batsman": "Bat2", "bowler": "Bowl1", "non_striker": "Bat1",
                         "runs": {"batsman": 1, "extras": 0, "total": 1}}},
                {"0.6": {"batsman": "Bat2", "bowler": "Bowl1", "non_striker": "Bat1",
                         "runs": {"batsman": 0, "extras": 0, "total": 0}}},
            ]}},
            {"2nd innings": {"team": "B", "deliveries": [
                # over 0: six clean dot balls -> a maiden for Bowl2
                *[{f"0.{i}": {"batsman": "Bat3", "bowler": "Bowl2", "non_striker": "Bat4",
                              "runs": {"batsman": 0, "extras": 0, "total": 0}}} for i in range(1, 7)],
                # over 1: wide, then a caught dismissal, then a leg-bye
                {"1.1": {"batsman": "Bat3", "bowler": "Bowl2", "non_striker": "Bat4",
                         "extras": {"wides": 1},
                         "runs": {"batsman": 0, "extras": 1, "total": 1}}},
                {"1.2": {"batsman": "Bat3", "bowler": "Bowl2", "non_striker": "Bat4",
                         "runs": {"batsman": 0, "extras": 0, "total": 0},
                         "wicket": {"kind": "caught", "player_out": "Bat3",
                                    "fielders": ["Field1"]}}},
                {"1.3": {"batsman": "Bat4", "bowler": "Bowl2", "non_striker": "Bat3",
                         "extras": {"legbyes": 2},
                         "runs": {"batsman": 0, "extras": 2, "total": 2}}},
            ]}},
        ],
    }


def test_parse_match(tmp_path):
    p = tmp_path / "mini.yaml"
    p.write_text(yaml.safe_dump(_mini_match()))
    meta, records = parse_match(p)
    by = {r["player"]: r for r in records}

    # --- match meta ---
    assert meta["competition"] == "Indian Premier League"
    assert meta["venue"] == "Test Stadium"

    # --- batting ---
    assert by["Bat1"]["runs"] == 10
    assert by["Bat1"]["balls_faced"] == 4
    assert by["Bat1"]["fours"] == 1
    assert by["Bat1"]["sixes"] == 1
    assert by["Bat1"]["out"] == 1
    assert by["Bat1"]["dismissal_kind"] == "bowled"
    assert by["Bat3"]["balls_faced"] == 7      # 6 dots + caught ball; wide not counted
    assert by["Bat4"]["balls_faced"] == 1      # only the leg-bye delivery

    # --- bowling ---
    assert by["Bowl1"]["wickets"] == 1
    assert by["Bowl1"]["runs_conceded"] == 11
    assert by["Bowl1"]["balls_bowled"] == 6
    assert by["Bowl1"]["dots"] == 3      # 0.2, 0.4 (wicket, 0 runs), 0.6

    assert by["Bowl2"]["wickets"] == 1
    assert by["Bowl2"]["balls_bowled"] == 8    # 6 + 2 legal (wide excluded)
    assert by["Bowl2"]["runs_conceded"] == 1   # only the wide; leg-byes not charged
    assert by["Bowl2"]["maidens"] == 1         # the clean first over
    assert by["Bowl2"]["dots"] == 8

    # --- fielding ---
    assert by["Field1"]["catches"] == 1

    # --- identity / context ---
    assert by["Bat1"]["team"] == "A"
    assert by["Bat1"]["opposition"] == "B"
    assert by["Bat1"]["won"] == 1


def _mini_match_json():
    """Same fixture in the CURRENT CricSheet JSON schema (team/overs/batter/wickets)."""
    return {
        "info": {
            "teams": ["A", "B"], "dates": ["2023-04-01"], "venue": "Test Stadium",
            "city": "Testville", "event": {"name": "Indian Premier League"},
            "toss": {"winner": "A", "decision": "bat"}, "outcome": {"winner": "A"},
            "players": {"A": ["Bat1", "Bat2", "Bowl2", "Field1"],
                        "B": ["Bat3", "Bat4", "Bowl1"]},
        },
        "innings": [
            {"team": "A", "overs": [{"over": 0, "deliveries": [
                {"batter": "Bat1", "bowler": "Bowl1", "runs": {"batter": 4, "extras": 0, "total": 4}},
                {"batter": "Bat1", "bowler": "Bowl1", "runs": {"batter": 0, "extras": 0, "total": 0}},
                {"batter": "Bat1", "bowler": "Bowl1", "runs": {"batter": 6, "extras": 0, "total": 6}},
                {"batter": "Bat1", "bowler": "Bowl1", "runs": {"batter": 0, "extras": 0, "total": 0},
                 "wickets": [{"player_out": "Bat1", "kind": "bowled"}]},
                {"batter": "Bat2", "bowler": "Bowl1", "runs": {"batter": 1, "extras": 0, "total": 1}},
                {"batter": "Bat2", "bowler": "Bowl1", "runs": {"batter": 0, "extras": 0, "total": 0}},
            ]}]},
            {"team": "B", "overs": [
                {"over": 0, "deliveries": [
                    {"batter": "Bat3", "bowler": "Bowl2", "runs": {"batter": 0, "extras": 0, "total": 0}}
                    for _ in range(6)
                ]},
                {"over": 1, "deliveries": [
                    {"batter": "Bat3", "bowler": "Bowl2", "extras": {"wides": 1},
                     "runs": {"batter": 0, "extras": 1, "total": 1}},
                    {"batter": "Bat3", "bowler": "Bowl2", "runs": {"batter": 0, "extras": 0, "total": 0},
                     "wickets": [{"player_out": "Bat3", "kind": "caught",
                                  "fielders": [{"name": "Field1"}]}]},
                    {"batter": "Bat4", "bowler": "Bowl2", "extras": {"legbyes": 2},
                     "runs": {"batter": 0, "extras": 2, "total": 2}},
                ]},
            ]},
        ],
    }


def test_parse_match_json_schema(tmp_path):
    """The current JSON schema must produce identical tallies to the YAML fixture."""
    import json
    p = tmp_path / "mini.json"
    p.write_text(json.dumps(_mini_match_json()))
    meta, records = parse_match(p)
    by = {r["player"]: r for r in records}

    assert meta["competition"] == "Indian Premier League"
    # batting
    assert by["Bat1"]["runs"] == 10 and by["Bat1"]["fours"] == 1 and by["Bat1"]["sixes"] == 1
    assert by["Bat1"]["out"] == 1 and by["Bat1"]["dismissal_kind"] == "bowled"
    assert by["Bat3"]["balls_faced"] == 7        # 6 dots + caught ball; wide excluded
    assert by["Bat4"]["balls_faced"] == 1
    # bowling
    assert by["Bowl1"]["wickets"] == 1 and by["Bowl1"]["runs_conceded"] == 11
    assert by["Bowl2"]["balls_bowled"] == 8 and by["Bowl2"]["runs_conceded"] == 1
    assert by["Bowl2"]["maidens"] == 1
    # fielding
    assert by["Field1"]["catches"] == 1
