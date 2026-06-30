"""Parse a single CricSheet match file into tidy per-player records.

CricSheet ships two schemas. This parser handles BOTH by normalising each
innings into a common shape before aggregating:

  CURRENT JSON (default downloads today)
      innings: [ { "team": <bat side>, "overs": [ { "over": N,
                   "deliveries": [ { batter, bowler, runs:{batter,extras,total},
                                     extras?, wickets?:[{kind,player_out,
                                                         fielders?:[{name}]}] } ] } ] } ]

  LEGACY YAML (older downloads / the bundled ODI files)
      innings: [ { "<n> innings": { "team": <bat side>, "deliveries":
                   [ { "<over>.<ball>": { batsman, bowler, runs:{batsman,extras,total},
                                          extras?, wicket?:{kind,player_out,
                                                            fielders?:[<name str>]} } } ] } } ]

Key field renames between them: batter/batsman, runs.batter/runs.batsman,
wickets(list)/wicket(dict), and fielders as objects ({"name": ...}) vs bare
strings. The normaliser hides all of that from the aggregation logic.

We still output ONE row per (player, match) with raw counting stats only;
turning these into fantasy points is Milestone 1.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml  # PyYAML parses JSON too (JSON is a subset of YAML)

from src.config import BOWLER_WICKET_KINDS


def _blank_record() -> dict:
    """One match's tallies for a single player (an all-rounder uses one record,
    so batting and bowling ball-counts live under separate keys)."""
    return {
        "runs": 0, "balls_faced": 0, "fours": 0, "sixes": 0,
        "out": 0, "dismissal_kind": None,
        "wickets": 0, "runs_conceded": 0, "balls_bowled": 0,
        "dots": 0, "maidens": 0,
        "catches": 0, "stumpings": 0, "run_outs": 0,
        "_batting_team": None, "_bowling_team": None,
    }


def _other_team(teams: list, team: str):
    for t in teams:
        if t != team:
            return t
    return None


def _team_of(name: str, squads: dict):
    for team, names in (squads or {}).items():
        if name in names:
            return team
    return None


def _match_meta(info: dict, match_id: str) -> dict:
    dates = info.get("dates") or [None]
    event = info.get("event")
    competition = event.get("name") if isinstance(event, dict) else event
    outcome = info.get("outcome", {}) or {}
    toss = info.get("toss", {}) or {}
    return {
        "match_id": match_id,
        "date": str(dates[0]) if dates and dates[0] else None,
        "competition": competition,
        "match_type": info.get("match_type"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "teams": info.get("teams", []),
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "winner": outcome.get("winner", "no result"),
    }


# --- normalisation: either schema -> (over_number, common delivery dict) ---
def _normalise_wickets(raw) -> list:
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    out = []
    for w in items:
        fielders = []
        for f in (w.get("fielders") or []):
            fielders.append(f.get("name") if isinstance(f, dict) else f)
        out.append({"kind": w.get("kind"),
                    "player_out": w.get("player_out"),
                    "fielders": fielders})
    return out


def _normalise_delivery(d: dict) -> dict:
    runs = d.get("runs", {}) or {}
    return {
        "batter": d.get("batter", d.get("batsman")),
        "bowler": d.get("bowler"),
        "bat_runs": runs.get("batter", runs.get("batsman", 0)),
        "extras_total": runs.get("extras", 0),
        "extras": d.get("extras", {}) or {},
        "wickets": _normalise_wickets(d.get("wickets", d.get("wicket"))),
    }


def _iter_innings(data: dict):
    """Yield (batting_team, [(over_no, delivery), ...]) per innings, detecting
    the JSON ('overs') vs legacy YAML (single-key wrapper) schema."""
    for innings in data.get("innings", []) or []:
        if isinstance(innings, dict) and "overs" in innings:          # CURRENT JSON
            if innings.get("super_over"):
                continue
            batting_team = innings.get("team")
            deliveries = []
            for over in innings.get("overs", []) or []:
                over_no = over.get("over")
                for d in over.get("deliveries", []) or []:
                    deliveries.append((over_no, _normalise_delivery(d)))
            yield batting_team, deliveries
        elif isinstance(innings, dict) and len(innings) == 1:         # LEGACY YAML
            label, body = next(iter(innings.items()))
            if "super over" in str(label).lower() or not isinstance(body, dict):
                continue
            batting_team = body.get("team")
            deliveries = []
            for ball in body.get("deliveries", []) or []:
                key, d = next(iter(ball.items()))
                over_no = int(str(key).split(".")[0])
                deliveries.append((over_no, _normalise_delivery(d)))
            yield batting_team, deliveries


def _accumulate(deliveries, batting_team, bowling_team, players, over_tally):
    for over_no, d in deliveries:
        batter, bowler = d["batter"], d["bowler"]
        bat_runs = d["bat_runs"]
        extras_total = d["extras_total"]
        extras = d["extras"]

        is_wide = "wides" in extras
        is_noball = "noballs" in extras
        byes = extras.get("byes", 0) + extras.get("legbyes", 0)
        bowler_conceded = bat_runs + extras_total - byes
        legal = not (is_wide or is_noball)

        bat = players[batter]
        bat["_batting_team"] = batting_team
        bowl = players[bowler]
        bowl["_bowling_team"] = bowling_team

        if not is_wide:
            bat["balls_faced"] += 1
        bat["runs"] += bat_runs
        if bat_runs == 4:
            bat["fours"] += 1
        elif bat_runs == 6:
            bat["sixes"] += 1

        if legal:
            bowl["balls_bowled"] += 1
            if bowler_conceded == 0:
                bowl["dots"] += 1
        bowl["runs_conceded"] += bowler_conceded
        t = over_tally[(bowler, over_no)]
        t[0] += bowler_conceded
        t[1] += 1 if legal else 0

        for w in d["wickets"]:
            kind = w["kind"]
            out_player = w["player_out"] or batter
            players[out_player]["out"] = 1
            players[out_player]["dismissal_kind"] = kind
            if kind in BOWLER_WICKET_KINDS:
                bowl["wickets"] += 1
            for fielder in w["fielders"]:
                if not fielder:
                    continue
                fp = players[fielder]
                if kind == "stumped":
                    fp["stumpings"] += 1
                elif kind == "run out":
                    fp["run_outs"] += 1
                else:
                    fp["catches"] += 1


def parse_match(path) -> tuple:
    """Parse one CricSheet file (JSON or YAML) -> (match_meta, [records])."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    info = data.get("info", {}) or {}
    meta = _match_meta(info, match_id=path.stem)

    players = defaultdict(_blank_record)
    over_tally = defaultdict(lambda: [0, 0])

    for batting_team, deliveries in _iter_innings(data):
        bowling_team = _other_team(meta["teams"], batting_team)
        _accumulate(deliveries, batting_team, bowling_team, players, over_tally)

    for (bowler, _over), (conceded, legal_balls) in over_tally.items():
        if conceded == 0 and legal_balls >= 6:
            players[bowler]["maidens"] += 1

    squads = info.get("players", {})
    records = []
    for name, rec in players.items():
        team = _team_of(name, squads) or rec["_batting_team"] or rec["_bowling_team"]
        records.append({
            "match_id": meta["match_id"],
            "date": meta["date"],
            "competition": meta["competition"],
            "venue": meta["venue"],
            "city": meta["city"],
            "player": name,
            "team": team,
            "opposition": _other_team(meta["teams"], team),
            "won": int(team == meta["winner"]) if meta["winner"] not in (None, "no result") else 0,
            **{k: v for k, v in rec.items() if not k.startswith("_")},
        })
    return meta, records
