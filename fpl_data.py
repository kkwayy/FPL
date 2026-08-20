#!/usr/bin/env python3
"""
FPL Data
========
Every byte the project reads comes through here: the live FPL API, historical
season snapshots, and per-gameweek match history for backtesting.

Downloads are cached to ./data so a backtest sweep doesn't re-pull ~30k-row
CSVs on every run. Delete the directory to force a refresh.
"""

from pathlib import Path

import pandas as pd

API_BOOTSTRAP = "https://fantasy.premierleague.com/api/bootstrap-static/"
API_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"
SNAP_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"

CACHE = Path(__file__).parent / "data"

# Seasons with a complete merged_gw.csv. 2025-26 is the one that matters most:
# it is the only season played under the current scoring rules (defensive
# contribution points), so it is the primary validation set and the earlier two
# are robustness checks.
SEASONS = ["2023-24", "2024-25", "2025-26"]
PRIMARY_SEASON = "2025-26"


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _cached_csv(url, key):
    """Read a CSV, keeping a local copy under ./data keyed by `key`."""
    path = CACHE / key
    if path.exists():
        return pd.read_csv(path)
    df = pd.read_csv(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------- #
# Live
# --------------------------------------------------------------------------- #
def load_live():
    """Fetch current players, teams and fixtures from the live FPL API."""
    import requests

    boot = requests.get(API_BOOTSTRAP, timeout=20).json()
    players = pd.DataFrame(boot["elements"])
    teams = pd.DataFrame(boot["teams"])
    fixtures = pd.DataFrame(requests.get(API_FIXTURES, timeout=20).json())
    return players, teams, fixtures


def next_gameweek():
    """The id of the next unplayed gameweek, or None if the season is over."""
    import requests

    boot = requests.get(API_BOOTSTRAP, timeout=20).json()
    for e in boot["events"]:
        if e.get("is_next"):
            return e["id"]
    for e in boot["events"]:
        if not e.get("finished"):
            return e["id"]
    return None


# --------------------------------------------------------------------------- #
# Historical
# --------------------------------------------------------------------------- #
def load_event_live(gw):
    """Every player's stats for one gameweek, in a single API call."""
    import requests
    r = requests.get(f"https://fantasy.premierleague.com/api/event/{gw}/live/", timeout=20)
    if r.status_code != 200:
        return None
    rows = [{"element": e["id"], **e["stats"]} for e in r.json().get("elements", [])]
    return pd.DataFrame(rows) if rows else None


def last_gameweek_minutes(start_gw):
    """Minutes each player logged in the most recent completed gameweek.

    Returns None before any football has been played, where there is no
    previous gameweek to read.
    """
    if start_gw is None or start_gw <= 1:
        return None
    live = load_event_live(start_gw - 1)
    if live is None or "minutes" not in live:
        return None
    return live.set_index("element")["minutes"]


def load_snapshot(season):
    """End-of-season snapshot of players/teams/fixtures for `season`.

    Note the player rows here are season *totals*, so they are only safe to use
    for a live-shaped run. Backtests must go through load_history() instead,
    which is per-gameweek and can be truncated to avoid lookahead.
    """
    base = f"{SNAP_BASE}/{season}"
    players = _cached_csv(f"{base}/players_raw.csv", f"{season}/players_raw.csv")
    teams = _cached_csv(f"{base}/teams.csv", f"{season}/teams.csv")
    fixtures = _cached_csv(f"{base}/fixtures.csv", f"{season}/fixtures.csv")
    return players, teams, fixtures


def load_history(season):
    """Per-player, per-gameweek match history for `season`.

    One row per player per *fixture*, so a double gameweek gives a player two
    rows in the same GW. Callers that need one row per player-GW should use
    aggregate_gw() rather than assuming uniqueness.
    """
    hist = _cached_csv(f"{SNAP_BASE}/{season}/gws/merged_gw.csv", f"{season}/merged_gw.csv")
    hist = hist.rename(columns={"GW": "gw"})
    hist["gw"] = pd.to_numeric(hist["gw"], errors="coerce")
    hist = hist.dropna(subset=["gw"])
    hist["gw"] = hist["gw"].astype(int)
    return hist


# Columns that are counting stats: a double gameweek should sum them, not
# average them. Anything not listed keeps its first value (name, position, ...).
SUM_COLS = [
    "total_points", "minutes", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed",
    "yellow_cards", "red_cards", "saves", "bonus", "bps", "starts",
    "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "influence", "creativity", "threat",
    "clearances_blocks_interceptions", "recoveries", "tackles",
    "defensive_contribution", "xP",
]

# Columns that describe the player's state that week rather than an accumulating
# tally -- take the first (they are identical across a DGW's rows).
FIRST_COLS = ["name", "position", "team", "value", "selected", "element"]


def aggregate_gw(hist):
    """Collapse a double gameweek into one row per (element, gw).

    Without this a DGW player appears twice and is double-counted by any
    groupby on element alone.
    """
    present_sum = [c for c in SUM_COLS if c in hist.columns]
    present_first = [c for c in FIRST_COLS if c in hist.columns and c != "element"]

    agg = {c: "sum" for c in present_sum}
    agg.update({c: "first" for c in present_first})
    agg["fixtures_played"] = "size"

    out = hist.assign(fixtures_played=1).groupby(["element", "gw"], as_index=False).agg(agg)
    return out
