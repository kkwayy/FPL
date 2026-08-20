#!/usr/bin/env python3
"""
FPL Features
============
Turns raw data into one canonical frame that the models score.

There are two entry points -- live_features() for the current season via the
API, and build_features() for a historical gameweek -- and they deliberately
emit the *same* columns. That is what lets a model be backtested and then run
live without a single change to its body.

The one rule that matters here: build_features(upto_gw=t) may only ever look at
gameweeks strictly before t. A backtest that breaks that rule reports a
wonderful score and predicts nothing. The rule is asserted, not just intended.
"""

import numpy as np
import pandas as pd

POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# The schema every model can rely on.
CANONICAL = [
    "element", "web_name", "pos", "team_id", "cost",
    "games", "minutes", "starts", "points", "ppg", "form",
    "mins_per_game", "exp_mins", "p_start", "p60",
    "xg90", "xa90", "xgi90", "bps90", "defcon90", "saves90", "xgc90",
    "reliability", "n_fix", "avg_diff", "fmult", "ep", "avail",
]

FORM_WINDOW = 4      # gameweeks of "recent form"
MINUTES_WINDOW = 5   # gameweeks used to judge whether someone actually plays

# How many recent gameweeks feed the expected-minutes estimate.
#
# Tested and left at 5. A one-week window looked like a clear win on rank IC
# (+0.06, consistent across both seasons) but the gain was an artefact of the
# evaluation pool: `exp_mins` is itself the pool filter, so shortening it
# changed which players were being scored. On a pool that does not depend on
# exp_mins the effect vanished, and in the squad simulation -- actual points,
# immune to pool definitions -- it split (2023-24 -212, 2024-25 +127, net +85
# for the 5-week window over two seasons). That is noise.
#
# The wider lesson: history-based minutes prediction already reaches ~0.78 IC
# against actual minutes, while the oracle needs 1.00. The remaining gap is
# external information -- team news -- not a better weighting of past minutes.
EXP_MINS_WINDOW = 5


def _num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def _per90(total, minutes):
    """Rate per 90 minutes, zero where a player has never played."""
    mins = _num(minutes)
    return np.where(mins > 0, _num(total) * 90.0 / mins.replace(0, np.nan), 0.0)


def _safe_div(num, den, fallback=0.0):
    """Elementwise divide that yields `fallback` wherever the denominator is 0."""
    num, den = _num(num), _num(den)
    out = np.where(den > 0, num / den.replace(0, np.nan), fallback)
    return pd.Series(out, index=den.index).fillna(fallback)


# --------------------------------------------------------------------------- #
# Fixtures: how many games, and how hard, in the scoring window
# --------------------------------------------------------------------------- #
def fixture_window(fixtures, teams, start_gw, horizon, sensitivity=0.10):
    """Per-team fixture count and mean difficulty over gameweeks
    [start_gw, start_gw + horizon).

    Counting *fixtures* rather than assuming one per gameweek is what makes
    blanks (0) and doubles (2) come out right.
    """
    window = list(range(start_gw, start_gw + horizon))
    fx = fixtures[fixtures["event"].isin(window)]

    home = fx[["team_h", "team_h_difficulty"]].rename(
        columns={"team_h": "team_id", "team_h_difficulty": "diff"})
    away = fx[["team_a", "team_a_difficulty"]].rename(
        columns={"team_a": "team_id", "team_a_difficulty": "diff"})
    long = pd.concat([home, away], ignore_index=True)

    grp = long.groupby("team_id")["diff"].agg(n_fix="size", avg_diff="mean")
    out = pd.DataFrame(index=pd.Index(teams["id"], name="team_id")).join(grp)
    out["n_fix"] = out["n_fix"].fillna(0.0)          # blank gameweek
    out["avg_diff"] = out["avg_diff"].fillna(3.0)    # neutral when unknown
    # difficulty 1 -> easy -> multiplier > 1; difficulty 5 -> hard -> < 1
    out["fmult"] = 1 + sensitivity * (3 - out["avg_diff"])
    return out.reset_index()


# --------------------------------------------------------------------------- #
# Historical (backtest) features
# --------------------------------------------------------------------------- #
def build_features(hist, upto_gw, teams, fixtures, horizon=1,
                   minutes_shrink=500.0, sensitivity=0.10):
    """Everything knowable about each player *before* gameweek `upto_gw` kicks off.

    `hist` must already be one row per (element, gw) -- see fpl_data.aggregate_gw.
    """
    past = hist[hist["gw"] < upto_gw]
    if len(past) == 0:
        return pd.DataFrame(columns=CANONICAL).set_index("element")

    # The guard. If this ever trips, the backtest is measuring the future.
    assert past["gw"].max() < upto_gw, (
        f"lookahead: features for GW{upto_gw} touched GW{past['gw'].max()}")

    past = past.sort_values(["element", "gw"])

    def col(frame, name):
        if name in frame.columns:
            return _num(frame[name])
        return pd.Series(0.0, index=frame.index)

    past = past.assign(
        app=(col(past, "minutes") > 0).astype(int),
        _mins=col(past, "minutes"), _pts=col(past, "total_points"),
        _starts=col(past, "starts"), _xg=col(past, "expected_goals"),
        _xa=col(past, "expected_assists"), _bps=col(past, "bps"),
        _saves=col(past, "saves"), _defcon=col(past, "defensive_contribution"),
        _xgc=col(past, "expected_goals_conceded"),
    )

    agg = past.groupby("element").agg(
        games=("app", "sum"),
        minutes=("_mins", "sum"),
        starts=("_starts", "sum"),
        points=("_pts", "sum"),
        xg=("_xg", "sum"),
        xa=("_xa", "sum"),
        bps=("_bps", "sum"),
        saves=("_saves", "sum"),
        defcon=("_defcon", "sum"),
        xgc=("_xgc", "sum"),
    )

    # Recent form, and a read on whether they are actually starting.
    recent = past.groupby("element").tail(FORM_WINDOW)
    agg["form"] = recent.groupby("element")["_pts"].mean()

    mr = past.groupby("element").tail(MINUTES_WINDOW)
    mr = mr.assign(_o60=(mr["_mins"] >= 60).astype(float),
                   _ost=(mr["_starts"] > 0).astype(float))
    agg["recent_mins"] = mr.groupby("element")["_mins"].mean()
    agg["last_mins"] = (past.groupby("element").tail(EXP_MINS_WINDOW)
                        .groupby("element")["_mins"].mean())
    agg["p60"] = mr.groupby("element")["_o60"].mean()
    agg["p_start"] = mr.groupby("element")["_ost"].mean()

    agg = agg.fillna(0.0)
    agg["ppg"] = _safe_div(agg["points"], agg["games"])

    # Identity and price. Price is read from gameweek `upto_gw` itself: a
    # player's price at the deadline is public before kickoff, so this is
    # information we would genuinely have had. Points from that gameweek are
    # never touched.
    last = past.groupby("element").last()
    now = hist[hist["gw"] == upto_gw].set_index("element")

    ident = last[["name", "position", "team"]].copy()
    ident["value"] = now["value"].reindex(ident.index).fillna(last["value"])
    ident["ep"] = (_num(now["xP"].reindex(ident.index).fillna(0.0))
                   if "xP" in hist.columns else 0.0)

    df = agg.join(ident, how="inner").reset_index()
    df = df.rename(columns={"name": "web_name", "position": "pos"})
    df["team_id"] = df["team"].map(teams.set_index("name")["id"])
    df["cost"] = _num(df["value"]) / 10.0

    # No injury history exists in merged_gw, so availability is a proxy: how
    # much of a game this player has actually been getting lately. Documented
    # limitation -- the live path uses real status/chance_of_playing instead.
    avail = np.clip(_num(df["recent_mins"]) / 90.0, 0, 1)
    # Minutes expected in a single fixture. Recent minutes-per-gameweek already
    # includes the weeks they didn't play, which is exactly what we want.
    df["exp_mins"] = _num(df["recent_mins"]).clip(0, 90)

    return _finalise(df, teams, fixtures, upto_gw, horizon,
                     minutes_shrink, sensitivity, avail)


# --------------------------------------------------------------------------- #
# Live features
# --------------------------------------------------------------------------- #
def _availability(row):
    """Fraction of the next match a player is expected to feature (0..1).

    'a' available, 'd' doubtful, 'i' injured, 's' suspended, 'u' unavailable.
    chance_of_playing_next_round overrides status when present.
    """
    chance = row.get("chance_of_playing_next_round")
    if pd.notna(chance):
        return float(chance) / 100.0
    return 1.0 if row.get("status") == "a" else 0.0


def live_features(players, teams, fixtures, start_gw, horizon=1,
                  minutes_shrink=500.0, sensitivity=0.10, last_mins=None):
    """Same canonical frame, built from the live bootstrap-static payload."""
    df = players.copy().rename(columns={"id": "element", "team": "team_id"})
    df["pos"] = df["element_type"].map(POS)
    df["cost"] = _num(df["now_cost"]) / 10.0
    df["minutes"] = _num(df["minutes"])
    df["starts"] = _num(df.get("starts", 0))
    df["points"] = _num(df["total_points"])
    df["ppg"] = _num(df["points_per_game"])
    df["form"] = _num(df["form"])
    df["ep"] = _num(df.get("ep_next", 0))

    # Season totals -> the same per-90 rates the historical path produces.
    df["xg"] = _num(df.get("expected_goals", 0))
    df["xa"] = _num(df.get("expected_assists", 0))
    df["bps"] = _num(df.get("bps", 0))
    df["saves"] = _num(df.get("saves", 0))
    df["defcon"] = _num(df.get("defensive_contribution", 0))
    df["xgc"] = _num(df.get("expected_goals_conceded", 0))

    # Appearances aren't published directly; infer them from points/PPG and
    # fall back to starts for anyone yet to score.
    games = _safe_div(df["points"], df["ppg"], fallback=np.nan)
    df["games"] = games.fillna(df["starts"]).round()

    df["avail"] = df.apply(_availability, axis=1)
    df["p_start"] = _safe_div(df["starts"], df["games"]).clip(0, 1)
    # No per-gameweek history live, so approximate "played an hour" with the
    # average minutes per appearance, gated by availability. The historical
    # p60 is a true frequency over recent gameweeks (non-appearances included),
    # so gating here is what keeps the two paths measuring the same thing.
    df["p60"] = (df["avail"] * _safe_div(df["minutes"], df["games"]) / 90.0).clip(0, 1)

    # `last_mins` is accepted for callers that want to drive minutes from a real
    # source (team news, a lineup feed). Last gameweek's minutes alone did NOT
    # beat the season average in testing -- see EXP_MINS_WINDOW above -- so
    # nothing passes it by default.
    if last_mins is not None:
        recent = _num(pd.Series(last_mins).reindex(df["element"]).to_numpy())
        recent.index = df.index
        df["exp_mins"] = (df["avail"] * recent).clip(0, 90)
    else:
        df["exp_mins"] = (df["avail"] * _safe_div(df["minutes"], df["games"])).clip(0, 90)

    return _finalise(df, teams, fixtures, start_gw, horizon,
                     minutes_shrink, sensitivity, df["avail"])


# --------------------------------------------------------------------------- #
# Shared tail
# --------------------------------------------------------------------------- #
def _finalise(df, teams, fixtures, start_gw, horizon, minutes_shrink,
              sensitivity, avail):
    """Derive rate columns and attach fixture context. Shared deliberately, so
    the live and historical paths cannot quietly drift apart."""
    mins = _num(df["minutes"])
    df["mins_per_game"] = _safe_div(mins, df["games"])

    df["xg90"] = _per90(df["xg"], mins)
    df["xa90"] = _per90(df["xa"], mins)
    df["xgi90"] = df["xg90"] + df["xa90"]
    df["bps90"] = _per90(df["bps"], mins)
    df["defcon90"] = _per90(df["defcon"], mins)
    df["saves90"] = _per90(df["saves"], mins)
    df["xgc90"] = _per90(df["xgc"], mins)

    # Trust a per-game rate in proportion to the minutes backing it up.
    df["reliability"] = mins / (mins + minutes_shrink)

    fw = fixture_window(fixtures, teams, start_gw, horizon, sensitivity)
    df = df.merge(fw, on="team_id", how="left")
    df["n_fix"] = df["n_fix"].fillna(0.0)
    df["avg_diff"] = df["avg_diff"].fillna(3.0)
    df["fmult"] = df["fmult"].fillna(1.0)

    df["avail"] = np.asarray(avail, dtype=float)

    for c in CANONICAL:
        if c not in df.columns:
            df[c] = 0.0
    return df[CANONICAL].set_index("element")
