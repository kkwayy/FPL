#!/usr/bin/env python3
"""
FPL Optimizer
=============
Pulls live Fantasy Premier League data, scores each player's expected points,
and solves a mixed-integer program for the optimal 15-man squad, starting XI,
and captain under every FPL rule.

The design splits into two halves:

    1.  the PREDICTION half -- now in fpl_model.py, scored off the canonical
        feature frame from fpl_features.py, and measurable via fpl_backtest.py.
        Which model to trust is a question with an answer; see the README notes
        in fpl_backtest.py for how it is decided.

    2.  optimise()  -- the OPTIMISATION half. A MILP (via PuLP/CBC) that is
        provably optimal given whatever numbers the model produces. Same shape
        as portfolio construction: maximise expected return subject to budget
        and composition constraints.

Usage
-----
    python fpl_optimizer.py                    # optimal squad from live FPL data
    python fpl_optimizer.py --model ep         # choose the scoring model
    python fpl_optimizer.py --model v2 --ep-blend 0   # pre-season: ignore ep's cap
    python fpl_optimizer.py --horizon 5        # score over the next 5 gameweeks
    python fpl_optimizer.py --budget 100       # squad budget in £m (default 100)
    python fpl_optimizer.py --compare          # show what each model would pick

Requires:  pip install pulp pandas requests
"""

import argparse
import sys

import pandas as pd
import pulp

import fpl_data as fd
import fpl_features as ff
import fpl_model as fm

# --------------------------------------------------------------------------- #
# Config -- FPL squad rules
# --------------------------------------------------------------------------- #
POS = ff.POS                                           # element_type -> position
SQUAD_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}  # 15-man squad make-up
XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}       # valid-formation minimums
XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
MAX_PER_CLUB = 3

# Legacy proxy weights, kept so the old --objective proxy path behaves as before.
W_FORM = 0.5
W_PPG = 0.5
FIXTURE_SENSITIVITY = 0.10
MINUTES_SHRINK = 500.0

# Bench players only score via automatic substitutions, but weighting them at
# exactly zero tells the solver to spend the literal minimum on four players,
# which is how you end up with a bench that can never cover an injury.
BENCH_WEIGHT = 0.1

# Re-exported so existing callers keep working.
load_live = fd.load_live
load_snapshot = fd.load_snapshot


# --------------------------------------------------------------------------- #
# The PREDICTION half -- a thin wrapper over fpl_features + fpl_model
# --------------------------------------------------------------------------- #
def xp(players, teams, fixtures, horizon=1, objective="proxy", start_gw=None,
       w_form=W_FORM, w_ppg=W_PPG, fixture_sensitivity=FIXTURE_SENSITIVITY,
       minutes_shrink=MINUTES_SHRINK, **params):
    """Score every player, returning a frame with an 'xp' column.

    The tuning arguments are real keyword parameters rather than module
    constants, so a caller (the dashboard, a sweep) can vary them per call.
    """
    if start_gw is None:
        start_gw = _infer_start_gw(fixtures)

    feat = ff.live_features(players, teams, fixtures, start_gw, horizon=horizon,
                            minutes_shrink=minutes_shrink,
                            sensitivity=fixture_sensitivity)

    if objective == "proxy":
        params.setdefault("w_form", w_form)
        params.setdefault("w_ppg", w_ppg)

    feat = feat.copy()
    feat["xp"] = fm.score(feat, objective, **params)
    return feat


def _infer_start_gw(fixtures):
    """The first gameweek that hasn't been played yet."""
    if "finished" not in fixtures.columns:
        return int(pd.to_numeric(fixtures["event"], errors="coerce").min() or 1)
    unplayed = fixtures[~fixtures["finished"].fillna(False).astype(bool)]
    events = pd.to_numeric(unplayed["event"], errors="coerce").dropna()
    return int(events.min()) if len(events) else 1


# --------------------------------------------------------------------------- #
# The OPTIMISATION half -- provably optimal given the scores it is handed.
# --------------------------------------------------------------------------- #
def optimise(df, budget, current=None, max_changes=None, bench_weight=BENCH_WEIGHT,
             must_include=None, must_start=False):
    """MILP: choose squad(15) + starting XI(11) + captain to maximise expected
    points. The captain's points count double.

    Pass `current` (a list of player ids already owned) and `max_changes` to
    solve the transfer problem instead of a blank-slate squad -- the same model
    then answers "what is the best squad reachable from here in N moves?".
    """
    ids = list(df.index)
    xpv = df["xp"].to_dict()
    cost = df["cost"].to_dict()
    pos = df["pos"].to_dict()
    team = df["team_id" if "team_id" in df.columns else "team"].to_dict()

    prob = pulp.LpProblem("FPL", pulp.LpMaximize)
    squad = pulp.LpVariable.dicts("squad", ids, cat="Binary")
    start = pulp.LpVariable.dicts("start", ids, cat="Binary")
    cap = pulp.LpVariable.dicts("cap", ids, cat="Binary")

    # Objective: starters score once, the captain scores an extra time, and a
    # bench slot is worth a fraction of a starting one.
    prob += (pulp.lpSum(xpv[i] * start[i] for i in ids)
             + pulp.lpSum(xpv[i] * cap[i] for i in ids)
             + bench_weight * pulp.lpSum(xpv[i] * (squad[i] - start[i]) for i in ids))

    # Link the three decision layers.
    for i in ids:
        prob += start[i] <= squad[i]
        prob += cap[i] <= start[i]

    # Squad: exactly 15, correct positional make-up, budget, <=3 per club.
    prob += pulp.lpSum(squad[i] for i in ids) == 15
    for p, q in SQUAD_QUOTA.items():
        prob += pulp.lpSum(squad[i] for i in ids if pos[i] == p) == q
    prob += pulp.lpSum(cost[i] * squad[i] for i in ids) <= budget
    for t in set(team.values()):
        prob += pulp.lpSum(squad[i] for i in ids if team[i] == t) <= MAX_PER_CLUB

    # Starting XI: exactly 11 in a legal formation, exactly one captain.
    prob += pulp.lpSum(start[i] for i in ids) == 11
    for p in SQUAD_QUOTA:
        starters_p = pulp.lpSum(start[i] for i in ids if pos[i] == p)
        prob += starters_p >= XI_MIN[p]
        prob += starters_p <= XI_MAX[p]
    prob += pulp.lpSum(cap[i] for i in ids) == 1

    # Forced picks. Useful for asking what a player actually costs you: solve
    # once without them and once with, and compare the objective.
    if must_include:
        for i in must_include:
            if i in xpv:
                prob += squad[i] == 1
                if must_start:
                    prob += start[i] == 1

    # Transfers: cap how far the new squad may drift from the current one.
    if current is not None and max_changes is not None:
        held = [i for i in current if i in xpv]
        prob += pulp.lpSum(1 - squad[i] for i in held) <= max_changes

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"Solver status: {pulp.LpStatus[prob.status]}")

    out = df.copy()
    out["in_squad"] = [squad[i].value() for i in ids]
    out["starter"] = [start[i].value() for i in ids]
    out["captain"] = [cap[i].value() for i in ids]
    return out[out["in_squad"] > 0.5].copy()


# --------------------------------------------------------------------------- #
# Presentation
# --------------------------------------------------------------------------- #
def show(squad, budget=100.0, teams=None):
    starters = squad[squad["starter"] > 0.5]
    bench = squad[squad["starter"] < 0.5]

    cap_id = squad[squad["captain"] > 0.5].index[0]
    vice_id = starters.drop(cap_id).sort_values("xp", ascending=False).index[0]

    club = {}
    if teams is not None:
        club = teams.set_index("id")["short_name"].to_dict()

    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}

    def line(r):
        tag = " (C)" if r.name == cap_id else " (VC)" if r.name == vice_id else ""
        c = club.get(r.get("team_id"), "")
        return (f"    {str(r['web_name'])[:18]:<18} {r['pos']:<3} {c:<4} "
                f"{r['cost']:>5.1f}m  xp {r['xp']:>5.2f}{tag}")

    n = {p: int((starters["pos"] == p).sum()) for p in ["DEF", "MID", "FWD"]}

    print("\n" + "=" * 52)
    print(f"  STARTING XI   ({n['DEF']}-{n['MID']}-{n['FWD']})")
    print("=" * 52)
    for _, r in starters.sort_values("pos", key=lambda s: s.map(order)).iterrows():
        print(line(r))

    print("-" * 52)
    print("  BENCH")
    for _, r in bench.sort_values("pos", key=lambda s: s.map(order)).iterrows():
        print(line(r))

    cost = squad["cost"].sum()
    pts = starters["xp"].sum() + starters.loc[cap_id, "xp"]
    print("=" * 52)
    print(f"  Squad cost:       {cost:.1f}m   (bank {budget - cost:.1f}m)")
    print(f"  Projected points: {pts:.1f}  (captain doubled)")
    print("=" * 52 + "\n")


# --------------------------------------------------------------------------- #
def main():
    # Windows consoles default to cp1252, which cannot encode names like
    # "Vlahovic" or "Odegaard". Replace rather than crash on the last line.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description="Optimal FPL squad picker.")
    ap.add_argument("--horizon", type=int, default=1,
                    help="number of upcoming gameweeks to score over (default 1)")
    ap.add_argument("--budget", type=float, default=100.0,
                    help="squad budget in £m (default 100)")
    ap.add_argument("--model", "--objective", dest="model", default="ep",
                    choices=sorted(fm.MODELS),
                    help="scoring model (default: ep, which backtests best)")
    ap.add_argument("--compare", action="store_true",
                    help="show the squad each model would pick")
    ap.add_argument("--snapshot", metavar="SEASON",
                    help="run offline on a season snapshot, e.g. 2025-26")
    ap.add_argument("--bench-weight", type=float, default=BENCH_WEIGHT,
                    help="how much a bench slot is worth vs a starting one")
    ap.add_argument("--ep-blend", type=float, default=None, metavar="W",
                    help="v2 only: how far to shrink toward FPL's own estimate "
                         "(0=ignore it, 1=lean on it). Backtests best near 1.0 "
                         "in-season. Use 0 pre-season, when ep_next is capped "
                         "at 4.0 and flattens the premiums.")
    ap.add_argument("--lineups", nargs="?", const="scrape", metavar="SRC",
                    help="fold in predicted lineups: 'scrape' for the live "
                         "source, or a path to a CSV of web_name,role")
    ap.add_argument("--confidence", type=float, default=0.85,
                    help="how far to trust the lineup source (0-1)")
    ap.add_argument("--save", metavar="CSV", help="write the chosen squad to CSV")
    args = ap.parse_args()

    if args.snapshot:
        print(f"Loading snapshot {args.snapshot} ...", file=sys.stderr)
        players, teams, fixtures = fd.load_snapshot(args.snapshot)
    else:
        print("Fetching live FPL data ...", file=sys.stderr)
        players, teams, fixtures = fd.load_live()

    extra = {} if args.ep_blend is None else {"ep_blend": args.ep_blend}

    lineups = None
    if args.lineups:
        import fpl_lineups as fl
        if args.lineups == "scrape":
            print("Fetching predicted lineups ...", file=sys.stderr)
            lineups = fl.match_to_fpl(fl.fetch_predicted_lineups(), players, teams)
        else:
            lineups = fl.match_to_fpl(fl.from_csv(args.lineups, players)
                                      .assign(team=""), players, teams)                 if "team" not in fl.from_csv(args.lineups, players).columns                 else fl.from_csv(args.lineups, players)

    models = sorted(fm.MODELS) if args.compare else [args.model]
    for m in models:
        scored = xp(players, teams, fixtures, args.horizon, m, **extra)
        if lineups is not None:
            import fpl_lineups as fl
            scored = fl.apply_lineups(scored, lineups, confidence=args.confidence)
            scored["xp"] = fm.score(scored, m, **extra)
        squad = optimise(scored, args.budget, bench_weight=args.bench_weight)
        if args.compare:
            print(f"\n### model: {m}")
        show(squad, args.budget, teams)

        if args.save and m == args.model:
            cols = ["web_name", "pos", "cost", "xp", "starter", "captain"]
            squad[cols].to_csv(args.save, index=False)
            print(f"Saved squad to {args.save}")


if __name__ == "__main__":
    main()
