#!/usr/bin/env python3
"""
FPL Mini-League
===============
Winning a mini-league is a different problem from maximising expected points,
and it is worth being precise about why.

Your rank depends on your score minus the field's. Write the field's exposure
to a player as their *effective ownership* -- the share of rivals who own them,
plus the share who captain them:

    EO = ownership% + captain%          (so a heavily captained pick exceeds 100%)

Your points relative to the field from one player are (m - EO) * P, where m is
your own multiplier: 0 if you don't own them, 1 if you do, 2 if you captain.

Here is the trap. Summed over a squad, E[your points - field points] differs
from E[your points] only by a constant that does not depend on your picks. So
maximising *expected* relative points has exactly the same optimum as
maximising expected points -- effective ownership cancels out entirely.

Ownership therefore cannot matter through the mean. It matters through the
*variance*, and only the full distribution reveals it:

  - owning a high-EO player moves you with the field: less relative variance
  - owning a differential moves you against it: more relative variance

To win one week among N rivals you need P(finish top), not the best average.
That is what this module estimates, by simulating player scores and rival
squads rather than reasoning about means.
"""

import numpy as np
import pandas as pd

API_LEAGUE = "https://fantasy.premierleague.com/api/leagues-classic/{}/standings/"
API_ENTRY_PICKS = "https://fantasy.premierleague.com/api/entry/{}/event/{}/picks/"

# Typical shape of a real FPL starting XI, used when synthesising rival squads.
RIVAL_SHAPE = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}

# Fraction of a player's ownership that also captains them. The armband
# concentrates far more heavily than ownership does, so the most-owned premium
# carries an effective ownership well above 100%.
CAPTAIN_CONCENTRATION = 0.6


# --------------------------------------------------------------------------- #
# Ownership
# --------------------------------------------------------------------------- #
def effective_ownership(feat, players=None, captain_share=None):
    """Estimate EO for every player, as a multiplier (1.0 == 100%).

    With no live league data we fall back to global ownership, assuming the
    armband concentrates on the highest-scoring owned assets.
    """
    own = pd.to_numeric(feat.get("own"), errors="coerce").fillna(0.0) / 100.0
    if captain_share is None:
        # Captaincy piles onto the few highest-xp premiums rather than spreading
        # evenly across everyone owned.
        weight = feat["xp"].clip(lower=0) ** 3
        weight = weight * own
        share = weight / weight.sum() if weight.sum() > 0 else weight
        captain_share = share * CAPTAIN_CONCENTRATION
    return own + captain_share


def fetch_league(league_id, page=1):
    """Members of a classic mini-league.

    Before the first gameweek completes, `standings` is empty and everyone sits
    in `new_entries` instead -- so read both, or a pre-season league looks
    deserted.
    """
    import requests
    r = requests.get(API_LEAGUE.format(league_id), params={"page_standings": page},
                     timeout=20)
    r.raise_for_status()
    data = r.json()

    members = pd.DataFrame(data["standings"]["results"])
    if members.empty:
        members = pd.DataFrame(data.get("new_entries", {}).get("results", []))
        if not members.empty:
            members["player_name"] = (members["player_first_name"] + " "
                                      + members["player_last_name"])
            members["total"] = 0
    return members, data["league"]["name"]


def find_entry(league_id, team_name):
    """Look up a manager's entry id by their team name."""
    members, name = fetch_league(league_id)
    hit = members[members["entry_name"].astype(str).str.strip().str.lower()
                  == str(team_name).strip().lower()]
    if hit.empty:
        raise LookupError(f"no team named {team_name!r} in {name!r}")
    return int(hit.iloc[0]["entry"]), name, len(members)


def fetch_picks(entry_id, gw):
    """One rival's actual picks. Only visible once the deadline has passed."""
    import requests
    r = requests.get(API_ENTRY_PICKS.format(entry_id, gw), timeout=20)
    if r.status_code != 200:
        return None
    return pd.DataFrame(r.json()["picks"])


def league_ownership(league_id, gw, feat):
    """Real effective ownership measured across an actual mini-league.

    Returns None before the deadline, when picks are still hidden.
    """
    standings, name = fetch_league(league_id)
    own = pd.Series(0.0, index=feat.index)
    cap = pd.Series(0.0, index=feat.index)
    n = 0
    for entry in standings["entry"]:
        picks = fetch_picks(entry, gw)
        if picks is None:
            continue
        n += 1
        starters = picks[picks["multiplier"] > 0]
        own[own.index.isin(starters["element"])] += 1
        capt = picks[picks["multiplier"] >= 2]["element"]
        cap[cap.index.isin(capt)] += 1
    if n == 0:
        return None, name, 0
    return (own + cap) / n, name, n


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_points(feat, n_sims=4000, seed=0):
    """Draw a distribution of gameweek scores for every player.

    Built from the same scoring rules as the v2 model, but sampling each
    component instead of taking its expectation -- which is the whole point,
    since rank depends on the tail and the mean cannot see it.
    """
    rng = np.random.default_rng(seed)
    n = len(feat)
    pos = feat["pos"].to_numpy()
    mins = feat["exp_mins"].to_numpy(dtype=float)
    share = mins / 90.0
    fmult = feat["fmult"].to_numpy(dtype=float)
    n_fix = feat["n_fix"].to_numpy(dtype=float)

    # Did they play, and did they last the hour?
    p_play = np.clip(mins / 30.0, 0, 1)
    p_60 = np.clip(feat["p60"].to_numpy(dtype=float), 0, 1)
    played = rng.random((n_sims, n)) < p_play
    hour = rng.random((n_sims, n)) < p_60
    pts = played * 1.0 + hour * 1.0

    goal_pts = pd.Series(pos).map({"GK": 6, "DEF": 6, "MID": 5, "FWD": 4}).to_numpy(float)
    cs_pts = pd.Series(pos).map({"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}).to_numpy(float)

    goals = rng.poisson(np.maximum(feat["xg90"].to_numpy(float) * share * fmult, 0),
                        size=(n_sims, n))
    assists = rng.poisson(np.maximum(feat["xa90"].to_numpy(float) * share * fmult, 0),
                          size=(n_sims, n))
    pts += goals * goal_pts + assists * 3.0

    lam = feat["xgc90"].to_numpy(float) / np.where(fmult > 0, fmult, 1.0)
    conceded = rng.poisson(np.maximum(lam, 0), size=(n_sims, n))
    pts += (conceded == 0) * cs_pts * hour
    concedes = np.isin(pos, ["GK", "DEF"])
    pts -= (conceded // 2) * concedes * hour

    # Defensive contribution, and bonus as a rough BPS threshold.
    dc_rate = feat["defcon90"].to_numpy(float) * share
    thr = pd.Series(pos).map({"DEF": 10, "MID": 12, "FWD": 12}).to_numpy(float)
    thr = np.where(np.isnan(thr), 1e9, thr)
    pts += (rng.poisson(np.maximum(dc_rate, 0), size=(n_sims, n)) >= thr) * 2.0

    bps = rng.poisson(np.maximum(feat["bps90"].to_numpy(float) * share, 0),
                      size=(n_sims, n))
    pts += np.clip((bps - 18) / 9.0, 0, 3)

    pts *= np.maximum(n_fix, 0)
    return np.maximum(pts, 0)


def sample_rival_squads(feat, eo, n_rivals, rng):
    """Synthesise plausible rival XIs by drawing from ownership.

    An approximation of the field, used when real picks aren't available --
    before a deadline nobody's team is public.
    """
    weights = np.clip(eo.to_numpy(dtype=float), 1e-6, None)
    idx = np.arange(len(feat))
    pos = feat["pos"].to_numpy()
    squads = []
    for _ in range(n_rivals):
        chosen = []
        for p, k in RIVAL_SHAPE.items():
            pool = idx[pos == p]
            if len(pool) < k:
                continue
            w = weights[pool] / weights[pool].sum()
            chosen.extend(rng.choice(pool, size=k, replace=False, p=w))
        chosen = np.array(chosen)
        # Rivals captain the highest-owned player they hold.
        cap = chosen[np.argmax(weights[chosen])]
        squads.append((chosen, cap))
    return squads


def p_win(feat, your_xi, your_cap, eo, n_rivals=15, n_sims=4000, seed=0):
    """Probability your XI outscores every rival in the gameweek.

    Ties count as a shared win, which is the honest treatment for a one-week
    contest that can genuinely end level.
    """
    rng = np.random.default_rng(seed)
    sims = simulate_points(feat, n_sims=n_sims, seed=seed)

    pos_of = {e: i for i, e in enumerate(feat.index)}
    mine = np.array([pos_of[e] for e in your_xi])
    my_score = sims[:, mine].sum(axis=1) + sims[:, pos_of[your_cap]]

    rivals = sample_rival_squads(feat, eo, n_rivals, rng)
    rival_scores = np.empty((n_sims, len(rivals)))
    for j, (sq, cap) in enumerate(rivals):
        rival_scores[:, j] = sims[:, sq].sum(axis=1) + sims[:, cap]

    best = rival_scores.max(axis=1)
    wins = (my_score > best).mean() + 0.5 * (my_score == best).mean()
    return {
        "p_win": float(wins),
        "mean": float(my_score.mean()),
        "p10": float(np.percentile(my_score, 10)),
        "p90": float(np.percentile(my_score, 90)),
        "sd": float(my_score.std()),
        "field_mean": float(rival_scores.mean()),
    }


# --------------------------------------------------------------------------- #
def main():
    import argparse
    import fpl_data as fd
    import fpl_optimizer as fo

    ap = argparse.ArgumentParser(description="Optimise for winning your mini-league.")
    ap.add_argument("--league", type=int, required=True, help="classic league id")
    ap.add_argument("--team", default=None, help="your team name, e.g. negxG")
    ap.add_argument("--gw", type=int, default=None, help="gameweek (default: next)")
    ap.add_argument("--model", default="v2")
    ap.add_argument("--ep-blend", type=float, default=0.0)
    ap.add_argument("--sims", type=int, default=8000)
    args = ap.parse_args()

    members, name = fetch_league(args.league)
    rivals = max(len(members) - 1, 1)
    print(f"League {name!r}: {len(members)} managers -> {rivals} rivals")

    players, teams, fixtures = fd.load_live()
    gw = args.gw or fd.next_gameweek()
    feat = fo.xp(players, teams, fixtures, 1, args.model, ep_blend=args.ep_blend)
    feat["own"] = pd.to_numeric(players.set_index("id")["selected_by_percent"],
                                errors="coerce").reindex(feat.index)

    # Real ownership if the deadline has passed, global ownership if not.
    real, _, n = league_ownership(args.league, gw, feat)
    if real is not None:
        print(f"Using REAL effective ownership from {n} rival squads (GW{gw}).")
        eo = real
    else:
        print(f"GW{gw} picks are not public yet -- falling back to global ownership.")
        eo = effective_ownership(feat)

    squad = fo.optimise(feat, 100.0)
    xi = list(squad[squad["starter"] > 0.5].index)
    fo.show(squad, 100.0, teams)

    print(f"  {'captain':<18}{'P(win)':>9}{'mean':>8}{'p90':>7}{'EO':>7}")
    for cid, r in squad[squad["starter"] > 0.5].nlargest(5, "xp").iterrows():
        res = p_win(feat, xi, cid, eo, n_rivals=rivals, n_sims=args.sims, seed=21)
        print(f"  {str(r['web_name'])[:16]:<18}{res['p_win']:>8.1%}"
              f"{res['mean']:>8.1f}{res['p90']:>7.0f}{eo[cid] * 100:>6.0f}%")
    print("\n  Note: before a deadline, rivals are synthesised from global ownership")
    print("  and are weaker than real managers, so absolute P(win) is optimistic.")
    print("  Compare options against each other, not against the raw number.\n")


if __name__ == "__main__":
    main()
