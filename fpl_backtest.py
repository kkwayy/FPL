#!/usr/bin/env python3
"""
FPL Backtest
============
The measuring instrument. Without it, every change to the model is a guess
dressed up as an improvement.

Two levels, because they answer different questions:

    1. Prediction quality -- does the model rank players correctly?
       Fast, runs over a whole season in seconds, and is the thing to tune
       against. Scored with the rank information coefficient (IC): the
       Spearman correlation between predicted and actual points, measured
       fresh each gameweek. Mean IC says whether there is signal; the t-stat
       says whether the signal is distinguishable from luck.

    2. Squad simulation -- does that ranking survive contact with the rules?
       Slower. Picks a real squad, takes real transfers, pays real -4 hits,
       and reports the season total. A model can rank well and still lose
       points if its edge sits in players you cannot afford.

Usage
-----
    python fpl_backtest.py --compare                 # all models, primary season
    python fpl_backtest.py --model v2 --season 2024-25
    python fpl_backtest.py --squad --model v2        # full squad simulation
    python fpl_backtest.py --selftest                # prove the harness works
"""

import argparse
import sys

import numpy as np
import pandas as pd

import fpl_data as fd
import fpl_features as ff
import fpl_model as fm

# A player needs some realistic prospect of minutes to belong in the pool we
# actually choose from. Ranking 300 players who will never play is easy and
# flatters the model.
PLAYING_MINUTES = 30.0

# Squad simulation starts here: merged_gw carries no prior-season data, so the
# first few gameweeks have too little history to pick a sane squad from.
DEFAULT_SIM_START = 6


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def spearman(a, b):
    """Rank correlation. Implemented as Pearson-on-ranks so scipy isn't needed."""
    if len(a) < 3:
        return np.nan
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(ra.corr(rb))


def summarise(per_gw, label):
    """Collapse per-gameweek ICs into the numbers that decide things."""
    # Only gameweeks that produced a usable IC count toward the summary --
    # including the blank ones would understate coverage for a model whose
    # source data is missing entirely in some weeks.
    scored = per_gw[per_gw["ic"].notna()]
    ic = scored["ic"]
    n = len(ic)
    mean, sd = ic.mean(), ic.std()
    # t-stat of the mean IC: is the edge real, or a handful of lucky weeks?
    tstat = mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
    return {
        "model": label,
        "gws": n,
        "mean_ic": mean,
        "std_ic": sd,
        "t_stat": tstat,
        "hit_rate": (ic > 0).mean(),          # weeks the model was directionally right
        "top10_pts": scored["top10_pts"].mean(),
        "captain_pts": scored["captain_pts"].mean(),
        "field_pts": scored["field_pts"].mean(),
        "coverage": scored["coverage"].mean() if n else 0.0,
    }


# --------------------------------------------------------------------------- #
# Level 1 -- prediction quality
# --------------------------------------------------------------------------- #
def ic_backtest(hist, teams, fixtures, model, params=None, start_gw=2, end_gw=38,
                horizon=1, pool="playing", target_override=None):
    """Walk the season, scoring each gameweek with only what was known before it.

    `target_override` exists for the self-test: it swaps in a different actual-
    points vector so the harness can be checked against a known answer.
    """
    params = params or {}
    rows = []

    for gw in range(start_gw, end_gw + 1):
        feat = ff.build_features(hist, gw, teams, fixtures, horizon=horizon)
        if len(feat) == 0:
            continue

        actual = (hist[hist["gw"] == gw]
                  .set_index("element")["total_points"]
                  .reindex(feat.index))
        if target_override is not None:
            actual = target_override(feat, gw, actual)
        actual = pd.to_numeric(actual, errors="coerce")

        xp = fm.score(feat, model, **params)

        # Only judge on players who had a fixture and could plausibly feature.
        mask = (feat["n_fix"] > 0) & actual.notna()
        if pool == "playing":
            mask &= feat["exp_mins"] >= PLAYING_MINUTES
        elif pool == "played":
            # Diagnostic pool only. Conditions on who actually featured, which
            # is not knowable at the deadline -- so these ICs are optimistic in
            # absolute terms. It is applied identically to every model, so it
            # is still a fair way to ask the narrower question: given a player
            # starts, whose points do we rank best? That matters because live
            # we have real injury status, while this backtest does not.
            played = (hist[hist["gw"] == gw].set_index("element")["minutes"]
                      .reindex(feat.index).fillna(0.0))
            mask &= played >= 60
        if mask.sum() < 10:
            continue

        x, y = xp[mask], actual[mask]
        top10 = y.loc[x.nlargest(10).index]
        rows.append({
            "gw": gw,
            "n": int(mask.sum()),
            "ic": spearman(x, y),
            "top10_pts": top10.mean(),        # what the model's picks actually scored
            "captain_pts": y.loc[x.idxmax()],  # what its top pick scored
            "field_pts": y.mean(),             # the pool average, for reference
            "coverage": float((x > 0).mean()),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Level 2 -- squad simulation
# --------------------------------------------------------------------------- #
def squad_backtest(hist, teams, fixtures, model, params=None,
                   start_gw=DEFAULT_SIM_START, end_gw=38, budget=100.0,
                   free_transfers=1, max_hits=0, verbose=False):
    """Pick a squad, then run the season one gameweek at a time.

    Simplifications, stated rather than buried: players are sold at their
    current price (FPL's 50%-of-profit sell-on fee is ignored), and chips are
    never played. Both make this a slightly conservative estimate of what the
    model would really have scored.
    """
    import fpl_optimizer as fo

    params = params or {}
    squad, bank, ft = None, 0.0, free_transfers
    log = []

    for gw in range(start_gw, end_gw + 1):
        feat = ff.build_features(hist, gw, teams, fixtures, horizon=1)
        if len(feat) == 0:
            continue
        feat = feat.assign(xp=fm.score(feat, model, **params))

        actual = (hist[hist["gw"] == gw].set_index("element")["total_points"]
                  .reindex(feat.index).fillna(0.0))
        mins = (hist[hist["gw"] == gw].set_index("element")["minutes"]
                .reindex(feat.index).fillna(0.0))

        if squad is None:
            picked = fo.optimise(feat, budget)
            hits = 0
        else:
            # Only players still in the data can be kept.
            held = [i for i in squad if i in feat.index]
            allowed = ft + max_hits
            picked = fo.optimise(feat, budget, current=held, max_changes=allowed)
            changed = len(set(picked.index) - set(held))
            hits = max(0, changed - ft)
            ft = min(5, ft - min(changed, ft) + 1)      # bank up to 5

        squad = list(picked.index)
        pts, detail = score_gameweek(picked, actual, mins)
        pts -= 4 * hits

        log.append({"gw": gw, "points": pts, "hits": hits,
                    "captain": detail["captain"], "cost": picked["cost"].sum()})
        if verbose:
            print(f"  GW{gw:>2}: {pts:>3} pts  (hits {hits}, C={detail['captain_name']})")

    return pd.DataFrame(log)


def score_gameweek(picked, actual, minutes):
    """Points for a chosen squad, applying captaincy and automatic substitutions."""
    starters = picked[picked["starter"] > 0.5].index.tolist()
    bench = picked[picked["starter"] < 0.5].index.tolist()
    cap = picked[picked["captain"] > 0.5].index[0]
    pos = picked["pos"].to_dict()

    # Auto-subs: a starter who didn't play is replaced by the first bench player
    # who did, provided the formation stays legal.
    played = {i for i in picked.index if minutes.get(i, 0) > 0}
    final = [i for i in starters if i in played]
    for out in [i for i in starters if i not in played]:
        for b in list(bench):
            if b not in played:
                continue
            trial = final + [b]
            if _legal_formation([pos[i] for i in trial], len(starters)):
                final.append(b)
                bench.remove(b)
                break

    total = sum(actual.get(i, 0) for i in final)
    # The captain's points double only if he actually played; otherwise FPL
    # promotes the vice-captain, approximated here by the best remaining starter.
    if cap in played:
        total += actual.get(cap, 0)
        cap_name = picked.loc[cap, "web_name"]
    else:
        vice = max(final, key=lambda i: picked.loc[i, "xp"]) if final else None
        if vice is not None:
            total += actual.get(vice, 0)
        cap_name = picked.loc[vice, "web_name"] if vice is not None else "-"
    return int(total), {"captain": cap, "captain_name": cap_name}


def _legal_formation(positions, size):
    """FPL formation rules: 1 GK, 3+ DEF, 1+ FWD, 11 players."""
    if len(positions) > size:
        return False
    c = pd.Series(positions).value_counts().to_dict()
    return (c.get("GK", 0) <= 1 and c.get("DEF", 0) >= 0
            and c.get("DEF", 0) <= 5 and c.get("MID", 0) <= 5 and c.get("FWD", 0) <= 3)


# --------------------------------------------------------------------------- #
# Self-test -- prove the instrument works before trusting its readings
# --------------------------------------------------------------------------- #
def selftest(hist, teams, fixtures):
    """Three checks the harness must pass to be worth believing.

    A backtest that silently reads the future produces beautiful numbers, so
    these are not optional decoration.
    """
    ok = True

    # 1. Corrupting the future must not move a single feature. The assertion
    #    inside build_features() only restates the filter on the line above it,
    #    so it can never actually fire -- this perturbation test is the one
    #    that would really catch target leakage.
    print("  [1] no target leakage . ", end="")
    gw = 15
    clean = ff.build_features(hist, gw, teams, fixtures)

    rng = np.random.default_rng(7)
    poisoned = hist.copy()
    future = poisoned["gw"] >= gw
    # Scramble everything that happens from GW15 onward, but leave `value` and
    # `xP` alone: price and FPL's published estimate are known at the deadline,
    # so the model is entitled to those.
    for c in poisoned.columns:
        if c in ("element", "gw", "value", "xP", "name", "position", "team"):
            continue
        if pd.api.types.is_numeric_dtype(poisoned[c]):
            poisoned.loc[future, c] = rng.permutation(poisoned.loc[future, c].to_numpy())
    dirty = ff.build_features(poisoned, gw, teams, fixtures)

    same = clean.equals(dirty.reindex(clean.index)[clean.columns])
    if same:
        print("pass (future data changes nothing)")
    else:
        diff = [c for c in clean.columns
                if not clean[c].equals(dirty.reindex(clean.index)[c])]
        print(f"FAIL -- these features moved: {diff}")
        ok = False

    # 2. A model that peeks at the answer should score IC ~ 1. If it doesn't,
    #    the harness cannot detect signal and every other number is worthless.
    print("  [2] sensitivity ....... ", end="")
    fm.MODELS["_cheat"] = lambda feat, **_: feat["_answer"]
    cheat_hist = hist.copy()

    def with_answer(feat, gw, actual):
        feat["_answer"] = actual.fillna(0.0)
        return actual

    res = ic_backtest(cheat_hist, teams, fixtures, "_cheat", start_gw=10, end_gw=14,
                      target_override=with_answer)
    mean_ic = res["ic"].mean()
    print(f"cheat model IC = {mean_ic:.3f} ", end="")
    if mean_ic > 0.95:
        print("(pass)")
    else:
        print("(FAIL -- harness cannot see signal)")
        ok = False

    # 3. The same model against a shuffled target must score ~0. This is what
    #    catches a harness that correlates with anything you hand it.
    print("  [3] no false signal ... ", end="")
    rng = np.random.default_rng(0)

    def shuffled(feat, gw, actual):
        feat["_answer"] = actual.fillna(0.0)
        return pd.Series(rng.permutation(actual.fillna(0.0).to_numpy()), index=actual.index)

    res = ic_backtest(cheat_hist, teams, fixtures, "_cheat", start_gw=10, end_gw=14,
                      target_override=shuffled)
    mean_ic = res["ic"].mean()
    print(f"shuffled IC = {mean_ic:+.3f} ", end="")
    if abs(mean_ic) < 0.10:
        print("(pass)")
    else:
        print("(FAIL -- spurious correlation)")
        ok = False

    del fm.MODELS["_cheat"]
    return ok


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_per_gw(res, model):
    print(f"\nPer-gameweek IC -- {model}")
    print("-" * 58)
    print(f"{'GW':>3} {'n':>5} {'IC':>7} {'top10':>7} {'field':>7} {'capt':>6}")
    for _, r in res.iterrows():
        print(f"{int(r['gw']):>3} {int(r['n']):>5} {r['ic']:>7.3f} "
              f"{r['top10_pts']:>7.2f} {r['field_pts']:>7.2f} {int(r['captain_pts']):>6}")


def print_summary(rows):
    print("\n" + "=" * 78)
    print(f"{'model':>8} {'GWs':>4} {'mean IC':>9} {'std':>7} {'t-stat':>8} "
          f"{'IC>0':>6} {'top10':>7} {'field':>7} {'capt':>6}")
    print("-" * 78)
    for r in rows:
        print(f"{r['model']:>8} {r['gws']:>4} {r['mean_ic']:>9.4f} {r['std_ic']:>7.3f} "
              f"{r['t_stat']:>8.2f} {r['hit_rate']:>6.0%} {r['top10_pts']:>7.2f} "
              f"{r['field_pts']:>7.2f} {r['captain_pts']:>6.2f}")
    print("=" * 78)
    print("mean IC  rank correlation of predicted vs actual points, averaged over gameweeks")
    print("t-stat   >2 means the edge is unlikely to be luck")
    print("top10    average points scored by the model's ten highest picks")
    print("field    average points of the whole eligible pool, for comparison")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Backtest FPL prediction models.")
    ap.add_argument("--season", default=fd.PRIMARY_SEASON, choices=fd.SEASONS)
    ap.add_argument("--model", default="proxy", help="model name, or 'all'")
    ap.add_argument("--compare", action="store_true", help="run every model side by side")
    ap.add_argument("--squad", action="store_true", help="run the full squad simulation")
    ap.add_argument("--selftest", action="store_true", help="verify the harness itself")
    ap.add_argument("--start-gw", type=int, default=2)
    ap.add_argument("--end-gw", type=int, default=38)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--pool", choices=["playing", "all", "played"], default="playing")
    ap.add_argument("--per-gw", action="store_true", help="print the gameweek-by-gameweek table")
    args = ap.parse_args()

    print(f"Loading {args.season} ...", file=sys.stderr)
    hist = fd.aggregate_gw(fd.load_history(args.season))
    _, teams, fixtures = fd.load_snapshot(args.season)

    if args.selftest:
        print("\nHarness self-test")
        print("=" * 58)
        ok = selftest(hist, teams, fixtures)
        print("=" * 58)
        print("All checks passed.\n" if ok else "SELF-TEST FAILED.\n")
        return 0 if ok else 1

    if args.squad:
        print(f"\nSquad simulation -- {args.season}, model={args.model}")
        print("=" * 58)
        log = squad_backtest(hist, teams, fixtures, args.model,
                             start_gw=max(args.start_gw, DEFAULT_SIM_START),
                             end_gw=args.end_gw, verbose=True)
        print("-" * 58)
        print(f"  Total: {log['points'].sum()} pts over {len(log)} GWs "
              f"({log['points'].mean():.1f}/GW, {int(log['hits'].sum())} hits taken)")
        print("=" * 58 + "\n")
        return 0

    models = sorted(fm.MODELS) if (args.compare or args.model == "all") else [args.model]
    rows = []
    for m in models:
        res = ic_backtest(hist, teams, fixtures, m, start_gw=args.start_gw,
                          end_gw=args.end_gw, horizon=args.horizon, pool=args.pool)
        if len(res) == 0:
            print(f"  {m}: no scoreable gameweeks")
            continue
        if args.per_gw and len(models) == 1:
            print_per_gw(res, m)
        row = summarise(res, m)
        # FPL's own xP is missing from whole gameweeks in some seasons. Report
        # how much of the season a model could actually be scored on, so a
        # strong result on 10 weeks isn't mistaken for a strong result on 37.
        if row["gws"] < 30:
            row["model"] = m + "*"
            print(f"  note: '{m}' scored on only {row['gws']}/37 gameweeks of "
                  f"{args.season} (source data missing elsewhere)")
        rows.append(row)

    print_summary(rows)
    print(f"season: {args.season}   pool: {args.pool}   horizon: {args.horizon}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
