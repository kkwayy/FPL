#!/usr/bin/env python3
"""
Pick Team
=========
The pre-deadline run. Re-scrapes predicted lineups, rebuilds the squad, ranks
captains by probability of winning your mini-league, and shows what changed
since last time.

Run it late. Fantasy Football Scout revises its predicted XIs after each club's
pre-match press conference, so an early scrape is a draft -- this script counts
how many clubs are still marked "further updates to follow" and tells you
whether the data is worth acting on yet.

    python pick_team.py                      # default confidence
    python pick_team.py --confidence 0.5     # trust the lineups less
    python pick_team.py --no-lineups         # history only
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

import fpl_data as fd
import fpl_league as flg
import fpl_lineups as fl
import fpl_model as fm
import fpl_optimizer as fo

# Display times in the timezone you actually read the deadline in. Kenya is
# UTC+3 year-round with no daylight saving, so a fixed offset is exact and
# avoids depending on a system tz database that Windows does not ship.
LOCAL_TZ = dt.timezone(dt.timedelta(hours=3), "EAT")

LEAGUE_ID = 1307403          # "Asimba's open"
TEAM_NAME = "negxG"
STATE = Path(__file__).parent / "data" / "last_squad.json"
POS_ORDER = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}


def deadline_info():
    """Next gameweek's deadline, and how long you have left."""
    import requests
    boot = requests.get(fd.API_BOOTSTRAP, timeout=20).json()
    ev = next((e for e in boot["events"] if e.get("is_next")), None)
    if ev is None:
        ev = next((e for e in boot["events"] if not e.get("finished")), None)
    if ev is None:
        return None, None, None
    when = dt.datetime.fromisoformat(ev["deadline_time"].replace("Z", "+00:00"))
    return ev["id"], when, when - dt.datetime.now(dt.timezone.utc)


def lineup_readiness():
    """How many clubs have published post-press-conference lineups."""
    import requests
    from bs4 import BeautifulSoup
    html = requests.get(fl.FFS_URL, headers={"User-Agent": fl.USER_AGENT}, timeout=25).text
    soup = BeautifulSoup(html, "lxml")
    pending, ready = [], []
    for block in soup.select("li.team-news-item"):
        node = block.select_one(".story-wrap")
        if node is None:
            continue
        team = node.get_text(" ", strip=True).split("Next Match")[0].strip()
        text = block.get_text(" ", strip=True).lower()
        awaiting = "further updates to follow" in text or "press conference" in text
        (pending if awaiting else ready).append(team)
    return html, pending, ready


def render(squad, cap_id, label):
    st = squad[squad["starter"] > 0.5]
    bn = squad[squad["starter"] < 0.5]
    n = {p: int((st["pos"] == p).sum()) for p in ["DEF", "MID", "FWD"]}
    print(f"\n  {label}   {n['DEF']}-{n['MID']}-{n['FWD']}   "
          f"£{squad['cost'].sum():.1f}m")
    print(f"  {'':<4}{'player':<16}{'club':<6}{'£m':>6}{'own':>7}{'xp':>7}")
    for _, r in st.sort_values("pos", key=lambda c: c.map(POS_ORDER)).iterrows():
        mark = " (C)" if r.name == cap_id else ""
        print(f"  {r['pos']:<4}{str(r['web_name'])[:15]:<16}{r['club']:<6}"
              f"{r['cost']:>6.1f}{r['own']:>6.1f}%{r['xp']:>7.2f}{mark}")
    gk = bn[bn["pos"] == "GK"]
    rest = bn[bn["pos"] != "GK"].sort_values("xp", ascending=False)
    print("  bench: " + ", ".join(f"{r['web_name']} ({r['club']})"
                                  for _, r in pd.concat([gk, rest]).iterrows()))


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description="Pre-deadline team picker.")
    ap.add_argument("--confidence", type=float, default=0.85)
    ap.add_argument("--model", default="v2")
    ap.add_argument("--ep-blend", type=float, default=0.0)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--no-lineups", action="store_true")
    ap.add_argument("--sims", type=int, default=10000)
    args = ap.parse_args()

    gw, when, left = deadline_info()
    print("=" * 66)
    if when is not None:
        local = when.astimezone(LOCAL_TZ)
        now = dt.datetime.now(LOCAL_TZ)
        hrs = left.total_seconds() / 3600
        print(f"  GW{gw} deadline  {local:%a %d %b %H:%M} EAT "
              f"({when:%H:%M} UTC)")
        print(f"  now            {now:%a %d %b %H:%M} EAT"
              f"   -> {hrs:.1f}h remaining")
        if hrs < 0:
            print("  !! DEADLINE HAS PASSED -- this is for the following gameweek")
        elif hrs > 6:
            print(f"  EARLY. Press conferences land in the final hours. Best window is")
            print(f"  {(local - dt.timedelta(hours=2)):%H:%M}-"
                  f"{(local - dt.timedelta(hours=1)):%H:%M} EAT; re-run then.")
        elif hrs < 0.5:
            print("  !! CUTTING IT FINE -- under 30 minutes. Enter the team now.")
        else:
            print("  GOOD WINDOW -- pressers should be in, still time to act.")
    print("=" * 66)

    players, teams, fixtures = fd.load_live()
    short = teams.set_index("id")["short_name"].to_dict()
    own = pd.to_numeric(players.set_index("id")["selected_by_percent"], errors="coerce")

    lineups, html = None, None
    if not args.no_lineups:
        html, pending, ready = lineup_readiness()
        total = len(pending) + len(ready)
        print(f"\n  Lineups finalised: {len(ready)}/{total} clubs")
        if pending:
            print(f"  Still awaiting press conferences: {', '.join(pending)}")
            if len(pending) > total / 3:
                print("  -> A lot is still provisional. Consider re-running later.")
        scraped = fl.fetch_predicted_lineups(html=html)
        lineups = fl.match_to_fpl(scraped, players, teams)

    feat = fo.xp(players, teams, fixtures, 1, args.model, ep_blend=args.ep_blend)
    if lineups is not None and len(lineups):
        feat = fl.apply_lineups(feat, lineups, confidence=args.confidence)
        feat["xp"] = fm.score(feat, args.model, ep_blend=args.ep_blend)
    feat["own"] = own.reindex(feat.index)
    feat["club"] = feat["team_id"].map(short)

    squad = fo.optimise(feat, args.budget)
    st = squad[squad["starter"] > 0.5]
    eo = flg.effective_ownership(feat)

    try:
        _, league_name, members = flg.find_entry(LEAGUE_ID, TEAM_NAME)
        rivals = max(members - 1, 1)
    except Exception:
        league_name, rivals = "(league unavailable)", 12

    print(f"\n  Captain ranked by P(win) -- {league_name}, {rivals} rivals")
    print(f"  {'':<18}{'P(win)':>9}{'xp':>7}{'EO':>7}{'p90':>7}")
    best = None
    for cid, r in st.nlargest(4, "xp").iterrows():
        res = flg.p_win(feat, list(st.index), cid, eo,
                        n_rivals=rivals, n_sims=args.sims, seed=7)
        print(f"  {str(r['web_name'])[:16]:<18}{res['p_win']:>8.1%}{r['xp']:>7.2f}"
              f"{eo[cid] * 100:>6.0f}%{res['p90']:>7.0f}")
        if best is None or res["p_win"] > best[1]["p_win"]:
            best = (cid, res)
    cap_id = best[0]

    render(squad, cap_id, f"SQUAD (confidence {args.confidence})")
    vice = st.drop(cap_id).nlargest(1, "xp")["web_name"].iloc[0]
    print(f"\n  CAPTAIN {st.loc[cap_id, 'web_name']}   VICE {vice}")
    print(f"  Projected {st['xp'].sum() + st.loc[cap_id, 'xp']:.1f} pts   "
          f"P(win) {best[1]['p_win']:.1%}")

    # What moved since the last run.
    names = set(squad["web_name"].astype(str))
    if STATE.exists():
        prev = set(json.loads(STATE.read_text(encoding="utf-8")).get("squad", []))
        gone, came = sorted(prev - names), sorted(names - prev)
        print("\n  Changes since last run:")
        print(f"    out: {', '.join(gone) if gone else 'none'}")
        print(f"    in : {', '.join(came) if came else 'none'}")
    else:
        print("\n  (no previous run saved -- this becomes the baseline)")

    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({
        "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gw": gw, "confidence": args.confidence,
        "captain": str(st.loc[cap_id, "web_name"]),
        "squad": sorted(names),
    }, indent=2), encoding="utf-8")
    print("=" * 66)


if __name__ == "__main__":
    main()
