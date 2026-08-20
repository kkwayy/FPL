#!/usr/bin/env python3
"""
FPL Lineups
===========
The one input measured to be worth having, and the only one this project
cannot derive for itself.

Backtesting put the headroom from perfect team news at **+0.28 IC**, with the
break-even against FPL's own estimate at only ~65% lineup accuracy. By
contrast, three attempts to squeeze more out of existing data -- a shorter
minutes window, a fitted ridge stack, and continuous team-strength ratings in
place of FDR -- all failed to beat the incumbent. The gap is information, not
modelling.

So this module is deliberately a thin adapter rather than a predictor. Point it
at whatever lineup source you have and it rewrites the minutes columns the
model reads:

    exp_mins   minutes expected in the fixture
    p60        probability of lasting the hour
    avail      probability of featuring at all

Two things worth knowing before wiring a provider in.

**"Actual" lineups are useless here.** Official XIs publish about an hour
before kick-off, but the FPL deadline falls 90 minutes before the *first*
match of the gameweek. Every official lineup therefore lands after you are
locked in. You need *predicted* lineups -- Sportmonks calls these
`expectedLineups`; most cheaper feeds only carry confirmed ones.

**A prediction is not a fact.** Feeds run 80-90% accurate on starters, so
`confidence` blends the prediction against the model's own history-based prior
rather than overwriting it. Setting confidence to 1.0 asserts certainty you do
not have.
"""

import re

import numpy as np
import pandas as pd

# Minutes a player is assumed to log given their predicted role.
ROLE_MINUTES = {
    "start": 85.0,     # a predicted starter who isn't rotated off early
    "doubt": 45.0,     # named but carrying a knock, or a rotation risk
    "bench": 15.0,     # likely a substitute appearance
    "out": 0.0,        # injured, suspended, or not in the squad
}

# How much of a game a predicted starter is expected to complete.
ROLE_P60 = {"start": 0.90, "doubt": 0.40, "bench": 0.08, "out": 0.0}

DEFAULT_CONFIDENCE = 0.85


# --------------------------------------------------------------------------- #
# Free source: FPL's own team news
# --------------------------------------------------------------------------- #
def from_fpl_news(players):
    """Derive roles from the official FPL `status` and `chance_of_playing`.

    Free, already in the bootstrap payload, and updated from club press
    conferences -- so it is the sensible floor before paying anyone. It knows
    who is *unavailable*, but says nothing about who is merely rotated, which
    is where a real lineup feed earns its money.
    """
    df = players.copy()
    chance = pd.to_numeric(df.get("chance_of_playing_next_round"), errors="coerce")
    status = df.get("status", pd.Series("a", index=df.index))

    # Only ever emit *negative* news. FPL's status "a" means "not injured", not
    # "will start" -- treating it as a role would tell the model that every
    # uninjured third-choice teenager is a nailed 85-minute starter, and the
    # optimiser would duly fill the squad with them. Players without news keep
    # whatever their match history implies.
    role = pd.Series(np.nan, index=df.index, dtype=object)
    role[status == "d"] = "doubt"
    role[status.isin(["i", "s", "u"])] = "out"
    role[chance.notna() & (chance > 25) & (chance < 75)] = "doubt"
    role[chance.notna() & (chance <= 25)] = "out"

    flagged = role.notna()
    return pd.DataFrame({"element": df.loc[flagged, "id"].values,
                         "role": role[flagged].values})


def from_csv(path, players=None):
    """Read predicted lineups from a CSV.

    Expects a `role` column (start/doubt/bench/out) plus either `element` (an
    FPL id) or `web_name`, which is resolved against the player list.
    """
    lineups = pd.read_csv(path)
    lineups["role"] = lineups["role"].astype(str).str.strip().str.lower()

    if "element" not in lineups.columns:
        if players is None:
            raise ValueError("need `players` to resolve web_name -> element id")
        names = players.drop_duplicates("web_name", keep=False)   # ambiguous names can't resolve
        key = names.set_index(names["web_name"].astype(str).str.lower())["id"]
        lineups["element"] = (lineups["web_name"].astype(str).str.lower().map(key))
        missing = lineups["element"].isna().sum()
        if missing:
            print(f"  warning: {missing} names did not match an FPL player")
        lineups = lineups.dropna(subset=["element"])

    lineups["element"] = lineups["element"].astype(int)
    return lineups[["element", "role"]]


# --------------------------------------------------------------------------- #
# Applying them
# --------------------------------------------------------------------------- #
def apply_lineups(feat, lineups, confidence=DEFAULT_CONFIDENCE):
    """Rewrite the minutes columns from predicted roles.

    Blends toward the prediction by `confidence` rather than replacing the
    prior outright, because a predicted XI is a probability call. Players the
    feed doesn't mention keep their history-based estimate untouched.
    """
    if lineups is None or len(lineups) == 0:
        return feat

    out = feat.copy()
    roles = lineups.drop_duplicates("element").set_index("element")["role"]
    roles = roles.reindex(out.index)
    known = roles.notna() & roles.isin(ROLE_MINUTES)

    if not known.any():
        return out

    w = float(np.clip(confidence, 0.0, 1.0))
    target_mins = roles.map(ROLE_MINUTES).astype(float)
    target_p60 = roles.map(ROLE_P60).astype(float)

    out.loc[known, "exp_mins"] = (
        w * target_mins[known] + (1 - w) * out.loc[known, "exp_mins"])
    out.loc[known, "p60"] = (
        w * target_p60[known] + (1 - w) * out.loc[known, "p60"])

    # Anyone ruled out is ruled out: no blending back toward a stale prior.
    ruled_out = known & (roles == "out")
    for col, val in (("exp_mins", 0.0), ("p60", 0.0), ("avail", 0.0)):
        out.loc[ruled_out, col] = val

    playing = known & (roles != "out")
    out.loc[playing, "avail"] = np.maximum(
        out.loc[playing, "avail"], np.where(roles[playing] == "start", 1.0, 0.75))
    return out


def coverage(feat, lineups):
    """How much of the pickable pool the feed actually covers."""
    if lineups is None or len(lineups) == 0:
        return {"players": 0, "share": 0.0, "starters": 0}
    roles = lineups.drop_duplicates("element").set_index("element")["role"]
    roles = roles.reindex(feat.index)
    known = roles.notna()
    return {
        "players": int(known.sum()),
        "share": float(known.mean()),
        "starters": int((roles == "start").sum()),
    }


# --------------------------------------------------------------------------- #
# Scraping a predicted-lineup source
# --------------------------------------------------------------------------- #
FFS_URL = "https://www.fantasyfootballscout.co.uk/team-news"

# Polite defaults. This page is public, server-rendered, and permitted by the
# site's robots.txt (User-agent: * / Disallow:, i.e. no restrictions). It is
# fetched once per gameweek, not polled -- keep it that way.
USER_AGENT = "Mozilla/5.0 (compatible; personal-FPL-tool/1.0)"

# Section headings on the page, mapped onto our role vocabulary.
HEADER_ROLES = {
    "out": "out",
    "banned": "out",
    "suspended": "out",
    "doubts": "doubt",
    "doubtful": "doubt",
}


# Letters NFKD will not decompose, because they are distinct letters rather
# than an accented base. Without these, "Odegaard" never matches "Ødegaard".
LETTER_FOLD = str.maketrans({
    "ø": "o", "Ø": "o", "æ": "ae", "Æ": "ae", "å": "a", "Å": "a",
    "ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "ð": "d", "Ð": "d",
    "ß": "ss", "þ": "th", "Þ": "th", "ı": "i", "œ": "oe", "Œ": "oe",
})


def _strip_accents(text):
    import unicodedata
    folded = str(text).translate(LETTER_FOLD)
    return "".join(c for c in unicodedata.normalize("NFKD", folded)
                   if not unicodedata.combining(c))


def _norm(text):
    """Casefold, drop accents and punctuation -- so 'Gabriel Magalhães'
    and 'Gabriel Magalhaes' compare equal."""
    t = _strip_accents(text).lower().replace("-", " ").replace("'", "")
    t = "".join(ch for ch in t if ch.isalnum() or ch.isspace())
    return " ".join(t.split())


# Longest plausible player name. The page mixes free-text "Latest News"
# paragraphs into the same list as the injury names, and those paragraphs do
# not always carry the header class -- so filter on shape rather than trusting
# the markup.
MAX_NAME_LEN = 40


def _clean_name(text):
    """Drop the trailing chance-of-playing marker, e.g. 'Bruno Guimaraes 75%'."""
    return re.sub(r"\s*\d{1,3}\s*%\s*$", "", str(text)).strip()


def _looks_like_name(text):
    """Reject prose that shares a list with the player names."""
    if not text or len(text) > MAX_NAME_LEN:
        return False
    low = text.lower()
    if ":" in text or low.startswith(("latest news", "further updates")):
        return False
    return len(text.split()) <= 4


def fetch_predicted_lineups(url=FFS_URL, html=None, timeout=25):
    """Scrape predicted XIs and team news into (team, name, role) rows.

    Returns the raw scrape, still keyed by display name -- run it through
    match_to_fpl() to attach FPL element ids.
    """
    from bs4 import BeautifulSoup

    if html is None:
        import requests
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        r.raise_for_status()
        html = r.text

    soup = BeautifulSoup(html, "lxml")
    rows = []
    for block in soup.select("li.team-news-item"):
        team_el = block.select_one(".story-wrap")
        if team_el is None:
            continue
        team = team_el.get_text(" ", strip=True).split("Next Match")[0].strip()

        # The predicted XI sits in the pitch graphic.
        pitch = block.select_one("[class*=scout-picks]")
        if pitch is not None:
            for li in pitch.find_all("li"):
                name = li.get_text(" ", strip=True)
                if name:
                    rows.append({"team": team, "name": name, "role": "start"})

        # Then the Out / Doubts / Banned lists beneath it.
        role = None
        for li in block.select("ul.story-parts li"):
            classes = li.get("class") or []
            text = li.get_text(" ", strip=True)
            if "headers" in classes:
                head = text.split(":")[0].strip().lower()
                role = HEADER_ROLES.get(head)
                continue
            text = _clean_name(text)
            if role and _looks_like_name(text):
                rows.append({"team": team, "name": text, "role": role})

    out = pd.DataFrame(rows)
    if len(out):
        # A player listed as both a predicted starter and a doubt is a doubt.
        priority = {"out": 0, "doubt": 1, "bench": 2, "start": 3}
        out["_p"] = out["role"].map(priority)
        out = (out.sort_values("_p").drop_duplicates(["team", "name"])
               .drop(columns="_p").reset_index(drop=True))
    return out


# Site team names that differ from FPL's.
TEAM_ALIASES = {
    "brighton and hove albion": "brighton",
    "tottenham hotspur": "spurs",
    "wolverhampton wanderers": "wolves",
    "manchester city": "man city",
    "manchester united": "man utd",
    "newcastle united": "newcastle",
    "nottingham forest": "nott'm forest",
    "leeds united": "leeds",
    "west ham united": "west ham",
    "ipswich town": "ipswich",
    "leicester city": "leicester",
    "coventry city": "coventry",
    "hull city": "hull",
    "sheffield united": "sheffield utd",
    "luton town": "luton",
}


def match_to_fpl(scraped, players, teams=None, verbose=True):
    """Attach FPL element ids to scraped names.

    Matching is constrained to the player's club wherever the club can be
    resolved, which is what makes surname-only matches safe -- there are three
    Gabriels in the game but rarely two at one club.
    """
    if scraped is None or len(scraped) == 0:
        return pd.DataFrame(columns=["element", "role"])

    p = players.copy()
    p["_web"] = p["web_name"].map(_norm)
    p["_second"] = p["second_name"].map(_norm)
    p["_full"] = (p["first_name"].astype(str) + " " + p["second_name"].astype(str)).map(_norm)

    team_of = {}
    if teams is not None:
        lookup = {}
        for _, t in teams.iterrows():
            lookup[_norm(t["name"])] = t["id"]
            lookup[_norm(t["short_name"])] = t["id"]
        for site_name in scraped["team"].unique():
            key = _norm(site_name)
            team_of[site_name] = lookup.get(key) or lookup.get(
                _norm(TEAM_ALIASES.get(key, ""))) 

    matched, missed = [], []
    for _, row in scraped.iterrows():
        target = _norm(row["name"])
        pool = p
        tid = team_of.get(row["team"])
        if tid is not None:
            same_club = p[p["team"] == tid]
            if len(same_club):
                pool = same_club

        hit = pool[(pool["_web"] == target) | (pool["_second"] == target)
                   | (pool["_full"] == target)]

        if len(hit) == 0 and target:
            # Token overlap within the club. FPL and the site often carry
            # different parts of a long name -- "Moises Caicedo" against
            # "Moises Caicedo Corozo" -- so any shared name token is enough
            # once the club has already narrowed the field.
            want = set(target.split())
            def shares(row_):
                tokens = set(str(row_["_full"]).split()) | set(str(row_["_web"]).split())
                return bool(want & tokens)
            overlap = pool[pool.apply(shares, axis=1)]
            if len(overlap) == 1:
                hit = overlap
            elif len(overlap) > 1:
                # Prefer whoever shares the most tokens.
                scores = overlap.apply(
                    lambda r: len(want & (set(str(r["_full"]).split())
                                          | set(str(r["_web"]).split()))), axis=1)
                hit = overlap.loc[[scores.idxmax()]]

        if len(hit) == 0:
            missed.append(f"{row['name']} ({row['team']})")
            continue
        matched.append({"element": int(hit.iloc[0]["id"]), "role": row["role"]})

    out = pd.DataFrame(matched).drop_duplicates("element") if matched else \
        pd.DataFrame(columns=["element", "role"])
    if verbose:
        total = len(scraped)
        print(f"  matched {len(out)}/{total} scraped names ({len(out)/max(total,1):.0%})")
        if missed:
            print(f"  unmatched ({len(missed)}): {', '.join(missed[:8])}"
                  + (" ..." if len(missed) > 8 else ""))
    return out
