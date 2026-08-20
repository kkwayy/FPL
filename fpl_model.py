#!/usr/bin/env python3
"""
FPL Models
==========
Every way of turning the canonical feature frame into expected points, kept
side by side in one registry so the backtest can run them against each other
on identical data. A model is picked because it measured better, not because
it sounded cleverer.

    proxy   the original form/PPG blend (the incumbent -- the thing to beat)
    ppg     season points per game, fixture- and minutes-adjusted
    ep      FPL's own published estimate (xP / ep_next), a strong free baseline
    v2      an explicit decomposition of the actual scoring rules

Every model returns expected points over the whole scoring window and honours
one shared convention: `n_fix` is how many fixtures the player's team actually
has in that window. Multiplying by it -- rather than by the horizon -- is what
makes blank gameweeks score zero and double gameweeks score twice.
"""

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 2026-27 scoring rules
# --------------------------------------------------------------------------- #
GOAL_PTS = {"GK": 6, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
ASSIST_PTS = 3
# Defensive contribution: 2 pts for clearing the threshold. Defenders need 10
# clearances/blocks/interceptions/tackles; everyone else needs 12, recoveries
# included. Goalkeepers don't score it.
DEFCON_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}
DEFCON_PTS = 2
SAVES_PER_POINT = 3
# Goals conceded costs GK/DEF one point per two conceded.
CONCEDE_POSITIONS = ("GK", "DEF")

# Goals conceded per 90 by an average Premier League side. Used as the prior
# for anyone without the minutes to have a measured rate of their own.
LEAGUE_AVG_XGC90 = 1.4

MODELS = {}


def register(name):
    def wrap(fn):
        MODELS[name] = fn
        fn.model_name = name
        return fn
    return wrap


def get(name):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; have {sorted(MODELS)}")
    return MODELS[name]


# --------------------------------------------------------------------------- #
# Small probability helpers (kept local -- scipy isn't a dependency here)
# --------------------------------------------------------------------------- #
def poisson_sf(threshold, lam):
    """P(X >= threshold) for X ~ Poisson(lam), vectorised over lam."""
    lam = np.asarray(lam, dtype=float)
    pmf = np.exp(-lam)
    cum = pmf.copy()
    for k in range(1, int(threshold)):
        pmf = pmf * lam / k
        cum = cum + pmf
    return np.clip(1.0 - cum, 0.0, 1.0)


def expected_floor_half(lam, kmax=12):
    """E[floor(X / 2)] for X ~ Poisson(lam) -- the goals-conceded penalty."""
    lam = np.asarray(lam, dtype=float)
    pmf = np.exp(-lam)
    total = np.zeros_like(lam)          # k = 0 contributes nothing
    for k in range(1, kmax + 1):
        pmf = pmf * lam / k
        total = total + (k // 2) * pmf
    return total


def _by_pos(pos, mapping, default=0.0):
    """Map a position column through a dict into a float array."""
    return pos.map(mapping).fillna(default).to_numpy(dtype=float)


def _blend_ep(xp, feat, weight):
    """Shrink a history-based score toward FPL's own estimate where we have
    little history to go on.

    This is what makes new signings and promoted players pickable at all: with
    no minutes behind them every history-based rate is zero, so without a prior
    they are invisible to the optimiser regardless of price or role.
    """
    if weight <= 0:
        return xp
    ep = pd.to_numeric(feat["ep"], errors="coerce").fillna(0.0)
    if (ep > 0).sum() == 0:          # no estimate published -- nothing to blend
        return xp
    trust = feat["reliability"].to_numpy(dtype=float)
    prior = ep.to_numpy(dtype=float) * feat["n_fix"].to_numpy(dtype=float)
    return np.where(ep.to_numpy() > 0,
                    trust * xp + (1 - trust) * weight * prior + (1 - trust) * (1 - weight) * xp,
                    xp)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
@register("ppg")
def ppg_model(feat, **_):
    """Season points per game, adjusted for fixtures, minutes and availability."""
    return (feat["ppg"] * feat["n_fix"] * feat["fmult"]
            * feat["avail"] * feat["reliability"])


@register("proxy")
def proxy_model(feat, w_form=0.5, w_ppg=0.5, ep_blend=0.0, **_):
    """The incumbent: a form/PPG blend.

    Note this degrades badly pre-season, when `form` is reset to zero for every
    player and the blend silently collapses to a scaled PPG.
    """
    base = w_form * feat["form"] + w_ppg * feat["ppg"]
    xp = base * feat["n_fix"] * feat["fmult"] * feat["avail"] * feat["reliability"]
    return pd.Series(_blend_ep(xp.to_numpy(dtype=float), feat, ep_blend), index=feat.index)


@register("ep")
def ep_model(feat, **_):
    """FPL's own published expected points.

    Already fixture-aware, so no difficulty multiplier is applied on top --
    doing so would count the fixture twice.
    """
    return feat["ep"] * feat["n_fix"] * feat["avail"]


# --------------------------------------------------------------------------- #
# v2 -- decompose the actual scoring rules
# --------------------------------------------------------------------------- #
@register("v2")
def v2_model(feat, ep_blend=0.5, use_bonus=True, use_defcon=True,
             bonus_scale=1.0, **_):
    """Expected points built up from the scoring rules themselves.

    Rather than extrapolating a past points total, this estimates each way a
    player actually earns points -- minutes, goals, assists, clean sheets,
    defensive contribution, saves, bonus -- and adds them up.
    """
    pos = feat["pos"]
    mins = feat["exp_mins"].to_numpy(dtype=float)      # minutes in one fixture
    share = mins / 90.0
    fmult = feat["fmult"].to_numpy(dtype=float)

    # -- minutes ---------------------------------------------------------- #
    p_play = np.clip(mins / 30.0, 0, 1)                 # got on the pitch
    p_60 = feat["p60"].to_numpy(dtype=float)            # lasted the hour
    pts = p_play + p_60                                  # 1 pt, plus 1 more

    # -- attacking returns ------------------------------------------------ #
    goal_pts = _by_pos(pos, GOAL_PTS)
    pts = pts + feat["xg90"].to_numpy(dtype=float) * share * goal_pts * fmult
    pts = pts + feat["xa90"].to_numpy(dtype=float) * share * ASSIST_PTS * fmult

    # -- clean sheets and goals conceded ---------------------------------- #
    # Expected concessions in this fixture: the team's rate while this player
    # is on the pitch, eased or worsened by the fixture.
    #
    # A zero here almost never means "concedes nothing" -- it means we have no
    # minutes to measure, as with promoted clubs and new signings. Taken
    # literally it implies exp(-0) = a *certain* clean sheet, handing every
    # unknown defender a free 4 points, and the optimiser will happily fill a
    # squad with £4.0m unknowns. Fall back to the league average instead.
    raw_xgc = feat["xgc90"].to_numpy(dtype=float)
    has_history = (feat["minutes"].to_numpy(dtype=float) > 0) & (raw_xgc > 0)
    raw_xgc = np.where(has_history, raw_xgc, LEAGUE_AVG_XGC90)
    lam = np.divide(raw_xgc, np.where(fmult > 0, fmult, 1.0))
    cs_pts = _by_pos(pos, CS_PTS)
    pts = pts + np.exp(-lam) * cs_pts * p_60             # a CS needs 60 minutes

    concedes = pos.isin(CONCEDE_POSITIONS).to_numpy()
    pts = pts - np.where(concedes, expected_floor_half(lam) * p_60, 0.0)

    # -- defensive contribution ------------------------------------------- #
    if use_defcon:
        dc_rate = feat["defcon90"].to_numpy(dtype=float) * share
        dc = np.zeros_like(dc_rate)
        for p, thr in DEFCON_THRESHOLD.items():
            mask = (pos == p).to_numpy()
            if mask.any():
                dc[mask] = poisson_sf(thr, dc_rate[mask]) * DEFCON_PTS
        pts = pts + dc

    # -- goalkeeping ------------------------------------------------------ #
    is_gk = (pos == "GK").to_numpy()
    saves = feat["saves90"].to_numpy(dtype=float) * share / SAVES_PER_POINT
    pts = pts + np.where(is_gk, saves, 0.0)

    # -- bonus ------------------------------------------------------------ #
    # BPS is ranked within a match, so exact bonus needs the other 21 players.
    # This approximates it: roughly 18 BPS is where bonus starts landing, and
    # it saturates at 3.
    if use_bonus:
        bps = feat["bps90"].to_numpy(dtype=float) * share
        pts = pts + np.clip((bps - 18.0) / 9.0, 0, 3) * bonus_scale

    # A player with no fixture scores nothing; a double gameweek scores twice.
    xp = pts * feat["n_fix"].to_numpy(dtype=float)
    xp = _blend_ep(xp, feat, ep_blend)
    return pd.Series(np.clip(xp, 0, None), index=feat.index)


# --------------------------------------------------------------------------- #
# blend -- combine our decomposition with FPL's own estimate
# --------------------------------------------------------------------------- #
def _rescale_to(src, ref):
    """Put `src` on the same mean/spread as `ref` so a convex blend of the two
    isn't silently dominated by whichever happens to have the wider range."""
    s_sd, r_sd = np.nanstd(src), np.nanstd(ref)
    if not np.isfinite(s_sd) or s_sd == 0:
        return src
    z = (src - np.nanmean(src)) / s_sd
    return z * r_sd + np.nanmean(ref)


@register("blend")
def blend_model(feat, w_ep=0.6, **params):
    """A weighted combination of FPL's published estimate and our own v2.

    FPL's number carries something we cannot reconstruct from match history:
    official availability and injury status at the deadline. Our decomposition
    carries per-90 underlying rates that FPL's smooths over. Neither dominates,
    so blend them -- and fall back to v2 wherever no estimate was published.
    """
    ep = np.asarray(ep_model(feat), dtype=float)
    v2 = np.asarray(v2_model(feat, **params), dtype=float)

    has_ep = np.asarray(feat["ep"], dtype=float) > 0
    if has_ep.sum() < 10:            # nothing published -- v2 is all we have
        return pd.Series(v2, index=feat.index)

    # A published estimate of zero is not missing data -- FPL zeroes players it
    # knows to be injured, suspended or out of the squad, and that is real
    # information available before the deadline. Backfilling those with v2
    # would promote exactly the players who are about to score nothing, so the
    # blend only operates where an estimate actually exists.
    v2_adj = _rescale_to(v2, ep[has_ep])
    out = np.where(has_ep, w_ep * ep + (1 - w_ep) * v2_adj, 0.0)
    return pd.Series(np.clip(out, 0, None), index=feat.index)


# --------------------------------------------------------------------------- #
def score(feat, model="proxy", **params):
    """Run `model` over `feat` and return expected points, hard-zeroed for
    anyone who cannot play so the optimiser never selects them."""
    xp = get(model)(feat, **params)
    xp = pd.Series(np.asarray(xp, dtype=float), index=feat.index).fillna(0.0)
    xp = xp.where(feat["avail"] > 0, 0.0)
    xp = xp.where(feat["n_fix"] > 0, 0.0)
    return xp
