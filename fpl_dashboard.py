#!/usr/bin/env python3
"""
FPL Dashboard
=============
An interactive front end over the optimiser. No model logic lives here -- this
file only loads data, exposes the knobs as controls, calls the same xp() and
optimise() functions, and draws the result. Add a model to fpl_model.py and it
appears in the sidebar automatically; measure it with fpl_backtest.py.

Run:
    pip install streamlit altair pulp pandas requests
    streamlit run fpl_dashboard.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import fpl_model as fm
import fpl_optimizer as fo

st.set_page_config(page_title="FPL Optimizer", page_icon="⚽", layout="wide")

POS_ORDER = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
POS_COLOR = {"GK": "#eab308", "DEF": "#22c55e", "MID": "#3b82f6", "FWD": "#ef4444"}


# --------------------------------------------------------------------------- #
# Data loading (cached so sliders don't re-download every interaction)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading FPL data…", ttl=3600)
def get_data(source):
    if source == "Live FPL API":
        return fo.load_live()
    return fo.load_snapshot(source)


# --------------------------------------------------------------------------- #
# Sidebar -- every knob of the model
# --------------------------------------------------------------------------- #
st.sidebar.title("⚽ FPL Optimizer")
source = st.sidebar.selectbox(
    "Data source",
    ["Live FPL API", "2026-27", "2025-26"],
    help="Live pulls the current season. Snapshots run offline via the vaastav repo.",
)

budget = st.sidebar.slider("Budget (£m)", 95.0, 102.0, 100.0, 0.5)
horizon = st.sidebar.slider("Fixture horizon (GWs)", 1, 8, 3,
                            help="Score each player over their next N fixtures.")
CAPTIONS = {
    "ep": "FPL's own estimate - best mean IC in backtest",
    "blend": "ep + v2, falls back to v2 where ep is missing",
    "v2": "Decomposes the scoring rules from xG/xA/DefCon",
    "proxy": "The original form/PPG blend (weakest)",
    "ppg": "Season points per game",
}
choices = [m for m in ["ep", "blend", "v2", "proxy", "ppg"] if m in fm.MODELS]
objective = st.sidebar.radio(
    "Scoring model", choices,
    captions=[CAPTIONS.get(m, "") for m in choices],
    help="Ranked by backtested mean IC. Run fpl_backtest.py --compare to re-check.",
)

st.sidebar.markdown("**Proxy weights** (only affect the proxy model)")
disabled = objective != "proxy"
w_form = st.sidebar.slider("Form vs season PPG", 0.0, 1.0, 0.5, 0.05,
                           disabled=disabled,
                           help="0 = all season PPG, 1 = all recent form.")
fix_sens = st.sidebar.slider("Fixture sensitivity", 0.0, 0.3, 0.10, 0.01,
                             disabled=disabled)
shrink = st.sidebar.slider("Minutes shrinkage", 0, 1500, 500, 50,
                           disabled=disabled,
                           help="Higher = distrust small-sample per-game rates more.")

bench_w = st.sidebar.slider(
    "Bench weight", 0.0, 0.5, fo.BENCH_WEIGHT, 0.05,
    help="0 spends the bare minimum on the bench; higher buys cover for auto-subs.")


# --------------------------------------------------------------------------- #
# Run the model
# --------------------------------------------------------------------------- #
try:
    players, teams, fixtures = get_data(source)
except Exception as e:
    st.error(f"Couldn't load data from **{source}** — {e}")
    st.stop()

scored = fo.xp(players, teams, fixtures, horizon, objective,
               w_form=w_form, w_ppg=1 - w_form,
               fixture_sensitivity=fix_sens, minutes_shrink=shrink)
squad = fo.optimise(scored, budget, bench_weight=bench_w)

team_name = teams.set_index("id")["short_name"].to_dict()
squad["club"] = squad["team_id"].map(team_name)
cap_id = squad[squad["captain"] > 0.5].index[0]
starters = squad[squad["starter"] > 0.5]
vice_id = starters.drop(cap_id).sort_values("xp", ascending=False).index[0]


def badge(pid):
    return " Ⓒ" if pid == cap_id else " Ⓥ" if pid == vice_id else ""


# --------------------------------------------------------------------------- #
# Header metrics
# --------------------------------------------------------------------------- #
st.title("Optimal Squad")
cost = squad["cost"].sum()
proj = starters["xp"].sum() + starters.loc[cap_id, "xp"]      # captain doubled
n = {p: int((starters["pos"] == p).sum()) for p in ["DEF", "MID", "FWD"]}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Projected points", f"{proj:.1f}", help=f"Over the next {horizon} GW(s), captain doubled")
c2.metric("Squad cost", f"£{cost:.1f}m")
c3.metric("In the bank", f"£{budget - cost:.1f}m")
c4.metric("Formation", f"{n['DEF']}-{n['MID']}-{n['FWD']}")

st.divider()


# --------------------------------------------------------------------------- #
# Pitch view
# --------------------------------------------------------------------------- #
def player_card(r):
    col = POS_COLOR[r["pos"]]
    star = "border:2px solid #fbbf24;" if r.name in (cap_id, vice_id) else "border:1px solid #334155;"
    st.markdown(
        f"""<div style="background:{col}1a;{star}border-radius:10px;padding:6px 4px;
                 text-align:center;margin:3px 0;">
              <div style="font-weight:600;font-size:0.9rem;">{r['web_name']}{badge(r.name)}</div>
              <div style="font-size:0.72rem;color:#94a3b8;">{r['club']} · £{r['cost']:.1f}m</div>
              <div style="font-size:0.8rem;color:{col};font-weight:600;">{r['xp']:.2f} xp</div>
            </div>""",
        unsafe_allow_html=True,
    )


def pitch_row(rows):
    n = len(rows)
    if n == 0:
        return
    pad = (5 - n) / 2                              # centre the row
    spec = ([pad] if pad > 0 else []) + [1] * n + ([pad] if pad > 0 else [])
    cols = st.columns(spec)
    inner = cols[1:-1] if pad > 0 else cols
    for c, (_, r) in zip(inner, rows.iterrows()):
        with c:
            player_card(r)


left, right = st.columns([3, 2])

with left:
    st.markdown("#### Starting XI")
    with st.container(border=True):
        for p in ["GK", "DEF", "MID", "FWD"]:
            pitch_row(starters[starters["pos"] == p])
    st.markdown("#### Bench")
    bench = squad[squad["starter"] < 0.5].sort_values("pos", key=lambda s: s.map(POS_ORDER))
    bcols = st.columns(4)
    for c, (_, r) in zip(bcols, bench.iterrows()):
        with c:
            player_card(r)

with right:
    st.markdown("#### Value: expected points vs price")
    scored_avail = scored[scored["xp"] > 0].copy()
    scored_avail["chosen"] = scored_avail.index.isin(squad.index)
    chart = (
        alt.Chart(scored_avail)
        .mark_circle()
        .encode(
            x=alt.X("cost:Q", title="Price (£m)"),
            y=alt.Y("xp:Q", title="Expected points"),
            color=alt.Color("pos:N", title="Position",
                            scale=alt.Scale(domain=list(POS_COLOR), range=list(POS_COLOR.values()))),
            size=alt.Size("chosen:N", scale=alt.Scale(domain=[False, True], range=[25, 130]),
                          legend=None),
            opacity=alt.condition("datum.chosen", alt.value(0.95), alt.value(0.25)),
            tooltip=["web_name", "pos", "cost", alt.Tooltip("xp", format=".2f")],
        )
        .properties(height=360)
        .interactive()
    )
    st.altair_chart(chart, width='stretch')
    st.caption("Big dots are your picks. Anything up-and-left is good value.")


# --------------------------------------------------------------------------- #
# Player explorer
# --------------------------------------------------------------------------- #
st.divider()
st.markdown("#### Player explorer")
f1, f2, f3 = st.columns(3)
pos_pick = f1.multiselect("Position", list(POS_COLOR), default=list(POS_COLOR))
club_pick = f2.multiselect("Club", sorted(scored["team_id"].map(team_name).dropna().unique()))
max_price = f3.slider("Max price (£m)", 3.5, 15.0, 15.0, 0.5)

view = scored[scored["pos"].isin(pos_pick) & (scored["cost"] <= max_price)].copy()
view["club"] = view["team_id"].map(team_name)
if club_pick:
    view = view[view["club"].isin(club_pick)]
view["value"] = view["xp"] / view["cost"]
view = view.sort_values("xp", ascending=False)

st.dataframe(
    view[["web_name", "pos", "club", "cost", "form", "ppg", "xp", "value"]]
    .rename(columns={"web_name": "player", "ppg": "pts/game", "value": "xp/£m"}),
    hide_index=True, width='stretch', height=340,
    column_config={
        "cost": st.column_config.NumberColumn("£m", format="%.1f"),
        "xp": st.column_config.NumberColumn("xp", format="%.2f"),
        "xp/£m": st.column_config.NumberColumn("xp/£m", format="%.2f"),
        "form": st.column_config.NumberColumn("form", format="%.1f"),
        "pts/game": st.column_config.NumberColumn("pts/game", format="%.1f"),
    },
)
st.caption("Models live in fpl_model.py, constraints in fpl_optimizer.py, and fpl_backtest.py measures which model is actually better.")
