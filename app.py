"""The Unluckiest Career in NBA History: interactive leaderboard (Streamlit).

Run locally:   streamlit run app.py
Data files (made by analysis.ipynb and export_app_data.py):
  outputs_luck_leaderboard.csv, outputs_robustness.csv,
  data/processed/app_player_seasons.csv, data/processed/team_seasons_with_predictions.csv
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(page_title="The Unluckiest Career in NBA History", layout="wide")

GOLD, SLATE, INK = "#E0A100", "#5B6780", "#121826"
FACTORS = {
    "ws_no_title": "Win Shares without a title",
    "title_gap": "Titles expected minus won",
    "prime_lost": "Prime lost to injury (ages 22-31)",
    "champ_exits": "Seasons ended by the champion",
    "deciders_lost": "Deciding-game losses",
    "playoff_pts_lost": "Playoff points lost vs. expected",
    "weak_teammates": "Weak teammates",
    "runner_ups": "Runner-up finishes (MVP, DPOY, scoring)",
    "bad_timing": "Bad timing",
}


@st.cache_data
def load():
    board = pd.read_csv("outputs_luck_leaderboard.csv")
    rob = pd.read_csv("outputs_robustness.csv")
    seasons = pd.read_csv("data/processed/app_player_seasons.csv")
    teams = pd.read_csv("data/processed/team_seasons_with_predictions.csv")
    # z-score each factor across the pool (the same scale the luck index sums)
    z = board[list(FACTORS)].apply(lambda c: (c - c.mean()) / c.std(ddof=0))
    z.columns = [f"z_{c}" for c in FACTORS]
    board = pd.concat([board, z], axis=1).sort_values("luck_index", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board, rob, seasons, teams


board, rob, seasons, teams = load()

st.title("The Unluckiest Career in NBA History")
st.caption("A championship-probability model, a nine-factor luck index and 10,000 versions of the answer. "
           "CS370 team project: Ben Shemesh, Isaiah Timas, Ethan Biancardi, Michael Fabiano, Ryan McAllister.")

tab1, tab2, tab3, tab4 = st.tabs(["Leaderboard", "Player breakdown", "Title odds by season", "How sure are we?"])

# ---------------- Leaderboard ----------------
with tab1:
    st.subheader("Career luck leaderboard")
    st.write("293 great careers (top 250 by Win Shares plus Hall of Famers), scored on nine kinds of bad luck. "
             "Each factor is converted to a z-score and the nine are added up. Higher means unluckier.")
    c1, c2, c3 = st.columns([2, 1, 1])
    query = c1.text_input("Search a player", "")
    ringless = c2.checkbox("Only players with no title", value=False)
    top_n = c3.slider("Show top", 10, len(board), 25, step=5)
    view = board.copy()
    if query:
        view = view[view.player.str.contains(query, case=False)]
    if ringless:
        view = view[view.titles == 0]
    view = view.head(top_n) if not query else view
    st.dataframe(
        view[["rank", "player", "first", "last", "ws", "titles", "exp_titles", "luck_index"]].rename(columns={
            "rank": "Rank", "player": "Player", "first": "First season", "last": "Last season", "ws": "Win Shares",
            "titles": "Titles", "exp_titles": "Expected titles", "luck_index": "Luck index"}),
        hide_index=True, width="stretch",
        column_config={"Win Shares": st.column_config.NumberColumn(format="%.1f"),
                       "Expected titles": st.column_config.NumberColumn(format="%.2f"),
                       "Luck index": st.column_config.NumberColumn(format="%.1f"),
                       "First season": st.column_config.NumberColumn(format="%d"),
                       "Last season": st.column_config.NumberColumn(format="%d")})
    chart_df = board.head(15)
    bars = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("luck_index:Q", title="Luck index (sum of nine z-scores)"),
        y=alt.Y("player:N", sort="-x", title=None),
        color=alt.condition(alt.datum.rank == 1, alt.value(GOLD), alt.value(SLATE)),
        tooltip=["player", alt.Tooltip("luck_index:Q", format=".1f"), "titles", alt.Tooltip("exp_titles:Q", format=".2f")])
    st.altair_chart(bars.properties(height=420, title="Top 15 unluckiest careers"), width="stretch")

# ---------------- Player breakdown ----------------
with tab2:
    names = board.player.tolist()
    who = st.selectbox("Pick a player", names, index=0)
    row = board[board.player == who].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Luck rank", f"#{int(row['rank'])} of {len(board)}")
    m2.metric("Titles won", int(row.titles))
    m3.metric("Titles expected", f"{row.exp_titles:.2f}")
    ps = seasons[seasons.player == who].sort_values("season")
    p_any = 1 - np.prod(1 - ps.p_title.values)
    m4.metric("Chance of at least one title", f"{p_any:.1%}",
              help="If his career were replayed at each season's model title odds.")

    zdf = pd.DataFrame({"Factor": list(FACTORS.values()), "z": [row[f"z_{c}"] for c in FACTORS]})
    zchart = alt.Chart(zdf).mark_bar().encode(
        x=alt.X("z:Q", title="z-score vs. the 293-player pool (right = unluckier)"),
        y=alt.Y("Factor:N", sort=list(FACTORS.values()), title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.condition(alt.datum.z > 0, alt.value(GOLD), alt.value(SLATE)),
        tooltip=["Factor", alt.Tooltip("z:Q", format=".2f")])
    st.altair_chart(zchart.properties(height=320, title=f"Where {who}'s bad luck came from"), width="stretch")

    ps = ps.assign(Result=np.where(ps.won_title, "Won the title", "Did not win"))
    schart = alt.Chart(ps).mark_bar().encode(
        x=alt.X("season:O", title="Season (year it ended)"),
        y=alt.Y("p_title:Q", title="Model title probability", axis=alt.Axis(format="%")),
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Won the title", "Did not win"], range=[GOLD, SLATE])),
        tooltip=["season", "team_name", "g", alt.Tooltip("p_title:Q", format=".1%"), "Result"])
    st.altair_chart(schart.properties(height=300, title="His team's title chance each season"), width="stretch")
    st.caption("Seasons where he played fewer than 20 games count as 0, the same rule the luck index uses.")

# ---------------- Title odds by season ----------------
with tab3:
    st.subheader("Title odds by season")
    st.write("Every team-season's title probability from the model, predicted without seeing that season "
             "(leave-one-season-out backtest).")
    yr = st.slider("Season", int(teams.season.min()), int(teams.season.max()), int(teams.season.max()))
    t = teams[(teams.season == yr) & (teams.made_playoffs == 1)].sort_values("p_title_lr", ascending=False)
    t = t.assign(Result=np.where(t.champion == 1, "Champion", "Did not win"))
    tchart = alt.Chart(t).mark_bar().encode(
        x=alt.X("p_title_lr:Q", title="Model title probability", axis=alt.Axis(format="%")),
        y=alt.Y("team:N", sort="-x", title=None),
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Champion", "Did not win"], range=[GOLD, SLATE])),
        tooltip=["team", "w", "l", alt.Tooltip("srs:Q", format=".2f"), alt.Tooltip("p_title_lr:Q", format=".1%")])
    st.altair_chart(tchart.properties(height=max(250, 22 * len(t)), title=f"{yr - 1}-{str(yr)[-2:]} playoff teams"),
                    width="stretch")
    champ = t[t.champion == 1]
    if len(champ):
        c = champ.iloc[0]
        rank = int((t.p_title_lr > c.p_title_lr).sum()) + 1
        st.info(f"Champion: **{c.team}**, given a {c.p_title_lr:.1%} chance (ranked #{rank} by the model).")

# ---------------- Robustness ----------------
with tab4:
    st.subheader("10,000 versions of the model")
    st.write("Each version randomly changes the factor weights, the player pool, the age range for a player's prime, "
             "and which title model supplies the odds, and drops a whole factor 30% of the time. "
             "No career wins a majority, so we call it a photo finish.")
    r = rob.sort_values("first %", ascending=False).head(10).rename(columns={
        "first %": "Ranked #1 (%)", "top-5 % (when in pool)": "In top 5 (%)", "first % (greatness x luck)": "#1 when luck is weighted by greatness (%)"})
    rchart = alt.Chart(r).mark_bar().encode(
        x=alt.X("Ranked #1 (%):Q"), y=alt.Y("player:N", sort="-x", title=None),
        color=alt.condition(alt.datum["Ranked #1 (%)"] == r["Ranked #1 (%)"].max(), alt.value(GOLD), alt.value(SLATE)),
        tooltip=["player", alt.Tooltip("Ranked #1 (%):Q", format=".1f"), alt.Tooltip("In top 5 (%):Q", format=".1f")])
    st.altair_chart(rchart.properties(height=320, title="Share of 10,000 versions where each career ranks #1"),
                    width="stretch")
    st.dataframe(r[["player", "Ranked #1 (%)", "In top 5 (%)", "#1 when luck is weighted by greatness (%)"]].round(1)
                 .rename(columns={"player": "Player"}), hide_index=True, width="stretch")

st.caption("Data: Basketball-Reference (via the bball-reference-datasets GitHub mirror), FiveThirtyEight nba-elo, "
           "ESPN via sportsdataverse. Built with Claude's help; the team reviewed and verified the code.")
