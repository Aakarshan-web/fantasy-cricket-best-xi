"""Streamlit dashboard for the Fantasy Cricket Best-XI Predictor.

Pure presentation over src.recommend.service.recommend(): pick two teams,
get an explained XI with captain/VC, confidence, risk and reasons.

Run:  streamlit run src/app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit runs this file directly, so the project root isn't on the import
# path by default. Add it so `import src...` works regardless of launch method.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import streamlit as st

from src.config import PROCESSED_DIR
from src.recommend.service import recommend

# --------------------------------------------------------------------------- #
# Page + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Fantasy XI Predictor", page_icon="🏏", layout="wide")

CSS = """
<style>
  .block-container { padding-top: 2rem; max-width: 1200px; }
  .hero { background: linear-gradient(135deg,#0f766e,#155e75); color:#fff;
          padding: 18px 22px; border-radius: 14px; margin-bottom: 6px; }
  .hero h1 { margin:0; font-size:1.5rem; }
  .hero p { margin:4px 0 0; opacity:.85; font-size:.9rem; }
  .pcard { background:#fff; border:1px solid #e6e8eb; border-radius:14px;
           padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,.06); height:100%; }
  .pcard .top { display:flex; justify-content:space-between; align-items:baseline; }
  .pcard .name { font-weight:700; font-size:1.02rem; color:#111; }
  .pcard .rank { color:#94a3b8; font-weight:700; font-size:.8rem; }
  .pcard .meta { color:#64748b; font-size:.8rem; margin:2px 0 8px; }
  .pcard .nums { display:flex; gap:14px; font-size:.85rem; color:#0f172a; margin-bottom:8px; }
  .pcard .nums b { color:#0f766e; }
  .pcard ul { margin:6px 0 0; padding-left:16px; color:#475569; font-size:.78rem; }
  .badge { padding:2px 8px; border-radius:999px; font-size:.72rem; font-weight:700; }
  .cap { background:#fde68a; color:#92400e; }
  .vc  { background:#bae6fd; color:#075985; }
  .Safe { background:#dcfce7; color:#166534; }
  .Balanced { background:#fef9c3; color:#854d0e; }
  .Differential { background:#fee2e2; color:#991b1b; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data helpers (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_teams() -> list:
    sq = pd.read_parquet(PROCESSED_DIR / "team_squads.parquet")
    return sorted(sq["team"].dropna().unique().tolist())


@st.cache_data(show_spinner="Building the optimal XI…")
def get_recommendation(team_a: str, team_b: str) -> dict:
    return recommend(team_a, team_b)


def _player_card(r: pd.Series, captain: str, vice: str) -> str:
    tag = ""
    if r["player"] == captain:
        tag = '<span class="badge cap">C · 2×</span>'
    elif r["player"] == vice:
        tag = '<span class="badge vc">VC · 1.5×</span>'
    reasons = "".join(f"<li>{x}</li>" for x in r["reasons"])
    return f"""
    <div class="pcard">
      <div class="top"><span class="name">{r['player']}</span>
           <span class="rank">#{int(r['rank'])}</span></div>
      <div class="meta">{r['team']} · {r['role']} {tag}</div>
      <div class="nums"><span><b>{r['pred_points']:.0f}</b> pts</span>
           <span><b>{r['credits']:.1f}</b> Cr</span>
           <span class="badge {r['risk']}">{r['risk']} · {int(r['confidence'])}%</span></div>
      <ul>{reasons}</ul>
    </div>"""


def render(res: dict, team_a: str, team_b: str) -> None:
    xi = res["xi"]
    st.markdown(
        f"""<div class="hero"><h1>{team_a} vs {team_b}</h1>
        <p>Captain <b>{res['captain']}</b> · Vice-Captain <b>{res['vice_captain']}</b>
        &nbsp;|&nbsp; Expected {res['expected_points']:.0f} pts
        &nbsp;|&nbsp; {res['total_credits']:.1f}/100 credits
        {' · role limits relaxed' if res.get('roles_relaxed') else ''}</p></div>""",
        unsafe_allow_html=True,
    )

    # metric strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Players", len(xi))
    c2.metric("Credits used", f"{res['total_credits']:.1f}/100")
    c3.metric("Expected points", f"{res['expected_points']:.0f}")
    c4.metric("Safe picks", int((xi["risk"] == "Safe").sum()))

    # player cards, 3 per row
    st.subheader("Recommended XI")
    cards = list(xi.iterrows())
    for i in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (_, r) in zip(cols, cards[i:i + 3]):
            col.markdown(_player_card(r, res["captain"], res["vice_captain"]),
                         unsafe_allow_html=True)

    # projected points chart
    st.subheader("Projected points")
    chart = xi.set_index("player")["pred_points"].sort_values(ascending=False)
    st.bar_chart(chart, color="#0f766e")

    # full ranked pool
    with st.expander("Full player ranking (both squads)"):
        ranks = res["rankings"][["rank", "player", "team", "role",
                                 "pred_points", "credits", "confidence", "risk"]]
        st.dataframe(ranks.round({"pred_points": 0, "credits": 1}),
                     hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def main() -> None:
    st.markdown('<div class="hero"><h1>🏏 Fantasy Cricket — Best XI Predictor</h1>'
                '<p>Pick two teams; get an optimized, explained Dream11 XI.</p></div>',
                unsafe_allow_html=True)

    teams = get_teams()
    if not teams:
        st.error("No squads found. Run `python -m scripts.build_features` first.")
        return

    c1, c2, c3 = st.columns([4, 4, 2])
    team_a = c1.selectbox("Team A", teams, index=0)
    team_b = c2.selectbox("Team B", teams, index=min(1, len(teams) - 1))
    c3.write("")
    c3.write("")
    go = c3.button("Generate XI", type="primary", use_container_width=True)

    if go:
        if team_a == team_b:
            st.warning("Please choose two different teams.")
            return
        res = get_recommendation(team_a, team_b)
        if res.get("status") != "optimal":
            st.error(res.get("message", "Could not build a valid XI for this fixture."))
            return
        render(res, team_a, team_b)
    else:
        st.info("Choose two teams and click **Generate XI**.")


if __name__ == "__main__":
    main()
