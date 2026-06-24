#!/usr/bin/env python3
"""FTC OPR Calculator — Streamlit web app."""

import streamlit as st
import numpy as np
import pandas as pd
import requests

st.set_page_config(page_title="FTC OPR Calculator", page_icon="🤖", layout="wide")

BASE_URL       = "https://api.ftcscout.org/rest/v1"
DEFAULT_SEASON = 2025
DEFAULT_SEARCH = "Goodall"


# ── API helpers ────────────────────────────────────────────────────────────────

def fetch_events(season: int, search_text: str = "", limit: int = 100) -> list:
    params = {"limit": limit}
    if search_text:
        params["searchText"] = search_text
    r = requests.get(f"{BASE_URL}/events/search/{season}", params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def fetch_matches(season: int, event_code: str) -> list:
    r = requests.get(f"{BASE_URL}/events/{season}/{event_code}/matches", timeout=15)
    r.raise_for_status()
    return r.json()


# ── OPR calculation ────────────────────────────────────────────────────────────

def calculate_opr(matches: list, score_field: str = "totalPointsNp") -> dict:
    teams: set[int] = set()
    valid: list[tuple] = []

    for m in matches:
        if not m.get("hasBeenPlayed"):
            continue
        sc = m.get("scores") or {}
        def gs(alliance, _sc=sc, _sf=score_field):
            v = (_sc.get(alliance) or {}).get(_sf)
            if v is None:
                v = (_sc.get(alliance) or {}).get("totalPoints")
            return float(v) if v is not None else None
        rs, bs = gs("red"), gs("blue")
        if rs is None or bs is None:
            continue
        red  = [t["teamNumber"] for t in m["teams"] if t.get("alliance") == "Red"]
        blue = [t["teamNumber"] for t in m["teams"] if t.get("alliance") == "Blue"]
        if not red or not blue:
            continue
        teams.update(red + blue)
        valid.append((red, rs, blue, bs))

    if not valid:
        return {}

    tl  = sorted(teams)
    idx = {t: i for i, t in enumerate(tl)}
    n   = len(tl)
    rows, svec = [], []
    for red, rs, blue, bs in valid:
        r = [0.0] * n
        for t in red:  r[idx[t]] = 1.0
        rows.append(r); svec.append(rs)
        b = [0.0] * n
        for t in blue: b[idx[t]] = 1.0
        rows.append(b); svec.append(bs)

    x, *_ = np.linalg.lstsq(np.array(rows), np.array(svec, dtype=float), rcond=None)
    return {tl[i]: float(x[i]) for i in range(n)}


# ── Session state init ─────────────────────────────────────────────────────────

defaults = {
    "step":        1,
    "season":      DEFAULT_SEASON,
    "events":      [],
    "event":       None,
    "played":      [],
    "score_field": "totalPointsNp",
    "opr":         {},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset():
    for k, v in defaults.items():
        st.session_state[k] = v
    st.rerun()


# ── UI ─────────────────────────────────────────────────────────────────────────

st.title("FTC OPR Calculator")
st.caption("Offensive Power Rating calculator using [ftcscout.org](https://ftcscout.org) data.")

# ── Step 1: Search events ──────────────────────────────────────────────────────

with st.container(border=True):
    st.subheader("1. Find Event")
    col1, col2 = st.columns([1, 3])
    with col1:
        season_in = st.number_input("Season year", min_value=2000, max_value=2035,
                                    value=st.session_state.season, step=1)
    with col2:
        search_in = st.text_input("Event name search", value=DEFAULT_SEARCH)

    if st.button("Search Events →", type="primary"):
        with st.spinner("Fetching events…"):
            try:
                events = fetch_events(int(season_in), search_in)
                st.session_state.season = int(season_in)
                st.session_state.events = events
                st.session_state.event  = None
                st.session_state.played = []
                st.session_state.opr    = {}
                st.session_state.step   = 2
                if not events:
                    st.warning("No events found — try a different search.")
                    st.session_state.step = 1
            except Exception as e:
                st.error(f"Error: {e}")
                st.session_state.step = 1

# ── Step 2: Pick event ─────────────────────────────────────────────────────────

if st.session_state.step >= 2:
    with st.container(border=True):
        st.subheader("2. Select Event")
        events = st.session_state.events
        labels = [f"{e['name']}  [{e['code']}]" for e in events]
        chosen = st.selectbox("Events found", labels)

        if st.button("Load Matches →", type="primary"):
            event = events[labels.index(chosen)]
            with st.spinner("Loading matches…"):
                try:
                    all_matches = fetch_matches(st.session_state.season, event["code"])
                    quals  = [m for m in all_matches if m.get("tournamentLevel") == "Quals"]
                    played = [m for m in quals      if m.get("hasBeenPlayed")]
                    st.session_state.event  = event
                    st.session_state.played = played
                    st.session_state.opr    = {}
                    st.session_state.step   = 3
                    if not played:
                        st.warning("No played qual matches found for this event.")
                        st.session_state.step = 2
                except Exception as e:
                    st.error(f"Error: {e}")

# ── Step 3: Match selector ─────────────────────────────────────────────────────

if st.session_state.step >= 3:
    event  = st.session_state.event
    played = st.session_state.played

    with st.container(border=True):
        st.subheader(f"3. Select Matches — {event['name']}")

        score_field = st.radio(
            "Score metric",
            options=["totalPointsNp", "totalPoints"],
            format_func=lambda x: (
                "Total Points — no penalties  (recommended)"
                if x == "totalPointsNp"
                else "Total Points — includes opponent penalties"
            ),
            horizontal=True,
        )
        st.session_state.score_field = score_field

        rows = []
        for m in played:
            sc  = m.get("scores") or {}
            rs  = (sc.get("red")  or {}).get(score_field)
            bs  = (sc.get("blue") or {}).get(score_field)
            tms = m.get("teams", [])
            rt  = " / ".join(str(t["teamNumber"]) for t in tms if t.get("alliance") == "Red")
            bt  = " / ".join(str(t["teamNumber"]) for t in tms if t.get("alliance") == "Blue")
            lvl = m.get("tournamentLevel", "")
            abbr = {"Quals": "Q", "SemiFinals": "SF", "Finals": "F"}.get(lvl, lvl[:2])
            rows.append({
                "Include":      True,
                "Match":        f"{abbr}{m.get('id', '')}",
                "Red Alliance": rt,
                "Red Score":    int(rs) if rs is not None else None,
                "Blue Alliance":bt,
                "Blue Score":   int(bs) if bs is not None else None,
            })

        df = pd.DataFrame(rows)
        edited = st.data_editor(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Include":    st.column_config.CheckboxColumn("Include", default=True),
                "Red Score":  st.column_config.NumberColumn("Red Score"),
                "Blue Score": st.column_config.NumberColumn("Blue Score"),
            },
            disabled=["Match", "Red Alliance", "Red Score", "Blue Alliance", "Blue Score"],
            height=400,
        )

        n_sel = int(edited["Include"].sum())
        st.caption(f"{n_sel} / {len(df)} matches selected")

        if st.button("Calculate OPR →", type="primary"):
            sel_matches = [played[i] for i in edited[edited["Include"]].index.tolist()]
            if not sel_matches:
                st.warning("Select at least one match.")
            else:
                with st.spinner("Calculating…"):
                    opr = calculate_opr(sel_matches, score_field)
                    st.session_state.opr  = opr
                    st.session_state.step = 4
                    if not opr:
                        st.error("Could not compute OPR — check that matches have scores.")
                        st.session_state.step = 3

# ── Step 4: Results ────────────────────────────────────────────────────────────

if st.session_state.step >= 4 and st.session_state.opr:
    opr   = st.session_state.opr
    event = st.session_state.event

    with st.container(border=True):
        st.subheader("4. OPR Results")
        st.caption(
            f"**{event['name']}** · "
            f"metric: `{st.session_state.score_field}` · "
            f"{len(opr)} teams"
        )

        ranked = sorted(opr.items(), key=lambda kv: kv[1], reverse=True)
        max_opr = ranked[0][1] if ranked else 1.0

        results_df = pd.DataFrame([
            {"Rank": i + 1, "Team": team, "OPR": round(val, 2)}
            for i, (team, val) in enumerate(ranked)
        ])

        search_team = st.text_input("Search by team number", placeholder="e.g. 25620")
        if search_team.strip():
            results_df = results_df[
                results_df["Team"].astype(str).str.contains(search_team.strip())
            ]

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "OPR": st.column_config.ProgressColumn(
                    "OPR",
                    min_value=0,
                    max_value=max_opr,
                    format="%.2f",
                ),
            },
        )

        st.button("Start Over", on_click=reset)
