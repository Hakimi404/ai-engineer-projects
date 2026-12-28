"""Trip planner with a map.

streamlit run trip_planner/app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm import get_client  # noqa: E402
from trip_planner.agent import TripAgent  # noqa: E402
from trip_planner.places import INTERESTS, distance_km, search_guide, search_places  # noqa: E402

COLORS = [[31, 119, 180], [214, 90, 30], [44, 140, 80], [150, 80, 170], [190, 60, 90], [90, 90, 90], [150, 130, 30]]

st.set_page_config(page_title="Trip planner", layout="wide")
# The free map servers should not get the same question twice
cached = {"search_places": st.cache_data(ttl=86400)(search_places),
          "search_guide": st.cache_data(ttl=86400)(search_guide)}


def draw_map(days):
    rows = [{**stop, "day": day["day"], "color": COLORS[(day["day"] - 1) % len(COLORS)]}
            for day in days for stop in day["stops"]]
    paths = [{"path": [[s["lon"], s["lat"]] for s in day["stops"]],
              "color": COLORS[(day["day"] - 1) % len(COLORS)], "name": day["title"], "day": day["day"]} for day in days]
    frame = pd.DataFrame(rows)
    st.pydeck_chart(pdk.Deck(
        initial_view_state=pdk.data_utils.compute_view(frame[["lon", "lat"]]),
        layers=[pdk.Layer("PathLayer", paths, get_path="path", get_color="color", width_min_pixels=2),
                pdk.Layer("ScatterplotLayer", frame, get_position=["lon", "lat"], get_fill_color="color",
                          get_radius=60, radius_min_pixels=6, pickable=True)],
        tooltip={"text": "Day {day}: {name}"}))


def run(action):
    try:
        with st.spinner("Looking up places and planning ..."):
            st.session_state.plan = action()
    except Exception as error:
        st.error(str(error))


st.title("Trip planner")
with st.sidebar.form("trip"):
    city = st.text_input("City", "Lisbon")
    days = st.slider("Days", 1, 7, 3)
    interests = st.multiselect("Interests", list(INTERESTS), default=["history", "food"])
    notes = st.text_input("Anything else?", placeholder="e.g. not much walking")
    if st.form_submit_button("Plan my trip") and interests:
        st.session_state.agent = TripAgent(get_client(), cached)
        st.session_state.days = days
        run(lambda: st.session_state.agent.plan(city, days, interests, notes))

if "plan" in st.session_state:
    plan = st.session_state.plan
    shown = st.selectbox("Show", ["All days"] + ["Day {0}".format(d["day"]) for d in plan["days"]])
    selected = [d for d in plan["days"] if shown in ("All days", "Day {0}".format(d["day"]))]
    left, right = st.columns([2, 3])
    with right:
        draw_map(selected)
    with left:
        for day in selected:
            st.subheader("Day {day}: {title}".format(**day))
            st.caption("At least {0:.1f} km from the first to the last stop".format(distance_km(day["stops"])))
            for stop in day["stops"]:
                st.markdown("**{name}** ({time})  \n{tip}".format(**stop))
        st.download_button("Save as JSON", json.dumps(plan, indent=2, ensure_ascii=False), "trip.json")
    if wish := st.chat_input("Change something, e.g. more parks on day 2"):
        run(lambda: st.session_state.agent.change(wish, st.session_state.days))
        st.rerun()
    st.caption("Places © OpenStreetMap contributors (ODbL). Guide texts: Wikivoyage (CC BY-SA).")
