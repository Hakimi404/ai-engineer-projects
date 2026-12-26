"""Chat that keeps a company handbook up to date.

streamlit run writing_assistant/app.py
"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from llm import get_client, run_tools  # noqa: E402
from writing_assistant.handbook import TOOLS, Handbook  # noqa: E402

SYSTEM = ("You help an HR manager with the company handbook. Read a section before you change it, keep the "
          "parts nobody asked to change, look people up instead of guessing, and say briefly what you did.")

st.title("Handbook assistant")
handbook = Handbook(HERE / "content")
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM}]
    st.session_state.shown = []

with st.sidebar:
    st.header("Sections")
    for section in handbook.list_sections():
        with st.expander(section):
            st.markdown(handbook.read_section(section))

for role, text, calls in st.session_state.shown:
    with st.chat_message(role):
        for call in calls:
            with st.expander("Used " + call["name"]):
                st.json(call)
        st.markdown(text)

if question := st.chat_input("e.g. Add a section about working from home"):
    st.session_state.shown.append(("user", question, []))
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Working ..."):
        answer, log = run_tools(get_client(), st.session_state.messages, TOOLS, handbook.functions())
    st.session_state.shown.append(("assistant", answer, log))
    st.rerun()
