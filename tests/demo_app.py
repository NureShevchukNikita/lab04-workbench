"""Офлайн-демо Streamlit UI (без викликів Gemini API): uv run streamlit run tests/demo_app.py."""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from streamlit_app import render_app
from tests.fakes import make_fake_service

st.set_page_config(
    page_title="Planning Poker Workbench (DEMO)",
    page_icon="🃏",
    layout="wide",
)

if "demo_service" not in st.session_state:
    demo_dir = Path(tempfile.mkdtemp(prefix="pp_demo_"))
    svc, vault = make_fake_service(demo_dir, scenario="two_rounds")
    st.session_state["demo_service"] = svc
    st.session_state["demo_vault"] = str(vault)

st.info(
    f"Демо-режим (офлайн, без Gemini API). Тимчасове сховище: `{st.session_state['demo_vault']}`"
)
render_app(st.session_state["demo_service"])
