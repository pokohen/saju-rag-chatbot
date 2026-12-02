"""Vercel에서 Streamlit 앱(app.py)을 여는 ASGI 진입점이에요."""

from pathlib import Path

import streamlit as st

app = st.App(Path(__file__).with_name("app.py"))
