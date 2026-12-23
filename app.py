"""Streamlit entry point for the private DisasterLens AI prototype."""

import streamlit as st

st.set_page_config(page_title="DisasterLens AI | CodeNova", layout="wide", initial_sidebar_state="expanded")

from frontend.dashboard import render

render()
