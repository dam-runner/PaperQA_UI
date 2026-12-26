"""Streamlit entry point; application code lives in paperqa_ui/chat.py."""

from paperqa_ui.runtime import configure_runtime_logging

configure_runtime_logging()

from paperqa_ui.chat import main

main()
