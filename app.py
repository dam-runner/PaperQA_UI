"""Streamlit entry point; application code lives in paperqa_ui/chat.py."""

from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    import sys
    print("Start this app with Streamlit, from the project root:\n"
          r".\venv\Scripts\python.exe -X utf8 -m streamlit run app.py", file=sys.stderr)
    raise SystemExit(2)

from paperqa_ui.runtime import configure_runtime_logging
configure_runtime_logging()
from paperqa_ui.chat import main

main()
