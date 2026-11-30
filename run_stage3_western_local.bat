@echo off
REM Stage3 Baseline-only local preview (port 8513).
REM Does NOT start Paper1, Hub, or the thesis full app.
cd /d F:\KeTi\Project\deploy\uc-stage12-western-demo
start "" http://localhost:8513
F:\KeTi\Project\.venv\Scripts\streamlit.exe run streamlit_app_stage3_western.py --server.port 8513
pause
