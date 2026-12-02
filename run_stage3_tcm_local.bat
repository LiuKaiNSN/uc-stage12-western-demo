@echo off
REM TCM Integrated Stage3-only local preview (port 8514).
REM Does NOT start Paper1, Hub, Baseline Stage3, or the thesis full app.
cd /d F:\KeTi\Project\deploy\uc-stage12-western-demo
start "" http://localhost:8514
F:\KeTi\Project\.venv\Scripts\streamlit.exe run streamlit_app_stage3_tcm.py --server.port 8514
pause
