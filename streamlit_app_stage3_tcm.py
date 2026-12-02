"""Paper 4 — TCM Integrated Stage 3 only (Montreal E1/E2/E3).

Dedicated Cloud entry. Does NOT replace or modify:
  - streamlit_app.py                 (Paper 1)
  - streamlit_app_hub.py             (Paper 2)
  - streamlit_app_stage3_western.py  (Baseline Stage 3)
  - streamlit_app_full.py            (Thesis Ch.4 full system)

Streamlit Cloud: create a *new* app with Main file = this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from src.artifacts import validate_config
from src.config_loader import load_config
from src.inference import load_stage3_model
from src.ui.western_stage3 import render_western_stage3

PROFILE = "stage3_tcm"
CONFIG_NAME = "tcm_stage3.yaml"

st.set_page_config(
    page_title="UC Montreal Extent — TCM Integrated Stage 3",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg = load_config(name=CONFIG_NAME, profile=PROFILE)

with st.sidebar:
    st.title("TCM Integrated Stage 3")
    st.caption("Montreal E1 / E2 / E3 — Baseline features + TCM encodings")
    st.markdown(
        "**Scope:** This demo is **Stage 3 only** (TCM Integrated Model).  \n"
        "**范围：** 本页仅含中西医融合 Stage 3（Montreal 病变范围），不含 Stage 1/2，也不含基线 Stage 3。"
    )
    st.divider()
    st.markdown(
        "Separate from the thesis full-system app and from the Baseline Stage 3 demo.  \n"
        "与博士论文全模型平台及基线 Stage 3 演示入口分离。"
    )
    with st.expander("Disclaimer / 免责声明", expanded=False):
        st.markdown(cfg["disclaimer"]["en"])
        st.markdown(cfg["disclaimer"]["zh"])

errors = validate_config(cfg)
if errors:
    st.error("Startup validation failed:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()


@st.cache_resource(show_spinner=False, max_entries=1)
def _load():
    return load_stage3_model(cfg)


st.header("UC Montreal Extent — TCM Integrated Model (Stage 3)")
st.header("溃疡性结肠炎 Montreal 病变范围 — 中西医融合模型（Stage 3）")
st.markdown(
    "Inference demo for **Montreal classification** among patients with ulcerative colitis: "
    "**E1** (proctitis) / **E2** (left-sided) / **E3** (extensive).  "
    "Locked CatBoost model with TCM encodings; E3 pathway flag uses the external DCA operating point.  "
    "**仅中西医融合 Stage 3；与 Stage 1/2 分段独立，非概率级联。**"
)

with st.spinner("Loading Stage 3 model… / 正在加载 Stage 3 模型…"):
    artifacts = _load()

render_western_stage3(cfg, artifacts)
