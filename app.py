import streamlit as st
import os
import sys

# Ensure playground dir is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import db
db.init_db()

st.set_page_config(
    page_title="Barometer VET Skills — Playground",
    page_icon="🎯",
    layout="wide",
)

st.markdown("""
<style>
.block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("## 🎯 Barometer VET Skills — Playground")

try:
    counts = db.kb_counts()
    col1, col2 = st.columns(2)
    col1.metric("KB Trends", counts["trends"])
    col2.metric("KB Skills", counts["skills"])
except Exception as e:
    st.warning(f"KB count error: {e}")

api_key = os.getenv("OPENROUTER_API_KEY", "")
if not api_key:
    st.warning("⚠️ Set OPENROUTER_API_KEY in .env to enable pipeline execution.")

st.divider()

tab1, tab2, tab3 = st.tabs(["📚 Library", "🔬 Test", "📋 Feedback Log"])

with tab1:
    try:
        from ui.library import render_library
        render_library()
    except Exception as e:
        st.error(f"Library error: {e}")
        import traceback
        st.code(traceback.format_exc())

with tab2:
    try:
        from ui.test_view import render_test_view
        render_test_view(api_key)
    except Exception as e:
        st.error(f"Test view error: {e}")
        import traceback
        st.code(traceback.format_exc())

with tab3:
    try:
        from ui.feedback_log import render_feedback_log
        render_feedback_log()
    except Exception as e:
        st.error(f"Feedback log error: {e}")
        import traceback
        st.code(traceback.format_exc())
