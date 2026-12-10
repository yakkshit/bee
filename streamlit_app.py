# Bee Analytics Studio Main Application
import sys
import logging
import streamlit as st

# Suppress stale browser media cache warning spam (MediaFileHandler)
logging.getLogger("streamlit.web.server.media_file_handler").setLevel(logging.ERROR)
logging.getLogger("tornado.access").setLevel(logging.ERROR)

from modules.styles import (
    inject_custom_styles,
    render_sidebar_controls,
    render_hero_banner,
    render_metadata_expander
)
from modules.tab_single import render_single_batch_tab
from modules.tab_multi import render_multi_batch_tab
from modules.tab_survival import render_survival_tab
from modules.tab_thermal_consumption import render_thermal_consumption_tab
from modules.tab_ai_plots import render_ai_plots_tab
from modules.tab_spss import render_spss_tab
from modules.tab_doc import render_doc_page

# Page configuration
st.set_page_config(
    page_title="Bee Analytics Studio",
    page_icon="🐝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply UI design system & theme styling
inject_custom_styles()

# Check for query param route: ?page=doc
if st.query_params.get("page") == "doc":
    col_back, _ = st.columns([1, 5])
    with col_back:
        if st.button("⬅️ Return to Main Studio"):
            st.query_params.clear()
            st.rerun()
    render_doc_page()
    st.stop()

# Sidebar aesthetic & statistical controls
settings = render_sidebar_controls()

# Top Hero header banner & Metadata sheet editor
render_hero_banner()
render_metadata_expander()

# Global Header Download Center (One-Click Bulk Downloads)
from modules.global_exporter import render_header_global_download
render_header_global_download(settings=settings)

# Global Plot Search & Direct Navigator
from modules.plot_search import render_global_plot_search
render_global_plot_search()

# Main Application Tabs
tab1, tab2, tab3, tab_therm, tab4, tab5, tab6 = st.tabs([
    "🐝 Single CSV Analysis",
    "📈 Multi-CSV Probit Comparison",
    "🔬 Survival Statistics (Log-Rank & Cox Regression)",
    "🌡️ Temperature × Pesticide Consumption",
    "🤖 AI Plot Studio (ChatGPT Code Runner)",
    "🔮 SPSS Suite (Coming Soon)",
    "📖 Scientific Documentation (/doc)"
])

with tab1:
    render_single_batch_tab(settings)

with tab2:
    render_multi_batch_tab(settings)

with tab3:
    render_survival_tab()

with tab_therm:
    render_thermal_consumption_tab()

with tab4:
    render_ai_plots_tab()

with tab5:
    render_spss_tab()

with tab6:
    render_doc_page()
