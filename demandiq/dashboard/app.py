"""The frame around every page: menu, logo, styles and what to show when something fails."""

import logging

import streamlit as st

from demandiq.config import PROJECT_ROOT, load_settings
from demandiq.dashboard import ui
from demandiq.dashboard.client import ApiUnavailable
from demandiq.errors import DemandIQError
from demandiq.logging_config import configure_logging

logger = logging.getLogger(__name__)

FOLDER = PROJECT_ROOT / "demandiq" / "dashboard" / "pages"
PAGES = {
    "": [("overview", "Overview", "space_dashboard")],
    "Forecasting": [("forecasts", "Product Forecasts", "show_chart"),
                    ("models", "Model Comparison", "leaderboard")],
    "Inventory": [("stock", "Stock Status", "inventory_2"),
                  ("recommendations", "Recommendations", "shopping_cart"),
                  ("simulator", "Simulator", "tune")],
    "Market": [("pricing", "Pricing", "sell"), ("promotions", "Promotions", "campaign"),
               ("customers", "Customers", "group"), ("baskets", "Baskets", "shopping_basket")],
    "Data": [("datasets", "Datasets", "database")],
}


def main() -> None:
    st.set_page_config(page_title="DemandIQ", page_icon=":material/monitoring:", layout="wide", initial_sidebar_state=240)
    st.html(ui.CSS)
    st.logo(ui.LOGO, size="large")
    page = st.navigation({
        group: [st.Page(FOLDER / f"{name}.py", title=title, icon=f":material/{icon}:", url_path=name,
                        default=name == "overview") for name, title, icon in pages]
        for group, pages in PAGES.items()}, expanded=True)
    if st.sidebar.button("Reload data", icon=":material/refresh:", type="tertiary", key="reload",
                         help="Read everything from the API again"):
        st.cache_data.clear()
    try:
        settings = load_settings()
        if not logging.getLogger("demandiq").handlers:
            configure_logging(settings.log_level)
        page.run()
    except DemandIQError as exc:
        failure(exc)
    except Exception:
        # Streamlit's own signals to stop or rerun are not Exceptions, so they pass.
        logger.exception("The page %s failed", page.title)
        failure(DemandIQError("Something went wrong on this page. The details are in the log"))


def failure(error: DemandIQError) -> None:
    with st.container(key="card_failure"):
        st.error(f"**{ui.plain(error)}.**", icon=":material/error:")
        if isinstance(error, ApiUnavailable):
            st.markdown("The dashboard shows nothing without the API. Check that the API and its database are "
                        "running and that `DEMANDIQ_API_URL` is its address, then try again.")
        # The click itself runs the page again. Another rerun here would send every request twice.
        st.button("Try again", type="primary", icon=":material/refresh:", key="retry")
