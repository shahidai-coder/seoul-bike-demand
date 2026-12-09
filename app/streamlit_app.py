"""Entry point: `streamlit run app/streamlit_app.py`.

Streamlit puts app/ on sys.path; we add the repo root as well so that both
`src` (needed to unpickle the pipeline's add_time_features) and the `app`
package import the same way locally, in tests and on Streamlit Cloud.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Seoul Bike Demand Forecaster", page_icon="🚲", layout="wide")

from app import components as ui, utils  # noqa: E402

ui.inject_css()

missing = utils.missing_files()
if missing:
    st.error("The trained model or results files are missing, so the app can't start yet.")
    st.markdown("Run these from the project root, then reload:\n\n"
                "```\npython -m src.train\npython -m src.evaluate\n```")
    st.caption("Missing: " + ", ".join(p.relative_to(ROOT).as_posix() for p in missing))
    st.stop()

try:
    from app.views import about, home, how, predictor, report, whatif  # noqa: E402
    from app.views.shared import init_state  # noqa: E402

    utils.get_model()
    init_state(utils.get_meta())
except Exception as exc:  # friendly message instead of a stack trace
    st.error("The model could not be loaded. The most common cause is a scikit-learn version that "
             "differs from the one used for training — install the pinned versions from requirements.txt.")
    st.caption(f"Details: {type(exc).__name__}: {exc}")
    st.stop()

pages = [
    st.Page(home.render, title="Home", icon="🏠", url_path="home", default=True),
    st.Page(predictor.render, title="Live Predictor", icon="🔮", url_path="predictor"),
    st.Page(whatif.render, title="What-If Lab", icon="🧪", url_path="what-if"),
    st.Page(report.render, title="Model Report", icon="📊", url_path="report"),
    st.Page(how.render, title="How It Works", icon="🧠", url_path="how-it-works"),
    st.Page(about.render, title="About", icon="ℹ️", url_path="about"),
]
st.navigation(pages, position="top").run()
