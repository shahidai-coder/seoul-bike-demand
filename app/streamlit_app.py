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
st.logo(str(Path(__file__).resolve().parent / "static" / "logo.svg"), size="large")

from app import components as ui, utils  # noqa: E402

ui.inject_css()

missing = utils.missing_files()
if missing:
    st.error("The trained model isn't here yet, so there's nothing to forecast with.")
    st.markdown("Run these two commands from the project folder, then reload this page:\n\n"
                "```\npython -m src.train\npython -m src.evaluate\n```")
    st.caption("Missing: " + ", ".join(p.relative_to(ROOT).as_posix() for p in missing))
    st.stop()

try:
    from app.views import about, home, how, predictor, report, whatif  # noqa: E402
    from app.views.shared import AUTHOR, DATASET_URL, GITHUB_URL, init_state  # noqa: E402

    utils.get_model()
    init_state(utils.get_meta())
except Exception as exc:  # friendly message instead of a stack trace
    st.error("The saved model couldn't be opened. This almost always means the installed scikit-learn "
             "version differs from the one it was trained with. Install the versions in requirements.txt.")
    st.caption(f"Details: {type(exc).__name__}: {exc}")
    st.stop()

pages = [
    st.Page(home.render, title="Overview", icon=":material/home:", url_path="home", default=True),
    st.Page(predictor.render, title="Forecast", icon=":material/pedal_bike:", url_path="predictor"),
    st.Page(whatif.render, title="What if", icon=":material/tune:", url_path="what-if"),
    st.Page(report.render, title="How well it works", icon=":material/insights:", url_path="report"),
    st.Page(how.render, title="How it works", icon=":material/schema:", url_path="how-it-works"),
    st.Page(about.render, title="About", icon=":material/info:", url_path="about"),
]
st.navigation(pages, position="top").run()
ui.footer(AUTHOR, GITHUB_URL, DATASET_URL)
