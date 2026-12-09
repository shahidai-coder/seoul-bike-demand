import streamlit as st

from app import components as ui, utils
from app.views.shared import AUTHOR, DATASET_URL, DOI_URL, GITHUB_URL


def render():
    meta = utils.get_meta()
    st.markdown("# About")
    st.markdown(f"I'm {AUTHOR}. I built this as a university project: an end-to-end scikit-learn pipeline, tuned "
                f"with cross-validation and tested once on data held back for the purpose. The code is on "
                f"[GitHub]({GITHUB_URL}).")

    st.markdown("## The data")
    st.markdown(f"Hourly rentals from Seoul's public bike system (Ddareungi) with the weather for each hour, "
                f"December 2017 to November 2018. Published by the "
                f"[UCI Machine Learning Repository]({DATASET_URL}) under the CC BY 4.0 licence.")
    st.caption(f"Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. {DOI_URL}. "
               "Introductory paper: Sathishkumar V E, Jangwoo Park and Yongyun Cho (2020), Using data mining "
               "techniques for bike sharing demand prediction in metropolitan city, Computer Communications 153, "
               "353 to 366.")

    st.markdown("## What it can't do")
    st.markdown(
        "- **It has only seen one year.** It forecasts too low for October and November, and it can't know how "
        "ridership has grown since 2018.\n"
        "- **It doesn't look at recent rentals.** That would make it more accurate, but someone planning ahead "
        "doesn't have those numbers yet.\n"
        "- **It treats the weather as known.** In real use you would feed it a forecast, and that forecast's own "
        "error would add to the model's.\n"
        "- **It can't extrapolate.** Outside the temperatures and rainfall it trained on, it just repeats the "
        "nearest value it knows. The app warns you when that happens.")

    st.markdown("## The model")
    st.markdown(f"HistGradientBoosting, scikit-learn {meta['sklearn_version']}, with these settings:")
    ui.chips(meta["best_params"])
    st.caption("Typefaces: Bricolage Grotesque and Public Sans, both under the SIL Open Font License.")
