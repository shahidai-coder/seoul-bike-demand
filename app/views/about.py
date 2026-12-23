import streamlit as st

from app import components as ui, utils
from app.views.shared import AUTHOR, DATASET_URL, DOI_URL, GITHUB_URL


def render():
    meta = utils.get_meta()
    ui.page_head("About", "About this project",
                 f"A university group project by {AUTHOR}: Shahid Ali, Muhammad Azeem and Muhammad Abdullah. "
                 "It is an end-to-end scikit-learn pipeline, tuned "
                 "with cross-validation and tested once on data held back for the purpose.")

    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(border=True, key="card_about_data", height="stretch"):
            ui.box_title("The data")
            st.markdown(f"Hourly rentals from Seoul's public bike system (Ddareungi) with the weather for each hour, "
                        f"December 2017 to November 2018. Published by the "
                        f"[UCI Machine Learning Repository]({DATASET_URL}) under the CC BY 4.0 licence.")
            st.caption(f"Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. {DOI_URL}. "
                       "Introductory paper: Sathishkumar V E, Jangwoo Park and Yongyun Cho (2020), Using data mining "
                       "techniques for bike sharing demand prediction in metropolitan city, Computer Communications "
                       "153, 353 to 366.")
    with b:
        with st.container(border=True, key="card_about_model", height="stretch"):
            ui.box_title("The model")
            st.markdown(f"**HistGradientBoosting**, scikit-learn {meta['sklearn_version']}, with these settings:")
            ui.chips(meta["best_params"])
            st.markdown(f"The code is on [GitHub]({GITHUB_URL}).")

    ui.section("What it can't do", "Worth knowing before you trust a forecast.")
    ui.limits([
        ("It has only seen one year", "It forecasts too low for October and November, and it can't know how "
                                          "ridership has grown since 2018."),
        ("It doesn't look at recent rentals", "That would make it more accurate, but someone planning ahead "
                                                   "doesn't have those numbers yet."),
        ("It treats the weather as known", "In real use you would feed it a forecast, and that forecast's own "
                                                "error would add to the model's."),
        ("It can't extrapolate", "Outside the temperatures and rainfall it trained on, it repeats the nearest "
                                      "value it knows. The app warns you when that happens."),
    ])
    st.caption("Typefaces: Public Sans and IBM Plex Mono, both under the SIL Open Font License. Interface unslopped "
               "with [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky, CC BY 4.0.")
