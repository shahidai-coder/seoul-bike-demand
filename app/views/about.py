import streamlit as st

from app import components as ui, utils
from app.views.shared import AUTHOR, DATASET_URL, DOI_URL, GITHUB_URL


def render():
    meta = utils.get_meta()
    st.markdown("## ℹ️ About")
    st.markdown(f"Built by **{AUTHOR}** as a university project: an end-to-end scikit-learn pipeline with "
                f"cross-validated hyperparameter search, evaluated on a held-out test set. "
                f"Source code: [{GITHUB_URL.removeprefix('https://')}]({GITHUB_URL})")

    st.markdown("### Dataset")
    st.markdown(f"Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. "
                f"[{DOI_URL}]({DOI_URL}) — licensed **CC BY 4.0**. [Dataset page]({DATASET_URL})")
    st.caption("Introductory paper: Sathishkumar V E, Jangwoo Park, Yongyun Cho (2020), "
               "“Using data mining techniques for bike sharing demand prediction in metropolitan city”, "
               "Computer Communications 153, 353–366.")

    st.markdown("### Limitations")
    sp = meta["split"]
    st.markdown(
        f"- **One year of data.** The test months ({sp['test_start']} → {sp['test_end']}) have no earlier "
        "autumn in training; the model under-predicts Oct–Nov.\n"
        "- **No lag features.** Recent rentals would improve accuracy, but a user planning ahead doesn't know "
        "them.\n"
        "- **Weather is assumed known.** Real use needs a forecast, whose own error would add to the model's.\n"
        "- **Extrapolation.** Tree models predict flat outside the training range — the app warns you.\n"
        "- **2017–2018 only.** Ridership patterns may have changed since.")

    st.markdown("### Model")
    st.markdown(f"`{meta['model_name']}` · scikit-learn {meta['sklearn_version']}")
    ui.chips(meta["best_params"])
