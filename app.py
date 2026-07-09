# app.py -> deploy on Streamlit Community Cloud from a GitHub repo
#
# BrightPress internal AI-Text Detector.
#
# This app loads a pre-trained scikit-learn pipeline (TF-IDF + Logistic
# Regression) bundled directly in this repo at model/ai_text_detector.joblib.
# No Hugging Face Hub, no secrets, no large downloads at runtime -- the
# whole model is ~60KB and ships in git, so this deploys reliably on
# Streamlit Community Cloud's free tier.
#
# Train / retrain the model with: python train_model.py

import json
from pathlib import Path

import joblib
import streamlit as st

st.set_page_config(page_title="AI Text Detector — BrightPress", page_icon="🔍", layout="centered")

MODEL_PATH = "model/ai_text_detector.joblib"
SCOREBOARD_PATH = "model/scoreboard.json"
MAX_CHARS = 4000


@st.cache_resource(show_spinner="Loading detector model…")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_scoreboard():
    if Path(SCOREBOARD_PATH).exists():
        return json.loads(Path(SCOREBOARD_PATH).read_text())
    return None


st.title("AI Text Detector — BrightPress internal tool")
st.caption(
    "Paste reader submissions or student writing below to get a HUMAN / "
    "AI-GENERATED verdict with a confidence score."
)

if not Path(MODEL_PATH).exists():
    st.error(
        f"No trained model found at `{MODEL_PATH}`. Run `python train_model.py` "
        "first, commit the resulting `model/` folder, and redeploy."
    )
    st.stop()

model = load_model()
scoreboard = load_scoreboard()

with st.sidebar:
    st.markdown("### About")
    st.write(
        "A TF-IDF + Logistic Regression classifier, adversarially hardened "
        "through one attack/retrain cycle (see `train_model.py` and the "
        "companion notebook, *Case Study H*, for the full DistilBERT/GAN-style "
        "version of this exercise)."
    )
    if scoreboard:
        st.markdown("---")
        st.markdown("**Measured performance**")
        st.write(f"Round-2 test accuracy: {scoreboard['round2_accuracy']:.0%}")
        st.write(f"Round-2 fooled by a fresh attack: {scoreboard['round2_fooled_fresh_attack']:.0%}")
    st.markdown("---")
    st.markdown(
        "**Not validated for other genres** (e.g. academic essays). "
        "Always pair a flagged result with human review — see the "
        "usage policy memo."
    )

text = st.text_area(
    "Paste the text to check:",
    height=220,
    max_chars=MAX_CHARS,
    placeholder="Paste a reader submission, essay, or article excerpt here…",
)

col1, col2 = st.columns([1, 3])
analyse = col1.button("Analyse", type="primary")

if analyse:
    if not text.strip():
        st.info("Paste some text first.")
    else:
        proba = model.predict_proba([text])[0]  # [P(HUMAN), P(AI)]
        verdict = "AI-GENERATED" if proba[1] > proba[0] else "HUMAN-WRITTEN"
        confidence = float(max(proba))

        st.subheader(f"Verdict: {verdict}")
        st.progress(confidence)
        st.caption(f"Confidence: {confidence:.0%}")

        st.warning(
            "This tool has a measured false-accusation rate. "
            "Never use it as sole evidence against a person. "
            "See the usage policy memo for approved use cases and confidence thresholds."
        )
