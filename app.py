#!/usr/bin/env python3
"""Local Streamlit demo for the saved Kannada article classifier."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from src.wikitext_cleaner import clean_wikitext

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


@st.cache_resource
def load_assets():
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model_name = metadata["best_model"]
    model = joblib.load(MODEL_DIR / f"{model_name.lower()}.joblib")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    return metadata, model, vectorizer


st.set_page_config(page_title="Kannada Article Classifier", page_icon="📚", layout="centered")
st.title("ಕನ್ನಡ Wikipedia Article Classifier")
st.write("Paste Kannada article text or wikitext to see the categories suggested by the trained model.")

metadata_path = MODEL_DIR / "model_metadata.json"
if not metadata_path.exists():
    st.error("Saved model files are missing. Train the models first with `python -m src.train_models`.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
required_sklearn = metadata.get("scikit_learn_version")
if required_sklearn and sklearn.__version__ != required_sklearn:
    st.error(
        f"This model requires scikit-learn {required_sklearn}, but this Streamlit "
        f"process is using {sklearn.__version__}. Stop the app and launch it with "
        "the project's Python environment using `./.venv/bin/python -m streamlit run app.py`."
    )
    st.stop()

try:
    metadata, model, vectorizer = load_assets()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

st.caption(
    f"Model: {metadata['best_model']} · {len(metadata['categories']):,} Wikipedia categories · "
    f"{metadata['vectorizer']['actual_features']:,} TF-IDF features"
)
text = st.text_area(
    "Article text",
    height=260,
    placeholder="ಉದಾಹರಣೆ: ಕನ್ನಡದಲ್ಲಿ ಲೇಖನದ ಪಠ್ಯವನ್ನು ಇಲ್ಲಿ ಅಂಟಿಸಿ…",
)

if st.button("Classify article", type="primary", disabled=not text.strip()):
    cleaned = clean_wikitext(text)
    if not cleaned:
        st.warning("No usable text remained after removing wiki markup.")
    else:
        matrix = vectorizer.transform([cleaned])
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(matrix)[0]
            score_label = "Model score (one-vs-rest; not calibrated)"
        else:
            scores = model.decision_function(matrix)[0]
            score_label = "Decision score (not a probability)"
        order = scores.argsort()[::-1][:3]
        predictions = pd.DataFrame([
            {"Rank": rank, "Category": metadata["categories"][i], score_label: float(scores[i])}
            for rank, i in enumerate(order, start=1)
        ])
        st.subheader("Suggested categories")
        st.dataframe(predictions, hide_index=True, width="stretch")
        st.caption("The corpus uses multi-label Wikipedia tags. Scores rank categories; they are not calibrated confidence values.")

st.divider()
st.caption("CPU-only TF-IDF classifier trained from the Kannada Wikipedia dump. No external inference API is used.")
