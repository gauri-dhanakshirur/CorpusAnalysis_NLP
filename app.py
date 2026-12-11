#!/usr/bin/env python3
"""Interactive Kannada Wikipedia classifier and evaluation dashboard."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st

from src.wikitext_cleaner import KANNADA_RE, TOKEN_RE, clean_wikitext

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PROCESSED_DATA = ROOT / "data/processed/kannada_classification_articles.jsonl.gz"


@st.cache_resource
def load_assets():
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model_name = metadata["best_model"]
    model = joblib.load(MODEL_DIR / f"{model_name.lower()}.joblib")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    return metadata, model, vectorizer


@st.cache_data
def load_dashboard_data():
    return {
        "comparison": pd.read_csv(RESULTS_DIR / "model_comparison.csv"),
        "audit": pd.read_csv(RESULTS_DIR / "dataset_audit.csv"),
        "classes": pd.read_csv(RESULTS_DIR / "class_distribution.csv"),
        "labels": pd.read_csv(RESULTS_DIR / "per_label_metrics.csv"),
        "examples": pd.read_csv(RESULTS_DIR / "sample_predictions.csv"),
        "errors": pd.read_csv(RESULTS_DIR / "misclassified_examples.csv"),
        "summary": json.loads((RESULTS_DIR / "training_summary.json").read_text(encoding="utf-8")),
    }


@st.cache_data(show_spinner="Loading held-out article text…")
def load_article_text(page_id: int) -> str:
    """Read one selected test article from the compressed article-aligned dataset."""
    if not PROCESSED_DATA.exists():
        return ""
    with gzip.open(PROCESSED_DATA, "rt", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["page_id"]) == int(page_id):
                return row.get("text", "")
    return ""


def metric_value(audit: pd.DataFrame, name: str, default=0):
    rows = audit.loc[audit["metric"] == name, "value"]
    if rows.empty:
        return default
    try:
        return int(float(rows.iloc[0]))
    except (TypeError, ValueError):
        return rows.iloc[0]


def display_number(value) -> str:
    return f"{int(value):,}" if pd.notna(value) else "—"


st.set_page_config(page_title="Kannada Classifier Lab", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px;}
      [data-testid="stMetric"] {background: #f5f7fb; border: 1px solid #e7eaf1;
        padding: 14px 16px; border-radius: 12px; color: #111827 !important;}
      [data-testid="stMetric"] label,
      [data-testid="stMetricLabel"],
      [data-testid="stMetricValue"],
      [data-testid="stMetricDelta"] {color: #111827 !important;}
      [data-testid="stMetric"] [data-testid="stMarkdownContainer"],
      [data-testid="stMetric"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stMetric"] svg {color: #111827 !important; fill: #111827 !important;}
      [data-testid="stWidgetLabel"],
      [data-testid="stWidgetLabel"] p,
      [data-testid="stCaptionContainer"],
      [data-testid="stCaptionContainer"] p,
      [data-testid="stDataFrame"] {color: #111827 !important;}
      [data-testid="stTabs"] button {color: #111827 !important;}
      [data-testid="stSidebar"],
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color: #ffffff !important;}
      [data-testid="stSidebar"] svg {fill: #ffffff !important; color: #ffffff !important;}
      .hero-note {color: #626b7b; font-size: 1rem; margin-top: -0.5rem;}
      div[data-testid="stTabs"] button {font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("ಕನ್ನಡ Wikipedia · Classification Lab")
st.markdown(
    '<p class="hero-note">Explore model quality, category behavior, held-out examples, and try the trained multi-label classifier.</p>',
    unsafe_allow_html=True,
)

metadata_path = MODEL_DIR / "model_metadata.json"
if not metadata_path.exists():
    st.error("Saved model files are missing. Train the models first with `python -m src.train_models`.")
    st.stop()

metadata_on_disk = json.loads(metadata_path.read_text(encoding="utf-8"))
required_sklearn = metadata_on_disk.get("scikit_learn_version")
if required_sklearn and sklearn.__version__ != required_sklearn:
    st.error(
        f"This model requires scikit-learn {required_sklearn}, but this Streamlit process is using "
        f"{sklearn.__version__}. Launch with `./.venv/bin/python -m streamlit run app.py`."
    )
    st.stop()

try:
    metadata, model, vectorizer = load_assets()
    dashboard = load_dashboard_data()
except Exception as exc:
    st.error(f"Could not load the saved project artifacts: {exc}")
    st.stop()

summary = dashboard["summary"]
audit = dashboard["audit"]
comparison = dashboard["comparison"]
class_distribution = dashboard["classes"]
per_label = dashboard["labels"]
examples = dashboard["examples"]

with st.sidebar:
    st.header("Project")
    st.caption(f"Selected model · **{metadata['best_model']}**")
    st.caption(f"Scikit-learn · {sklearn.__version__}")
    st.caption("CPU inference · 88 retained Wikipedia tags")
    st.divider()
    st.markdown("**Task**")
    st.caption("Multi-label tagging: an article can receive several Wikipedia categories. Scores rank labels and are not calibrated confidence values.")

main_tab, dashboard_tab = st.tabs(["✍️ Classify an article", "📊 Evaluation dashboard"])

with main_tab:
    top1, top2, top3, top4 = st.columns(4)
    top1.metric("Test macro F1", f"{summary['test_metrics']['macro_f1']:.3f}", help="Equal weight for each of the 88 categories.")
    top2.metric("Test weighted F1", f"{summary['test_metrics']['weighted_f1']:.3f}", help="Weights each category by its test-set support.")
    top3.metric("Test articles", display_number(summary["test_articles"]))
    top4.metric("TF-IDF features", display_number(summary["feature_count"]))

    st.subheader("Try the classifier")
    st.caption("Paste Kannada article prose or wikitext. Adjust the cutoff to control how many labels are returned.")

    sample_lookup = {}
    if not examples.empty:
        for _, row in examples.iterrows():
            sample_lookup[int(row["page_id"])] = str(row["title"])
    sample_ids = list(sample_lookup)
    sample_cols = st.columns([3, 1])
    if sample_ids:
        selected_sample = sample_cols[0].selectbox(
            "Optional: load a held-out test article",
            options=[None, *sample_ids],
            format_func=lambda value: "Choose a test example…" if value is None else sample_lookup[value],
            key="sample_article_id",
        )
        if sample_cols[1].button("Load example", disabled=selected_sample is None, use_container_width=True):
            loaded_text = load_article_text(selected_sample)
            if loaded_text:
                st.session_state["classifier_text"] = loaded_text
                st.session_state["loaded_sample_id"] = selected_sample
                st.session_state["loaded_sample_text"] = loaded_text
                st.session_state.pop("classification_result", None)
                st.rerun()
            st.warning("Could not find text for this held-out example.")

    with st.form("classifier_form"):
        article_text = st.text_area(
            "Article text",
            key="classifier_text",
            height=250,
            placeholder="ಉದಾಹರಣೆ: ಕನ್ನಡದಲ್ಲಿ ಲೇಖನದ ಪಠ್ಯವನ್ನು ಇಲ್ಲಿ ಅಂಟಿಸಿ…",
        )
        controls = st.columns([1, 1, 2])
        score_is_probability = hasattr(model, "predict_proba")
        initial_threshold = float(metadata.get("threshold", 0.5))
        if score_is_probability:
            threshold = controls[0].slider("Label cutoff", 0.0, 1.0, min(max(initial_threshold, 0.0), 1.0), 0.01,
                                            help="A label is selected when its one-vs-rest model score is at least this value.")
        else:
            threshold = controls[0].slider("Label cutoff", -2.0, 2.0, 0.0, 0.05,
                                            help="LinearSVC margins are ranking scores, not probabilities.")
        top_k = controls[1].select_slider("Ranked labels", options=[3, 5, 8, 10, 15, 20], value=8)
        show_cleaned = controls[2].checkbox("Show cleaned text after classification", value=False)
        submitted = st.form_submit_button("Classify article", type="primary", use_container_width=True)

    if submitted:
        cleaned = clean_wikitext(article_text)
        if not cleaned:
            st.session_state.pop("classification_result", None)
            st.warning("No readable text remained after removing wiki markup.")
        else:
            matrix = vectorizer.transform([cleaned])
            scores = (model.predict_proba(matrix)[0] if score_is_probability else model.decision_function(matrix)[0])
            order = scores.argsort()[::-1]
            predicted = [i for i in order if scores[i] >= threshold]
            ranked = pd.DataFrame({
                "Rank": range(1, len(order) + 1),
                "Category": [metadata["categories"][i] for i in order],
                "Score": [float(scores[i]) for i in order],
                "Selected": [bool(scores[i] >= threshold) for i in order],
            })
            tokens = TOKEN_RE.findall(cleaned)
            kannada_tokens = sum(bool(KANNADA_RE.search(token)) for token in tokens)
            st.session_state["classification_result"] = {
                "cleaned": cleaned, "ranked": ranked, "predicted": predicted,
                "threshold": threshold, "score_type": "One-vs-rest score" if score_is_probability else "Decision margin",
                "token_count": len(tokens), "kannada_tokens": kannada_tokens,
                "active_features": int(matrix.nnz), "show_cleaned": show_cleaned,
                "sample_id": st.session_state.get("loaded_sample_id")
                if article_text == st.session_state.get("loaded_sample_text") else None,
            }

    result = st.session_state.get("classification_result")
    if result:
        st.divider()
        st.subheader("Suggested categories")
        stats = st.columns(4)
        stats[0].metric("Selected tags", len(result["predicted"]))
        stats[1].metric("Kannada tokens", display_number(result["kannada_tokens"]))
        stats[2].metric("All word tokens", display_number(result["token_count"]))
        stats[3].metric("Active TF-IDF features", display_number(result["active_features"]))

        if result["predicted"]:
            tags = "　 ·　 ".join(metadata["categories"][i] for i in result["predicted"])
            st.success(tags)
        else:
            st.info("No category reached the selected cutoff. Lower the cutoff or inspect the ranked labels below.")

        ranked = result["ranked"].head(top_k).copy()
        ranked["Score"] = ranked["Score"].round(4)
        left, right = st.columns([1.25, 1])
        with left:
            chart = (
                alt.Chart(ranked)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Score:Q", title=result["score_type"]),
                    y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                    color=alt.condition(alt.datum.Selected, alt.value("#3454D1"), alt.value("#B8C2D8")),
                    tooltip=["Rank:Q", "Category:N", "Score:Q", "Selected:N"],
                )
                .properties(height=max(260, min(520, 28 * len(ranked))))
            )
            st.altair_chart(chart, use_container_width=True)
        with right:
            st.markdown("**Ranked categories**")
            st.dataframe(ranked, hide_index=True, use_container_width=True, height=420,
                         column_config={"Selected": st.column_config.CheckboxColumn("Selected by cutoff")})
            st.download_button(
                "Download ranked labels as CSV",
                data=result["ranked"].to_csv(index=False).encode("utf-8-sig"),
                file_name="kannada_category_predictions.csv",
                mime="text/csv",
            )

        sample_id = result.get("sample_id")
        if sample_id in sample_lookup:
            expected_row = examples.loc[examples["page_id"] == sample_id].iloc[0]
            expected = json.loads(expected_row["actual_categories"])
            with st.expander("Compare with held-out article labels"):
                st.write(f"**Article:** {sample_lookup[sample_id]}")
                st.write("**Wikipedia labels:** " + (", ".join(expected) if expected else "(none in retained label set)"))
                st.write("**Predicted labels:** " + (", ".join(metadata["categories"][i] for i in result["predicted"]) or "(none at this cutoff)"))
        if result["show_cleaned"]:
            with st.expander("Cleaned text sent to the model"):
                st.text(result["cleaned"])

with dashboard_tab:
    st.subheader("Evaluation dashboard")
    st.caption("All evaluation views below are calculated from the saved held-out results; model selection and cutoff tuning used validation data.")
    overview_tab, models_tab, labels_tab, examples_tab = st.tabs(["Overview", "Model comparison", "Category diagnostics", "Held-out predictions"])

    with overview_tab:
        source_articles = metric_value(audit, "source_articles")
        cleaned_articles = metric_value(audit, "articles_after_text_filter_and_dedup")
        model_articles = metric_value(audit, "articles_in_model_dataset")
        tokens = metric_value(audit, "tokens_in_model_dataset")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Source articles", display_number(source_articles))
        c2.metric("After cleaning & dedup", display_number(cleaned_articles))
        c3.metric("Labeled model articles", display_number(model_articles))
        c4.metric("Selected categories", display_number(summary["category_count"]))
        c5.metric("Cleaned word tokens", display_number(tokens))

        left, right = st.columns([1, 1.15])
        with left:
            st.markdown("**Dataset pipeline**")
            pipeline = pd.DataFrame([
                {"Stage": "Source articles", "Articles": source_articles},
                {"Stage": "After text filter and dedup", "Articles": cleaned_articles},
                {"Stage": "Labeled model dataset", "Articles": model_articles},
                {"Stage": "Training", "Articles": int(summary["train_articles"])},
                {"Stage": "Validation", "Articles": int(summary["validation_articles"])},
                {"Stage": "Test", "Articles": int(summary["test_articles"])},
            ])
            pipeline_chart = alt.Chart(pipeline).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Articles:Q", title="Articles"),
                y=alt.Y("Stage:N", sort="-x", title=None),
                color=alt.Color("Stage:N", legend=None, scale=alt.Scale(scheme="blues")),
                tooltip=["Stage", "Articles"],
            ).properties(height=270)
            st.altair_chart(pipeline_chart, use_container_width=True)
        with right:
            st.markdown("**Category support by data split**")
            top_n = st.slider("Categories to show", 8, 30, 15, key="overview_top_n")
            top_categories = class_distribution.nlargest(top_n, "total_articles")["category"].tolist()
            split_data = class_distribution[class_distribution["category"].isin(top_categories)].melt(
                id_vars=["category", "total_articles"], value_vars=["train_articles", "validation_articles", "test_articles"],
                var_name="Split", value_name="Articles",
            )
            split_data["Split"] = split_data["Split"].str.replace("_articles", "", regex=False).str.title()
            split_chart = alt.Chart(split_data).mark_bar().encode(
                x=alt.X("Articles:Q", title="Articles"),
                y=alt.Y("category:N", sort=alt.SortField("total_articles", order="descending"), title=None,
                        axis=alt.Axis(labelLimit=300)),
                color=alt.Color("Split:N", scale=alt.Scale(domain=["Train", "Validation", "Test"],
                                                            range=["#3454D1", "#55A7A1", "#E6A23C"])),
                tooltip=["category:N", "Split:N", "Articles:Q"],
            ).properties(height=max(300, 24 * len(top_categories)))
            st.altair_chart(split_chart, use_container_width=True)

        with st.expander("Preprocessing audit counts"):
            audit_view = audit.copy()
            numeric_values = pd.to_numeric(audit_view["value"], errors="coerce")
            audit_view["value"] = numeric_values.where(numeric_values.notna(), audit_view["value"])
            st.dataframe(audit_view, hide_index=True, use_container_width=True)
        st.info(
            f"Test macro F1 is **{summary['test_metrics']['macro_f1']:.3f}** and subset accuracy is "
            f"**{summary['test_metrics']['subset_accuracy']:.3f}**. Subset accuracy requires every tag for an article to match exactly."
        )

    with models_tab:
        st.markdown("**Test metrics across all trained models**")
        metric_options = {
            "Macro F1": "macro_f1", "Weighted F1": "weighted_f1",
            "Macro precision": "macro_precision", "Macro recall": "macro_recall",
            "Weighted precision": "weighted_precision", "Weighted recall": "weighted_recall",
            "Subset accuracy": "subset_accuracy",
        }
        chosen_metric = st.selectbox("Compare models by", list(metric_options), key="model_metric")
        column = metric_options[chosen_metric]
        plot_data = comparison[["model", column]].rename(columns={"model": "Model", column: "Score"})
        chart = alt.Chart(plot_data).mark_bar(cornerRadiusEnd=6).encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title=chosen_metric),
            y=alt.Y("Model:N", sort="-x", title=None),
            color=alt.Color("Model:N", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["Model:N", alt.Tooltip("Score:Q", format=".3f")],
        ).properties(height=210)
        st.altair_chart(chart, use_container_width=True)
        st.markdown("**Validation scores and held-out test metrics**")
        st.dataframe(comparison, hide_index=True, use_container_width=True,
                     column_config={name: st.column_config.NumberColumn(format="%.3f") for name in comparison.select_dtypes(include="number").columns})
        st.caption(f"Selected model: {summary['best_model']}. Selection criterion: {summary['selection_metric']}. Threshold was tuned on validation data: {summary['threshold_selected_on_validation']}; test used for tuning: {summary['test_used_for_threshold_tuning']}.")
        st.markdown("**Per-label yes/no confusion matrices for the ten most represented test labels**")
        confusion_image = RESULTS_DIR / "confusion_matrix.png"
        if confusion_image.exists():
            st.image(str(confusion_image), use_container_width=True)
        else:
            st.caption("Confusion matrix plot was not found in the results folder.")

    with labels_tab:
        st.markdown("**Category-level precision, recall, F1, and test support**")
        controls = st.columns([1, 1, 2])
        min_support = controls[0].slider("Minimum test support", 1, max(1, int(per_label["test_support"].max())), 10, key="label_min_support")
        sort_metric_label = controls[1].selectbox("Rank categories by", ["f1", "precision", "recall", "test_support"], format_func=lambda x: x.replace("_", " ").title(), key="label_sort_metric")
        search = controls[2].text_input("Find category", key="category_search")
        filtered = per_label[per_label["test_support"] >= min_support].copy()
        if search.strip():
            filtered = filtered[filtered["category"].str.contains(search.strip(), case=False, na=False)]
        filtered = filtered.sort_values(sort_metric_label, ascending=False)
        if filtered.empty:
            st.warning("No categories match these filters.")
        else:
            if len(filtered) > 5:
                view_n = st.slider("Categories in chart", 5, min(30, len(filtered)), min(15, len(filtered)), key="label_chart_n")
            else:
                view_n = len(filtered)
            chart_data = filtered.head(view_n).copy()
            scatter = alt.Chart(filtered).mark_circle(opacity=0.75, stroke="white", strokeWidth=1).encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), title="Recall"),
                y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1]), title="Precision"),
                size=alt.Size("test_support:Q", title="Test support", scale=alt.Scale(range=[40, 700])),
                color=alt.Color("f1:Q", title="F1", scale=alt.Scale(scheme="viridis", domain=[0, 1])),
                tooltip=["category:N", alt.Tooltip("test_support:Q", title="Test support"),
                         alt.Tooltip("precision:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("f1:Q", format=".3f")],
            ).properties(height=430).interactive()
            x_axis = alt.X(f"{sort_metric_label}:Q", title=sort_metric_label.replace("_", " ").title())
            if sort_metric_label != "test_support":
                x_axis = alt.X(f"{sort_metric_label}:Q", scale=alt.Scale(domain=[0, 1]),
                               title=sort_metric_label.replace("_", " ").title())
            bars = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=3).encode(
                x=x_axis,
                y=alt.Y("category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
                color=alt.Color("f1:Q", title="F1", scale=alt.Scale(scheme="viridis", domain=[0, 1])),
                tooltip=["category:N", "test_support:Q", "precision:Q", "recall:Q", "f1:Q"],
            ).properties(height=max(300, view_n * 25))
            st.markdown("**Precision vs recall** · point size is support; color is F1")
            st.altair_chart(scatter, use_container_width=True)
            st.markdown(f"**Top {len(chart_data)} categories by {sort_metric_label.replace('_', ' ')}**")
            st.altair_chart(bars, use_container_width=True)
            st.dataframe(filtered, hide_index=True, use_container_width=True,
                         column_config={name: st.column_config.NumberColumn(format="%.3f") for name in ["precision", "recall", "f1"]})

    with examples_tab:
        exact_only = st.checkbox("Show exact-match examples only", value=False)
        example_view = examples.copy()
        if exact_only:
            example_view = example_view[example_view["exact_match"].astype(str).str.lower().isin(["true", "1"])]
        st.metric("Exact matches in saved sample", f"{(examples['exact_match'].astype(str).str.lower().isin(['true','1'])).sum()} / {len(examples)}")
        st.dataframe(example_view, hide_index=True, use_container_width=True, height=440)
        st.download_button("Download held-out examples", example_view.to_csv(index=False).encode("utf-8-sig"),
                           "held_out_predictions.csv", "text/csv")
        with st.expander("Saved misclassified examples"):
            st.dataframe(dashboard["errors"], hide_index=True, use_container_width=True)

st.divider()
st.caption("Kannada Wikipedia mainspace corpus · explicit category links · sparse TF-IDF models · offline CPU inference")
