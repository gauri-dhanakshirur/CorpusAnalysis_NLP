#!/usr/bin/env python3
"""Build the Phase 2 report from measured pipeline and test outputs."""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

from src.preprocess_classification import ROOT

RESULTS = ROOT / "results"
REPORT_DIR = ROOT / "report"
OUTPUT = REPORT_DIR / "Phase2_Kannada_Article_Classification.md"


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    audit = {row["metric"]: row for row in read_csv(RESULTS / "dataset_audit.csv")}
    classes = read_csv(RESULTS / "class_distribution.csv")
    comparison = read_csv(RESULTS / "model_comparison.csv")
    summary = json.loads((RESULTS / "training_summary.json").read_text(encoding="utf-8"))
    examples = read_csv(RESULTS / "sample_predictions.csv")
    mistakes = read_csv(RESULTS / "misclassified_examples.csv")

    audit_rows = [
        ["Raw Wikimedia dump", "Present; bzip2 XML", "Used as original source; not changed"],
        ["Phase 1 extracted text", "Present", "Useful for corpus analysis; lacks article IDs/categories"],
        ["Phase 1 cleaned text", "Present, with documented residual markup", "Not used for supervised samples because it is not aligned to page labels"],
        ["Phase 1 frequencies/coverage/plots", "Present; plots from earlier passes", "Retained as Phase 1 deliverables, not reused as model features"],
        ["Recovered category metadata", "37,475 page IDs; 34,194 with explicit labels", "Used with page-aligned article wikitext"],
        ["Article text/category alignment", "Recovered in JSONL", "Used; explicit links only, no template-transcluded labels"],
    ]
    model_rows = []
    for r in comparison:
        model_rows.append([
            r["model"],
            f"{float(r['subset_accuracy']):.4f}",
            f"{float(r['validation_macro_f1']):.4f}",
            f"{float(r['macro_precision']):.4f}",
            f"{float(r['macro_recall']):.4f}",
            f"{float(r['macro_f1']):.4f}",
            f"{float(r['weighted_precision']):.4f}",
            f"{float(r['weighted_recall']):.4f}",
            f"{float(r['weighted_f1']):.4f}",
            f"{float(r['validation_threshold']):.5g}",
        ])
    example_rows = []
    for r in examples[:8]:
        example_rows.append([
            r["title"],
            r["actual_categories"],
            r["predicted_categories"],
            "Yes" if r["exact_match"].lower() == "true" else "No",
        ])

    top_classes = sorted(classes, key=lambda x: int(x["total_articles"]), reverse=True)[:10]
    class_rows = [[r["category"], r["total_articles"], r["train_articles"], r["validation_articles"], r["test_articles"]] for r in top_classes]

    best = summary["best_model"]
    metrics = summary["test_metrics"]
    article_count = int(audit["articles_in_model_dataset"]["value"])
    token_count = int(audit["tokens_in_model_dataset"]["value"])
    train_n = int(audit["train_articles"]["value"])
    val_n = int(audit["validation_articles"]["value"])
    test_n = int(audit["test_articles"]["value"])
    clean_unique_n = int(audit["articles_after_text_filter_and_dedup"]["value"])
    short_removed_n = int(audit["removed_short_or_low_Kannada_articles"]["value"])
    exact_dupes_n = int(audit["removed_exact_duplicate_articles"]["value"])
    near_dupes_n = int(audit["removed_near_duplicate_articles"]["value"])
    cutoff = next((r["notes"].split("Minimum support ")[1].split(" ")[0] for r in read_csv(RESULTS / "dataset_audit.csv") if r["metric"] == "selected_categories"), "100")
    misclassified_text = "; ".join(f"{r['title']}: actual {r['actual_categories']}, predicted {r['predicted_categories']}" for r in mistakes[:5])
    if not misclassified_text:
        misclassified_text = "No exact-match errors were saved in the sample; inspect the full per-label report."

    content = f"""# Kannada Wikipedia Article Category Classification

**Report date:** {date.today().isoformat()}  
**Task:** Predict explicit Wikipedia categories from Kannada article text  
**Best model:** {best}, selected by validation macro F1

## 1. Problem Statement

Kannada Wikipedia articles carry one or more category tags. This project trains CPU-compatible text classifiers to suggest categories for an unseen article. Wikipedia labels are multi-label and include subject, location, award, maintenance, and project tags; therefore, the system predicts the original category labels rather than treating articles as belonging to one invented broad subject.

## 2. Objectives

- Audit Phase 1 artifacts and preserve them.
- Recover page-aligned text and explicit category metadata from the stored dump.
- Clean the wikitext, normalize Unicode, remove duplicates, and create reproducible train, validation, and test splits.
- Compare three traditional classifiers using a common Kannada-aware TF-IDF representation.
- Save evaluation outputs, trained models, and a local demonstration app.

## 3. Dataset Description and Phase 1 Audit

The Phase 1 raw dump, extracted text, cleaned text, frequency/coverage tables, sentence data, plots, and reports remain available. The Phase 1 cleaned text had documented residual MediaWiki markup and did not retain page IDs or category labels, so it was not used as the supervised dataset. The sentence and frequency outputs also had inconsistent token counts; those analysis outputs were retained but are unrelated to classification.

{md_table(["Deliverable", "Audit status", "Reuse decision"], audit_rows)}

The aligned category recovery produced 37,475 mainspace, non-redirect article records. Of these, 34,194 (91.24%) had at least one explicit category link. The recovered metadata contains 21,209 distinct labels and 84,747 article-label assignments. Categories that exist only through template transclusion are not recoverable from explicit wikitext links and are absent.

Of the 37,475 source pages, {short_removed_n:,} were below the Kannada-token threshold, {exact_dupes_n:,} exact-text duplicates were removed, and {near_dupes_n:,} conservative near-duplicates were merged, leaving **{clean_unique_n:,} cleaned unique articles**. The selected-label filter then retained **{article_count:,} model articles**, **{len(classes):,} original category labels** with minimum support of **{cutoff} articles**, and **{token_count:,} cleaned word tokens**. The split contains {train_n:,} training, {val_n:,} validation, and {test_n:,} test articles. No hand-authored broad classes were introduced.

The labels are long-tailed. Before filtering, 21,209 categories were observed, and 75.99% appeared on only one article. The model therefore evaluates the supported subset and does not claim coverage of rare labels.

### Largest retained categories

{md_table(["Wikipedia category", "Total", "Train", "Validation", "Test"], class_rows)}

## 4. Technology Stack

Python {__import__('sys').version.split()[0]}, Unicode NFC normalization, regular-expression wikitext cleanup, NumPy, Pandas, scikit-learn, iterative-stratification, Matplotlib, Joblib, and Streamlit. All model fitting and inference are CPU-only; no paid API or external inference service is used.

## 5. Methodology

### Preprocessing and split

The new pipeline reads `data/articles_with_categories.jsonl.gz`, preserving each page ID, title, text, and category list together. It removes references, tables, nested templates, namespace/category/file links, HTML tags, formatting, and URLs; keeps displayed internal-link text; applies Unicode NFC; and collapses whitespace. Articles with fewer than 20 Kannada-script tokens are excluded. Exact normalized-text duplicates are removed. Near duplicates are conservatively screened using four deterministic MinHash signatures over word trigrams; at least three matching minima and a token-length ratio of at least 0.85 are required. Category labels from removed duplicates are merged into the retained article.

The remaining dataset uses iterative multi-label stratification for an 80/10/10 train/validation/test split (fixed seeds 42 and 43). TF-IDF vocabulary fitting uses only the training split. The test split is reserved for final comparison, reports, confusion matrices, and examples; no threshold is tuned on test results. A single global classification threshold is chosen on validation macro F1 for each model.

### Features and models

TF-IDF uses Unicode-aware tokens that keep Kannada combining signs attached, word unigrams and bigrams, `min_df={3}`, a maximum of {summary['feature_count']:,} actual features (configured cap 50,000), sublinear term frequency, and float32 sparse values.

Each algorithm is trained one-vs-rest because an article can have multiple categories:

1. Multinomial Naive Bayes (`alpha=0.3`).
2. Logistic Regression (`C=2`, balanced class weights, liblinear solver).
3. LinearSVC (`C=1`, balanced class weights).

## 6. Model Evaluation

Macro F1 is the primary comparison metric; ties are resolved using weighted F1 and exact-match (subset) accuracy. Precision and recall are reported as macro and weighted averages. The selected model is **{best}**. Its held-out test results are: subset accuracy **{metrics['subset_accuracy']:.4f}**, macro precision **{metrics['macro_precision']:.4f}**, macro recall **{metrics['macro_recall']:.4f}**, macro F1 **{metrics['macro_f1']:.4f}**, weighted precision **{metrics['weighted_precision']:.4f}**, weighted recall **{metrics['weighted_recall']:.4f}**, and weighted F1 **{metrics['weighted_f1']:.4f}**.

{md_table(["Model", "Exact-match accuracy", "Validation macro F1", "Macro precision", "Macro recall", "Macro F1", "Weighted precision", "Weighted recall", "Weighted F1", "Validation threshold"], model_rows)}

![Model comparison chart](../results/model_comparison.png)

![Per-category confusion matrices](../results/confusion_matrix.png)

The confusion figure contains a separate 2×2 yes/no matrix for each of the ten most represented held-out labels. This matches the multi-label task; it is not a single mutually exclusive class confusion matrix.

## 7. Results and Discussion

The held-out examples below come directly from model predictions, not illustrative hand-written outputs:

{md_table(["Article title", "Actual categories", "Predicted categories", "Exact match"], example_rows)}

Examples of non-exact predictions include: {misclassified_text}

### Error inspection

- **ಗಂಗ್ನಿಹೆಸ್ಸೊ** is tagged `ಇತಿಹಾಸ`, but the selected model returns no thresholded label; its highest history score is below the validation-selected global cutoff. This illustrates that a fixed multilabel threshold can leave an article without a suggestion even when the correct category ranks near the top.
- **ಮಧ್ವಾಚಾರ್ಯ** is correctly associated with `ಹಿಂದೂ ಧರ್ಮ`, but the related `ಇತಿಹಾಸ` tag is missed. The labels overlap semantically and need not be equally visible in the article's wording.
- **ವಿಜಯನಗರ** receives related `ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು` and `ಇತಿಹಾಸ` predictions, while it also gets extra place/temple and editorial labels. This shows both topical overlap and the noise in Wikipedia's maintenance/project tags.
- **ತುಮಕೂರು** retains the true `ಭೂಗೋಳ` label but also receives history-related labels, which is plausible for a place article and reflects the breadth of the original tagging scheme.

These are observed test cases; the explanations are qualitative inferences from their labels and scores, not additional measured causes.

The models learn from article text and tag co-occurrence. Errors are expected when categories are rare, overlapping, or assigned using information outside the article prose (for example, awards, birth/death year, editorial campaigns, or template-generated tags). The retained label set also includes non-subject categories. The application shows ranked scores; LinearSVC margins and one-vs-rest outputs are not presented as calibrated probabilities.

The multi-label metrics differ from single-label classification: subset accuracy requires every label for an article to match exactly, while macro F1 gives each category equal weight. The difference between macro and weighted F1 should be read in light of the category imbalance.

## 8. Conclusion

This project builds a reproducible, article-level Kannada Wikipedia category predictor from recovered page metadata and cleaned wikitext. It compares three sparse linear classifiers on the same held-out test split, selects the best model using validation macro F1, and provides a local Streamlit interface. Results apply only to explicit Wikipedia category links meeting the support cutoff; they do not represent a general Kannada subject taxonomy or categories supplied only by template transclusion.

## Reproducibility and files

- Preprocess: `python -m src.preprocess_classification`
- Train/evaluate: `python -m src.train_models`
- Demo: `streamlit run app.py`
- Dataset audit: `results/dataset_audit.csv`
- Category distribution: `results/class_distribution.csv`
- Model metrics: `results/model_comparison.csv`, `results/per_label_metrics.csv`
- Examples: `results/sample_predictions.csv`, `results/misclassified_examples.csv`
- Detailed report: `results/classification_report.txt`
"""
    OUTPUT.write_text(content, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
