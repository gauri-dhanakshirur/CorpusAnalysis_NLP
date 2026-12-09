#!/usr/bin/env python3
"""Train and compare CPU-only multilabel Kannada article classifiers."""
from __future__ import annotations

import csv
import gzip
import json
import os
import warnings
from pathlib import Path

# Keep matplotlib's cache in the project, not in a protected home directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(_PROJECT_ROOT / "results/.mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from src.preprocess_classification import ROOT, word_tokens

_KANNADA_FONT = Path("/System/Library/Fonts/NotoSansKannada.ttc")
if _KANNADA_FONT.is_file():
    font_manager.fontManager.addfont(str(_KANNADA_FONT))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(_KANNADA_FONT)).get_name(), "DejaVu Sans"]

DATASET = ROOT / "data/processed/kannada_classification_articles.jsonl.gz"
CLASS_COUNTS = ROOT / "results/class_distribution.csv"
MODELS_DIR = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 42
MAX_FEATURES = 50000
MIN_DF = 3


def read_metadata():
    rows = []
    with gzip.open(DATASET, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            rows.append({k: row[k] for k in ("page_id", "title", "categories", "split")})
    return rows


def iter_texts(split: str):
    with gzip.open(DATASET, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] == split:
                yield row["text"]


def score_matrix(estimator, matrix):
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(matrix), dtype=np.float32)
    return np.asarray(estimator.decision_function(matrix), dtype=np.float32)


def threshold_candidates(scores: np.ndarray, is_probability: bool) -> list[float]:
    if is_probability:
        return [float(x) for x in np.linspace(0.02, 0.50, 25)]
    qs = np.percentile(scores, [10, 20, 30, 40, 50, 60, 70, 80, 90])
    return sorted(set([0.0] + [float(x) for x in qs]))


def tune_global_threshold(scores: np.ndarray, truth: np.ndarray, is_probability: bool):
    best = None
    for threshold in threshold_candidates(scores, is_probability):
        pred = scores >= threshold
        macro = f1_score(truth, pred, average="macro", zero_division=0)
        weighted = f1_score(truth, pred, average="weighted", zero_division=0)
        subset = accuracy_score(truth, pred)
        key = (macro, weighted, subset, -abs(threshold))
        if best is None or key > best[0]:
            best = (key, threshold, pred)
    return best[1], best[2]


def calculate_metrics(truth, pred):
    return {
        "subset_accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(precision_score(truth, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(truth, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(truth, pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(truth, pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(truth, pred, average="weighted", zero_division=0)),
    }


def short_label(label: str, limit: int = 22) -> str:
    return label if len(label) <= limit else label[:limit - 1] + "…"


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows = read_metadata()
    classes = pd.read_csv(CLASS_COUNTS)["category"].astype(str).tolist()
    class_index = {label: i for i, label in enumerate(classes)}
    y_by_split = {}
    rows_by_split = {}
    for split in ("train", "validation", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        rows_by_split[split] = split_rows
        y = np.zeros((len(split_rows), len(classes)), dtype=np.uint8)
        for i, row in enumerate(split_rows):
            for label in row["categories"]:
                j = class_index.get(label)
                if j is not None:
                    y[i, j] = 1
        y_by_split[split] = y
    print(f"Article counts: { {k: len(v) for k, v in rows_by_split.items()} }", flush=True)
    print(f"Selected category labels: {len(classes)}", flush=True)

    vectorizer = TfidfVectorizer(
        tokenizer=word_tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=MIN_DF,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )
    print("Fitting word unigram/bigram TF-IDF on training articles…", flush=True)
    x_train = vectorizer.fit_transform(iter_texts("train"))
    print(f"TF-IDF training matrix: {x_train.shape}, {x_train.nnz:,} non-zero values", flush=True)
    x_validation = vectorizer.transform(iter_texts("validation"))
    x_test = vectorizer.transform(iter_texts("test"))
    y_train = y_by_split["train"]
    y_validation = y_by_split["validation"]
    y_test = y_by_split["test"]
    del rows

    models = {
        "MultinomialNB": OneVsRestClassifier(MultinomialNB(alpha=0.3), n_jobs=1),
        "LogisticRegression": OneVsRestClassifier(
            LogisticRegression(C=2.0, solver="liblinear", class_weight="balanced", max_iter=250), n_jobs=1
        ),
        "LinearSVC": OneVsRestClassifier(
            LinearSVC(C=1.0, class_weight="balanced", max_iter=2500, dual="auto"), n_jobs=1
        ),
    }
    results = []
    test_outputs = {}
    validation_outputs = {}
    warning_lines = []
    for name, model in models.items():
        print(f"Training {name}…", flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        warning_lines.extend(f"{name}: {w.message}" for w in caught)
        val_scores = score_matrix(model, x_validation)
        is_probability = hasattr(model, "predict_proba")
        threshold, val_pred = tune_global_threshold(val_scores, y_validation, is_probability)
        validation_metrics = calculate_metrics(y_validation, val_pred)
        test_scores = score_matrix(model, x_test)
        test_pred = test_scores >= threshold
        metrics = calculate_metrics(y_test, test_pred)
        results.append({
            "model": name,
            "validation_threshold": threshold,
            "validation_subset_accuracy": validation_metrics["subset_accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "validation_weighted_f1": validation_metrics["weighted_f1"],
            **metrics,
        })
        validation_outputs[name] = {"scores": val_scores, "pred": val_pred}
        test_outputs[name] = {"scores": test_scores, "pred": test_pred}
        joblib.dump(model, MODELS_DIR / f"{name.lower()}.joblib", compress=3)
        print(f"{name}: macro-F1={metrics['macro_f1']:.4f}; weighted-F1={metrics['weighted_f1']:.4f}; threshold={threshold:.5g}", flush=True)

    comparison = pd.DataFrame(results).sort_values(
        ["validation_macro_f1", "validation_weighted_f1", "validation_subset_accuracy"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = models[best_name]
    best_row = comparison.iloc[0]
    best_threshold = float(best_row["validation_threshold"])
    best_pred = test_outputs[best_name]["pred"]
    best_scores = test_outputs[best_name]["scores"]
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib", compress=3)
    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name,
            "scikit_learn_version": sklearn.__version__,
            "threshold": best_threshold,
            "score_type": "one-vs-rest probability score" if hasattr(best_model, "predict_proba") else "one-vs-rest decision margin (not a probability)",
            "categories": classes,
            "vectorizer": {"ngram_range": [1, 2], "min_df": MIN_DF, "max_features": MAX_FEATURES, "actual_features": len(vectorizer.vocabulary_)},
            "seed": SEED,
        }, f, ensure_ascii=False, indent=2)

    best_model_report = classification_report(y_test, best_pred, target_names=classes, zero_division=0, digits=4)
    all_reports = [f"Best model by validation-tuned test macro F1: {best_name}\n", best_model_report, "\n\nPer-model test metrics\n"]
    for row in comparison.to_dict(orient="records"):
        all_reports.append(json.dumps(row, ensure_ascii=False) + "\n")
    if warning_lines:
        all_reports.extend(["\nTraining warnings\n", *[line + "\n" for line in warning_lines]])
    (RESULTS / "classification_report.txt").write_text("".join(all_reports), encoding="utf-8")

    supports = y_test.sum(axis=0)
    per_class = classification_report(y_test, best_pred, target_names=classes, output_dict=True, zero_division=0)
    per_rows = []
    for j, label in enumerate(classes):
        row = per_class[label]
        per_rows.append({"category": label, "test_support": int(supports[j]), "precision": row["precision"], "recall": row["recall"], "f1": row["f1-score"]})
    pd.DataFrame(per_rows).sort_values("test_support", ascending=False).to_csv(RESULTS / "per_label_metrics.csv", index=False)

    # Multi-label confusion is one 2x2 matrix per label. Plot the 10 most
    # represented test labels to keep the figure readable.
    cm_all = multilabel_confusion_matrix(y_test, best_pred)
    top_indices = np.argsort(supports)[::-1][:10]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7))
    for ax, j in zip(axes.flat, top_indices):
        cm = cm_all[j]
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color="black", fontsize=9)
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(short_label(classes[j]), fontsize=9)
    fig.suptitle(f"Per-category confusion matrices (best model: {best_name})")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = comparison.set_index("model")[["macro_f1", "weighted_f1", "subset_accuracy"]]
    plot_df.plot(kind="bar", ax=ax, color=["#2f6690", "#3a7d44", "#e09f3e"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Kannada article category model comparison")
    ax.set_xlabel("")
    ax.legend(["Macro F1", "Weighted F1", "Exact-match accuracy"], loc="best")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    dist = pd.read_csv(CLASS_COUNTS).sort_values("total_articles", ascending=False).head(20).sort_values("total_articles")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([short_label(x, 28) for x in dist["category"]], dist["total_articles"], color="#2f6690")
    ax.set_xlabel("Articles")
    ax.set_title("20 most frequent retained Wikipedia categories")
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    examples = []
    misclassified = []
    for i, row in enumerate(rows_by_split["test"]):
        score = best_scores[i]
        top3_idx = np.argsort(score)[::-1][:3]
        predicted_idx = np.flatnonzero(best_pred[i])
        actual = sorted(row["categories"])
        predicted = sorted(classes[j] for j in predicted_idx)
        top3 = [classes[j] for j in top3_idx]
        exact = bool(np.array_equal(y_test[i], best_pred[i]))
        item = {
            "page_id": row["page_id"],
            "title": row["title"],
            "actual_categories": json.dumps(actual, ensure_ascii=False),
            "predicted_categories": json.dumps(predicted, ensure_ascii=False),
            "top_3_model_scores": json.dumps([{ "category": classes[j], "score": float(score[j]) } for j in top3_idx], ensure_ascii=False),
            "exact_match": exact,
        }
        if len(examples) < 20:
            examples.append(item)
        if not exact and len(misclassified) < 20:
            misclassified.append(item)
    pd.DataFrame(examples).to_csv(RESULTS / "sample_predictions.csv", index=False)
    pd.DataFrame(misclassified).to_csv(RESULTS / "misclassified_examples.csv", index=False)

    manifest = {
        "best_model": best_name,
        "selection_metric": "validation macro F1, with validation weighted F1 and validation subset accuracy as tie-breakers",
        "test_metrics": {k: float(best_row[k]) for k in ("subset_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1")},
        "category_count": len(classes),
        "train_articles": len(rows_by_split["train"]),
        "validation_articles": len(rows_by_split["validation"]),
        "test_articles": len(rows_by_split["test"]),
        "feature_count": len(vectorizer.vocabulary_),
        "threshold_selected_on_validation": best_threshold,
        "test_used_for_threshold_tuning": False,
    }
    with (RESULTS / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("Model comparison:", flush=True)
    print(comparison.to_string(index=False), flush=True)
    print(f"Best model: {best_name}", flush=True)
    print(f"Saved models, metrics, examples, and plots under {MODELS_DIR} and {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
