#!/usr/bin/env python3
"""Regenerate model plots from saved test predictions and result tables."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/.mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix

DATASET = ROOT / "data/processed/kannada_classification_articles.jsonl.gz"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

FONT = Path("/System/Library/Fonts/NotoSansKannada.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(FONT)).get_name(), "DejaVu Sans"]


def short_label(label, limit=22):
    return label if len(label) <= limit else label[:limit - 1] + "…"


def main():
    metadata = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    classes = metadata["categories"]
    model = joblib.load(MODELS / f"{metadata['best_model'].lower()}.joblib")
    vectorizer = joblib.load(MODELS / "tfidf_vectorizer.joblib")
    rows, texts = [], []
    with gzip.open(DATASET, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] == "test":
                rows.append(row)
                texts.append(row["text"])
    class_index = {label: i for i, label in enumerate(classes)}
    truth = np.zeros((len(rows), len(classes)), dtype=np.uint8)
    for i, row in enumerate(rows):
        for label in row["categories"]:
            if label in class_index:
                truth[i, class_index[label]] = 1
    matrix = vectorizer.transform(texts)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(matrix)
    else:
        scores = model.decision_function(matrix)
    pred = np.asarray(scores) >= float(metadata["threshold"])
    supports = truth.sum(axis=0)
    confusion = multilabel_confusion_matrix(truth, pred)
    top = np.argsort(supports)[::-1][:10]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7))
    for ax, j in zip(axes.flat, top):
        cm = confusion[j]
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r,c]:,}", ha="center", va="center", color="black", fontsize=9)
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(short_label(classes[j]), fontsize=9)
    fig.suptitle(f"Per-category confusion matrices (best model: {metadata['best_model']})")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    comparison = pd.read_csv(RESULTS / "model_comparison.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(9, 5))
    comparison[["macro_f1", "weighted_f1", "subset_accuracy"]].plot(
        kind="bar", ax=ax, color=["#2f6690", "#3a7d44", "#e09f3e"]
    )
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

    distribution = pd.read_csv(RESULTS / "class_distribution.csv").sort_values("total_articles", ascending=False).head(20).sort_values("total_articles")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([short_label(x, 28) for x in distribution["category"]], distribution["total_articles"], color="#2f6690")
    ax.set_xlabel("Articles")
    ax.set_title("20 most frequent retained Wikipedia categories")
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Regenerated model_comparison.png, confusion_matrix.png, and class_distribution.png")


if __name__ == "__main__":
    main()
