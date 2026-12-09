#!/usr/bin/env python3
"""Clean article-level wikitext, retain category labels, and make a multilabel split."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from src.wikitext_cleaner import KANNADA_RE, TOKEN_RE, clean_wikitext, word_tokens

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/articles_with_categories.jsonl.gz"
PROCESSED_DIR = ROOT / "data/processed"
PROCESSED = PROCESSED_DIR / "kannada_classification_articles.jsonl.gz"
CLASS_COUNTS = ROOT / "results/class_distribution.csv"
AUDIT = ROOT / "results/dataset_audit.csv"
SPLIT_SEED = 42
MIN_CATEGORY_SUPPORT = 100
MIN_KANNADA_TOKENS = 20

MINHASH_SEEDS = (0x13579BDF, 0x2468ACE0, 0x10293847, 0x56473829)


def minhash_signature(tokens: list[str]) -> tuple[int, int, int, int]:
    """Four deterministic minima over word trigrams for conservative dedupe."""
    minima = [0xFFFFFFFF] * len(MINHASH_SEEDS)
    for i in range(max(0, len(tokens) - 2)):
        shingle = (tokens[i] + "\x1f" + tokens[i + 1] + "\x1f" + tokens[i + 2]).encode("utf-8")
        for j, seed in enumerate(MINHASH_SEEDS):
            value = zlib.crc32(shingle, seed) & 0xFFFFFFFF
            if value < minima[j]:
                minima[j] = value
    return tuple(minima)


def read_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    # Keep the multilabel splitter lazy: the saved TF-IDF vectorizer resolves
    # word_tokens through this module when loaded by the demo, but inference
    # does not need iterative-stratification installed.
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    if not SOURCE.is_file():
        raise SystemExit(f"Missing article-aligned source: {SOURCE}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_cleaned = PROCESSED_DIR / ".cleaned_articles.jsonl.gz.part"
    article_counts: collections.Counter[str] = collections.Counter()
    seen_hashes: dict[str, str] = {}
    merged_categories: dict[str, set[str]] = defaultdict(set)
    signatures: list[tuple[int, int, int, int]] = []
    representative_ids: list[str] = []
    representative_lengths: list[int] = []
    signature_buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in MINHASH_SEEDS]
    raw_count = cleaned_count = short_count = duplicate_count = near_duplicate_count = 0

    with gzip.open(raw_cleaned, "wt", encoding="utf-8", newline="\n", compresslevel=5) as out:
        for record in read_records(SOURCE):
            raw_count += 1
            text = clean_wikitext(record.get("wikitext", ""))
            tokens = TOKEN_RE.findall(text)
            token_count = len(tokens)
            kannada_count = sum(1 for token in tokens if KANNADA_RE.search(token))
            if kannada_count < MIN_KANNADA_TOKENS:
                short_count += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            labels = set(record.get("categories", []))
            if digest in seen_hashes:
                duplicate_count += 1
                merged_categories[seen_hashes[digest]].update(labels)
                continue

            signature = minhash_signature(tokens)
            candidate_matches: collections.Counter[int] = collections.Counter()
            for band, value in enumerate(signature):
                candidate_matches.update(signature_buckets[band].get(value, ()))
            duplicate_rep = None
            for candidate, equal_bands in candidate_matches.items():
                if equal_bands < 3:
                    continue
                old_len = representative_lengths[candidate]
                if min(old_len, token_count) / max(old_len, token_count) >= 0.85:
                    duplicate_rep = representative_ids[candidate]
                    break
            if duplicate_rep is not None:
                near_duplicate_count += 1
                seen_hashes[digest] = duplicate_rep
                merged_categories[duplicate_rep].update(labels)
                continue

            page_id = record["page_id"]
            seen_hashes[digest] = page_id
            merged_categories[page_id].update(labels)
            signature_index = len(signatures)
            signatures.append(signature)
            representative_ids.append(page_id)
            representative_lengths.append(token_count)
            for band, value in enumerate(signature):
                signature_buckets[band][value].append(signature_index)
            cleaned_count += 1
            out.write(json.dumps({
                "page_id": page_id,
                "title": record["title"],
                "categories": [],
                "text": text,
                "token_count": token_count,
                "kannada_token_count": kannada_count,
            }, ensure_ascii=False) + "\n")

    # Consolidate labels from exact/near-duplicate pages onto their retained
    # representative before choosing the supported category set.
    consolidated_tmp = PROCESSED_DIR / ".cleaned_consolidated.jsonl.gz.part"
    with gzip.open(consolidated_tmp, "wt", encoding="utf-8", newline="\n", compresslevel=5) as out:
        for record in read_records(raw_cleaned):
            record["categories"] = sorted(merged_categories[record["page_id"]])
            article_counts.update(record["categories"])
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    raw_cleaned.unlink(missing_ok=True)
    consolidated_tmp.replace(raw_cleaned)

    selected = sorted(label for label, count in article_counts.items() if count >= MIN_CATEGORY_SUPPORT)
    if len(selected) < 2:
        raise SystemExit(f"Only {len(selected)} categories meet support cutoff {MIN_CATEGORY_SUPPORT}.")

    # Build the multilabel indicator matrix from eligible articles only.
    mlb = MultiLabelBinarizer(classes=selected)
    labels_by_id: dict[str, list[str]] = {}
    for record in read_records(raw_cleaned):
        labels = [label for label in record["categories"] if article_counts[label] >= MIN_CATEGORY_SUPPORT]
        if labels:
            labels_by_id[record["page_id"]] = labels
    ids = list(labels_by_id)
    y = mlb.fit_transform([labels_by_id[page_id] for page_id in ids])
    indices = np.arange(len(ids))
    train_split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SPLIT_SEED)
    train_idx, holdout_idx = next(train_split.split(np.zeros((len(ids), 1)), y))
    validation_split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SPLIT_SEED + 1)
    val_relative, test_relative = next(
        validation_split.split(np.zeros((len(holdout_idx), 1)), y[holdout_idx])
    )
    split_for_id = {ids[i]: "train" for i in train_idx}
    split_for_id.update({ids[holdout_idx[i]]: "validation" for i in val_relative})
    split_for_id.update({ids[holdout_idx[i]]: "test" for i in test_relative})

    class_splits: dict[str, collections.Counter[str]] = {
        label: collections.Counter() for label in selected
    }
    split_sizes: collections.Counter[str] = collections.Counter()
    eligible_count = 0
    model_token_count = 0
    output_tmp = PROCESSED.with_suffix(PROCESSED.suffix + ".part")
    with gzip.open(output_tmp, "wt", encoding="utf-8", newline="\n", compresslevel=5) as out:
        for record in read_records(raw_cleaned):
            split = split_for_id.get(record["page_id"])
            if split is None:
                continue
            labels = labels_by_id[record["page_id"]]
            record["categories"] = labels
            record["split"] = split
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            eligible_count += 1
            split_sizes[split] += 1
            model_token_count += record["token_count"]
            for label in labels:
                class_splits[label][split] += 1

    CLASS_COUNTS.parent.mkdir(parents=True, exist_ok=True)
    with CLASS_COUNTS.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "total_articles", "train_articles", "validation_articles", "test_articles"])
        for label in sorted(selected, key=lambda x: (-sum(class_splits[x].values()), x)):
            counts = class_splits[label]
            writer.writerow([label, sum(counts.values()), counts["train"], counts["validation"], counts["test"]])

    audit_rows = [
        ("source_articles", raw_count, "All article records from the recovered aligned JSONL."),
        ("articles_after_text_filter_and_dedup", cleaned_count, f"At least {MIN_KANNADA_TOKENS} Kannada-script tokens; exact and conservative near-duplicates removed."),
        ("removed_short_or_low_Kannada_articles", short_count, "Below Kannada token threshold."),
        ("removed_exact_duplicate_articles", duplicate_count, "SHA-256 hash of normalized cleaned text."),
        ("removed_near_duplicate_articles", near_duplicate_count, "Four-seed MinHash over word trigrams; >=3/4 minima agree and token lengths differ by no more than 15%."),
        ("distinct_categories_after_text_filter", len(article_counts), "Explicit category links only."),
        ("selected_categories", len(selected), f"Minimum support {MIN_CATEGORY_SUPPORT} articles before label filtering."),
        ("articles_in_model_dataset", eligible_count, "Articles with at least one selected category."),
        ("tokens_in_model_dataset", model_token_count, "Unicode-aware word tokens in cleaned article text."),
        ("train_articles", split_sizes["train"], "Iterative multilabel stratification; seed 42."),
        ("validation_articles", split_sizes["validation"], "Iterative multilabel stratification; seed 43 for holdout split."),
        ("test_articles", split_sizes["test"], "Held out from feature fitting and threshold selection."),
        ("unique_categories_in_model_dataset", len(selected), "Original Wikipedia labels retained; no hand-created broad labels."),
    ]
    with AUDIT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value", "notes"])
        writer.writerows(audit_rows)

    raw_cleaned.unlink(missing_ok=True)
    output_tmp.replace(PROCESSED)
    print(f"Source articles: {raw_count}")
    print(f"After text filtering and deduplication: {cleaned_count}")
    print(f"Near-duplicate articles merged: {near_duplicate_count}")
    print(f"Selected labels (support >= {MIN_CATEGORY_SUPPORT}): {len(selected)}")
    print(f"Model articles: {eligible_count} (train={split_sizes['train']}, validation={split_sizes['validation']}, test={split_sizes['test']})")
    print(f"Wrote {PROCESSED}")
    print(f"Wrote {CLASS_COUNTS}")
    print(f"Wrote {AUDIT}")


if __name__ == "__main__":
    main()
