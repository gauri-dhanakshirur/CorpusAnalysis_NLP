#!/usr/bin/env python3
"""Recover article text and explicit category links from the Kannada dump.

Outputs are new files; existing Phase 1 corpus files are left untouched.
The JSONL contains raw page wikitext so article text stays aligned with its
page ID, title, and categories. Categories added only by template transclusion
are not present in the source wikitext and therefore cannot be recovered here.
"""
from __future__ import annotations

import bz2
import collections
import csv
import gzip
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data/raw/knwiki-latest-pages-articles.xml.bz2"
ARTICLES_OUT = ROOT / "data/articles_with_categories.jsonl.gz"
METADATA_OUT = ROOT / "data/article_categories.tsv"
FREQUENCIES_OUT = ROOT / "results/category_frequencies.tsv"
SUMMARY_OUT = ROOT / "results/category_recovery_summary.txt"
NS = "{http://www.mediawiki.org/xml/export-0.11/}"
CATEGORY_RE = re.compile(
    r"\[\[\s*(?:category|ವರ್ಗ)\s*:\s*([^\]|]+)(?:\|[^\]]*)?\]\]",
    flags=re.IGNORECASE,
)


def extract_categories(wikitext: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for raw in CATEGORY_RE.findall(wikitext):
        category = html.unescape(raw).replace("_", " ").strip()
        if category and category not in seen:
            found.append(category)
            seen.add(category)
    return found


def main() -> None:
    if not ARCHIVE.is_file():
        raise SystemExit(f"Dump not found: {ARCHIVE}")
    for path in (ARTICLES_OUT, METADATA_OUT, FREQUENCIES_OUT, SUMMARY_OUT):
        path.parent.mkdir(parents=True, exist_ok=True)

    article_tmp = ARTICLES_OUT.with_suffix(ARTICLES_OUT.suffix + ".part")
    metadata_tmp = METADATA_OUT.with_suffix(METADATA_OUT.suffix + ".part")
    frequency_tmp = FREQUENCIES_OUT.with_suffix(FREQUENCIES_OUT.suffix + ".part")
    summary_tmp = SUMMARY_OUT.with_suffix(SUMMARY_OUT.suffix + ".part")
    page_count = 0
    categorized_count = 0
    category_counts: collections.Counter[str] = collections.Counter()
    page_ids: set[str] = set()

    with bz2.open(ARCHIVE, "rb") as source, \
            gzip.open(article_tmp, "wt", encoding="utf-8", newline="\n", compresslevel=6) as articles, \
            metadata_tmp.open("w", encoding="utf-8", newline="") as metadata_file:
        metadata = csv.writer(metadata_file, delimiter="\t", lineterminator="\n")
        metadata.writerow(["page_id", "title", "categories_json", "category_count"])

        for _, page in ET.iterparse(source, events=("end",)):
            if page.tag != NS + "page":
                continue

            namespace = page.findtext(NS + "ns", default="")
            redirect = page.find(NS + "redirect")
            page_id = page.findtext(NS + "id", default="")
            title = page.findtext(NS + "title", default="")
            revisions = page.findall(NS + "revision")
            wikitext = revisions[-1].findtext(NS + "text", default="") if revisions else ""

            # Match Phase 1's article scope: mainspace, non-redirect pages.
            if namespace == "0" and redirect is None and wikitext.strip():
                cats = extract_categories(wikitext)
                record = {
                    "page_id": page_id,
                    "title": title,
                    "categories": cats,
                    "wikitext": wikitext,
                }
                articles.write(json.dumps(record, ensure_ascii=False) + "\n")
                metadata.writerow([page_id, title, json.dumps(cats, ensure_ascii=False), len(cats)])
                page_count += 1
                if cats:
                    categorized_count += 1
                category_counts.update(cats)
                if page_id:
                    page_ids.add(page_id)

            page.clear()

    with frequency_tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["rank", "category", "article_count"])
        for rank, (category, count) in enumerate(
            sorted(category_counts.items(), key=lambda item: (-item[1], item[0])), start=1
        ):
            writer.writerow([rank, category, count])

    summary_tmp.write_text(
        "Kannada Wikipedia category recovery\n"
        f"Source dump: {ARCHIVE.relative_to(ROOT)}\n"
        "Page scope: namespace 0, non-redirect pages with non-empty latest revision text\n"
        "Category source: explicit [[Category:...]] and [[ವರ್ಗ:...]] links in wikitext\n"
        "Note: categories supplied only through template transclusion are not included.\n"
        f"Articles written: {page_count}\n"
        f"Articles with one or more explicit categories: {categorized_count}\n"
        f"Articles without explicit categories: {page_count - categorized_count}\n"
        f"Unique explicit categories: {len(category_counts)}\n"
        f"Unique non-empty page IDs: {len(page_ids)}\n"
        f"Article dataset: {ARTICLES_OUT.relative_to(ROOT)}\n"
        f"Metadata index: {METADATA_OUT.relative_to(ROOT)}\n"
        f"Category frequencies: {FREQUENCIES_OUT.relative_to(ROOT)}\n",
        encoding="utf-8",
        newline="\n",
    )

    article_tmp.replace(ARTICLES_OUT)
    metadata_tmp.replace(METADATA_OUT)
    frequency_tmp.replace(FREQUENCIES_OUT)
    summary_tmp.replace(SUMMARY_OUT)
    print(f"Articles: {page_count}")
    print(f"With explicit categories: {categorized_count}")
    print(f"Unique categories: {len(category_counts)}")
    print(f"Wrote {ARTICLES_OUT}")
    print(f"Wrote {METADATA_OUT}")
    print(f"Wrote {FREQUENCIES_OUT}")
    print(f"Wrote {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
