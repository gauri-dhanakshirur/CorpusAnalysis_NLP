# Kannada corpus analysis

This project downloads and analyzes the Kannada Wikipedia article dump. It
produces a cleaned-text attempt, a ranked type-frequency list, token-coverage
thresholds, sentence-like lines, length plots, and a written report.

## Current results

The current frequency table contains 15,868,929 refined Kannada-script tokens
and 1,325,096 types (type-token ratio 0.083503). See `results/coverage.tsv` for
the number of ranked types required to cover 10%, 25%, 50%, 90%, 95%, and 99%
of tokens. The detailed report is available in Markdown, Word, and PDF formats
under `report.md` and `results/`.

These are provisional pipeline results. Inspection found residual MediaWiki
infobox and table markup in `data/kannada_clean.txt`. The current
`data/sentences.txt` contains 8,452,401 Kannada-script tokens, which does not
match the 15,868,929 tokens in the frequency table. The existing PNG plots
predate category-link cleanup. The report documents these limitations; the
sentence statistics and plots should be regenerated after cleaning is fixed.

## Run the analysis

Python 3.10+, `curl`, and `matplotlib` are required for corpus analysis. A
virtual environment keeps dependencies isolated:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze_kannada.py
file data/kannada_clean.txt data/sentences.txt
```

The downloader uses `curl` with a descriptive user agent because Wikimedia may
return HTTP 403 to Python's default `urllib` user agent. It saves the archive
to `data/raw/` and validates the bzip2 file before extraction. To create the
Word report from current result files, install the requirements and run
`python build_report.py`. The PDF is rendered from the Word file using
LibreOffice.

## Data and methods

The source archive is the Kannada Wikipedia mainspace articles dump. The
compressed XML is not plain text; the script extracts article revision text
and writes UTF-8. It attempts to remove references, links, category/file links,
tables, templates, tags, formatting, and headings. This cleaning is currently
incomplete, as noted above. If a separate input is UTF-16, convert it with
`iconv -f UTF-16 -t UTF-8 input.txt > output.txt`; use `dos2unix` if it has
CRLF line endings.

Refined tokens must contain Kannada-script characters; punctuation-only,
number-only, and non-Kannada-only tokens are excluded. Mixed-script tokens
containing Kannada can remain. Surface forms are counted separately, so
inflected forms count as different types. Coverage is cumulative token mass
over types sorted in decreasing frequency order. Sentence splitting uses `.`,
`?`, `!`, Kannada danda (`।`), and double danda (`॥`) at whitespace or line
boundaries. This can split abbreviations or miss punctuation without
whitespace. Word length is an approximate Unicode code-point measure, not a
grapheme-cluster or syllable count.

## Source and reuse

The corpus comes from [Kannada Wikipedia](https://kn.wikipedia.org/) and its
[dump index](https://dumps.wikimedia.org/knwiki/). Wikipedia text is licensed
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve
attribution and compatible share-alike terms when redistributing adapted text.
This encyclopedic corpus is not balanced everyday or spoken Kannada.

Large source and derived corpus files are stored with Git LFS. The LFS
exclusions and temporary build files are listed in `.gitignore`.

## Article category metadata

The raw dump also contains page IDs, titles, and category links. Recover these
with:

```sh
python3 recover_category_metadata.py
```

The script leaves the Phase 1 corpus files untouched and creates:

- `data/articles_with_categories.jsonl.gz` — one JSON record per mainspace,
  non-redirect article, with `page_id`, `title`, `categories`, and raw
  `wikitext`. The text is kept beside its labels so article-level data splits
  can be made without losing the metadata alignment.
- `data/article_categories.tsv` — page ID, title, JSON-encoded category list,
  and category count, for convenient metadata inspection.
- `results/category_frequencies.tsv` — categories ranked by number of
  articles.
- `results/category_recovery_summary.txt` — extraction counts and scope.

The current dump yielded 37,475 articles and 21,209 distinct explicit
categories; 34,194 articles (91.24%) have at least one. The labels are
multi-label and long-tailed: 75.99% of categories occur on only one article.
The category extractor recognizes explicit `[[Category:...]]` and
`[[ವರ್ಗ:...]]` links. It cannot recover categories that are added only by
template transclusion, and the JSONL text is raw wikitext, not cleaned prose.
For modeling, clean each record's wikitext while retaining `page_id` and
categories. Consider filtering maintenance/event categories and rare labels
before training a classifier.

## Phase 2: article category classification

The Phase 2 pipeline keeps original Wikipedia labels as a **multi-label** task:
each article may have several categories. It uses only labels with at least 100
articles after text cleaning and duplicate handling, without inventing broad
subject labels.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.preprocess_classification
python -m src.train_models
python -m src.build_phase2_report
./.venv/bin/python -m streamlit run app.py
```

To guarantee the saved model uses its training version of scikit-learn, launch
it directly through the project interpreter:

```sh
./.venv/bin/python -m streamlit run app.py
```

Launch the demo from the activated project environment shown above. If you see
`ModuleNotFoundError`, activate `.venv`, install dependencies with
`python -m pip install -r requirements.txt`, and use
`python -m streamlit run app.py` so Streamlit uses that same Python environment.
The demo imports a lightweight cleaner and does not need the training-only
`iterative-stratification` package at runtime.

Preprocessing writes the cleaned, split dataset to
`data/processed/kannada_classification_articles.jsonl.gz` and records data
counts in `results/dataset_audit.csv` and `results/class_distribution.csv`.
Training fits word unigram/bigram TF-IDF on the training split only, compares
Multinomial Naive Bayes, Logistic Regression, and LinearSVC, tunes a single
decision threshold on validation data, and evaluates once on the held-out test
split. Saved models are in `models/`; evaluation CSVs, text reports, examples,
and PNG graphs are in `results/`. The app's interactive classifier lets users
change the category cutoff, inspect ranked scores and cleaned text, download
predictions, and load held-out examples. Its dashboard covers corpus and split
statistics, model comparisons, category-level precision/recall/F1 and support,
confusion matrices, and saved test predictions. LinearSVC scores are decision
margins, not probabilities; the interface labels scores accordingly.

The split is multi-label stratified and fixed-seed. Exact normalized-text
duplicates and conservative near-duplicates are removed before splitting;
near-duplicate detection uses four deterministic MinHash signatures over
three-word shingles and merges their category labels into the retained record.
The category labels remain noisy Wikipedia tags, including some project and
maintenance labels. Template-generated categories absent from explicit
wikitext links are not represented.

### Executed Phase 2 results

The run retained 16,796 labeled articles across 88 original category labels
(support cutoff: 100), with an 80/10/10 split of 13,439 / 1,658 / 1,699. The
cleaned model dataset contains 8,830,897 word tokens and 50,000 TF-IDF
features. All three models were evaluated on the same held-out test set:

| Model | Macro F1 | Weighted F1 | Exact-match accuracy |
|---|---:|---:|---:|
| Logistic Regression | 0.5203 | 0.5838 | 0.2690 |
| LinearSVC | 0.4763 | 0.5599 | 0.3608 |
| Multinomial Naive Bayes | 0.2952 | 0.3865 | 0.1389 |

Logistic Regression was selected by validation macro F1 (0.5302); its test
macro F1 was 0.5203. LinearSVC achieved higher exact-match accuracy, which is
stricter for multi-label predictions. The complete measured report is
`report/Phase2_Kannada_Article_Classification.md`.
The app's top-three suggestions were exercised with a held-out Kannada article
and returned `ತಂತ್ರಜ್ಞಾನ` as its top category. Its displayed scores are
ranking scores, not calibrated confidence probabilities.
