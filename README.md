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
