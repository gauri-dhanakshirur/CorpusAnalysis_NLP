# Kannada corpus analysis

## Type-token, coverage, sentence-length, and word-length results

**Analysis date:** 4 December 2026
**Language:** Kannada (ಕನ್ನಡ)
**Source:** Kannada Wikipedia articles dump

## Summary

The current refined frequency table contains **15,868,929 Kannada-script word tokens** and **1,325,096 distinct surface forms** (types), giving a type-token ratio of **0.083503**. The most frequent form, *ಮತ್ತು* (“and”), occurs 376,199 times, or 2.37% of tokens. The ranked vocabulary has a long tail: 531,650 types are needed to cover 95% of tokens, and 1,166,407 types to cover 99%.

These figures describe the outputs presently in `results/`, not a fully validated clean corpus. Review found that some MediaWiki infobox and table markup remains in the supposed plain-text file. The frequency and coverage figures are useful provisional measurements, but markup removal and re-analysis are needed before treating them as final linguistic results. The two existing plots are included as requested; they were generated before the category-link cleanup and are labelled as earlier-pass figures.

## Corpus and source

The corpus was collected from the Kannada Wikipedia main-namespace articles dump. The archive downloaded on 4 December 2026 was 118,399,363 bytes; the HTTP response reported a last-modified date of 1 December 2026. The XML export was streamed to extract non-redirect article revisions. Wikipedia content is available under the [Creative Commons Attribution-ShareAlike 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/); attribution and share-alike terms apply to redistributed adapted text. The source is the [Kannada Wikipedia dump index](https://dumps.wikimedia.org/knwiki/).

The archive is a bzip2-compressed XML file, not plain text. The extracted and cleaned text files are UTF-8 Unicode text, as reported by the Unix `file` command. They use LF line endings. The corpus pipeline writes UTF-8 directly, so `iconv` and `dos2unix` were not needed.

## Cleaning and tokenization

The pipeline extracts article revision text, excludes redirects and non-mainspace pages, and attempts to remove references, links, category and file links, tables, templates, tags, formatting, and headings. A refined token must contain Kannada-script characters; punctuation-only and number-only forms are dropped. Mixed-script tokens containing Kannada may remain. Tokens are case-sensitive, and inflected forms are counted as separate types. No automatic spelling correction was applied, since proper names and valid inflections could be damaged.

The raw extracted text is available as `data/knwiki_raw_extracted.txt`; cleaned text is `data/kannada_clean.txt`; sentence-like lines are `data/sentences.txt`. The current files pass `file` as UTF-8 text. However, inspection of `data/kannada_clean.txt` found residual constructs such as `{{Infobox ...}}` and pipe-delimited fields. Thus, markup removal is incomplete. The cleaned corpus can also retain names, fragments, and words in other scripts if they are embedded with Kannada. This is a material limitation on all counts.

## Type-token analysis

The preliminary whitespace count is **16,427,497 fields**. After Kannada-script token filtering, the corpus has **15,868,929 tokens** and **1,325,096 types**. The ratio of types to tokens is 8.35%. This ratio depends strongly on corpus size and tokenization and should not be compared directly with ratios from differently sized corpora.

The most frequent surface forms are:

| Rank | Kannada form | Frequency | Share of tokens |
|---:|---|---:|---:|
| 1 | ಮತ್ತು | 376,199 | 2.371% |
| 2 | ಈ | 153,844 | 0.969% |
| 3 | ಒಂದು | 93,334 | 0.588% |
| 4 | ಎಂದು | 76,201 | 0.480% |
| 5 | ಅವರು | 75,572 | 0.476% |
| 6 | ಇದು | 66,363 | 0.418% |
| 7 | ಅಥವಾ | 62,555 | 0.394% |
| 8 | ನ | 59,902 | 0.377% |
| 9 | ಹಾಗೂ | 55,438 | 0.349% |
| 10 | ಅವರ | 52,648 | 0.332% |

The top ten forms account for about 6.76% of all tokens. The high rank of common connective and grammatical forms is expected in running text. The single-character form `ನ` ranks eighth; it may be a valid Kannada form or a tokenization fragment, so it should be checked in context. The long vocabulary tail also includes the expected effects of Kannada inflection and compounding, alongside possible names, rare forms, and residual extraction noise.

The complete ranked list, including every observed type, is in `results/type_frequencies.tsv`.

## Coverage analysis

Coverage is the cumulative share of running tokens accounted for by types in descending frequency order. The required type count is the first rank at which the cumulative total reaches the requested threshold.

| Target coverage | Types required | Tokens covered | Actual coverage |
|---:|---:|---:|---:|
| 10% | 26 | 1,609,981 | 10.145% |
| 25% | 336 | 3,967,290 | 25.000% |
| 50% | 3,576 | 7,934,826 | 50.002% |
| 90% | 195,748 | 14,282,040 | 90.000% |
| 95% | 531,650 | 15,075,483 | 95.000% |
| 99% | 1,166,407 | 15,710,240 | 99.000% |

The head is concentrated: 26 forms cover about one tenth of all tokens, and 3,576 forms cover half. The tail is large: about 40.1% of all types are needed to reach 95% coverage, and about 88.0% are needed for 99%. This supports the inference that a small set of frequent forms carries much of the running-token mass while many rare surface forms make up the vocabulary tail. Because residual wiki markup remains, some of that tail may be extraction noise.

## Sentence segmentation and sentence length

Sentence-like units are intended to split at `.`, `?`, `!`, Kannada danda (`।`) and double danda (`॥`) when followed by whitespace or end of line; line breaks also create boundaries. This heuristic can split abbreviations and fail where punctuation lacks following whitespace. The current `data/sentences.txt` contains 839,539 lines and tokenizes to 8,452,401 Kannada-script tokens, while the ranked frequency table contains 15,868,929 tokens. The files therefore do not represent the same complete token set. No mean or median sentence length is reported as a final result from this inconsistent sentence file.

**Existing plot note:** `results/sentence_length.png` is included in this report because the requested figure already exists. It predates category-link cleanup and the current sentence-file generation, so its histogram is illustrative only and is not numerically aligned with the latest frequency table. It should be regenerated after the text cleaning and sentence-file consistency are corrected.

## Word length

The current mean word length is **6.389 Unicode code points** under the script’s approximate measure. The measure excludes the Kannada virama and combining characters in U+0300–U+036F, but Kannada vowel signs and other marks in the Kannada block are counted. It is therefore not a grapheme-cluster, syllable, or morpheme count.

**Existing plot note:** `results/word_length.png` is also included as requested. It was created before category-link cleanup and should be treated as a visualization of the earlier pass rather than a plot regenerated from the current frequency table.

## Observations, limitations, and next improvement

1. **Frequent forms cover many tokens.** The top 26 types reach 10% coverage, while the most frequent individual type contributes 2.37%.
2. **The type tail is substantial.** Reaching 99% coverage requires nearly nine tenths of the observed types. Inflection and compounding are plausible contributors in Kannada; names, domain vocabulary, and extraction artifacts also contribute.
3. **Residual markup remains.** The cleaned text still contains infobox and table structures. Counts and sentence statistics are provisional until those structures are removed and the analyses are rerun.
4. **Sentence results are not reconciled.** The current sentence file accounts for only about 53.3% of the token total in the ranked frequency table. Its length metrics should not be used as a final measurement.
5. **The plots are from an earlier pass.** They are included from the existing results folder as requested, but they are not represented as exact plots of the corrected tables.

The next quality pass should remove MediaWiki templates and table blocks robustly, then regenerate the cleaned text, sentence lines, frequency and coverage tables, summary, and both plots together. Review samples of the most frequent forms, low-frequency forms, zero-token lines, and longest sentence-like lines before using the figures as final conclusions.

## Reproducibility files

- `data/raw/knwiki-latest-pages-articles.xml.bz2` — downloaded compressed dump.
- `data/knwiki_raw_extracted.txt` — extracted article revision text.
- `data/kannada_clean.txt` — current UTF-8 cleaned-text output; residual markup is noted above.
- `data/sentences.txt` — current one-unit-per-line output.
- `results/type_frequencies.tsv` — ranked type frequency table.
- `results/coverage.tsv` — cumulative coverage thresholds.
- `results/summary.txt` — current summary statistics.
- `results/sentence_length.png` and `results/word_length.png` — existing earlier-pass plots included in this report.
