# Kannada Wikipedia Article Category Classification

**Report date:** 2026-12-09  
**Task:** Predict explicit Wikipedia categories from Kannada article text  
**Best model:** LogisticRegression, selected by validation macro F1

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

| Deliverable | Audit status | Reuse decision |
|---|---|---|
| Raw Wikimedia dump | Present; bzip2 XML | Used as original source; not changed |
| Phase 1 extracted text | Present | Useful for corpus analysis; lacks article IDs/categories |
| Phase 1 cleaned text | Present, with documented residual markup | Not used for supervised samples because it is not aligned to page labels |
| Phase 1 frequencies/coverage/plots | Present; plots from earlier passes | Retained as Phase 1 deliverables, not reused as model features |
| Recovered category metadata | 37,475 page IDs; 34,194 with explicit labels | Used with page-aligned article wikitext |
| Article text/category alignment | Recovered in JSONL | Used; explicit links only, no template-transcluded labels |

The aligned category recovery produced 37,475 mainspace, non-redirect article records. Of these, 34,194 (91.24%) had at least one explicit category link. The recovered metadata contains 21,209 distinct labels and 84,747 article-label assignments. Categories that exist only through template transclusion are not recoverable from explicit wikitext links and are absent.

Of the 37,475 source pages, 3,123 were below the Kannada-token threshold, 49 exact-text duplicates were removed, and 1,138 conservative near-duplicates were merged, leaving **33,165 cleaned unique articles**. The selected-label filter then retained **16,796 model articles**, **88 original category labels** with minimum support of **100 articles**, and **8,830,897 cleaned word tokens**. The split contains 13,439 training, 1,658 validation, and 1,699 test articles. No hand-authored broad classes were introduced.

The labels are long-tailed. Before filtering, 21,209 categories were observed, and 75.99% appeared on only one article. The model therefore evaluates the supported subset and does not claim coverage of rare labels.

### Largest retained categories

| Wikipedia category | Total | Train | Validation | Test |
|---|---|---|---|---|
| ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾನಿಲಯ ವಿಶ್ವಕೋಶ | 3320 | 2656 | 332 | 332 |
| ವಿಕಿ ಇ-ಲರ್ನಿಂಗ್‍ನಲ್ಲಿ ತಯಾರಿಸಿದ ಲೇಖನ | 993 | 794 | 99 | 100 |
| ಕನ್ನಡ ವಿಕಿಪೀಡಿಯ ಗುಣಮಟ್ಟ ಸುಧಾರಣೆ | 860 | 688 | 86 | 86 |
| ಜೀವಂತ ವ್ಯಕ್ತಿಗಳು | 823 | 658 | 82 | 83 |
| ಸಾಹಿತಿಗಳು | 811 | 649 | 81 | 81 |
| ಕನ್ನಡ ಚಲನಚಿತ್ರಗಳು | 746 | 597 | 74 | 75 |
| ಕನ್ನಡ ಸಾಹಿತ್ಯ | 547 | 438 | 54 | 55 |
| ಸಸ್ಯಗಳು | 544 | 435 | 54 | 55 |
| Pages with unreviewed translations | 475 | 380 | 47 | 48 |
| ಸ್ತ್ರೀವಾದ ಮತ್ತು ಜಾನಪದ ಸಂಪಾದನೋತ್ಸವ ೨೦೨೬ ಸ್ಪರ್ಧಾ ಲೇಖನ | 438 | 350 | 44 | 44 |

## 4. Technology Stack

Python 3.14.3, Unicode NFC normalization, regular-expression wikitext cleanup, NumPy, Pandas, scikit-learn, iterative-stratification, Matplotlib, Joblib, and Streamlit. All model fitting and inference are CPU-only; no paid API or external inference service is used.

## 5. Methodology

### Preprocessing and split

The new pipeline reads `data/articles_with_categories.jsonl.gz`, preserving each page ID, title, text, and category list together. It removes references, tables, nested templates, namespace/category/file links, HTML tags, formatting, and URLs; keeps displayed internal-link text; applies Unicode NFC; and collapses whitespace. Articles with fewer than 20 Kannada-script tokens are excluded. Exact normalized-text duplicates are removed. Near duplicates are conservatively screened using four deterministic MinHash signatures over word trigrams; at least three matching minima and a token-length ratio of at least 0.85 are required. Category labels from removed duplicates are merged into the retained article.

The remaining dataset uses iterative multi-label stratification for an 80/10/10 train/validation/test split (fixed seeds 42 and 43). TF-IDF vocabulary fitting uses only the training split. The test split is reserved for final comparison, reports, confusion matrices, and examples; no threshold is tuned on test results. A single global classification threshold is chosen on validation macro F1 for each model.

### Features and models

TF-IDF uses Unicode-aware tokens that keep Kannada combining signs attached, word unigrams and bigrams, `min_df=3`, a maximum of 50,000 actual features (configured cap 50,000), sublinear term frequency, and float32 sparse values.

Each algorithm is trained one-vs-rest because an article can have multiple categories:

1. Multinomial Naive Bayes (`alpha=0.3`).
2. Logistic Regression (`C=2`, balanced class weights, liblinear solver).
3. LinearSVC (`C=1`, balanced class weights).

## 6. Model Evaluation

Macro F1 is the primary comparison metric; ties are resolved using weighted F1 and exact-match (subset) accuracy. Precision and recall are reported as macro and weighted averages. The selected model is **LogisticRegression**. Its held-out test results are: subset accuracy **0.2690**, macro precision **0.4659**, macro recall **0.6241**, macro F1 **0.5203**, weighted precision **0.5147**, weighted recall **0.7008**, and weighted F1 **0.5838**.

| Model | Exact-match accuracy | Validation macro F1 | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 | Validation threshold |
|---|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.2690 | 0.5302 | 0.4659 | 0.6241 | 0.5203 | 0.5147 | 0.7008 | 0.5838 | 0.5 |
| LinearSVC | 0.3608 | 0.4856 | 0.6425 | 0.4190 | 0.4763 | 0.6631 | 0.5285 | 0.5599 | 0 |
| MultinomialNB | 0.1389 | 0.3081 | 0.3845 | 0.3542 | 0.2952 | 0.3842 | 0.5699 | 0.3865 | 0.02 |

![Model comparison chart](../results/model_comparison.png)

![Per-category confusion matrices](../results/confusion_matrix.png)

The confusion figure contains a separate 2×2 yes/no matrix for each of the ten most represented held-out labels. This matches the multi-label task; it is not a single mutually exclusive class confusion matrix.

## 7. Results and Discussion

The held-out examples below come directly from model predictions, not illustrative hand-written outputs:

| Article title | Actual categories | Predicted categories | Exact match |
|---|---|---|---|
| ಯುನಿಕೋಡ್ | ["ತಂತ್ರಜ್ಞಾನ"] | ["ತಂತ್ರಜ್ಞಾನ"] | Yes |
| ವಿಜಯನಗರ | ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕನ್ನಡ ವಿಕಿಪೀಡಿಯ ಗುಣಮಟ್ಟ ಸುಧಾರಣೆ"] | ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕರ್ನಾಟಕದ ಇತಿಹಾಸ", "ದೇವಾಲಯಗಳು", "ವಿಕಿ ಇ-ಲರ್ನಿಂಗ್‍ನಲ್ಲಿ ತಯಾರಿಸಿದ ಲೇಖನ"] | No |
| ಗಂಗ್ನಿಹೆಸ್ಸೊ | ["ಇತಿಹಾಸ"] | [] | No |
| ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾಲಯ | ["ಶೈಕ್ಷಣಿಕ ಸಂಸ್ಥೆಗಳು"] | ["ಶೈಕ್ಷಣಿಕ ಸಂಸ್ಥೆಗಳು"] | Yes |
| ಮಧ್ವಾಚಾರ್ಯ | ["ಇತಿಹಾಸ", "ಹಿಂದೂ ಧರ್ಮ"] | ["ಹಿಂದೂ ಧರ್ಮ"] | No |
| ಮಾಸ್ತಿ ವೆಂಕಟೇಶ ಅಯ್ಯಂಗಾರ್ | ["ಕನ್ನಡ ವಿಕಿಪೀಡಿಯ ಗುಣಮಟ್ಟ ಸುಧಾರಣೆ", "ಕವಿಗಳು", "ಲೇಖಕರು"] | ["ಕನ್ನಡ ಸಾಹಿತ್ಯ", "ಲೇಖಕರು", "ಸಾಹಿತಿಗಳು", "ಸಾಹಿತ್ಯ"] | No |
| ತುಮಕೂರು | ["ಭೂಗೋಳ"] | ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕರ್ನಾಟಕದ ಇತಿಹಾಸ", "ಭೂಗೋಳ", "ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾನಿಲಯ ವಿಶ್ವಕೋಶ"] | No |
| ಕಡೆಂಗೋಡ್ಲು ಶಂಕರಭಟ್ಟ | ["ಕನ್ನಡ ಸಾಹಿತ್ಯ", "ಪತ್ರಕರ್ತರು", "ಸಾಹಿತಿಗಳು"] | ["ಕನ್ನಡ ಸಾಹಿತ್ಯ", "ಸಾಹಿತಿಗಳು"] | No |

Examples of non-exact predictions include: ವಿಜಯನಗರ: actual ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕನ್ನಡ ವಿಕಿಪೀಡಿಯ ಗುಣಮಟ್ಟ ಸುಧಾರಣೆ"], predicted ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕರ್ನಾಟಕದ ಇತಿಹಾಸ", "ದೇವಾಲಯಗಳು", "ವಿಕಿ ಇ-ಲರ್ನಿಂಗ್‍ನಲ್ಲಿ ತಯಾರಿಸಿದ ಲೇಖನ"]; ಗಂಗ್ನಿಹೆಸ್ಸೊ: actual ["ಇತಿಹಾಸ"], predicted []; ಮಧ್ವಾಚಾರ್ಯ: actual ["ಇತಿಹಾಸ", "ಹಿಂದೂ ಧರ್ಮ"], predicted ["ಹಿಂದೂ ಧರ್ಮ"]; ಮಾಸ್ತಿ ವೆಂಕಟೇಶ ಅಯ್ಯಂಗಾರ್: actual ["ಕನ್ನಡ ವಿಕಿಪೀಡಿಯ ಗುಣಮಟ್ಟ ಸುಧಾರಣೆ", "ಕವಿಗಳು", "ಲೇಖಕರು"], predicted ["ಕನ್ನಡ ಸಾಹಿತ್ಯ", "ಲೇಖಕರು", "ಸಾಹಿತಿಗಳು", "ಸಾಹಿತ್ಯ"]; ತುಮಕೂರು: actual ["ಭೂಗೋಳ"], predicted ["ಇತಿಹಾಸ", "ಐತಿಹಾಸಿಕ ಸ್ಥಳಗಳು", "ಕರ್ನಾಟಕದ ಇತಿಹಾಸ", "ಭೂಗೋಳ", "ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾನಿಲಯ ವಿಶ್ವಕೋಶ"]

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
