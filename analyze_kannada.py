#!/usr/bin/env python3
"""Download/clean Kannada Wikipedia and produce reproducible corpus analyses.

Requires Python 3.10+ and matplotlib. The Wikimedia XML dump is CC BY-SA;
retain the attribution in README.md when redistributing derived material.
"""
from __future__ import annotations

import bz2
import collections
import html
import gc
import re
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "results"
URL = "https://dumps.wikimedia.org/knwiki/latest/knwiki-latest-pages-articles.xml.bz2"
ARCHIVE = RAW_DIR / "knwiki-latest-pages-articles.xml.bz2"
RAW_TEXT = ROOT / "data" / "knwiki_raw_extracted.txt"
CLEAN_TEXT = ROOT / "data" / "kannada_clean.txt"
SENTENCES = ROOT / "data" / "sentences.txt"
NS = "{http://www.mediawiki.org/xml/export-0.11/}"

def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Wikimedia's dump host may reject Python urllib's default User-Agent.
    # Download to a temporary path so interrupted/failed transfers are not
    # mistaken for a complete archive on the next run.
    if ARCHIVE.exists():
        try:
            with bz2.open(ARCHIVE, "rb") as f:
                f.read(3)
            return
        except (OSError, EOFError):
            ARCHIVE.unlink()
    temporary = ARCHIVE.with_suffix(ARCHIVE.suffix + ".part")
    temporary.unlink(missing_ok=True)
    print(f"Downloading {URL}")
    try:
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "3",
            "--user-agent", "KannadaCorpusStudy/1.0 (educational corpus analysis)",
            "--output", str(temporary), URL,
        ], check=True)
        with bz2.open(temporary, "rb") as f:
            f.read(3)
        temporary.replace(ARCHIVE)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

def extract_pages():
    """Stream page revisions, excluding redirects and non-mainspace pages."""
    RAW_TEXT.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(ARCHIVE, "rb") as stream, RAW_TEXT.open("w", encoding="utf-8", newline="\n") as out:
        for _, elem in ET.iterparse(stream, events=("end",)):
            if elem.tag == NS + "page":
                ns = elem.findtext(NS + "ns", default="")
                redirect = elem.find(NS + "redirect")
                rev = elem.find(NS + "revision")
                text = rev.findtext(NS + "text", default="") if rev is not None else ""
                if ns == "0" and redirect is None and text.strip():
                    out.write(f"\n\n{text}\n")
                elem.clear()

def strip_wikitext(s: str) -> str:
    # Remove comments, refs, templates, tables, tags, and formatting markup.
    s = html.unescape(s)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", s, flags=re.I | re.S)
    s = re.sub(r"<ref\b[^>]*/\s*>", " ", s, flags=re.I)
    s = re.sub(r"\{\|.*?\|\}", " ", s, flags=re.S)
    # Nested templates are removed iteratively (bounded for malformed input).
    for _ in range(12):
        newer = re.sub(r"\{\{[^{}]*\}\}", " ", s, flags=re.S)
        if newer == s: break
        s = newer
    # Namespace links are metadata/navigation rather than article prose.
    # Kannada Wikipedia uses ವರ್ಗ for Category; account for common English
    # aliases too, plus file/image and media links.
    s = re.sub(
        r"\[\[\s*(?:ವರ್ಗ|category|ಕಡತ|file|ಚಿತ್ರ|image|media):[^\]]*\]\]",
        " ", s, flags=re.I,
    )
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[(?:https?://\S+\s+)?([^\]]+)\]", r"\1", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"^\s*={1,6}.*?={1,6}\s*$", " ", s, flags=re.M)
    s = re.sub(r"^\s*[*#;:]+\s*", "", s, flags=re.M)
    s = re.sub(r"'{2,5}", "", s)
    s = re.sub(r"&(?:nbsp|amp|lt|gt|quot);", " ", s, flags=re.I)
    return s

def is_kannada_word(token: str) -> bool:
    return bool(token) and any("\u0c80" <= c <= "\u0cff" for c in token) and all(
        ("\u0c80" <= c <= "\u0cff") or (c.isalpha() and ord(c) < 128) or
        (0x300 <= ord(c) <= 0x36F) for c in token
    )

def sentence_split(text: str):
    """Yield sentence-like segments without retaining the full sentence list."""
    # Include Kannada danda and common Western sentence punctuation. Newlines
    # also split paragraphs; the punctuation remains attached to its sentence.
    start = 0
    for match in re.finditer(r"[.!?।॥](?=\s|$)|[\r\n]+", text):
        end = match.end()
        sentence = re.sub(r"\s+", " ", text[start:end]).strip()
        if sentence:
            yield sentence
        start = end
    sentence = re.sub(r"\s+", " ", text[start:]).strip()
    if sentence:
        yield sentence

def tokenise(text: str) -> list[str]:
    # Unicode letters/marks and optional internal apostrophe/hyphen; later
    # refinement keeps tokens containing Kannada script and drops numeric-only,
    # punctuation-only, and predominantly foreign-script forms.
    candidates = re.findall(r"[\w\u0c80-\u0cff]+(?:['’\-][\w\u0c80-\u0cff]+)*", text, flags=re.UNICODE)
    return [t for t in candidates if is_kannada_word(t)]

def codepoint_length(word: str) -> int:
    # Approximate orthographic length: count base characters, not combining marks.
    return sum(1 for c in word if not (0x300 <= ord(c) <= 0x36F) and c != "್")

def histogram_quantile(histogram, count: int, quantile: float) -> int:
    target = max(1, int(count * quantile + 0.999999))
    running = 0
    for value in sorted(histogram):
        running += histogram[value]
        if running >= target:
            return value
    return max(histogram, default=0)

def histogram_median(histogram, count: int) -> float:
    if not count:
        return 0.0
    ranks = ((count + 1)//2, (count + 2)//2)
    found = []
    running = 0
    for value in sorted(histogram):
        running += histogram[value]
        while len(found) < 2 and running >= ranks[len(found)]:
            found.append(value)
    return sum(found)/2

def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plots. Install it with: python3 -m pip install matplotlib") from exc
    if "--reuse-clean" not in sys.argv:
        download()
        if not RAW_TEXT.exists(): extract_pages()
        raw = RAW_TEXT.read_text(encoding="utf-8", errors="replace")
        clean = strip_wikitext(raw)
        del raw
        CLEAN_TEXT.write_text(clean, encoding="utf-8", newline="\n")
        del clean
        gc.collect()

    # Keep word counts on disk; a million-plus distinct surface forms can make
    # an in-memory Counter plus its sorted copy exceed available RAM.
    sentence_hist = collections.Counter()
    word_hist = collections.Counter()
    initial_fields = 0
    sentence_count = 0
    total = 0
    OUT_DIR.mkdir(exist_ok=True)
    db_path = OUT_DIR / ".word_counts.sqlite"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE words (token TEXT PRIMARY KEY, frequency INTEGER NOT NULL)")
    pending = collections.Counter()

    def flush_counts():
        if pending:
            db.executemany(
                "INSERT INTO words(token, frequency) VALUES (?, ?) "
                "ON CONFLICT(token) DO UPDATE SET frequency=frequency+excluded.frequency",
                pending.items(),
            )
            db.commit()
            pending.clear()

    with CLEAN_TEXT.open(encoding="utf-8") as source, SENTENCES.open("w", encoding="utf-8", newline="\n") as sent_out:
        for line in source:
            initial_fields += len(line.split())
            for sentence in sentence_split(line):
                words = tokenise(sentence)
                sentence_hist[len(words)] += 1
                sentence_count += 1
                sent_out.write(sentence + "\n")
                total += len(words)
                for word in words:
                    pending[word] += 1
                    word_hist[codepoint_length(word)] += 1
                if len(pending) >= 50000:
                    flush_counts()
    flush_counts()
    types = db.execute("SELECT COUNT(*) FROM words").fetchone()[0]
    targets = [10, 25, 50, 90, 95, 99]
    coverage = []
    running = 0
    rank = 0
    with (OUT_DIR / "type_frequencies.tsv").open("w", encoding="utf-8", newline="\n") as freq_out:
        freq_out.write("rank\ttype\tfrequency\tpercent_of_tokens\n")
        cursor = db.execute("SELECT token, frequency FROM words ORDER BY frequency DESC, token COLLATE BINARY")
        for word, count in cursor:
            rank += 1
            running += count
            freq_out.write(f"{rank}\t{word}\t{count}\t{100*count/total:.6f}\n")
            while len(coverage) < len(targets) and running >= total*targets[len(coverage)]/100:
                pct = targets[len(coverage)]
                coverage.append((pct, rank, running, running/total*100))
    print("Wrote type frequencies and coverage", flush=True)
    with (OUT_DIR / "coverage.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("target_percent\ttypes_required\ttokens_covered\tactual_percent\n")
        for row in coverage: f.write("\t".join(map(str, row)) + "\n")
    db.close()
    db_path.unlink(missing_ok=True)
    print("Counted sentence and word lengths", flush=True)
    sent_total = sum(sentence_hist.values())
    mean_sentence = sum(length*count for length, count in sentence_hist.items())/sent_total if sent_total else 0
    mean_word = sum(length*count for length, count in word_hist.items())/total if total else 0
    sentence_median = histogram_median(sentence_hist, sent_total)

    for hist, count, title, xlabel, filename in [
        (sentence_hist, sent_total, "Kannada sentence length distribution", "Kannada word tokens per sentence", "sentence_length.png"),
        (word_hist, total, "Kannada word length distribution", "Approximate orthographic characters per word", "word_length.png")]:
        if not count: continue
        upper = histogram_quantile(hist, count, .99)
        shown = [(n, v) for n, v in sorted(hist.items()) if n <= upper]
        plt.figure(figsize=(9, 5)); plt.bar([x for x, _ in shown], [y for _, y in shown], color="#3569a8", edgecolor="white", width=.85)
        plt.title(title + f" (display through 99th percentile: {upper})"); plt.xlabel(xlabel); plt.ylabel("Frequency")
        plt.tight_layout(); plt.savefig(OUT_DIR / filename, dpi=160); plt.close()
    print("Wrote length plots", flush=True)
    stats = [f"Raw whitespace fields (rough initial count): {initial_fields}", f"Refined Kannada tokens: {total}", f"Unique types: {types}", f"Type-token ratio: {types/total:.6f}" if total else "Type-token ratio: n/a", f"Cleaned sentence lines: {sentence_count}", f"Mean sentence length (tokens): {mean_sentence:.3f}" if sent_total else "Mean sentence length: n/a", f"Median sentence length (tokens): {sentence_median:.3f}" if sent_total else "Median sentence length: n/a", f"Mean word length (approx. characters): {mean_word:.3f}" if total else "Mean word length: n/a"]
    (OUT_DIR / "summary.txt").write_text("\n".join(stats)+"\n", encoding="utf-8")
    print("\n".join(stats)); print(f"Results written to {OUT_DIR}")

if __name__ == "__main__": main()
