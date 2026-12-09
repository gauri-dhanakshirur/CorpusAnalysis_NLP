"""Lightweight Kannada Wikipedia wikitext cleanup for preprocessing and the demo."""
from __future__ import annotations

import html
import re
import unicodedata

TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
TOKEN_RE = re.compile(
    r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f\u0c00-\u0c04\u0c3c\u0c3e-\u0c44\u0c46-\u0c48\u0c4a-\u0c4d\u0c55-\u0c56\u0c62-\u0c63\u0c81-\u0c83\u0cbc\u0cbe-\u0ccd\u0cd5-\u0cde])*",
    re.UNICODE,
)
KANNADA_RE = re.compile(r"[\u0c80-\u0cff]")
NAMESPACE_LINK_RE = re.compile(
    r"\[\[\s*(?:category|ವರ್ಗ|file|image|ಚಿತ್ರ|ಕಡತ|media)\s*:[^\]]*\]\]",
    re.I,
)
INTERNAL_LINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
EXTERNAL_LINK_RE = re.compile(r"\[(?:https?://|//)[^\s\]]+(?:\s+([^\]]+))?\]")


def strip_balanced_templates(text: str) -> str:
    """Drop nested {{...}} constructs in one linear scan."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
            continue
        if depth and text.startswith("}}", i):
            depth -= 1
            i += 2
            if depth == 0:
                out.append(" ")
            continue
        if depth == 0:
            out.append(text[i])
        i += 1
    return "".join(out)


def clean_wikitext(source: str) -> str:
    """Remove common MediaWiki markup while retaining readable link labels."""
    text = unicodedata.normalize("NFC", html.unescape(source))
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.S)
    for _ in range(8):
        newer = TABLE_RE.sub(" ", text)
        if newer == text:
            break
        text = newer
    text = re.sub(r"\{\|.*\Z", " ", text, flags=re.S)
    text = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<ref\b[^>]*/\s*>", " ", text, flags=re.I)
    text = re.sub(r"<ref\b[^\n]*(?:\n|$)", " ", text, flags=re.I)
    text = strip_balanced_templates(text)
    text = TEMPLATE_RE.sub(" ", text)
    text = NAMESPACE_LINK_RE.sub(" ", text)

    def internal_link(match: re.Match[str]) -> str:
        content = match.group(1)
        if "|" in content:
            return content.split("|", 1)[1]
        return content.split("#", 1)[0]

    text = INTERNAL_LINK_RE.sub(internal_link, text)
    text = EXTERNAL_LINK_RE.sub(lambda m: m.group(1) or " ", text)
    text = re.sub(r"https?://\S+|//\S+", " ", text)
    text = re.sub(r"<(br|hr)\b[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"</?[^>]+>", " ", text)
    text = re.sub(r"</?ref[^\n]*", " ", text, flags=re.I)
    text = re.sub(r"^\s*={1,6}.*?={1,6}\s*$", " ", text, flags=re.M)
    text = re.sub(r"^\s*[*#;:]+\s*", " ", text, flags=re.M)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"__[A-Z]+__", " ", text)
    text = re.sub(r"\{\{|\}\}|\[\[|\]\]", " ", text)
    text = re.sub(r"&(?:nbsp|amp|lt|gt|quot);", " ", text, flags=re.I)
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def count_kannada_tokens(text: str) -> tuple[int, int]:
    tokens = TOKEN_RE.findall(text)
    return len(tokens), sum(1 for token in tokens if KANNADA_RE.search(token))


def word_tokens(text: str) -> list[str]:
    """Unicode-aware tokenizer that keeps Kannada combining signs attached."""
    return TOKEN_RE.findall(text)
