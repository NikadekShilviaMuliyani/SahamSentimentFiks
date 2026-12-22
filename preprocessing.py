"""Preprocessing yang sama dengan tahap UTS (dipakai saat training dan online)."""
import html
import re


def preprocessing(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\[(username|url|hashtag)\]", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def anonimkan(text):
    """Samarkan email, mention, tautan, dan nomor panjang sebelum dicatat ke log."""
    text = re.sub(r"\S+@\S+\.\S+", "[EMAIL]", str(text))
    text = re.sub(r"@\w+", "[USERNAME]", text)
    text = re.sub(r"http\S+|www\.\S+", "[URL]", text)
    return re.sub(r"\+?\d[\d\s-]{8,}\d", "[NOMOR]", text)
