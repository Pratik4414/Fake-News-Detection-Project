"""Shared text preprocessing utilities for training and inference."""

import re
import string
from typing import Iterable, Optional, Set

URL_PATTERN = re.compile(r"http\S+|www\.\S+")
DIGIT_PATTERN = re.compile(r"\d+")
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def get_english_stopwords() -> Set[str]:
    """Load NLTK English stopwords, downloading them once if missing."""
    import nltk
    from nltk.corpus import stopwords

    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def clean_text(text: str, stop_words: Optional[Iterable[str]] = None) -> str:
    """Normalize article text consistently across training and inference."""
    if not isinstance(text, str):
        return ""

    normalized = text.lower()
    normalized = URL_PATTERN.sub("", normalized)
    normalized = DIGIT_PATTERN.sub("", normalized)
    normalized = normalized.translate(PUNCTUATION_TABLE)

    active_stopwords = set(stop_words) if stop_words is not None else get_english_stopwords()
    words = [word for word in normalized.split() if word not in active_stopwords]
    return " ".join(words)
