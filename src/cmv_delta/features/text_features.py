"""Text and argument marker features."""

import re

import pandas as pd

URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)

ARGUMENT_MARKERS = [
    "because",
    "since",
    "therefore",
    "thus",
    "hence",
    "as a result",
    "consequently",
    "reason",
    "evidence",
    "argument",
    "argue",
    "premise",
    "conclusion",
    "so",
]


def _normalize(text) -> str:
    if isinstance(text, str):
        return text
    return "" if text is None else str(text)


def _char_count(text) -> int:
    return len(_normalize(text))


def _token_count(text) -> int:
    return len(_normalize(text).split())


def _sentence_count(text) -> int:
    t = _normalize(text)
    return t.count(".") + t.count("?") + t.count("!")


def _question_count(text) -> int:
    return _normalize(text).count("?")


def _link_count(text) -> int:
    return len(URL_PATTERN.findall(_normalize(text)))


def _uppercase_ratio(text) -> float:
    t = _normalize(text)
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isupper() for c in letters) / len(letters)


def _digit_ratio(text) -> float:
    t = _normalize(text)
    if not t:
        return 0.0
    return sum(c.isdigit() for c in t) / len(t)


def _argument_marker_count(text) -> int:
    lower = _normalize(text).lower()
    return sum(lower.count(m) for m in ARGUMENT_MARKERS)


def add_text_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add all text-based features including argument markers."""
    if text_col not in df.columns:
        raise ValueError(f"Missing column: {text_col}")

    texts = df[text_col]
    out = df.copy()

    # Basic text features
    out["n_chars"] = texts.apply(_char_count)
    out["n_tokens"] = texts.apply(_token_count)
    out["n_sentences"] = texts.apply(_sentence_count)
    out["n_questions"] = texts.apply(_question_count)
    out["n_links"] = texts.apply(_link_count)
    out["uppercase_ratio"] = texts.apply(_uppercase_ratio)
    out["digit_ratio"] = texts.apply(_digit_ratio)

    # Argument markers
    out["argument_marker_count"] = texts.apply(_argument_marker_count)
    out["argument_marker_density"] = out["argument_marker_count"] / out[
        "n_tokens"
    ].replace(0, 1)

    return out
