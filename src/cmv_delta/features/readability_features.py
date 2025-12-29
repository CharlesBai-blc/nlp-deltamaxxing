"""Readability features using textstat."""

import pandas as pd
import textstat


def _normalize(text) -> str:
    if isinstance(text, str):
        return text
    return "" if text is None else str(text)


def _safe_metric(func):
    """Wrap textstat function to handle errors gracefully."""

    def wrapper(text):
        try:
            return float(func(_normalize(text)))
        except Exception:
            return float("nan")

    return wrapper


fk_grade = _safe_metric(textstat.flesch_kincaid_grade)
fk_ease = _safe_metric(textstat.flesch_reading_ease)
smog = _safe_metric(textstat.smog_index)
dale_chall = _safe_metric(textstat.dale_chall_readability_score)


def add_readability_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add fk_grade, fk_ease, smog_index, dale_chall."""
    if text_col not in df.columns:
        raise ValueError(f"Missing column: {text_col}")

    texts = df[text_col]
    out = df.copy()
    out["fk_grade"] = texts.apply(fk_grade)
    out["fk_ease"] = texts.apply(fk_ease)
    out["smog_index"] = texts.apply(smog)
    out["dale_chall"] = texts.apply(dale_chall)
    return out
