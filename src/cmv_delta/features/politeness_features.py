"""Politeness features using ConvoKit."""

import pandas as pd
from convokit import Corpus, PolitenessStrategies, TextParser


def add_politeness_to_corpus(corpus: Corpus) -> Corpus:
    """Run ConvoKit PolitenessStrategies transformer on corpus."""
    corpus = TextParser(verbosity=1).transform(corpus)
    return PolitenessStrategies().transform(corpus)


def politeness_dataframe_from_corpus(corpus: Corpus) -> pd.DataFrame:
    """Extract politeness features as a DataFrame keyed by utt_id."""
    rows = []
    for utt in corpus.iter_utterances():
        meta = utt.meta or {}
        pol = meta.get("politeness") or meta.get("politeness_strategies") or {}
        if pol and isinstance(pol, dict):
            rows.append({"utt_id": utt.id, **pol})

    if not rows:
        return pd.DataFrame(columns=["utt_id"])
    return pd.DataFrame(rows).drop_duplicates(subset=["utt_id"])


def add_politeness_features(
    df: pd.DataFrame, politeness_df: pd.DataFrame, utt_id_col: str = "utt_id"
) -> pd.DataFrame:
    """Merge politeness features onto base DataFrame."""
    if utt_id_col not in df.columns or utt_id_col not in politeness_df.columns:
        raise ValueError(f"Both DataFrames must have '{utt_id_col}' column")
    return df.merge(politeness_df, on=utt_id_col, how="left")
