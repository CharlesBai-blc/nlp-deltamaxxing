"""Sentence embedding features."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def compute_embeddings(
    texts,
    model_name: str = "all-mpnet-base-v2",
    batch_size: int = 32,
    show_progress: bool = True,
) -> np.ndarray:
    """Compute sentence embeddings using SentenceTransformers.

    Default model: all-mpnet-base-v2 (768-dim, higher quality than MiniLM)
    """
    model = SentenceTransformer(model_name)
    return model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )


def build_embedding_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    utt_id_col: str = "utt_id",
    model_name: str = "all-mpnet-base-v2",
    batch_size: int = 32,
) -> pd.DataFrame:
    """Build DataFrame with utt_id and embedding columns (emb_0, emb_1, ...)."""
    if text_col not in df.columns or utt_id_col not in df.columns:
        raise ValueError(f"Missing required columns: {text_col}, {utt_id_col}")

    texts = df[text_col].fillna("").astype(str)
    embeddings = compute_embeddings(texts, model_name, batch_size)

    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols)
    emb_df[utt_id_col] = df[utt_id_col].values
    return emb_df[[utt_id_col] + emb_cols]
