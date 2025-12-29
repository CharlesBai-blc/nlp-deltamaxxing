"""Data loading and dataset building."""

import pandas as pd
from convokit import Corpus, download

from .utils import project_root


def load_corpus() -> Corpus:
    """Load the Winning Arguments (ChangeMyView) corpus."""
    return Corpus(filename=download("winning-args-corpus"))


def iter_utterances(corpus):
    """Yield dicts for each utterance with key fields."""
    for utt in corpus.iter_utterances():
        meta = utt.meta or {}
        speaker = None
        if utt.speaker:
            speaker = getattr(utt.speaker, "id", None) or getattr(
                utt.speaker, "name", None
            )

        yield {
            "utt_id": utt.id,
            "speaker": speaker,
            "conversation_id": utt.conversation_id,
            "reply_to": utt.reply_to,
            "timestamp": utt.timestamp,
            "text": utt.text,
            "success": meta.get("success"),
            "pair_ids": meta.get("pair_ids"),
        }


def build_utterance_df(corpus=None) -> pd.DataFrame:
    """Build utterance DataFrame from corpus."""
    if corpus is None:
        corpus = load_corpus()

    df = pd.DataFrame(iter_utterances(corpus))
    if "success" in df.columns:
        df["success"] = df["success"].astype("float").where(df["success"].notna(), None)
    return df


def save_utterance_df(df: pd.DataFrame = None, path=None):
    """Save utterance DataFrame to CSV."""
    if df is None:
        df = build_utterance_df()
    if path is None:
        path = project_root() / "data" / "processed" / "winning_args_utterances.csv"

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    df = build_utterance_df()
    out = save_utterance_df(df)
    print(f"Saved {len(df):,} rows to {out}")
