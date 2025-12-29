"""Build feature pipeline for CMV delta prediction.

Usage:
    python scripts/build_pipeline.py              # Run full pipeline
    python scripts/build_pipeline.py --step text  # Run specific step
    python scripts/build_pipeline.py --from text  # Run from step onwards

Steps: utterances, text, readability, politeness, conversation, embeddings
"""

import sys

import pandas as pd

from cmv_delta.data import build_utterance_df, load_corpus, save_utterance_df
from cmv_delta.features.conversation_structure import build_conversation_structure_df
from cmv_delta.features.embedding_features import build_embedding_dataframe
from cmv_delta.features.politeness_features import (
    add_politeness_features,
    add_politeness_to_corpus,
    politeness_dataframe_from_corpus,
)
from cmv_delta.features.readability_features import add_readability_features
from cmv_delta.features.text_features import add_text_features
from cmv_delta.models import filter_labeled
from cmv_delta.utils import processed_dir

STEPS = [
    "utterances",
    "text",
    "readability",
    "politeness",
    "conversation",
    "embeddings",
]


def run_utterances():
    print("Building utterances...")
    df = build_utterance_df()
    save_utterance_df(df)
    print(f"  Saved {len(df):,} rows")
    return df


def run_text(df=None):
    print("Adding text features...")
    if df is None:
        df = pd.read_csv(processed_dir() / "winning_args_utterances.csv")
    df = add_text_features(df)
    print("  Added 9 text features")
    return df


def run_readability(df):
    print("Adding readability features...")
    df = add_readability_features(df)
    print("  Added 4 readability features")
    return df


def run_politeness(df, corpus=None):
    print("Adding politeness features (this takes a while)...")
    if corpus is None:
        corpus = load_corpus()
    corpus = add_politeness_to_corpus(corpus)
    pol_df = politeness_dataframe_from_corpus(corpus)
    df = add_politeness_features(df, pol_df)
    print(f"  Added {len(pol_df.columns) - 1} politeness features")
    return df, corpus


def run_conversation(df, corpus=None):
    print("Adding conversation features...")
    if corpus is None:
        corpus = load_corpus()
    conv_df = build_conversation_structure_df(corpus)
    df = df.merge(conv_df, on=["utt_id", "conversation_id"], how="left")
    print("  Added 9 conversation features")
    return df


def run_embeddings(df=None):
    print("Computing embeddings...")
    # Load from previous step if not provided
    if df is None:
        prev_file = processed_dir() / "winning_args_full_features_with_conv.csv"
        if not prev_file.exists():
            prev_file = processed_dir() / "winning_args_full_features.csv"
        print(f"  Loading from {prev_file.name}...")
        df = pd.read_csv(prev_file)

    df = filter_labeled(df)
    emb_df = build_embedding_dataframe(df)
    df = df.merge(emb_df, on="utt_id", how="inner")
    print(f"  Added {len(emb_df.columns) - 1} embedding dimensions")
    return df


def run_pipeline(from_step=None):
    out = processed_dir() / "winning_args_modeling.csv"
    corpus = None

    start_idx = STEPS.index(from_step) if from_step else 0

    df = None
    for i, step in enumerate(STEPS):
        if i < start_idx:
            continue

        if step == "utterances":
            df = run_utterances()
        elif step == "text":
            df = run_text(df)
        elif step == "readability":
            df = run_readability(df)
        elif step == "politeness":
            df, corpus = run_politeness(df, corpus)
        elif step == "conversation":
            df = run_conversation(df, corpus)
        elif step == "embeddings":
            df = run_embeddings(df)

    df.to_csv(out, index=False)
    print(f"\nSaved final dataset: {df.shape} to {out}")
    return df


def main():
    args = sys.argv[1:]

    if "--step" in args:
        step = args[args.index("--step") + 1]
        if step not in STEPS:
            print(f"Unknown step: {step}. Valid: {STEPS}")
            sys.exit(1)
        # Run single step
        if step == "utterances":
            run_utterances()
        else:
            df = pd.read_csv(processed_dir() / "winning_args_utterances.csv")
            if step == "text":
                run_text(df)
            # etc - for now just run full pipeline
    elif "--from" in args:
        step = args[args.index("--from") + 1]
        if step not in STEPS:
            print(f"Unknown step: {step}. Valid: {STEPS}")
            sys.exit(1)
        run_pipeline(from_step=step)
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
