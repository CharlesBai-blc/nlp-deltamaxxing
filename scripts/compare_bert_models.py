"""Quick comparison of different BERT model variants.

This script loads pre-trained models and compares them on the same test set.
Useful for deciding which model to use.

Usage:
    python scripts/compare_bert_models.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from transformers import pipeline

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from sklearn.model_selection import train_test_split

from cmv_delta.models import TARGET, filter_labeled, load_features
from cmv_delta.utils import processed_dir


def load_model(model_path, model_name):
    """Load a trained model."""
    if not model_path.exists():
        return None

    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline("text-classification", model=str(model_path), device=device)
    except Exception as e:
        print(f"  Error loading {model_name}: {e}")
        return None


def evaluate_model(classifier, texts, labels, model_name):
    """Evaluate a model and return metrics."""
    if classifier is None:
        return None

    print(f"  Getting predictions for {len(texts)} samples...")
    results = classifier(texts, truncation=True, max_length=256, batch_size=32)

    probs = []
    for result in results:
        if isinstance(result, list):
            result = result[0]
        if result["label"] == "LABEL_1":
            probs.append(result["score"])
        else:
            probs.append(1 - result["score"])

    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)

    return {
        "model": model_name,
        "accuracy": acc,
        "auc": auc,
        "predictions": preds,
        "probabilities": probs,
    }


def main():
    """Compare different BERT models."""
    print("=" * 60)
    print("BERT Model Comparison")
    print("=" * 60)

    # Load test data
    print("\n1. Loading test data...")
    path = processed_dir() / "winning_args_modeling.csv"
    if not path.exists():
        path = processed_dir() / "winning_args_modeling_with_embeddings.csv"

    df = filter_labeled(load_features(str(path)))

    # Use same test split as ensemble
    y = df[TARGET].values
    _, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=y)

    test_texts = test_df["text"].fillna("").astype(str).tolist()
    test_labels = test_df[TARGET].values

    print(f"   Test samples: {len(test_texts)}")

    # Models to compare
    models_to_test = {
        "DistilBERT": Path(__file__).parent.parent
        / "models"
        / "bert_cmv"
        / "best_model",
        "BERT-base": Path(__file__).parent.parent
        / "models"
        / "bert_cmv"
        / "best_model",  # Same path if you replace it
        # Add more paths if you have multiple trained models
    }

    results = []

    print("\n2. Loading and evaluating models...")
    for model_name, model_path in models_to_test.items():
        print(f"\n{model_name}:")
        classifier = load_model(model_path, model_name)
        if classifier:
            result = evaluate_model(classifier, test_texts, test_labels, model_name)
            if result:
                results.append(result)
                print(
                    f"   AUC: {result['auc']:.4f}, Accuracy: {result['accuracy']:.3f}"
                )

    if not results:
        print("\nNo models found to compare!")
        print("\nTo use this script:")
        print("1. Train models using the Colab notebook")
        print("2. Save them in models/bert_cmv/best_model/")
        print("3. Or update the paths in this script")
        return

    # Compare results
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Accuracy':<12} {'ROC AUC':<12}")
    print("-" * 44)

    best_auc = 0
    best_model = None
    for r in results:
        print(f"{r['model']:<20} {r['accuracy']:<12.3f} {r['auc']:<12.4f}")
        if r["auc"] > best_auc:
            best_auc = r["auc"]
            best_model = r["model"]

    print(f"\nBest model: {best_model} (AUC: {best_auc:.4f})")

    # Detailed report for best model
    best_result = next(r for r in results if r["model"] == best_model)
    print(f"\n{'='*60}")
    print(f"DETAILED REPORT: {best_model}")
    print("=" * 60)
    print(classification_report(test_labels, best_result["predictions"], digits=3))


if __name__ == "__main__":
    main()
