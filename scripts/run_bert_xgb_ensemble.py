"""Ensemble BERT/RoBERTa + XGBoost for CMV persuasion prediction.

This combines:
- BERT/RoBERTa: Predictions from raw text (understands meaning)
- XGBoost: Predictions from handcrafted features (structure, politeness, etc.)

Automatically uses RoBERTa if available (models/roberta_cmv/best_model/),
otherwise falls back to BERT (models/bert_cmv/best_model/).

Usage:
    python scripts/run_bert_xgb_ensemble.py              # Regular XGBoost (all 300 trees)
    python scripts/run_bert_xgb_ensemble.py --early-stop  # XGBoost with early stopping

Estimated time: ~5-10 minutes (mostly BERT/RoBERTa predictions on test set)
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import pipeline

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not installed
    def tqdm(iterable, desc=""):
        return iterable


# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from sklearn.model_selection import train_test_split

from cmv_delta.models import (
    TARGET,
    Split,
    build_pipeline,
    filter_labeled,
    get_feature_cols,
    load_features,
    train_xgb_with_early_stopping,
)
from cmv_delta.utils import processed_dir


def load_bert_model():
    """Load the trained BERT or RoBERTa model (prefers RoBERTa if available)."""
    import torch

    base_path = Path(__file__).parent.parent / "models"
    roberta_path = base_path / "roberta_cmv" / "best_model"
    bert_path = base_path / "bert_cmv" / "best_model"

    # Prefer RoBERTa if available, fall back to BERT
    if roberta_path.exists():
        model_path = roberta_path
        model_name = "RoBERTa"
    elif bert_path.exists():
        model_path = bert_path
        model_name = "BERT"
    else:
        print("[ERROR] No model found!")
        print(f"   RoBERTa: {roberta_path} (exists: {roberta_path.exists()})")
        print(f"   BERT: {bert_path} (exists: {bert_path.exists()})")
        print("\nPlease train a model first using the Colab notebook")
        print("  - RoBERTa: notebooks/train_bert_colab.ipynb")
        print("  - BERT: Use same notebook with model_name='bert-base-uncased'")
        sys.exit(1)

    # Use GPU if available
    device = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print(f"Loading {model_name} from {model_path}...")
    print(f"Using device: {device_name}")

    return pipeline("text-classification", model=str(model_path), device=device)


def find_optimal_weight(bert_probs, xgb_probs, y_true, verbose=True):
    """Find optimal weight for weighted ensemble on validation set.

    Tests different weight combinations and picks the one with best validation AUC.

    Returns:
        best_weight: Weight for BERT (0-1), XGBoost gets (1 - best_weight)
        best_auc: Best AUC achieved
        all_results: List of (weight, auc) tuples for all tested weights
    """
    best_auc = 0
    best_weight = 0.5
    all_results = []

    if verbose:
        print("   Testing weight combinations on validation set...")
        print(f"   {'BERT Weight':<15} {'XGBoost Weight':<15} {'Validation AUC':<15}")
        print("   " + "-" * 45)

    # Try weights from 0.0 to 1.0 in steps of 0.05
    for weight in np.arange(0.0, 1.01, 0.05):
        ensemble_probs = weight * bert_probs + (1 - weight) * xgb_probs
        auc = roc_auc_score(y_true, ensemble_probs)
        all_results.append((weight, auc))

        if verbose:
            marker = " <- BEST" if auc > best_auc else ""
            print(f"   {weight:<15.2f} {1-weight:<15.2f} {auc:<15.4f}{marker}")

        if auc > best_auc:
            best_auc = auc
            best_weight = weight

    if verbose:
        print(
            f"\n   Found optimal: BERT={best_weight:.2f}, XGBoost={1-best_weight:.2f}"
        )
        print(f"   Validation AUC: {best_auc:.4f}")

    return best_weight, best_auc, all_results


def get_bert_predictions(classifier, texts, batch_size=64):
    """Get BERT predictions for a list of texts.

    Args:
        classifier: BERT pipeline
        texts: List of text strings
        batch_size: Batch size for processing (larger = faster but more memory)
    """
    print(f"   Processing {len(texts)} texts in batches of {batch_size}...")

    # Process in batches with progress bar
    probs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="BERT predictions"):
        batch = texts[i : i + batch_size]
        results = classifier(batch, truncation=True, max_length=256)

        # Convert to probabilities (LABEL_1 = success)
        for result in results:
            if isinstance(result, list):
                result = result[0]  # Handle batch output
            if result["label"] == "LABEL_1":
                probs.append(result["score"])
            else:
                probs.append(1 - result["score"])

    return np.array(probs)


def main(use_early_stopping: bool = False):
    """Train XGBoost and combine with BERT predictions.

    Args:
        use_early_stopping: If True, use early stopping for XGBoost training
    """
    print("=" * 60)
    print("BERT/RoBERTa + XGBoost Ensemble")
    print("=" * 60)

    # Load data
    print("\n1. Loading data...")
    path = processed_dir() / "winning_args_modeling.csv"
    if not path.exists():
        path = processed_dir() / "winning_args_modeling_with_embeddings.csv"

    df = filter_labeled(load_features(str(path)))
    features = get_feature_cols(df)

    # Split into train/val/test for optimal ensemble tuning
    X, y = df[features], df[TARGET].values
    all_indices = df.index

    # First split: train+val vs test (80/20)
    train_val_indices, test_indices = train_test_split(
        all_indices, test_size=0.2, random_state=42, stratify=y
    )

    # Second split: train vs val (80/20 of train+val, so 64/16/20 overall)
    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=0.2, random_state=42, stratify=y[train_val_indices]
    )

    # Get data splits
    X_train = X.loc[train_indices]
    X_val = X.loc[val_indices]
    X_test = X.loc[test_indices]
    y_train = y[train_indices]
    y_val = y[val_indices]
    y_test = y[test_indices]

    # Get text for validation and test sets
    val_texts = df.loc[val_indices, "text"].fillna("").astype(str).tolist()
    test_texts = df.loc[test_indices, "text"].fillna("").astype(str).tolist()

    print(f"   Features: {len(features)}")
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Load BERT/RoBERTa (automatically uses RoBERTa if available)
    print("\n2. Loading BERT/RoBERTa model...")
    bert_classifier = load_bert_model()
    print("   Model loaded")

    # Train XGBoost first (needed for both val and test)
    print("\n3. Training XGBoost...")
    xgb_pipeline = build_pipeline(features, "xgb", y_train=y_train)

    if use_early_stopping:
        print("   Using early stopping to reduce overfitting...")
        # Create a Split object for early stopping (it will create its own val split from train)
        # We use X_test as the "test" split, but early stopping uses train/val internally
        split_for_early_stop = Split(X_train, X_test, y_train, y_test, features)
        xgb_pipeline, train_loss, val_loss, loss_gap = train_xgb_with_early_stopping(
            xgb_pipeline, split_for_early_stop, early_stopping_rounds=10, verbose=True
        )
        print("   XGBoost trained with early stopping")
        print(
            f"      Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, Loss gap: {loss_gap:.4f}"
        )
    else:
        xgb_pipeline.fit(X_train, y_train)
        print("   XGBoost trained (no early stopping)")

    # Get predictions on VALIDATION set (for tuning ensemble weights)
    print("\n4. Getting predictions on validation set (for ensemble tuning)...")
    print(f"   BERT predictions on {len(val_texts)} validation samples...")
    bert_probs_val = get_bert_predictions(bert_classifier, val_texts, batch_size=32)
    xgb_probs_val = xgb_pipeline.predict_proba(X_val)[:, 1]
    print("   Validation predictions complete")

    # Find optimal ensemble weights on validation set
    print("\n5. Finding optimal ensemble weights on validation set...")
    best_weight, best_auc, weight_results = find_optimal_weight(
        bert_probs_val, xgb_probs_val, y_val, verbose=True
    )
    print("   Optimal weights found!")

    # Get predictions on TEST set
    print("\n6. Getting predictions on test set...")
    print(f"   BERT predictions on {len(test_texts)} test samples...")
    bert_probs = get_bert_predictions(bert_classifier, test_texts, batch_size=32)
    xgb_probs = xgb_pipeline.predict_proba(X_test)[:, 1]
    print("   Test predictions complete")

    # Ensemble: Use optimal weighted combination
    print(
        f"\n7. Combining predictions with optimal weights (BERT: {best_weight:.2f}, XGBoost: {1-best_weight:.2f})..."
    )
    ensemble_probs = best_weight * bert_probs + (1 - best_weight) * xgb_probs
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    # Evaluate ensemble
    acc = accuracy_score(y_test, ensemble_preds)
    auc = roc_auc_score(y_test, ensemble_probs)
    prec = precision_score(y_test, ensemble_preds)
    rec = recall_score(y_test, ensemble_preds)
    f1 = f1_score(y_test, ensemble_preds)

    print("\n" + "=" * 60)
    print("ENSEMBLE RESULTS (BERT/RoBERTa + XGBoost - Weighted)")
    print("=" * 60)
    print(f"\nAccuracy:  {acc:.3f}")
    print(f"ROC AUC:   {auc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1-Score:  {f1:.3f}\n")
    print(classification_report(y_test, ensemble_preds, digits=3))

    # Compare individual models
    bert_preds = (bert_probs >= 0.5).astype(int)
    xgb_preds = (xgb_probs >= 0.5).astype(int)

    bert_acc = accuracy_score(y_test, bert_preds)
    bert_auc = roc_auc_score(y_test, bert_probs)
    bert_prec = precision_score(y_test, bert_preds)
    bert_rec = recall_score(y_test, bert_preds)
    bert_f1 = f1_score(y_test, bert_preds)

    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_auc = roc_auc_score(y_test, xgb_probs)
    xgb_prec = precision_score(y_test, xgb_preds)
    xgb_rec = recall_score(y_test, xgb_preds)
    xgb_f1 = f1_score(y_test, xgb_preds)

    print("\n" + "=" * 60)
    print("DETAILED MODEL COMPARISON")
    print("=" * 60)
    print(
        f"\n{'Model':<20} {'Accuracy':<10} {'AUC':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}"
    )
    print("-" * 70)
    print(
        f"{'BERT':<20} {bert_acc:<10.3f} {bert_auc:<10.3f} {bert_prec:<10.3f} {bert_rec:<10.3f} {bert_f1:<10.3f}"
    )
    print(
        f"{'XGBoost':<20} {xgb_acc:<10.3f} {xgb_auc:<10.3f} {xgb_prec:<10.3f} {xgb_rec:<10.3f} {xgb_f1:<10.3f}"
    )
    print(
        f"{'Ensemble (weighted)':<20} {acc:<10.3f} {auc:<10.3f} {prec:<10.3f} {rec:<10.3f} {f1:<10.3f}"
    )

    improvement_auc = auc - max(bert_auc, xgb_auc)
    improvement_f1 = f1 - max(bert_f1, xgb_f1)

    print("\n" + "=" * 60)
    print("IMPROVEMENT SUMMARY")
    print("=" * 60)
    if improvement_auc > 0:
        print(f"AUC improved by {improvement_auc:.4f} over best single model")
    else:
        print(
            f"Warning: AUC: {improvement_auc:.4f} (best single: {max(bert_auc, xgb_auc):.3f})"
        )

    if improvement_f1 > 0:
        print(f"F1-Score improved by {improvement_f1:.4f} over best single model")
    else:
        print(
            f"Warning: F1-Score: {improvement_f1:.4f} (best single: {max(bert_f1, xgb_f1):.3f})"
        )

    # Show top weight combinations from validation
    print("\n" + "=" * 60)
    print("WEIGHT SEARCH SUMMARY (from validation set)")
    print("=" * 60)
    sorted_results = sorted(weight_results, key=lambda x: x[1], reverse=True)
    print("\nTop 5 weight combinations tested:")
    print(f"{'Rank':<6} {'BERT Weight':<15} {'XGBoost Weight':<15} {'Val AUC':<12}")
    print("-" * 48)
    for i, (weight, auc) in enumerate(sorted_results[:5], 1):
        marker = " * SELECTED" if weight == best_weight else ""
        print(f"{i:<6} {weight:<15.2f} {1-weight:<15.2f} {auc:<12.4f}{marker}")
    print(f"\nSelected weight (BERT={best_weight:.2f}, XGBoost={1-best_weight:.2f})")
    print(f"because it achieved the highest validation AUC: {best_auc:.4f}")

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "bert_auc": bert_auc,
        "xgb_auc": xgb_auc,
        "optimal_weight": best_weight,
    }


if __name__ == "__main__":
    import sys

    # Check for --early-stop flag
    use_early_stopping = "--early-stop" in sys.argv or "--early-stopping" in sys.argv

    if use_early_stopping:
        print("Early stopping enabled for XGBoost")

    main(use_early_stopping=use_early_stopping)
