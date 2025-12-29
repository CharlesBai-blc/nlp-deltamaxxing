"""Optimize decision threshold and ensemble weights for RoBERTa + XGBoost ensemble.

This script:
1. Optimizes the decision threshold (currently 0.5) for best F1/precision/recall
2. Refines ensemble weights with finer granularity around the current optimal (0.70 RoBERTa, 0.30 XGBoost)

Usage:
    python scripts/optimize_ensemble.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import torch
from sklearn.model_selection import train_test_split
from transformers import pipeline

from cmv_delta.models import TARGET, filter_labeled, get_feature_cols, load_features
from cmv_delta.utils import processed_dir

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, desc=""):
        return iterable


def load_bert_model():
    """Load the trained BERT or RoBERTa model (prefers RoBERTa if available)."""
    base_path = Path(__file__).parent.parent / "models"
    roberta_path = base_path / "roberta_cmv" / "best_model"
    bert_path = base_path / "bert_cmv" / "best_model"

    if roberta_path.exists():
        model_path = roberta_path
        model_name = "RoBERTa"
    elif bert_path.exists():
        model_path = bert_path
        model_name = "BERT"
    else:
        print("[ERROR] No model found!")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print(f"Loading {model_name} from {model_path}...")
    print(f"Using device: {device_name}")

    return (
        pipeline("text-classification", model=str(model_path), device=device),
        model_name,
    )


def get_bert_predictions(classifier, texts, batch_size=32):
    """Get BERT predictions for a list of texts."""
    probs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="BERT predictions"):
        batch = texts[i : i + batch_size]
        results = classifier(batch, truncation=True, max_length=256)

        for result in results:
            if isinstance(result, list):
                result = result[0]
            if result["label"] == "LABEL_1":
                probs.append(result["score"])
            else:
                probs.append(1 - result["score"])

    return np.array(probs)


def optimize_threshold(y_true, y_probs, metric="f1", thresholds=None):
    """Find optimal threshold for a given metric.

    Args:
        y_true: True labels
        y_probs: Predicted probabilities
        metric: 'f1', 'precision', 'recall', or 'balanced' (F1 with precision/recall balance)
        thresholds: List of thresholds to test (default: 0.3 to 0.7 in 0.01 steps)

    Returns:
        best_threshold: Optimal threshold
        best_score: Best metric score
        results: List of (threshold, score) tuples
    """
    if thresholds is None:
        thresholds = np.arange(0.30, 0.71, 0.01)

    best_score = 0
    best_threshold = 0.5
    results = []

    for threshold in thresholds:
        y_pred = (y_probs >= threshold).astype(int)

        if metric == "f1":
            score = f1_score(y_true, y_pred)
        elif metric == "precision":
            score = precision_score(y_true, y_pred)
        elif metric == "recall":
            score = recall_score(y_true, y_pred)
        elif metric == "balanced":
            # Balance between precision and recall
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            score = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        else:
            score = f1_score(y_true, y_pred)

        results.append((threshold, score))

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score, results


def refine_ensemble_weights(
    bert_probs, xgb_probs, y_true, center_weight=0.70, range_size=0.20, step=0.01
):
    """Refine ensemble weights with finer granularity around a center weight.

    Args:
        bert_probs: BERT/RoBERTa predictions
        xgb_probs: XGBoost predictions
        y_true: True labels
        center_weight: Center weight for BERT (default: 0.70)
        range_size: Range to search around center (default: 0.20, so 0.60-0.80)
        step: Step size for search (default: 0.01)

    Returns:
        best_weight: Optimal weight for BERT
        best_auc: Best AUC achieved
        results: List of (weight, auc) tuples
    """
    min_weight = max(0.0, center_weight - range_size / 2)
    max_weight = min(1.0, center_weight + range_size / 2)
    weights = np.arange(min_weight, max_weight + step, step)

    best_auc = 0
    best_weight = center_weight
    results = []

    print(
        f"\n   Refining weights around {center_weight:.2f} (range: {min_weight:.2f} to {max_weight:.2f})"
    )
    print(f"   {'BERT Weight':<15} {'XGBoost Weight':<15} {'Validation AUC':<15}")
    print("   " + "-" * 45)

    for weight in weights:
        ensemble_probs = weight * bert_probs + (1 - weight) * xgb_probs
        auc = roc_auc_score(y_true, ensemble_probs)
        results.append((weight, auc))

        marker = " <- BEST" if auc > best_auc else ""
        print(f"   {weight:<15.2f} {1-weight:<15.2f} {auc:<15.4f}{marker}")

        if auc > best_auc:
            best_auc = auc
            best_weight = weight

    return best_weight, best_auc, results


def main():
    """Optimize threshold and ensemble weights."""
    print("=" * 70)
    print("ENSEMBLE OPTIMIZATION: Threshold + Weight Refinement")
    print("=" * 70)

    # Load data
    print("\n1. Loading data...")
    path = processed_dir() / "winning_args_modeling.csv"
    if not path.exists():
        path = processed_dir() / "winning_args_modeling_with_embeddings.csv"

    df = filter_labeled(load_features(str(path)))
    features = get_feature_cols(df)

    # Split into train/val/test (same as ensemble script)
    X, y = df[features], df[TARGET].values
    all_indices = df.index

    train_val_indices, test_indices = train_test_split(
        all_indices, test_size=0.2, random_state=42, stratify=y
    )

    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=0.2, random_state=42, stratify=y[train_val_indices]
    )

    X_train = X.loc[train_indices]
    X_val = X.loc[val_indices]
    X_test = X.loc[test_indices]
    y_train = y[train_indices]
    y_val = y[val_indices]
    y_test = y[test_indices]

    val_texts = df.loc[val_indices, "text"].fillna("").astype(str).tolist()
    test_texts = df.loc[test_indices, "text"].fillna("").astype(str).tolist()

    print(f"   Features: {len(features)}")
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Load models
    print("\n2. Loading models...")
    bert_classifier, model_name = load_bert_model()

    # Train XGBoost
    print("\n3. Training XGBoost...")
    from cmv_delta.models import build_pipeline

    xgb_pipeline = build_pipeline(features, "xgb", y_train=y_train)
    xgb_pipeline.fit(X_train, y_train)
    print("   XGBoost trained")

    # Get predictions on validation set
    print("\n4. Getting predictions on validation set...")
    print(f"   {model_name} predictions on {len(val_texts)} validation samples...")
    bert_probs_val = get_bert_predictions(bert_classifier, val_texts, batch_size=32)
    xgb_probs_val = xgb_pipeline.predict_proba(X_val)[:, 1]
    print("   Validation predictions complete")

    # Step 1: Refine ensemble weights
    print("\n" + "=" * 70)
    print("STEP 1: ENSEMBLE WEIGHT REFINEMENT")
    print("=" * 70)
    print("Refining weights around 0.70 RoBERTa / 0.30 XGBoost with 0.01 steps...")

    best_weight, best_auc_val, weight_results = refine_ensemble_weights(
        bert_probs_val,
        xgb_probs_val,
        y_val,
        center_weight=0.70,
        range_size=0.20,
        step=0.01,
    )

    print(
        f"\n   Optimal refined weight: {model_name}={best_weight:.3f}, XGBoost={1-best_weight:.3f}"
    )
    print(f"   Validation AUC: {best_auc_val:.4f}")

    # Get ensemble predictions on validation set with refined weights
    ensemble_probs_val = (
        best_weight * bert_probs_val + (1 - best_weight) * xgb_probs_val
    )

    # Step 2: Optimize decision threshold
    print("\n" + "=" * 70)
    print("STEP 2: DECISION THRESHOLD OPTIMIZATION")
    print("=" * 70)

    thresholds_to_test = {
        "F1-Score": "f1",
        "Precision": "precision",
        "Recall": "recall",
        "Balanced (Precision/Recall)": "balanced",
    }

    threshold_results = {}

    for metric_name, metric_key in thresholds_to_test.items():
        print(f"\n   Optimizing for {metric_name}...")
        best_thresh, best_score, thresh_results = optimize_threshold(
            y_val, ensemble_probs_val, metric=metric_key
        )
        threshold_results[metric_name] = {
            "threshold": best_thresh,
            "score": best_score,
            "results": thresh_results,
        }
        print(f"   Best threshold: {best_thresh:.3f}, {metric_name}: {best_score:.4f}")

    # Show top thresholds for F1
    print("\n   Top 5 thresholds for F1-Score:")
    f1_results = sorted(
        threshold_results["F1-Score"]["results"], key=lambda x: x[1], reverse=True
    )
    print(f"   {'Rank':<6} {'Threshold':<12} {'F1-Score':<12}")
    print("   " + "-" * 30)
    for i, (thresh, score) in enumerate(f1_results[:5], 1):
        marker = (
            " * SELECTED"
            if thresh == threshold_results["F1-Score"]["threshold"]
            else ""
        )
        print(f"   {i:<6} {thresh:<12.3f} {score:<12.4f}{marker}")

    # Get predictions on test set
    print("\n" + "=" * 70)
    print("STEP 3: EVALUATION ON TEST SET")
    print("=" * 70)

    print("\n5. Getting predictions on test set...")
    print(f"   {model_name} predictions on {len(test_texts)} test samples...")
    bert_probs_test = get_bert_predictions(bert_classifier, test_texts, batch_size=32)
    xgb_probs_test = xgb_pipeline.predict_proba(X_test)[:, 1]
    ensemble_probs_test = (
        best_weight * bert_probs_test + (1 - best_weight) * xgb_probs_test
    )
    print("   Test predictions complete")

    # Evaluate with different thresholds
    print("\n" + "=" * 70)
    print("RESULTS WITH OPTIMIZED SETTINGS")
    print("=" * 70)

    print("\nOptimized Ensemble Weights:")
    print(f"   {model_name}: {best_weight:.3f}, XGBoost: {1-best_weight:.3f}")
    print(f"   Validation AUC: {best_auc_val:.4f}")

    print("\nThreshold Options:")
    for metric_name, result in threshold_results.items():
        print(
            f"   {metric_name}: threshold={result['threshold']:.3f}, score={result['score']:.4f}"
        )

    # Evaluate with default threshold (0.5)
    ensemble_preds_default = (ensemble_probs_test >= 0.5).astype(int)
    acc_default = accuracy_score(y_test, ensemble_preds_default)
    auc_default = roc_auc_score(y_test, ensemble_probs_test)
    f1_default = f1_score(y_test, ensemble_preds_default)
    prec_default = precision_score(y_test, ensemble_preds_default)
    rec_default = recall_score(y_test, ensemble_preds_default)

    # Evaluate with F1-optimized threshold
    f1_threshold = threshold_results["F1-Score"]["threshold"]
    ensemble_preds_f1 = (ensemble_probs_test >= f1_threshold).astype(int)
    acc_f1 = accuracy_score(y_test, ensemble_preds_f1)
    auc_f1 = roc_auc_score(
        y_test, ensemble_probs_test
    )  # AUC doesn't depend on threshold
    f1_opt = f1_score(y_test, ensemble_preds_f1)
    prec_f1 = precision_score(y_test, ensemble_preds_f1)
    rec_f1 = recall_score(y_test, ensemble_preds_f1)

    print("\n" + "=" * 70)
    print("COMPARISON: Default (0.5) vs Optimized Threshold")
    print("=" * 70)
    print(
        f"\n{'Metric':<20} {'Default (0.5)':<15} {'Optimized ({:.3f})':<20} {'Change':<10}"
    )
    print("-" * 65)
    print(
        f"{'Accuracy':<20} {acc_default:<15.3f} {acc_f1:<20.3f} {acc_f1-acc_default:+.3f}"
    )
    print(
        f"{'ROC AUC':<20} {auc_default:<15.3f} {auc_f1:<20.3f} {auc_f1-auc_default:+.3f}"
    )
    print(
        f"{'F1-Score':<20} {f1_default:<15.3f} {f1_opt:<20.3f} {f1_opt-f1_default:+.3f}"
    )
    print(
        f"{'Precision':<20} {prec_default:<15.3f} {prec_f1:<20.3f} {prec_f1-prec_default:+.3f}"
    )
    print(
        f"{'Recall':<20} {rec_default:<15.3f} {rec_f1:<20.3f} {rec_f1-rec_default:+.3f}"
    )

    # Calculate losses for loss gap
    train_texts = df.loc[train_indices, "text"].fillna("").astype(str).tolist()
    print("\n6. Getting predictions on training set (for loss gap calculation)...")
    bert_probs_train = get_bert_predictions(bert_classifier, train_texts, batch_size=32)
    xgb_probs_train = xgb_pipeline.predict_proba(X_train)[:, 1]
    ensemble_probs_train = (
        best_weight * bert_probs_train + (1 - best_weight) * xgb_probs_train
    )

    train_loss = log_loss(y_train, ensemble_probs_train)
    val_loss = log_loss(y_val, ensemble_probs_val)
    test_loss = log_loss(y_test, ensemble_probs_test)

    loss_gap_train_val = val_loss - train_loss
    loss_gap_train_test = test_loss - train_loss

    print("\n" + "=" * 70)
    print("LOSS GAP ANALYSIS")
    print("=" * 70)
    print("\nCross-Entropy Losses:")
    print(f"   Training:   {train_loss:.4f}")
    print(f"   Validation: {val_loss:.4f}")
    print(f"   Test:       {test_loss:.4f}")
    print("\nLoss Gaps:")
    print(f"   Train -> Val:   {loss_gap_train_val:.4f}")
    print(f"   Train -> Test:  {loss_gap_train_test:.4f}")

    if loss_gap_train_val < 0.05:
        print("   Great! Very low overfitting (loss gap < 0.05)")
    elif loss_gap_train_val < 0.10:
        print("   Good! Low overfitting (loss gap < 0.10)")
    else:
        print("   Caution: Moderate overfitting (loss gap >= 0.10)")

    # Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print("\nOptimized Ensemble Configuration:")
    print(f"   Weights: {model_name}={best_weight:.3f}, XGBoost={1-best_weight:.3f}")
    print(f"   Threshold: {f1_threshold:.3f} (optimized for F1-Score)")
    print("\nPerformance:")
    print(f"   Test AUC: {auc_f1:.4f}")
    print(f"   Test F1:  {f1_opt:.4f}")
    print(f"   Test Accuracy: {acc_f1:.4f}")
    print("\nGeneralization:")
    print(f"   Loss Gap (Train->Val): {loss_gap_train_val:.4f}")
    print(f"   Loss Gap (Train->Test): {loss_gap_train_test:.4f}")

    return {
        "optimal_weight": best_weight,
        "optimal_threshold": f1_threshold,
        "test_auc": auc_f1,
        "test_f1": f1_opt,
        "test_accuracy": acc_f1,
        "loss_gap_train_val": loss_gap_train_val,
        "loss_gap_train_test": loss_gap_train_test,
    }


if __name__ == "__main__":
    main()
