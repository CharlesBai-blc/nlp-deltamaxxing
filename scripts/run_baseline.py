"""Run baseline model training and evaluation.

Usage:
    python scripts/run_baseline.py logreg          # Run with defaults
    python scripts/run_baseline.py rf              # Random Forest with defaults
    python scripts/run_baseline.py logreg --tune   # Run with hyperparameter tuning
    python scripts/run_baseline.py rf --tune       # Random Forest with tuning
"""

import sys

from cmv_delta.models import (
    build_pipeline,
    evaluate,
    filter_labeled,
    get_feature_cols,
    load_features,
    split_data,
    train_xgb_with_early_stopping,
    tune_model,
)
from cmv_delta.utils import processed_dir

MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "ensemble": "Ensemble (LogReg + XGBoost)",
}


def main(model_type: str = "logreg", tune: bool = False):
    # Try new path first, fall back to old
    path = processed_dir() / "winning_args_modeling.csv"
    if not path.exists():
        path = processed_dir() / "winning_args_modeling_with_embeddings.csv"

    df = filter_labeled(load_features(str(path)))
    features = get_feature_cols(df)
    split = split_data(df, features)

    print(
        f"Features: {len(features)}, Train: {len(split.X_train)}, Test: {len(split.X_test)}"
    )

    # Pass y_train for XGBoost class imbalance handling
    pipeline = build_pipeline(features, model_type, y_train=split.y_train)
    name = MODEL_NAMES.get(model_type, model_type)

    if tune:
        name += " (Tuned)"
        model = tune_model(pipeline, split, model_type, cv=5)
    elif model_type == "xgb":
        # Use early stopping to reduce overfitting
        print("\nTraining XGBoost with early stopping...")
        print("  - Early stopping: Stops when validation loss stops improving")
        print("  - Regularization: L1 (reg_alpha=0.1), L2 (reg_lambda=1.0)")
        print("  - Min child weight: 3, Gamma: 0.1")
        name += " (Early Stopping)"
        model, train_loss, val_loss, loss_gap = train_xgb_with_early_stopping(
            pipeline, split, early_stopping_rounds=10, verbose=True
        )
        print("\nEarly Stopping Results:")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val loss:   {val_loss:.4f}")
        print(f"  Loss gap:   {loss_gap:.4f}")
    else:
        model = pipeline

    return evaluate(model, split, name)


if __name__ == "__main__":
    args = sys.argv[1:]

    # Parse arguments
    tune = "--tune" in args
    args = [a for a in args if a != "--tune"]

    model = args[0] if args else "logreg"
    if model not in ("logreg", "rf", "xgb", "ensemble"):
        print("Usage: python run_baseline.py [logreg|rf|xgb|ensemble] [--tune]")
        print("\nOptions:")
        print("  logreg     Logistic Regression (default)")
        print("  rf         Random Forest")
        print("  xgb        XGBoost (gradient boosting)")
        print("  ensemble   Ensemble (LogReg + XGBoost combined)")
        print("  --tune     Run GridSearchCV for hyperparameter tuning")
        sys.exit(1)

    main(model, tune=tune)
