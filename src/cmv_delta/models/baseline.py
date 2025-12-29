"""Baseline classification models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TARGET = "success"

# Hyperparameter grids for tuning
# Note: sklearn 1.8+ uses l1_ratio instead of penalty (0=L2, 1=L1, between=elastic net)
PARAM_GRIDS = {
    "logreg": {
        "clf__C": [0.01, 0.1, 1, 10],
        "clf__l1_ratio": [0, 0.5, 1],  # 0=L2, 1=L1, 0.5=elastic net
        "clf__solver": ["saga"],
        "clf__class_weight": [None, "balanced"],
    },
    "rf": {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [10, 20, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "xgb": {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [4, 6, 8],
        "clf__learning_rate": [0.05, 0.1],
        "clf__subsample": [0.7, 0.8, 0.9],
        "clf__colsample_bytree": [0.7, 0.8, 0.9],
        "clf__reg_alpha": [0.0, 0.1, 0.5],  # L1 regularization
        "clf__reg_lambda": [0.5, 1.0, 2.0],  # L2 regularization
        "clf__min_child_weight": [1, 3, 5],  # Minimum samples per leaf
        "clf__gamma": [0.0, 0.1, 0.2],  # Minimum loss reduction
    },
}


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    features: list


def load_features(
    path: str = "data/processed/winning_args_full_features.csv",
) -> pd.DataFrame:
    return pd.read_csv(path)


def filter_labeled(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with success=0 or success=1."""
    df = df[df[TARGET].isin([0, 1])].dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    """Select feature columns for modeling."""
    base = [
        "n_tokens",
        "n_sentences",
        "n_questions",
        "n_links",
        "uppercase_ratio",
        "digit_ratio",
        "argument_marker_density",
        "fk_grade",
        "fk_ease",
        "conv_depth",
        "position_in_conversation",
        "is_root",
        "is_reply_to_root",
        "delta_tokens_child_minus_parent",
        "delta_chars_child_minus_parent",
    ]
    # Include ALL politeness features dynamically (was only 6, now ~20+)
    politeness = [c for c in df.columns if c.startswith("feature_")]

    cols = [c for c in base if c in df.columns]
    cols += sorted(politeness)
    cols += sorted(c for c in df.columns if c.startswith("emb_"))

    if not cols:
        raise ValueError("No feature columns found")
    return cols


def split_data(
    df: pd.DataFrame, features: list, test_size: float = 0.2, seed: int = 42
) -> Split:
    """Create stratified train/test split."""
    X, y = df[features], df[TARGET].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return Split(X_train, X_test, y_train, y_test, features)


def build_pipeline(
    features: list, model_type: str = "logreg", y_train: np.ndarray = None
) -> Pipeline:
    """Build sklearn pipeline for given model type."""
    if model_type == "logreg":
        preprocessor = ColumnTransformer([("scale", StandardScaler(), features)])
        # Tuned parameters (from GridSearchCV): C=0.1, l1_ratio=1 (L1/Lasso)
        clf = LogisticRegression(
            max_iter=1000, solver="saga", penalty="elasticnet", l1_ratio=1, C=0.1
        )
    elif model_type == "rf":
        preprocessor = ColumnTransformer([("pass", "passthrough", features)])
        clf = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
    elif model_type == "xgb":
        preprocessor = ColumnTransformer([("pass", "passthrough", features)])
        # Calculate scale_pos_weight for class imbalance (ratio of negative to positive)
        scale_pos_weight = 1.0
        if y_train is not None:
            neg_count = (y_train == 0).sum()
            pos_count = (y_train == 1).sum()
            if pos_count > 0:
                scale_pos_weight = neg_count / pos_count
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,  # L1 regularization (NEW - prevents overfitting)
            reg_lambda=1.0,  # L2 regularization (NEW - prevents overfitting)
            min_child_weight=3,  # Minimum samples per leaf (NEW - prevents overfitting)
            gamma=0.1,  # Minimum loss reduction for split (NEW - prevents overfitting)
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="auc",
        )
    elif model_type == "ensemble":
        # Ensemble: Combine LogReg + XGBoost with soft voting (average probabilities)
        preprocessor = ColumnTransformer([("scale", StandardScaler(), features)])

        # Calculate scale_pos_weight for XGBoost
        scale_pos_weight = 1.0
        if y_train is not None:
            neg_count = (y_train == 0).sum()
            pos_count = (y_train == 1).sum()
            if pos_count > 0:
                scale_pos_weight = neg_count / pos_count

        clf = VotingClassifier(
            estimators=[
                (
                    "logreg",
                    LogisticRegression(
                        max_iter=1000,
                        solver="saga",
                        penalty="elasticnet",
                        l1_ratio=0.5,
                        C=0.1,
                    ),
                ),
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.1,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        random_state=42,
                        n_jobs=-1,
                        eval_metric="auc",
                    ),
                ),
            ],
            voting="soft",  # Use predicted probabilities (better than hard voting)
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def tune_model(
    pipeline: Pipeline,
    split: Split,
    model_type: str,
    cv: int = 5,
    n_jobs: int = 2,
    use_random_search: bool = True,
    n_iter: int = 100,
) -> GridSearchCV:
    """Run grid search or random search with cross-validation to find best hyperparameters.

    Args:
        pipeline: The sklearn Pipeline to tune
        split: Train/test split data
        model_type: Model type key for PARAM_GRIDS
        cv: Number of cross-validation folds
        n_jobs: Number of parallel jobs (default 2 to avoid Windows resource issues)
        use_random_search: If True, use RandomizedSearchCV; if False, use GridSearchCV
        n_iter: Number of iterations for random search (default 100)
    """
    param_grid = PARAM_GRIDS.get(model_type, {})

    if not param_grid:
        print(f"No param grid for {model_type}, using defaults")
        pipeline.fit(split.X_train, split.y_train)
        return pipeline

    n_combinations = 1
    for values in param_grid.values():
        n_combinations *= len(values)

    if use_random_search:
        print(f"Running RandomizedSearchCV with {cv}-fold CV...")
        print(
            f"Testing {n_iter} random combinations from {n_combinations} total ({n_iter * cv} total fits)"
        )
        print(f"Parameter grid: {param_grid}")
        # Actual timing: ~40 seconds per iteration (5 CV folds)
        estimated_minutes = (n_iter * 40) // 60
        estimated_hours = estimated_minutes // 60
        if estimated_hours > 0:
            print(
                f"\n⏳ Estimated time: ~{estimated_hours} hour(s) {estimated_minutes % 60} minutes ({n_iter} iterations × ~40s each)"
            )
        else:
            print(
                f"\n⏳ Estimated time: ~{estimated_minutes} minutes ({n_iter} iterations × ~40s each)"
            )
        print("   Progress will be shown below (each line = 1 CV fold):\n")

        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="roc_auc",
            n_jobs=n_jobs,
            verbose=2,  # Higher verbosity to show progress
            return_train_score=True,
            random_state=42,
        )
    else:
        print(f"Running GridSearchCV with {cv}-fold CV...")
        print(
            f"Testing {n_combinations} parameter combinations ({n_combinations * cv} total fits)"
        )
        print(f"Parameter grid: {param_grid}")

        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=n_jobs,
            verbose=2,  # Higher verbosity to show progress
            return_train_score=True,
        )

    search.fit(split.X_train, split.y_train)

    print(f"\nBest CV AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    return search


def train_xgb_with_early_stopping(
    pipeline: Pipeline,
    split: Split,
    early_stopping_rounds: int = 10,
    verbose: bool = True,
) -> tuple:
    """Train XGBoost with early stopping and loss tracking.

    Args:
        pipeline: XGBoost pipeline
        split: Train/test split data
        early_stopping_rounds: Number of rounds without improvement before stopping
        verbose: Whether to print progress

    Returns:
        tuple: (fitted_pipeline, train_loss, val_loss, loss_gap)
    """
    from sklearn.model_selection import train_test_split

    # Create validation set from training data (20% of train)
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        split.X_train,
        split.y_train,
        test_size=0.2,
        random_state=42,
        stratify=split.y_train,
    )

    # Get the preprocessor and XGBoost classifier from pipeline
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]

    # Fit preprocessor and transform data
    X_train_processed = preprocessor.fit_transform(X_train_split)
    X_val_processed = preprocessor.transform(X_val_split)

    # Manual early stopping: train with incremental n_estimators and track validation loss
    max_rounds = clf.get_params().get("n_estimators", 300)
    best_val_loss = float("inf")
    best_iteration = 0
    no_improve_count = 0

    if verbose:
        print(
            f"  Training with early stopping (max {max_rounds} rounds, patience {early_stopping_rounds})..."
        )

    # Try different numbers of trees and find the best
    for n_trees in range(10, max_rounds + 1, 10):  # Check every 10 trees for speed
        # Create a temporary classifier with n_trees
        clf_temp = clf.__class__(
            **{k: v for k, v in clf.get_params().items() if k != "n_estimators"}
        )
        clf_temp.set_params(n_estimators=n_trees)

        # Train
        clf_temp.fit(X_train_processed, y_train_split)

        # Evaluate on validation set
        val_probs = clf_temp.predict_proba(X_val_processed)[:, 1]
        current_val_loss = log_loss(y_val_split, val_probs)

        # Check for improvement
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_iteration = n_trees
            no_improve_count = 0
        else:
            no_improve_count += 1

        # Early stopping check
        if (
            no_improve_count * 10 >= early_stopping_rounds
        ):  # Multiply by 10 since we check every 10
            if verbose:
                print(
                    f"  Early stopping at {n_trees} trees (no improvement for {no_improve_count * 10} rounds)"
                )
            break

    # Train the original classifier with optimal n_estimators
    clf.set_params(n_estimators=best_iteration)
    clf.fit(X_train_processed, y_train_split)

    # Calculate losses
    train_probs = clf.predict_proba(X_train_processed)[:, 1]
    val_probs = clf.predict_proba(X_val_processed)[:, 1]

    train_loss = log_loss(y_train_split, train_probs)
    val_loss = log_loss(y_val_split, val_probs)
    loss_gap = val_loss - train_loss

    if verbose:
        print("\nXGBoost Training Results:")
        print(f"  Best iteration: {best_iteration} (out of {max_rounds} max)")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val loss: {val_loss:.4f}")
        print(f"  Loss gap: {loss_gap:.4f}")

    # Refit preprocessor and classifier on full training data
    X_train_full_processed = preprocessor.fit_transform(split.X_train)
    clf.fit(X_train_full_processed, split.y_train)

    return pipeline, train_loss, val_loss, loss_gap


def evaluate(model, split: Split, name: str = "Model") -> dict:
    """Fit and evaluate model, return metrics dict.

    Args:
        model: Pipeline or GridSearchCV/RandomizedSearchCV (if already fitted from tuning)
        split: Train/test split data
        name: Display name for the model
    """
    # Check if model is already fitted (e.g., from GridSearchCV or RandomizedSearchCV)
    is_search_cv = isinstance(model, (GridSearchCV, RandomizedSearchCV))

    if not is_search_cv:
        model.fit(split.X_train, split.y_train)

    # For search CV, use best_estimator_ for predictions
    estimator = model.best_estimator_ if is_search_cv else model

    y_pred = estimator.predict(split.X_test)
    y_proba = estimator.predict_proba(split.X_test)[:, 1]

    acc = accuracy_score(split.y_test, y_pred)
    auc = roc_auc_score(split.y_test, y_proba)
    report = classification_report(split.y_test, y_pred, digits=3)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}")
    print(f"ROC AUC:  {auc:.3f}\n")
    print(report)

    # Calculate losses for loss gap analysis
    y_proba_train = estimator.predict_proba(split.X_train)[:, 1]
    train_loss = log_loss(split.y_train, y_proba_train)
    test_loss = log_loss(split.y_test, y_proba)
    loss_gap = test_loss - train_loss

    result = {
        "accuracy": acc,
        "roc_auc": auc,
        "report": report,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "loss_gap": loss_gap,
    }

    # Add search CV results if applicable
    if is_search_cv:
        result["best_params"] = model.best_params_
        result["cv_score"] = model.best_score_

    # Print loss gap
    print("\nLoss Analysis:")
    print(f"  Train loss: {train_loss:.4f}")
    print(f"  Test loss:  {test_loss:.4f}")
    print(f"  Loss gap:   {loss_gap:.4f}")
    if loss_gap < 0.05:
        print("  ✅ Excellent! Very low overfitting (loss gap < 0.05)")
    elif loss_gap < 0.10:
        print("  ✅ Good! Low overfitting (loss gap < 0.10)")
    else:
        print("  ⚠️  Moderate overfitting (loss gap ≥ 0.10)")

    # Feature importances for tree models
    clf = estimator.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = sorted(
            zip(split.features, clf.feature_importances_), key=lambda x: -x[1]
        )
        print("=== Top 15 Features ===")
        for feat_name, imp in importances[:15]:
            print(f"{feat_name:30s} {imp:.4f}")
        result["importances"] = importances

    # Coefficients for logistic regression
    if hasattr(clf, "coef_"):
        coefs = sorted(zip(split.features, clf.coef_[0]), key=lambda x: -abs(x[1]))
        print("=== Top 15 Features (by |coefficient|) ===")
        for feat_name, coef in coefs[:15]:
            print(f"{feat_name:30s} {coef:+.4f}")
        result["coefficients"] = coefs

    return result
