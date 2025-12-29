"""Analyze hyperparameter search results."""

import pandas as pd

# Load results
df = pd.read_csv("data/external/bert_hyperparameter_search_results.csv")

print("=" * 70)
print("HYPERPARAMETER SEARCH ANALYSIS")
print("=" * 70)
print(f"\nTotal configurations tested: {len(df)}")
print(f"Models tested: {df['model'].unique().tolist()}\n")

# Top 5 by AUC
print("\n" + "=" * 70)
print("TOP 5 BY VALIDATION AUC")
print("=" * 70)
top_auc = df.nlargest(5, "val_auc")[
    [
        "model",
        "val_auc",
        "val_loss",
        "loss_gap",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "num_epochs",
    ]
]
print(top_auc.to_string(index=False))

# Top 5 by lowest loss gap
print("\n" + "=" * 70)
print("TOP 5 BY LOWEST LOSS GAP (Least Overfitting)")
print("=" * 70)
top_low_gap = df.nsmallest(5, "loss_gap")[
    [
        "model",
        "val_auc",
        "val_loss",
        "loss_gap",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "num_epochs",
    ]
]
print(top_low_gap.to_string(index=False))

# Model comparison
print("\n" + "=" * 70)
print("MODEL COMPARISON (Average Performance)")
print("=" * 70)
model_stats = (
    df.groupby("model")
    .agg(
        {
            "val_auc": ["mean", "max", "std"],
            "loss_gap": ["mean", "min", "std"],
            "val_loss": ["mean", "min"],
        }
    )
    .round(4)
)
print(model_stats)

# Best overall
print("\n" + "=" * 70)
print("BEST CONFIGURATION (Highest Validation AUC)")
print("=" * 70)
best = df.loc[df["val_auc"].idxmax()]
print(f"Model: {best['model']}")
print(f"Validation AUC: {best['val_auc']:.4f}")
print(f"Validation Loss: {best['val_loss']:.4f}")
print(f"Loss Gap: {best['loss_gap']:.4f}")
print(f"Learning Rate: {best['learning_rate']}")
print(f"Weight Decay: {best['weight_decay']}")
print(f"Batch Size: {best['batch_size']}")
print(f"Epochs: {best['num_epochs']}")
print(f"Warmup Steps: {best['warmup_steps']}")

# Best by loss gap
print("\n" + "=" * 70)
print("BEST BY LOWEST LOSS GAP (Least Overfitting)")
print("=" * 70)
best_gap = df.loc[df["loss_gap"].idxmin()]
print(f"Model: {best_gap['model']}")
print(f"Validation AUC: {best_gap['val_auc']:.4f}")
print(f"Validation Loss: {best_gap['val_loss']:.4f}")
print(f"Loss Gap: {best_gap['loss_gap']:.4f}")
print(f"Learning Rate: {best_gap['learning_rate']}")
print(f"Weight Decay: {best_gap['weight_decay']}")
print(f"Batch Size: {best_gap['batch_size']}")
print(f"Epochs: {best_gap['num_epochs']}")
print(f"Warmup Steps: {best_gap['warmup_steps']}")

# Hyperparameter patterns
print("\n" + "=" * 70)
print("HYPERPARAMETER PATTERNS")
print("=" * 70)
print("\nLearning Rate Analysis:")
lr_stats = df.groupby("learning_rate")["val_auc"].agg(["mean", "max", "count"]).round(4)
print(lr_stats)

print("\nWeight Decay Analysis:")
wd_stats = df.groupby("weight_decay")["val_auc"].agg(["mean", "max", "count"]).round(4)
print(wd_stats)

print("\nBatch Size Analysis:")
bs_stats = df.groupby("batch_size")["val_auc"].agg(["mean", "max", "count"]).round(4)
print(bs_stats)

# Recommendations
print("\n" + "=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)

# Find best balanced (high AUC, low gap)
df["balanced_score"] = df["val_auc"] - (df["loss_gap"] * 0.5)  # Penalize large gaps
best_balanced = df.loc[df["balanced_score"].idxmax()]

print(f"\nBest Overall Model: {best['model']}")
print(
    f"   Config: LR={best['learning_rate']}, WD={best['weight_decay']}, BS={best['batch_size']}"
)
print(f"   AUC: {best['val_auc']:.4f}, Loss Gap: {best['loss_gap']:.4f}")

print(f"\nBest Balanced (High AUC + Low Gap): {best_balanced['model']}")
print(
    f"   Config: LR={best_balanced['learning_rate']}, WD={best_balanced['weight_decay']}, BS={best_balanced['batch_size']}"
)
print(
    f"   AUC: {best_balanced['val_auc']:.4f}, Loss Gap: {best_balanced['loss_gap']:.4f}"
)

print(f"\nBest for Production (Lowest Overfitting): {best_gap['model']}")
print(
    f"   Config: LR={best_gap['learning_rate']}, WD={best_gap['weight_decay']}, BS={best_gap['batch_size']}"
)
print(f"   AUC: {best_gap['val_auc']:.4f}, Loss Gap: {best_gap['loss_gap']:.4f}")
