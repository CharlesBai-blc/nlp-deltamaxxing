"""Optimize Line 28 configuration with local hyperparameter search.

Line 28 current config:
- roberta-base, lr=1e-5, wd=0.03, bs=48, epochs=3, warmup=500
- Val AUC: 0.7459, Val Loss: 0.5505, Loss Gap: 0.0371 (best generalization!)

This script tests variations around line 28 to find improvements.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from cmv_delta.utils import processed_dir


def load_data():
    """Load CMV data for BERT training."""
    path = processed_dir() / "winning_args_modeling.csv"
    if not path.exists():
        path = processed_dir() / "winning_args_modeling_with_embeddings.csv"

    df = pd.read_csv(path)
    df = df[df["success"].isin([0, 1])].dropna(subset=["success", "text"])
    df["success"] = df["success"].astype(int)
    df["text"] = df["text"].fillna("").astype(str)

    return df


def train_and_evaluate(
    model_name,
    lr,
    weight_decay,
    batch_size,
    num_epochs,
    warmup_steps,
    max_length,
    train_df,
    val_df,
    seed=42,
):
    """Train a model with given hyperparameters and return metrics."""

    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create datasets
    train_dataset = Dataset.from_pandas(
        train_df[["text", "success"]].rename(columns={"success": "label"})
    )
    val_dataset = Dataset.from_pandas(
        val_df[["text", "success"]].rename(columns={"success": "label"})
    )

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # Tokenize
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])

    # Training args
    training_args = TrainingArguments(
        output_dir=f"./bert_optimize_line28_{seed}",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=num_epochs,
        weight_decay=weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        warmup_steps=warmup_steps,
        report_to="none",
        dataloader_num_workers=0,  # Windows compatibility
        seed=seed,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "roc_auc": roc_auc_score(labels, probs),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )

    # Train
    trainer.train()

    # Get metrics
    best_auc = trainer.state.best_metric

    # Get loss information
    train_losses = [
        log["loss"]
        for log in trainer.state.log_history
        if "loss" in log and "eval_loss" not in log
    ]
    eval_losses = [
        log["eval_loss"] for log in trainer.state.log_history if "eval_loss" in log
    ]

    # Calculate loss gap
    if len(eval_losses) > 0 and len(train_losses) > 0:
        best_epoch_idx = (
            trainer.state.best_metric_index
            if hasattr(trainer.state, "best_metric_index")
            else -1
        )
        if best_epoch_idx >= 0 and best_epoch_idx < len(eval_losses):
            best_train_loss = (
                train_losses[min(best_epoch_idx, len(train_losses) - 1)]
                if train_losses
                else None
            )
            best_eval_loss = eval_losses[best_epoch_idx]
            loss_gap = best_eval_loss - best_train_loss if best_train_loss else None
        else:
            loss_gap = eval_losses[-1] - train_losses[-1] if train_losses else None
    else:
        loss_gap = None

    final_eval_loss = eval_losses[-1] if eval_losses else None

    return best_auc, final_eval_loss, loss_gap


def main():
    """Run optimization around line 28 configuration."""

    print("=" * 70)
    print("OPTIMIZING LINE 28 CONFIGURATION")
    print("=" * 70)
    print("\nLine 28 baseline:")
    print("  roberta-base, lr=1e-5, wd=0.03, bs=48, epochs=3, warmup=500")
    print("  Val AUC: 0.7459, Val Loss: 0.5505, Loss Gap: 0.0371")
    print("\n" + "=" * 70 + "\n")

    # Load data
    print("Loading data...")
    df = load_data()

    # Split data
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["success"]
    )
    train_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=42, stratify=train_df["success"]
    )

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}\n")

    # Line 28 baseline config
    BASE_CONFIG = {
        "model_name": "roberta-base",
        "lr": 1e-5,
        "weight_decay": 0.03,
        "batch_size": 48,
        "num_epochs": 3,
        "warmup_steps": 500,
        "max_length": 256,
    }

    # Optimization variations to test
    # Priority 1: Quick wins (combine line 28 + line 31 strengths)
    configs_to_test = [
        # Test 1: 4 epochs (line 31 uses 4, might improve AUC)
        {**BASE_CONFIG, "num_epochs": 4, "name": "4_epochs"},
        # Test 2: Weight decay middle ground (between line 28's 0.03 and line 31's 0.01)
        {**BASE_CONFIG, "weight_decay": 0.02, "name": "wd_0.02"},
        # Test 3: Batch size middle ground (between line 28's 48 and line 31's 32)
        {**BASE_CONFIG, "batch_size": 40, "name": "bs_40"},
        # Test 4: Warmup middle ground (between line 28's 500 and line 31's 300)
        {**BASE_CONFIG, "warmup_steps": 400, "name": "warmup_400"},
        # Test 5: Combine best ideas (4 epochs + middle ground hyperparams)
        {
            **BASE_CONFIG,
            "num_epochs": 4,
            "weight_decay": 0.02,
            "batch_size": 40,
            "warmup_steps": 400,
            "name": "hybrid_best",
        },
        # Test 6: Fine-tune learning rate (slightly higher)
        {**BASE_CONFIG, "lr": 1.1e-5, "name": "lr_1.1e-5"},
        # Test 7: Fine-tune learning rate (slightly lower)
        {**BASE_CONFIG, "lr": 9e-6, "name": "lr_9e-6"},
        # Test 8: Longer sequences (might capture more context)
        {**BASE_CONFIG, "max_length": 320, "name": "maxlen_320"},
    ]

    results = []

    print(f"Testing {len(configs_to_test)} configurations...\n")

    for i, config in enumerate(configs_to_test, 1):
        name = config.pop("name")
        print(f"[{i}/{len(configs_to_test)}] Testing: {name}")
        print(
            f"  Config: lr={config['lr']}, wd={config['weight_decay']}, "
            f"bs={config['batch_size']}, epochs={config['num_epochs']}, "
            f"warmup={config['warmup_steps']}, maxlen={config['max_length']}"
        )

        try:
            val_auc, val_loss, loss_gap = train_and_evaluate(
                config["model_name"],
                config["lr"],
                config["weight_decay"],
                config["batch_size"],
                config["num_epochs"],
                config["warmup_steps"],
                config["max_length"],
                train_df,
                val_df,
            )

            results.append(
                {
                    "name": name,
                    "model": config["model_name"],
                    "learning_rate": config["lr"],
                    "weight_decay": config["weight_decay"],
                    "batch_size": config["batch_size"],
                    "num_epochs": config["num_epochs"],
                    "warmup_steps": config["warmup_steps"],
                    "max_length": config["max_length"],
                    "val_auc": val_auc,
                    "val_loss": val_loss,
                    "loss_gap": loss_gap,
                }
            )

            print(f"  AUC: {val_auc:.4f}, Loss: {val_loss:.4f}, Gap: {loss_gap:.4f}\n")

        except Exception as e:
            print(f"  Error: {e}\n")
            continue

    # Analyze results
    if results:
        results_df = pd.DataFrame(results)

        print("\n" + "=" * 70)
        print("OPTIMIZATION RESULTS")
        print("=" * 70)

        # Best by AUC
        best_auc = results_df.loc[results_df["val_auc"].idxmax()]
        print("\nBEST BY AUC:")
        print(f"  Name: {best_auc['name']}")
        print(f"  Val AUC: {best_auc['val_auc']:.4f}")
        print(f"  Val Loss: {best_auc['val_loss']:.4f}")
        print(f"  Loss Gap: {best_auc['loss_gap']:.4f}")
        print(
            f"  Config: lr={best_auc['learning_rate']}, wd={best_auc['weight_decay']}, "
            f"bs={best_auc['batch_size']}, epochs={best_auc['num_epochs']}"
        )

        # Best by loss gap (generalization)
        if results_df["loss_gap"].notna().any():
            best_gap = results_df.loc[results_df["loss_gap"].idxmin()]
            print("\nBEST BY GENERALIZATION (lowest loss gap):")
            print(f"  Name: {best_gap['name']}")
            print(f"  Val AUC: {best_gap['val_auc']:.4f}")
            print(f"  Val Loss: {best_gap['val_loss']:.4f}")
            print(f"  Loss Gap: {best_gap['loss_gap']:.4f}")

        # Best by val loss
        best_loss = results_df.loc[results_df["val_loss"].idxmin()]
        print("\nBEST BY VALIDATION LOSS:")
        print(f"  Name: {best_loss['name']}")
        print(f"  Val AUC: {best_loss['val_auc']:.4f}")
        print(f"  Val Loss: {best_loss['val_loss']:.4f}")
        print(f"  Loss Gap: {best_loss['loss_gap']:.4f}")

        # Compare to baseline
        print("\nCOMPARISON TO LINE 28 BASELINE:")
        print("  Baseline AUC: 0.7459")
        print("  Baseline Loss: 0.5505")
        print("  Baseline Gap: 0.0371")
        print("\n  Best improvement:")
        auc_improvement = best_auc["val_auc"] - 0.7459
        loss_improvement = 0.5505 - best_loss["val_loss"]
        print(f"    AUC: +{auc_improvement:.4f} ({auc_improvement*100:.2f}%)")
        print(f"    Loss: -{loss_improvement:.4f}")

        # Save results
        output_path = (
            Path(__file__).parent.parent
            / "data"
            / "external"
            / "line28_optimization_results.csv"
        )
        results_df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")

        # Show full results table
        print("\nALL RESULTS:")
        print(
            results_df[["name", "val_auc", "val_loss", "loss_gap"]].to_string(
                index=False
            )
        )
    else:
        print("\nNo successful runs. Check errors above.")


if __name__ == "__main__":
    main()
