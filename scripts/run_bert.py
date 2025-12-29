"""Fine-tune RoBERTa for CMV delta prediction (Optimal Balanced Configuration).

Balanced optimal configuration (from hyperparameter search):
- Model: roberta-base
- Learning rate: 1e-5 with cosine decay
- Weight decay: 0.03
- Batch size: 48
- Epochs: 3
- Warmup steps: 500
- Expected: AUC ~0.7459, Loss Gap ~0.0371

Usage:
    python scripts/run_bert.py              # Train with optimal balanced config
    python scripts/run_bert.py --epochs 5   # Custom epochs
    python scripts/run_bert.py --model bert-base-uncased  # Use different model
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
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


def compute_metrics(eval_pred):
    """Compute accuracy and AUC for evaluation."""
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "roc_auc": roc_auc_score(labels, probs),
    }


def main(epochs: int = 3, batch_size: int = 48, model_name: str = "roberta-base"):
    """Train and evaluate RoBERTa with optimal balanced configuration."""

    print("=" * 70)
    print("RoBERTa Training - Balanced Optimal Configuration")
    print("=" * 70)
    print(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
    )
    print(f"Model: {model_name}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    if model_name == "roberta-base" and epochs == 3 and batch_size == 48:
        print("[INFO] Using balanced optimal config from hyperparameter search")
        print("        Expected: AUC ~0.7459, Loss Gap ~0.0371")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    df = load_data()

    # Split data
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["success"]
    )
    train_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=42, stratify=train_df["success"]
    )

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Create datasets
    train_dataset = Dataset.from_pandas(
        train_df[["text", "success"]].rename(columns={"success": "label"})
    )
    val_dataset = Dataset.from_pandas(
        val_df[["text", "success"]].rename(columns={"success": "label"})
    )
    test_dataset = Dataset.from_pandas(
        test_df[["text", "success"]].rename(columns={"success": "label"})
    )

    # Load tokenizer and model
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        problem_type="single_label_classification",
    )

    # Tokenize
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=256,  # Reddit posts can be long
        )

    print("Tokenizing...")
    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize, batched=True, remove_columns=["text"])

    # Training arguments
    output_dir = Path(__file__).parent.parent / "models" / "bert_cmv"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Balanced optimal configuration from hyperparameter search
    learning_rate = 1e-5  # Optimal LR
    weight_decay = (
        0.03 if model_name == "roberta-base" else 0.01
    )  # Stronger reg for RoBERTa
    warmup_steps = 500 if model_name == "roberta-base" and epochs == 3 else 300

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",  # Cosine decay (prevents overfitting)
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),  # Mixed precision for faster training
        dataloader_num_workers=0,  # Windows compatibility
        report_to="none",  # Don't report to wandb etc.
    )

    # Trainer with early stopping
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=1)
        ],  # Aggressive early stopping
    )

    # Train
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50 + "\n")

    trainer.train()

    # Evaluate on test set
    print("\n" + "=" * 50)
    print("Evaluating on test set...")
    print("=" * 50 + "\n")

    test_results = trainer.predict(test_dataset)

    logits = test_results.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = np.argmax(logits, axis=-1)
    labels = test_results.label_ids

    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)

    model_display_name = (
        "RoBERTa"
        if "roberta" in model_name.lower()
        else "BERT" if "bert" in model_name.lower() else model_name
    )
    print(f"=== {model_display_name} Results ===")
    print(f"Accuracy: {acc:.3f}")
    print(f"ROC AUC:  {auc:.3f}\n")
    print(classification_report(labels, preds, digits=3))

    # Save model
    model_path = output_dir / "best_model"
    trainer.save_model(str(model_path))
    tokenizer.save_pretrained(str(model_path))
    print(f"\nModel saved to: {model_path}")

    return {"accuracy": acc, "roc_auc": auc}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train RoBERTa/BERT for CMV prediction"
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Number of training epochs (default: 3)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=48, help="Batch size (default: 48)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="roberta-base",
        choices=["roberta-base", "bert-base-uncased", "distilbert-base-uncased"],
        help="Model to use (default: roberta-base)",
    )

    args = parser.parse_args()

    main(epochs=args.epochs, batch_size=args.batch_size, model_name=args.model)
