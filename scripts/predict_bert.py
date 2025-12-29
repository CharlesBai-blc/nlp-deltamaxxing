"""Test your trained BERT/RoBERTa model with custom arguments.

Usage:
    python scripts/predict_bert.py                    # Interactive mode (uses RoBERTa if available, else BERT)
    python scripts/predict_bert.py "Your argument"   # Single prediction
    python scripts/predict_bert.py --model roberta    # Force RoBERTa
    python scripts/predict_bert.py --model bert       # Force BERT
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from transformers import pipeline


def load_model(model_type: str = "auto"):
    """Load the trained BERT or RoBERTa model.

    Args:
        model_type: "auto" (prefer RoBERTa), "roberta", or "bert"
    """
    base_path = Path(__file__).parent.parent / "models"
    roberta_path = base_path / "roberta_cmv" / "best_model"
    bert_path = base_path / "bert_cmv" / "best_model"

    # Determine which model to load
    if model_type == "roberta" or (model_type == "auto" and roberta_path.exists()):
        model_path = roberta_path
        model_name = "RoBERTa"
    elif model_type == "bert" or bert_path.exists():
        model_path = bert_path
        model_name = "BERT"
    else:
        print("No model found!")
        print(f"   RoBERTa: {roberta_path} (exists: {roberta_path.exists()})")
        print(f"   BERT: {bert_path} (exists: {bert_path.exists()})")
        print("\nTo set up a model:")
        print("1. Train in Colab (see notebooks/train_bert_colab.ipynb)")
        print("2. Unzip the model zip from Colab")
        print(
            "3. Put files in: models/roberta_cmv/best_model/ or models/bert_cmv/best_model/"
        )
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print(f"Loading {model_name} from {model_path}...")
    print(f"Using device: {device_name}")
    return pipeline("text-classification", model=str(model_path), device=device)


def predict(classifier, text: str) -> dict:
    """Predict persuasion probability for text."""
    result = classifier(text, truncation=True, max_length=256)[0]

    # LABEL_1 = success, LABEL_0 = failure
    if result["label"] == "LABEL_1":
        prob = result["score"]
    else:
        prob = 1 - result["score"]

    return {"probability": prob, "raw": result}


def main():
    parser = argparse.ArgumentParser(description="Test BERT/RoBERTa model predictions")
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        choices=["auto", "roberta", "bert"],
        help="Model to use: auto (prefer RoBERTa), roberta, or bert",
    )
    parser.add_argument("text", nargs="*", help="Text to predict (optional)")

    args = parser.parse_args()

    classifier = load_model(args.model)
    print("Model loaded!\n")

    # Single prediction mode
    if args.text:
        text = " ".join(args.text)
        result = predict(classifier, text)
        print(f"Text: {text[:100]}...")
        print(f"Persuasion Score: {result['probability']:.1%}")
        return

    # Interactive mode
    print("=" * 50)
    print("BERT Persuasion Predictor")
    print("=" * 50)
    print("Enter an argument to see how persuasive it is.")
    print("Type 'quit' to exit.\n")

    while True:
        text = input("\nEnter argument: ").strip()

        if text.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not text:
            continue

        result = predict(classifier, text)
        prob = result["probability"]

        print(f"\nPersuasion Score: {prob:.1%}")

        if prob >= 0.75:
            print("Excellent! Very persuasive argument.")
        elif prob >= 0.60:
            print("Good argument, likely to be effective.")
        elif prob >= 0.45:
            print("Average - could go either way.")
        else:
            print("Might want to rephrase this...")


if __name__ == "__main__":
    main()
