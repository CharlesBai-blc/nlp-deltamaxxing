# CMV Delta: What Speech Patterns Win Deltas on /r/ChangeMyView?

This project uses the [ConvoKit](https://convokit.cornell.edu/) CMV corpus to analyze which linguistic and conversational features are associated with receiving a delta badge on the /r/ChangeMyView subreddit. The project implements a comprehensive feature extraction pipeline and multiple machine learning models to predict persuasion success.

## Features

### Feature Extraction
- **Text Features**: Token counts, sentence structure, argument markers, URL presence
- **Readability Features**: Flesch-Kincaid grade level and reading ease scores
- **Politeness Features**: 20+ politeness markers from ConvoKit's politeness strategies
- **Conversation Structure**: Thread depth, position in conversation, parent-child relationships
- **Embeddings**: Sentence transformer embeddings (all-mpnet-base-v2) for semantic representation

### Models
- **Baseline Models**: Logistic Regression, Random Forest, XGBoost
- **Ensemble Models**: Voting classifier combining Logistic Regression and XGBoost
- **Transformer Models**: Fine-tuned BERT and RoBERTa for sequence classification
- **Hybrid Ensemble**: Combines transformer predictions with traditional ML features

## Installation

### Prerequisites
- Python >= 3.9
- pip or conda

### Setup

1. Clone the repository:
```bash
git clone https://github.com/CharlesBai-blc/nlp-delta
cd nlp-delta
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install -e .
```

### Additional Setup

The project uses spaCy for some text processing. You may need to download a language model:
```bash
python -m spacy download en_core_web_sm
```

## Usage

### 1. Build Feature Pipeline

Extract all features from the ConvoKit corpus:

```bash
python scripts/build_pipeline.py
```

This will:
- Download the ConvoKit CMV corpus (if not already present)
- Extract utterances and metadata
- Compute text, readability, politeness, conversation, and embedding features
- Save the final dataset to `data/processed/winning_args_modeling.csv`

You can also run specific steps:
```bash
python scripts/build_pipeline.py --from embeddings  # Run from embeddings step onwards
```

### 2. Train Baseline Models

Train traditional machine learning models:

```bash
# Logistic Regression (default)
python scripts/run_baseline.py logreg

# Random Forest
python scripts/run_baseline.py rf

# XGBoost with early stopping
python scripts/run_baseline.py xgb

# Ensemble (Logistic Regression + XGBoost)
python scripts/run_baseline.py ensemble

# With hyperparameter tuning
python scripts/run_baseline.py logreg --tune
python scripts/run_baseline.py xgb --tune
```

### 3. Train Transformer Models

Fine-tune BERT or RoBERTa:

```bash
# Train RoBERTa with optimal configuration (default)
python scripts/run_bert.py

# Custom configuration
python scripts/run_bert.py --epochs 5 --batch-size 32 --model roberta-base
```

The trained model will be saved to `models/roberta_cmv/best_model/` or `models/bert_cmv/best_model/`.

### 4. Run Hybrid Ensemble

Combine transformer and traditional ML models:

```bash
# Standard ensemble
python scripts/run_bert_xgb_ensemble.py

# With early stopping for XGBoost
python scripts/run_bert_xgb_ensemble.py --early-stop
```

### 5. Make Predictions

Test a trained model on custom text:

```bash
# Interactive mode
python scripts/predict_bert.py

# Single prediction
python scripts/predict_bert.py "Your argument text here"

# Specify model
python scripts/predict_bert.py --model roberta "Your argument text here"
```

## Project Structure

```
cmv-nlp/
├── src/cmv_delta/          # Main package
│   ├── features/            # Feature extraction modules
│   │   ├── text_features.py
│   │   ├── readability_features.py
│   │   ├── politeness_features.py
│   │   ├── conversation_structure.py
│   │   └── embedding_features.py
│   ├── models/              # Model training and evaluation
│   │   └── baseline.py
│   ├── data.py              # Data loading utilities
│   └── utils/               # Path utilities
│       └── paths.py
├── scripts/                 # Executable scripts
│   ├── build_pipeline.py    # Feature extraction pipeline
│   ├── run_baseline.py      # Baseline model training
│   ├── run_bert.py          # Transformer model training
│   ├── run_bert_xgb_ensemble.py  # Hybrid ensemble
│   ├── predict_bert.py      # Prediction interface
│   └── ...                  # Additional utility scripts
├── data/                    # Data directory
│   ├── raw/                 # Raw data (empty, corpus downloaded automatically)
│   ├── processed/           # Generated locally (not tracked)
│   └── external/            # Generated/downloaded locally (not tracked)
├── models/                  # Trained models (not tracked)
│   ├── bert_cmv/
│   └── roberta_cmv/
├── reports/                 # Generated reports and figures
│   ├── figures/
│   └── tables/
├── notebooks/               # Jupyter notebooks (tracked)
├── pyproject.toml          # Package configuration
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Dependencies

Core dependencies are specified in `pyproject.toml`:
- pandas, numpy
- scikit-learn
- convokit (for corpus access)
- textstat (for readability metrics)
- sentence-transformers (for embeddings)
- transformers, torch (for BERT/RoBERTa models)
- xgboost

Development dependencies (in `requirements.txt`):
- jupyterlab, ipykernel
- black, ruff, isort (code formatting)
- pytest (testing)

## Data

The project uses the ConvoKit "winning-args-corpus" which is automatically downloaded on first use. The corpus contains Reddit posts from /r/ChangeMyView with labels indicating whether each argument received a delta (successful persuasion).

Processed datasets are saved to `data/processed/` and are not tracked in git due to size.

## Model Performance

The project implements multiple approaches to predict persuasion success:

- **Baseline Models**: Logistic Regression, Random Forest, and XGBoost with handcrafted features
- **Transformer Models**: Fine-tuned BERT and RoBERTa for sequence classification
- **Ensemble Methods**: Combining multiple models for improved performance

Models are evaluated using accuracy, ROC AUC, and classification reports. Loss gap analysis is performed to assess overfitting.

## Development

### Code Style
The project uses:
- `black` for code formatting
- `ruff` for linting
- `isort` for import sorting

### Running Tests
```bash
pytest tests/
```

