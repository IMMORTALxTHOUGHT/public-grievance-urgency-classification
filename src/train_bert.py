#!/usr/bin/env python3
"""
Training pipeline for DistilBERT-based category and urgency classifiers.

Trains both BERT models, evaluates on held-out test set, saves models and
metadata to models/bert/. Generates BERT-specific confusion matrix figures.

Usage:
    python3 src/train_bert.py
"""
import json
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    BERT_MODEL_DIR, FIGURE_DIR, RANDOM_STATE, BERT_EPOCHS, BERT_BATCH_SIZE,
    DATA_PATH, SAMPLE_PATH,
)
from src.preprocessing import load_and_preprocess, clean_text
from src.features import stratified_split
from src.bert_models import (
    DistilBertCategoryClassifier,
    DistilBertUrgencyClassifier,
    get_device,
)
from src.escalation import recommend_escalation, generate_response


def plot_confusion_matrix(cm, class_names, title, filename):
    """Save a confusion matrix figure with BERT prefix."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'{FIGURE_DIR}/{filename}', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {FIGURE_DIR}/{filename}")


def main():
    parser = argparse.ArgumentParser(description="Train DistilBERT classifiers.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows for training.")
    args = parser.parse_args()

    print("=" * 60)
    print("PUBLIC GRIEVANCE URGENCY CLASSIFICATION SYSTEM")
    print("DistilBERT Training Pipeline")
    print("=" * 60)

    os.makedirs(BERT_MODEL_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    device = get_device()
    print(f"\n  Device: {device}")

    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    data_path = DATA_PATH
    if not os.path.exists(DATA_PATH):
        print(f"  {DATA_PATH} not found, falling back to {SAMPLE_PATH}")
        data_path = SAMPLE_PATH
    df = load_and_preprocess(data_path)
    print(f"  Total samples: {len(df)}")

    if args.limit and len(df) > args.limit:
        print(f"  Limiting dataset to {args.limit} rows (stratified)...")
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=args.limit, random_state=RANDOM_STATE)
        try:
            idx, _ = next(sss.split(df, df['category']))
            df = df.iloc[idx].copy().reset_index(drop=True)
        except ValueError:
            print("  Stratified split failed, falling back to random sampling...")
            df = df.sample(n=args.limit, random_state=RANDOM_STATE).copy().reset_index(drop=True)
        print(f"  New total samples: {len(df)}")

    # Step 2: Train/test split
    print("\n[Step 2] Creating train/test splits...")
    train_idx, test_idx = stratified_split(df, 'category')
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    print(f"  Train: {len(train_df)} samples, Test: {len(test_df)} samples")

    # Prepare text lists and labels
    train_texts = train_df['cleaned_text'].tolist()
    test_texts = test_df['cleaned_text'].tolist()
    train_cats = train_df['category'].tolist()
    test_cats = test_df['category'].tolist()
    train_urg = train_df['urgency_label'].tolist()
    test_urg = test_df['urgency_label'].tolist()

    # Step 3: Train DistilBERT category classifier
    print("\n" + "=" * 60)
    print("[Step 3] TRAINING DistilBERT CATEGORY CLASSIFIER")
    print("=" * 60)

    cat_model = DistilBertCategoryClassifier()
    cat_model.fit(
        train_texts, train_cats,
        val_texts=test_texts, val_labels=test_cats,
        epochs=BERT_EPOCHS, batch_size=BERT_BATCH_SIZE,
    )

    print("\n  Evaluating on test set...")
    cat_results = cat_model.evaluate(test_texts, test_cats)

    # Step 4: Train DistilBERT urgency classifier
    print("\n" + "=" * 60)
    print("[Step 4] TRAINING DistilBERT URGENCY CLASSIFIER")
    print("=" * 60)

    urg_model = DistilBertUrgencyClassifier()
    urg_model.fit(
        train_texts, train_urg,
        val_texts=test_texts, val_labels=test_urg,
        epochs=BERT_EPOCHS, batch_size=BERT_BATCH_SIZE,
    )

    print("\n  Evaluating on test set...")
    urg_results = urg_model.evaluate(test_texts, test_urg)

    # Step 5: Save models
    print("\n[Step 5] Saving models...")
    cat_model.save(os.path.join(BERT_MODEL_DIR, "category"))
    urg_model.save(os.path.join(BERT_MODEL_DIR, "urgency"))

    # Save metadata
    metadata = {
        "model_type": "distilbert",
        "categories": sorted(train_df['category'].unique().tolist()),
        "category_accuracy": float(cat_results['accuracy']),
        "category_f1": float(cat_results['f1_weighted']),
        "urgency_accuracy": float(urg_results['accuracy']),
        "urgency_f1": float(urg_results['f1_weighted']),
        "epochs": BERT_EPOCHS,
        "batch_size": BERT_BATCH_SIZE,
        "device": str(device),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        # Store per-class metrics for comparison
        "category_report": cat_results['classification_report'],
        "urgency_report": urg_results['classification_report'],
    }
    metadata_path = os.path.join(BERT_MODEL_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"  Metadata saved to {metadata_path}")

    # Step 6: Plot confusion matrices with BERT prefix
    print("\n[Step 6] Saving confusion matrix plots...")
    cat_names = sorted(train_df['category'].unique())
    urg_names = ['Low', 'Medium', 'High']

    plot_confusion_matrix(
        cat_results['confusion_matrix'], cat_names,
        'DistilBERT — Category Classification Confusion Matrix',
        'bert_category_confusion_matrix.png'
    )
    plot_confusion_matrix(
        urg_results['confusion_matrix'], urg_names,
        'DistilBERT — Urgency Classification Confusion Matrix',
        'bert_urgency_confusion_matrix.png'
    )

    # Step 7: Demo predictions
    print("\n[Step 7] Sample predictions...")
    sample_texts = [
        "There is no water supply in our colony for the past one week. "
        "Residents are suffering from severe shortage. Please arrange water tanker urgently.",
        "The road in front of our house has a large pothole that has been there for months. "
        "It causes accidents regularly.",
        "I would like to inquire about the status of my application for a new electricity connection.",
    ]

    for text in sample_texts:
        cleaned = clean_text(text)
        cat_pred = cat_model.predict([cleaned])[0]
        urg_pred = urg_model.predict([cleaned])[0]

        escalation = recommend_escalation(cat_pred, urg_pred)
        response = generate_response(text, cat_pred, urg_pred, escalation)
        print(response)
        print()

    # Summary
    print("\n" + "=" * 60)
    print("✓ DistilBERT training pipeline complete!")
    print("=" * 60)
    print(f"  Category model:  {BERT_MODEL_DIR}category/")
    print(f"  Urgency model:   {BERT_MODEL_DIR}urgency/")
    print(f"  Metadata:        {metadata_path}")
    print(f"  Figures:         {FIGURE_DIR}bert_*.png")
    print(f"\n  Category Accuracy: {cat_results['accuracy']:.4f}  "
          f"F1: {cat_results['f1_weighted']:.4f}")
    print(f"  Urgency Accuracy:  {urg_results['accuracy']:.4f}  "
          f"F1: {urg_results['f1_weighted']:.4f}")


if __name__ == '__main__':
    main()
