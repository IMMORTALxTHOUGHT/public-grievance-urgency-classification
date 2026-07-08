#!/usr/bin/env python3
"""
Generate side-by-side comparison figures for TF-IDF vs DistilBERT models.

Reads metadata from both model directories and produces:
    - model_comparison_metrics.png: Bar chart of Accuracy & F1 for both tasks
    - model_comparison_category_cm.png: Side-by-side category confusion matrices
    - model_comparison_urgency_cm.png: Side-by-side urgency confusion matrices

Usage:
    python3 src/compare_models.py
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import MODEL_DIR, BERT_MODEL_DIR, FIGURE_DIR


def load_tfidf_metadata():
    """Load TF-IDF model metadata from pickle."""
    import joblib
    path = os.path.join(MODEL_DIR, 'metadata.pkl')
    if not os.path.exists(path):
        print(f"  WARNING: TF-IDF metadata not found at {path}")
        return None
    return joblib.load(path)


def load_bert_metadata():
    """Load BERT model metadata from JSON."""
    path = os.path.join(BERT_MODEL_DIR, 'metadata.json')
    if not os.path.exists(path):
        print(f"  WARNING: BERT metadata not found at {path}")
        return None
    with open(path, 'r') as f:
        return json.load(f)


def plot_metrics_comparison(tfidf_meta, bert_meta):
    """Bar chart comparing Accuracy and F1 for both models across both tasks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Colors
    tfidf_color = '#4285F4'  # Google Blue
    bert_color = '#EA4335'   # Google Red

    for ax, task in zip(axes, ['Category', 'Urgency']):
        task_key = task.lower()
        metrics = ['Accuracy', 'F1 (Weighted)']

        tfidf_vals = [
            tfidf_meta.get(f'{task_key}_accuracy', 0),
            tfidf_meta.get(f'{task_key}_f1', 0),
        ]
        bert_vals = [
            bert_meta.get(f'{task_key}_accuracy', 0),
            bert_meta.get(f'{task_key}_f1', 0),
        ]

        x = np.arange(len(metrics))
        width = 0.3

        bars1 = ax.bar(x - width/2, tfidf_vals, width, label='TF-IDF',
                       color=tfidf_color, edgecolor='white', linewidth=1.5)
        bars2 = ax.bar(x + width/2, bert_vals, width, label='DistilBERT',
                       color=bert_color, edgecolor='white', linewidth=1.5)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom',
                        fontweight='bold', fontsize=11)

        ax.set_xlabel('')
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'{task} Classification', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=11, loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Model Comparison: TF-IDF vs DistilBERT',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = f'{FIGURE_DIR}/model_comparison_metrics.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {path}")


def plot_side_by_side_cm(task_name, class_names):
    """Plot side-by-side confusion matrices for TF-IDF and BERT."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    task_key = task_name.lower()

    tfidf_path = f'{FIGURE_DIR}/{task_key}_confusion_matrix.png'
    bert_path = f'{FIGURE_DIR}/bert_{task_key}_confusion_matrix.png'

    if not os.path.exists(tfidf_path):
        print(f"  WARNING: TF-IDF CM not found: {tfidf_path}")
        return
    if not os.path.exists(bert_path):
        print(f"  WARNING: BERT CM not found: {bert_path}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    img1 = mpimg.imread(tfidf_path)
    ax1.imshow(img1)
    ax1.set_title('TF-IDF + Logistic Regression', fontsize=14, fontweight='bold',
                  color='#4285F4')
    ax1.axis('off')

    img2 = mpimg.imread(bert_path)
    ax2.imshow(img2)
    ax2.set_title('DistilBERT (Fine-tuned)', fontsize=14, fontweight='bold',
                  color='#EA4335')
    ax2.axis('off')

    fig.suptitle(f'{task_name} Classification — Confusion Matrix Comparison',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = f'{FIGURE_DIR}/model_comparison_{task_key}_cm.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {path}")


def main():
    print("=" * 60)
    print("MODEL COMPARISON: TF-IDF vs DistilBERT")
    print("=" * 60)

    os.makedirs(FIGURE_DIR, exist_ok=True)

    tfidf_meta = load_tfidf_metadata()
    bert_meta = load_bert_metadata()

    if tfidf_meta is None or bert_meta is None:
        print("\n  Cannot generate comparison — need both models trained.")
        print("  Run `python3 src/train.py` and `python3 src/train_bert.py` first.")
        return

    # Print summary table
    print("\n  ┌─────────────────┬────────────────┬────────────────┐")
    print("  │ Metric          │ TF-IDF         │ DistilBERT     │")
    print("  ├─────────────────┼────────────────┼────────────────┤")
    for task in ['category', 'urgency']:
        for metric in ['accuracy', 'f1']:
            tfidf_val = tfidf_meta.get(f'{task}_{metric}', 0)
            bert_val = bert_meta.get(f'{task}_{metric}', 0)
            label = f"{task.title()} {metric.upper()}"
            winner = "◀" if tfidf_val > bert_val else "▶" if bert_val > tfidf_val else "="
            print(f"  │ {label:<15} │ {tfidf_val:>10.4f}  {winner if tfidf_val > bert_val else ' '} │"
                  f" {bert_val:>10.4f}  {winner if bert_val > tfidf_val else ' '} │")
    print("  └─────────────────┴────────────────┴────────────────┘")

    # Generate comparison figures
    print("\n  Generating comparison figures...")
    plot_metrics_comparison(tfidf_meta, bert_meta)
    plot_side_by_side_cm('Category', None)
    plot_side_by_side_cm('Urgency', None)

    print("\n✓ Comparison figures generated!")


if __name__ == '__main__':
    main()
