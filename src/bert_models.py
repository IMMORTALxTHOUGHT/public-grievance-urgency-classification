"""
DistilBERT-based classifiers for category and urgency prediction.

Uses HuggingFace transformers to fine-tune distilbert-base-uncased for:
    - Multi-class category classification (8 categories)
    - Urgency level classification (Low/Medium/High)

Both classifiers share the same architecture pattern:
    DistilBERT encoder → dropout → linear head
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score,
)

from src.config import (
    BERT_MODEL_NAME, BERT_MAX_LENGTH, BERT_BATCH_SIZE,
    BERT_EPOCHS, BERT_LEARNING_RATE, BERT_WARMUP_RATIO,
)


def get_device():
    """Select best available device: MPS (Apple Silicon) > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class GrievanceDataset(Dataset):
    """PyTorch Dataset for tokenized grievance texts."""

    def __init__(self, texts, labels, tokenizer, max_length=BERT_MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class DistilBertClassifier:
    """Base DistilBERT fine-tuning classifier.

    Subclassed by DistilBertCategoryClassifier and DistilBertUrgencyClassifier.
    """

    def __init__(self, num_labels, label_names=None,
                 model_name=BERT_MODEL_NAME, max_length=BERT_MAX_LENGTH):
        self.num_labels = num_labels
        self.label_names = label_names or [str(i) for i in range(num_labels)]
        self.model_name = model_name
        self.max_length = max_length
        self.device = get_device()

        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
        self.model.to(self.device)

        # Label encoding maps (populated during fit or load)
        self.label2id = {name: i for i, name in enumerate(self.label_names)}
        self.id2label = {i: name for i, name in enumerate(self.label_names)}

    def fit(self, texts, labels, val_texts=None, val_labels=None,
            epochs=BERT_EPOCHS, batch_size=BERT_BATCH_SIZE,
            learning_rate=BERT_LEARNING_RATE, warmup_ratio=BERT_WARMUP_RATIO):
        """Fine-tune the model on training data.

        Args:
            texts: List of raw text strings
            labels: List of label strings (will be encoded via label2id)
            val_texts: Optional validation texts
            val_labels: Optional validation labels
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Peak learning rate for AdamW
            warmup_ratio: Fraction of steps for warmup
        """
        # Encode string labels to ints
        encoded_labels = [self.label2id[l] for l in labels]

        dataset = GrievanceDataset(
            texts, encoded_labels, self.tokenizer, self.max_length
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=0.01
        )
        total_steps = len(loader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                batch_labels = batch["label"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == batch_labels).sum().item()
                total += batch_labels.size(0)

            avg_loss = total_loss / len(loader)
            train_acc = correct / total

            # Validation
            val_info = ""
            if val_texts is not None and val_labels is not None:
                val_results = self.evaluate(val_texts, val_labels, verbose=False)
                val_info = (f" | Val Acc: {val_results['accuracy']:.4f}"
                           f" | Val F1: {val_results['f1_weighted']:.4f}")

            print(f"  Epoch {epoch+1}/{epochs}: "
                  f"Loss={avg_loss:.4f} | Train Acc={train_acc:.4f}{val_info}")

        return self

    def predict(self, texts, batch_size=BERT_BATCH_SIZE):
        """Predict labels for a list of texts.

        Returns: list of label strings
        """
        probs = self.predict_proba(texts, batch_size=batch_size)
        pred_ids = probs.argmax(axis=1)
        return [self.id2label[i] for i in pred_ids]

    def predict_proba(self, texts, batch_size=BERT_BATCH_SIZE):
        """Predict class probabilities for a list of texts.

        Returns: numpy array of shape (n_samples, num_labels)
        """
        self.model.eval()
        all_probs = []

        # Create a simple dataset without labels
        dummy_labels = [0] * len(texts)
        dataset = GrievanceDataset(
            texts, dummy_labels, self.tokenizer, self.max_length
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                probs = torch.softmax(outputs.logits, dim=-1)
                all_probs.append(probs.cpu().numpy())

        return np.concatenate(all_probs, axis=0)

    def evaluate(self, texts, labels, verbose=True):
        """Evaluate model performance.

        Args:
            texts: List of text strings
            labels: List of label strings
            verbose: Whether to print results

        Returns: dict with accuracy, f1_weighted, confusion_matrix, etc.
        """
        preds = self.predict(texts)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="weighted")
        cm = confusion_matrix(labels, preds, labels=self.label_names)
        report = classification_report(
            labels, preds, labels=self.label_names,
            output_dict=True, zero_division=0
        )

        if verbose:
            print(f"\n=== DistilBERT Classifier ===")
            print(f"Accuracy: {acc:.4f}")
            print(f"Weighted F1: {f1:.4f}")
            print(f"\nClassification Report:")
            print(classification_report(
                labels, preds, labels=self.label_names, zero_division=0
            ))
            print(f"\nConfusion Matrix:\n{cm}")

        return {
            "accuracy": acc,
            "f1_weighted": f1,
            "classification_report": report,
            "confusion_matrix": cm,
            "predictions": preds,
        }

    def save(self, path):
        """Save model, tokenizer, and config to directory."""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

        config = {
            "num_labels": self.num_labels,
            "label_names": self.label_names,
            "label2id": self.label2id,
            "id2label": {str(k): v for k, v in self.id2label.items()},
            "model_name": self.model_name,
            "max_length": self.max_length,
        }
        with open(os.path.join(path, "classifier_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"  Model saved to {path}")

    @classmethod
    def load(cls, path):
        """Load a saved classifier from directory."""
        with open(os.path.join(path, "classifier_config.json"), "r") as f:
            config = json.load(f)

        obj = cls.__new__(cls)
        obj.num_labels = config["num_labels"]
        obj.label_names = config["label_names"]
        obj.model_name = config["model_name"]
        obj.max_length = config["max_length"]
        obj.label2id = config["label2id"]
        obj.id2label = {int(k): v for k, v in config["id2label"].items()}
        obj.device = get_device()

        obj.tokenizer = DistilBertTokenizer.from_pretrained(path)
        obj.model = DistilBertForSequenceClassification.from_pretrained(path)
        obj.model.to(obj.device)

        print(f"  Model loaded from {path} (device: {obj.device})")
        return obj


class DistilBertCategoryClassifier(DistilBertClassifier):
    """DistilBERT fine-tuned for complaint category classification."""

    def __init__(self, categories=None, **kwargs):
        if categories is None:
            from src.config import CATEGORIES
            categories = sorted(CATEGORIES)

        super().__init__(
            num_labels=len(categories),
            label_names=categories,
            **kwargs,
        )

    def evaluate(self, texts, labels, verbose=True):
        results = super().evaluate(texts, labels, verbose=False)
        if verbose:
            print(f"\n=== DistilBERT Category Classifier ===")
            print(f"Accuracy: {results['accuracy']:.4f}")
            print(f"Weighted F1: {results['f1_weighted']:.4f}")
            print(f"\nClassification Report:")
            print(classification_report(
                labels, results['predictions'],
                labels=self.label_names, zero_division=0
            ))
            print(f"\nConfusion Matrix:\n{results['confusion_matrix']}")
        return results


class DistilBertUrgencyClassifier(DistilBertClassifier):
    """DistilBERT fine-tuned for urgency level classification."""

    def __init__(self, **kwargs):
        urgency_labels = ["Low", "Medium", "High"]
        super().__init__(
            num_labels=3,
            label_names=urgency_labels,
            **kwargs,
        )

    def evaluate(self, texts, labels, verbose=True):
        results = super().evaluate(texts, labels, verbose=False)
        if verbose:
            print(f"\n=== DistilBERT Urgency Classifier ===")
            print(f"Accuracy: {results['accuracy']:.4f}")
            print(f"Weighted F1: {results['f1_weighted']:.4f}")
            print(f"\nClassification Report:")
            print(classification_report(
                labels, results['predictions'],
                labels=self.label_names, zero_division=0
            ))
            print(f"\nConfusion Matrix:\n{results['confusion_matrix']}")
        return results
