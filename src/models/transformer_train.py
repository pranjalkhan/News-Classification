"""
transformer_train.py
Phase 9 — Fine-tune DistilBERT on AG News.

Usage:
    python src/models/transformer_train.py

Requires: transformers torch accelerate evaluate
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import mlflow
import mlflow.pytorch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate as hf_evaluate

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert/distilbert-base-uncased"
NUM_LABELS = 4
MAX_LENGTH = 256
LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
ID2LABEL = {v: k for k, v in LABEL_NAMES.items()}


def tokenize_function(batch, tokenizer):
    return tokenizer(batch["text"], padding=False, truncation=True, max_length=MAX_LENGTH)


def compute_metrics(eval_pred):
    accuracy_metric = hf_evaluate.load("accuracy")
    f1_metric = hf_evaluate.load("f1")
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
    return {"accuracy": acc, "macro_f1": f1}


def main():
    print("Loading AG News dataset …")
    dataset = load_dataset("fancyzhx/ag_news")

    # Use a subset for speed; remove limit for full training
    train_ds = dataset["train"].shuffle(seed=42).select(range(20_000))
    test_ds = dataset["test"]

    print(f"Train size: {len(train_ds)}  Test size: {len(test_ds)}")

    print("Loading DistilBERT tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizing …")
    train_tok = train_ds.map(lambda b: tokenize_function(b, tokenizer), batched=True)
    test_tok = test_ds.map(lambda b: tokenize_function(b, tokenizer), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABEL_NAMES,
        label2id=ID2LABEL,
    )

    training_args = TrainingArguments(
        output_dir=str(ROOT / "results" / "distilbert"),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        report_to="none",
        logging_steps=100,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=test_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Fine-tuning DistilBERT …")
    mlflow.set_experiment("News Classification")
    with mlflow.start_run(run_name="DistilBERT"):
        train_result = trainer.train()
        eval_result = trainer.evaluate()

        mlflow.log_param("model", MODEL_NAME)
        mlflow.log_param("max_length", MAX_LENGTH)
        mlflow.log_param("learning_rate", 2e-5)
        mlflow.log_param("epochs", 3)
        mlflow.log_metric("val_accuracy", eval_result.get("eval_accuracy", 0))
        mlflow.log_metric("val_macro_f1", eval_result.get("eval_macro_f1", 0))

    # Save model
    save_path = str(MODELS_DIR / "distilbert_news")
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"DistilBERT model saved → {save_path}")
    print("Eval results:", eval_result)


if __name__ == "__main__":
    main()
