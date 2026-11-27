"""
train.py
Train Naive Bayes, Logistic Regression, and Linear SVM on AG News.
Tracks every experiment with MLflow and saves the best pipeline.

Usage:
    python src/models/train.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.data.load_data import LABEL_NAMES, load_ag_news
from src.preprocessing.text_cleaner import clean_text, TextCleaner
from src.features.tfidf import build_tfidf

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = list(LABEL_NAMES.values())

# Trusted types for mlflow skops serialisation
_SKOPS_TRUSTED = [
    "sklearn.pipeline.Pipeline",
    "sklearn.preprocessing._function_transformer.FunctionTransformer",
    "sklearn.feature_extraction.text.TfidfVectorizer",
    "sklearn.naive_bayes.MultinomialNB",
    "sklearn.linear_model._logistic.LogisticRegression",
    "sklearn.svm._classes.LinearSVC",
    "sklearn.calibration.CalibratedClassifierCV",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.calibration._IsotonicCalibration",
    "numpy.dtype",
    "numpy.ndarray",
    "numpy.float64",
    "numpy.int64",
    "numpy.int32",
    "builtins.NoneType",
    "builtins.dict",
    "builtins.list",
    "builtins.bool",
    "builtins.int",
    "builtins.float",
    "builtins.str",
    "builtins.tuple",
    "builtins.frozenset",
    "builtins.set",
    "builtins.bytes",
    "src.preprocessing.text_cleaner.TextCleaner",
]


# ── helpers ──────────────────────────────────────────────────────────────────

def evaluate(model, X, y_true, split_name="validation"):
    preds = model.predict(X)
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro")
    print(f"\n[{split_name}] Accuracy={acc:.4f}  Macro-F1={f1:.4f}")
    print(classification_report(y_true, preds, target_names=CLASS_NAMES))
    return acc, f1, preds


def log_mlflow_run(run_name, model, params, acc, f1, pipeline):
    mlflow.set_experiment("News Classification")
    try:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            mlflow.log_metric("val_accuracy", acc)
            mlflow.log_metric("val_macro_f1", f1)
            mlflow.sklearn.log_model(
                pipeline,
                name="news_pipeline",
                skops_trusted_types=_SKOPS_TRUSTED,
            )
        print(f"MLflow run '{run_name}' logged.")
    except Exception as e:
        print(f"WARNING: MLflow model logging failed for '{run_name}': {e}")
        print("  (Metrics were logged; only model artifact serialisation failed.)")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    # 1. Load data
    print("=" * 60)
    print("Loading AG News …")
    train_df, test_df = load_ag_news()
    print(f"Train: {train_df.shape}  Test: {test_df.shape}")

    # 2. Split train → train / validation (85/15)
    X = train_df["text"]
    y = train_df["label"]
    X_train_text, X_valid_text, y_train, y_valid = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # Apply text cleaning for TF-IDF models
    print("Cleaning text …")
    X_train_clean = X_train_text.apply(clean_text)
    X_valid_clean = X_valid_text.apply(clean_text)
    X_test_clean = test_df["text"].apply(clean_text)

    # 3. TF-IDF features
    print("Building TF-IDF features …")
    feat = build_tfidf(X_train_clean, X_valid_clean, X_test_clean)
    tfidf = feat["tfidf"]
    X_tr, X_vl, X_te = feat["X_train"], feat["X_valid"], feat["X_test"]

    results = {}

    # ── Model 1: Multinomial Naive Bayes ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training Naive Bayes …")
    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_tr, y_train)
    acc_nb, f1_nb, _ = evaluate(nb, X_vl, y_valid, "NB-valid")
    results["Naive Bayes"] = (acc_nb, f1_nb)

    nb_pipeline = Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", tfidf),
        ("classifier", nb),
    ])
    log_mlflow_run("Naive Bayes", nb, {"model": "MultinomialNB", "alpha": 0.5,
                   "tfidf_max_features": 50000, "ngram_range": "(1,2)"}, acc_nb, f1_nb, nb_pipeline)
    joblib.dump(nb_pipeline, MODELS_DIR / "nb_pipeline.pkl")

    # ── Model 2: Logistic Regression ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training Logistic Regression …")
    lr = LogisticRegression(C=4, max_iter=1000, random_state=42, n_jobs=-1)
    lr.fit(X_tr, y_train)
    acc_lr, f1_lr, _ = evaluate(lr, X_vl, y_valid, "LR-valid")
    results["Logistic Regression"] = (acc_lr, f1_lr)

    lr_pipeline = Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", tfidf),
        ("classifier", lr),
    ])
    log_mlflow_run("Logistic Regression", lr,
                   {"model": "LogisticRegression", "C": 4, "max_iter": 1000,
                    "tfidf_max_features": 50000, "ngram_range": "(1,2)"},
                   acc_lr, f1_lr, lr_pipeline)
    joblib.dump(lr_pipeline, MODELS_DIR / "lr_pipeline.pkl")

    # ── Model 3: Linear SVM (calibrated for probabilities) ───────────────────
    print("\n" + "=" * 60)
    print("Training Linear SVM …")
    base_svm = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    svm = CalibratedClassifierCV(base_svm, cv=3)
    svm.fit(X_tr, y_train)
    acc_svm, f1_svm, _ = evaluate(svm, X_vl, y_valid, "SVM-valid")
    results["Linear SVM"] = (acc_svm, f1_svm)

    svm_pipeline = Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", tfidf),
        ("classifier", svm),
    ])
    log_mlflow_run("Linear SVM", svm,
                   {"model": "LinearSVC+Calibration", "C": 1.0,
                    "tfidf_max_features": 50000, "ngram_range": "(1,2)"},
                   acc_svm, f1_svm, svm_pipeline)
    joblib.dump(svm_pipeline, MODELS_DIR / "svm_pipeline.pkl")

    # ── Select best model ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Model comparison (validation Macro-F1):")
    for name, (acc, f1) in results.items():
        print(f"  {name:25s}  acc={acc:.4f}  f1={f1:.4f}")

    best_name = max(results, key=lambda k: results[k][1])
    print(f"\nBest model: {best_name}")

    # Save best as default news_classifier.pkl
    best_map = {
        "Naive Bayes": nb_pipeline,
        "Logistic Regression": lr_pipeline,
        "Linear SVM": svm_pipeline,
    }
    best_pipeline = best_map[best_name]
    joblib.dump(best_pipeline, MODELS_DIR / "news_classifier.pkl")
    joblib.dump(LABEL_NAMES, MODELS_DIR / "label_names.pkl")
    print(f"Saved → models/news_classifier.pkl  (best: {best_name})")

    # Save comparison report
    report_df = pd.DataFrame(
        [(n, a, f) for n, (a, f) in results.items()],
        columns=["Model", "Accuracy", "Macro_F1"],
    )
    report_path = ROOT / "reports" / "model_comparison.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_path, index=False)
    print(f"Comparison saved → {report_path}")


if __name__ == "__main__":
    main()
