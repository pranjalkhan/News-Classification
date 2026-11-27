"""
evaluate.py
Comprehensive model evaluation utilities.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def full_report(y_true, y_pred, model_name: str = "Model") -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    print(f"\n{'='*60}")
    print(f"[{model_name}]  Accuracy={acc:.4f}  Macro-F1={f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    return {"accuracy": acc, "macro_f1": f1, "report": report}


def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model", save: bool = True):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save:
        path = REPORTS_DIR / f"confusion_matrix_{model_name.replace(' ', '_')}.png"
        fig.savefig(path, dpi=150)
        print(f"Saved → {path}")
    return fig


def plot_top_words(tfidf, clf, class_names=None, top_n: int = 15, save: bool = True):
    """Plot top TF-IDF words per class for a linear classifier."""
    class_names = class_names or CLASS_NAMES
    if not hasattr(clf, "coef_"):
        print("Model has no .coef_ — skipping top-words plot.")
        return
    feat_names = np.array(tfidf.get_feature_names_out())
    coef = np.asarray(clf.coef_)
    n_classes = len(class_names)
    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 6))
    for i, (ax, name) in enumerate(zip(axes, class_names)):
        idx = np.argsort(coef[i])[-top_n:][::-1]
        ax.barh(range(top_n), coef[i][idx], align="center")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(feat_names[idx], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(name)
    plt.suptitle("Top Discriminative Words per Category", fontsize=13)
    plt.tight_layout()
    if save:
        path = REPORTS_DIR / "top_words_per_class.png"
        fig.savefig(path, dpi=150)
        print(f"Saved → {path}")
    return fig


def error_analysis(X_text, y_true, y_pred, n: int = 10) -> pd.DataFrame:
    """Return sample of misclassified articles."""
    df = pd.DataFrame({"text": list(X_text), "actual": y_true, "predicted": y_pred})
    df["actual_name"] = df["actual"].map({i: n for i, n in enumerate(CLASS_NAMES)})
    df["predicted_name"] = df["predicted"].map({i: n for i, n in enumerate(CLASS_NAMES)})
    errors = df[df["actual"] != df["predicted"]].copy()
    return errors.head(n)
