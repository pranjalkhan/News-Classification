"""
eda.py
Exploratory Data Analysis — run this after loading AG News.
Saves all charts to reports/.

Usage:
    python src/data/eda.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.data.load_data import load_ag_news, LABEL_NAMES

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


def run_eda():
    train_df, test_df = load_ag_news()

    # ── Basic stats ────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"Train shape : {train_df.shape}")
    print(f"Test  shape : {test_df.shape}")
    print("\nMissing values:\n", train_df.isnull().sum())
    print("\nDuplicate rows:", train_df.duplicated(subset=["text"]).sum())
    print("\nCategory distribution:\n", train_df["category"].value_counts())

    # ── 1. Category bar chart ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = train_df["category"].value_counts()
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    ax.bar_label(bars, fmt="%d")
    ax.set_title("News Category Distribution (Train Set)", fontsize=14)
    ax.set_xlabel("Category"); ax.set_ylabel("Number of Articles")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "category_distribution.png", dpi=150)
    print("Saved → reports/category_distribution.png")
    plt.close()

    # ── 2. Text length histogram ───────────────────────────────────────────
    train_df["text_length"] = train_df["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(train_df["text_length"], bins=50, kde=True, ax=ax)
    ax.set_title("Distribution of Article Length (words)")
    ax.set_xlabel("Number of Words")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "text_length_distribution.png", dpi=150)
    print("Saved → reports/text_length_distribution.png")
    plt.close()

    # ── 3. Text length by category ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=train_df, x="category", y="text_length",
                hue="category", legend=False,
                palette=["#4C72B0", "#DD8452", "#55A868", "#C44E52"], ax=ax)
    ax.set_title("Article Length by Category")
    ax.set_xlabel("Category"); ax.set_ylabel("Word Count")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "length_by_category.png", dpi=150)
    print("Saved → reports/length_by_category.png")
    plt.close()

    # ── 4. Top words per category ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    for ax, (label, name) in zip(axes, LABEL_NAMES.items()):
        texts = train_df[train_df["label"] == label]["text"]
        vec = CountVectorizer(stop_words="english", max_features=15)
        X = vec.fit_transform(texts)
        word_counts = X.sum(axis=0).A1
        words = vec.get_feature_names_out()
        sorted_idx = word_counts.argsort()[::-1]
        ax.barh(range(15), word_counts[sorted_idx], align="center")
        ax.set_yticks(range(15))
        ax.set_yticklabels(words[sorted_idx], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(name)
    plt.suptitle("Top 15 Words per Category (stop-words removed)", fontsize=13)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "top_words_per_category_eda.png", dpi=150)
    print("Saved → reports/top_words_per_category_eda.png")
    plt.close()

    print("\n✅ EDA complete. All charts saved to reports/")

    # ── Print sample articles ──────────────────────────────────────────────
    print("\n--- Sample Articles ---")
    for name in LABEL_NAMES.values():
        article = train_df[train_df["category"] == name]["text"].iloc[0]
        print(f"\n[{name}] {article[:200]}…")


if __name__ == "__main__":
    run_eda()
