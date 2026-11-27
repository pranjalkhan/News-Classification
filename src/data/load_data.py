"""
load_data.py
Load the AG News dataset from Hugging Face and save as CSV files.
"""

from pathlib import Path
import pandas as pd
from datasets import load_dataset


LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


def load_ag_news() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download AG News and return (train_df, test_df)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    train_path = RAW_DIR / "train.csv"
    test_path = RAW_DIR / "test.csv"

    if train_path.exists() and test_path.exists():
        print("Loading cached dataset from disk …")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    else:
        print("Downloading AG News from Hugging Face …")
        dataset = load_dataset("fancyzhx/ag_news")
        train_df = dataset["train"].to_pandas()
        test_df = dataset["test"].to_pandas()
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        print(f"Saved to {RAW_DIR}")

    train_df["category"] = train_df["label"].map(LABEL_NAMES)
    test_df["category"] = test_df["label"].map(LABEL_NAMES)
    return train_df, test_df


if __name__ == "__main__":
    train, test = load_ag_news()
    print("Train shape:", train.shape)
    print("Test  shape:", test.shape)
    print(train.head(3))
