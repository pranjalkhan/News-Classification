"""
tfidf.py
Build and persist TF-IDF feature matrices.
"""

from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def build_tfidf(
    X_train,
    X_valid=None,
    X_test=None,
    max_features: int = 50_000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
):
    """Fit TF-IDF on training text, transform all splits."""
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
    )
    X_tr = tfidf.fit_transform(X_train)
    result = {"tfidf": tfidf, "X_train": X_tr}
    if X_valid is not None:
        result["X_valid"] = tfidf.transform(X_valid)
    if X_test is not None:
        result["X_test"] = tfidf.transform(X_test)
    return result


def save_vectorizer(tfidf: TfidfVectorizer, path: str = None):
    path = path or str(MODELS_DIR / "tfidf_vectorizer.pkl")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, path)
    print(f"TF-IDF vectorizer saved → {path}")


def load_vectorizer(path: str = None) -> TfidfVectorizer:
    path = path or str(MODELS_DIR / "tfidf_vectorizer.pkl")
    return joblib.load(path)
