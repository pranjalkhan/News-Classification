"""
text_cleaner.py
Conservative text cleaning pipeline for news articles.
"""

import html
import re
from sklearn.base import BaseEstimator, TransformerMixin


def clean_text(text: str) -> str:
    """Clean a single news article string."""
    text = html.unescape(str(text))
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove non-printable / control characters
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class TextCleaner(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer that applies clean_text to a list of strings."""

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        return [clean_text(doc) for doc in X]


if __name__ == "__main__":
    sample = """
    NEW Technology Launch! <b>Bold</b> headline.
    Visit https://example.com for more. Lots   of   spaces.
    """
    print(repr(clean_text(sample)))
