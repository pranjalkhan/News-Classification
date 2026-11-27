"""
predict.py
Reusable prediction + explanation utilities.
"""

from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


class NewsClassifier:
    """
    Wraps a saved sklearn Pipeline and provides:
      - predict()      → category string
      - predict_proba()→ dict[category, float]
      - explain()      → top words influencing prediction
    """

    CONFIDENCE_THRESHOLD = 0.40

    def __init__(self, model_path: str = None, labels_path: str = None):
        model_path = model_path or str(MODELS_DIR / "news_classifier.pkl")
        labels_path = labels_path or str(MODELS_DIR / "label_names.pkl")
        self.pipeline = joblib.load(model_path)
        self.labels: dict = joblib.load(labels_path)
        self.class_names = list(self.labels.values())

    # ── public API ───────────────────────────────────────────────────────────

    def classify(self, text: str) -> dict:
        """Full classification result for one article."""
        self._validate(text)
        proba = self._get_probabilities([text])[0]
        best_idx = int(np.argmax(proba))
        confidence = float(proba[best_idx])
        category = (
            self.class_names[best_idx]
            if confidence >= self.CONFIDENCE_THRESHOLD
            else "Uncertain – needs review"
        )
        return {
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "probabilities": {
                self.class_names[i]: round(float(p), 4)
                for i, p in enumerate(proba)
            },
            "top_words": self._explain(text, best_idx),
        }

    def classify_batch(self, texts: list[str]) -> list[dict]:
        return [self.classify(t) for t in texts]

    # ── internals ────────────────────────────────────────────────────────────

    def _validate(self, text: str):
        if not text or not text.strip():
            raise ValueError("Article text cannot be empty.")
        if len(text.split()) < 3:
            raise ValueError("Article is too short to classify reliably.")

    def _get_probabilities(self, texts):
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(texts)
        # Fallback: decision function → softmax
        scores = self.pipeline.decision_function(texts)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _explain(self, text: str, class_idx: int, top_n: int = 10) -> list[str]:
        """Return top contributing words for the predicted class."""
        try:
            steps = {name: step for name, step in self.pipeline.steps}
            tfidf = steps.get("tfidf")
            clf = steps.get("classifier")
            if tfidf is None or clf is None:
                return []

            # Clean the text via pipeline's cleaner step if present
            cleaner = steps.get("cleaner")
            cleaned = cleaner.transform([text])[0] if cleaner else text

            vec = tfidf.transform([cleaned])
            feat_names = np.array(tfidf.get_feature_names_out())
            nonzero_idx = vec.nonzero()[1]

            # Unwrap CalibratedClassifierCV → get base estimator's coef_
            coef_clf = clf
            if hasattr(clf, "calibrated_classifiers_"):
                # Average coefficients across CV folds
                base_estimators = []
                for c in clf.calibrated_classifiers_:
                    est = getattr(c, "estimator", None) or getattr(c, "base_estimator", None)
                    if est is not None:
                        base_estimators.append(est)
                if base_estimators:
                    coef_clf = base_estimators[0]
            elif hasattr(clf, "estimator"):
                coef_clf = clf.estimator

            if hasattr(coef_clf, "coef_"):
                coef = np.asarray(coef_clf.coef_)
                if coef.ndim == 2 and class_idx < coef.shape[0]:
                    class_coef = coef[class_idx]
                elif coef.ndim == 1:
                    class_coef = coef[0]
                else:
                    return []
                tfidf_vals = vec[0, nonzero_idx].toarray().flatten()
                scores = class_coef[nonzero_idx] * tfidf_vals
                top_local = np.argsort(scores)[-top_n:][::-1]
                return feat_names[nonzero_idx[top_local]].tolist()
        except Exception:
            pass
        return []


if __name__ == "__main__":
    clf = NewsClassifier()
    articles = [
        "The stock market surged today as investors reacted to strong quarterly earnings.",
        "The national football team won the championship after a dramatic penalty shootout.",
        "Scientists discover a new exoplanet using advanced telescope technology.",
        "The government announced new immigration reform legislation.",
    ]
    for article in articles:
        result = clf.classify(article)
        print(f"\nArticle: {article[:60]}…")
        print(f"  Category   : {result['predicted_category']}")
        print(f"  Confidence : {result['confidence']:.2%}")
        print(f"  Top words  : {result['top_words'][:5]}")
