"""
classifier.py — Mood classification with two backends.

Backend 1: VADER (fast, no GPU, no training)
  - Outputs: positive / negative / neutral
  - Good for: quick prototyping, high-volume data

Backend 2: HuggingFace Transformer (accurate, rich labels)
  - Model: j-hartmann/emotion-english-distilroberta-base
  - Outputs: joy / sadness / anger / fear / disgust / surprise / neutral
  - Requires: torch + transformers

Usage:
    from classifier import MoodClassifier

    clf = MoodClassifier(backend="transformer")   # or "vader"
    result = clf.predict("I'm so excited about today!")
    # {"label": "joy", "confidence": 0.94, "scores": {...}}

    results = clf.predict_batch(entries)  # list of dicts from ingest.py
"""

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Label mapping helpers
# ---------------------------------------------------------------------------

VADER_THRESHOLDS = {"positive": 0.05, "negative": -0.05}

EMOTION_EMOJI = {
    "joy":      "😊",
    "sadness":  "😢",
    "anger":    "😠",
    "fear":     "😨",
    "disgust":  "🤢",
    "surprise": "😲",
    "neutral":  "😐",
    "positive": "😊",
    "negative": "😔",
}

EMOTION_COLOR = {
    "joy":      "#F9CB42",
    "sadness":  "#378ADD",
    "anger":    "#E24B4A",
    "fear":     "#7F77DD",
    "disgust":  "#3B6D11",
    "surprise": "#EF9F27",
    "neutral":  "#888780",
    "positive": "#63A522",
    "negative": "#E24B4A",
}


# ---------------------------------------------------------------------------
# Main classifier class
# ---------------------------------------------------------------------------

class MoodClassifier:
    """
    Unified interface for mood/emotion classification.

    Parameters
    ----------
    backend : "transformer" | "vader"
        Which model to use. "transformer" is recommended for production.
    model_name : str
        HuggingFace model ID. Only used when backend="transformer".
    device : int
        GPU device index (-1 = CPU).
    """

    def __init__(
        self,
        backend: str = "transformer",
        model_name: str = "j-hartmann/emotion-english-distilroberta-base",
        device: int = -1,
    ):
        self.backend = backend
        self._pipeline = None
        self._vader = None

        if backend == "transformer":
            self._load_transformer(model_name, device)
        elif backend == "vader":
            self._load_vader()
        else:
            raise ValueError(f"Unknown backend: {backend!r}. Choose 'transformer' or 'vader'.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, text: str) -> dict:
        """
        Classify a single text string.

        Returns
        -------
        dict with keys:
            label      : str   — top emotion label
            confidence : float — confidence of top label (0–1)
            scores     : dict  — {label: score} for all labels
            emoji      : str   — emoji for the top label
            color      : str   — hex color for the top label
        """
        if not text or not text.strip():
            return self._empty_result()

        if self.backend == "transformer":
            return self._predict_transformer(text)
        else:
            return self._predict_vader(text)

    def predict_batch(self, entries: list[dict], batch_size: int = 32) -> list[dict]:
        """
        Classify a list of entry dicts (as returned by ingest.load_logs).

        Each entry dict is enriched in-place with mood fields and returned.
        """
        results = []
        texts = [e["text"] for e in entries]

        if self.backend == "transformer":
            preds = self._predict_transformer_batch(texts, batch_size)
        else:
            preds = [self._predict_vader(t) for t in texts]

        for entry, pred in zip(entries, preds):
            enriched = {**entry, **pred}
            results.append(enriched)
        return results

    # ------------------------------------------------------------------
    # Transformer backend
    # ------------------------------------------------------------------

    def _load_transformer(self, model_name: str, device: int):
        try:
            from transformers import pipeline
            print(f"Loading model '{model_name}' (first run downloads ~300MB)...")
            self._pipeline = pipeline(
                "text-classification",
                model=model_name,
                top_k=None,          # return all label scores
                device=device,
                truncation=True,
                max_length=512,
            )
            print("Model loaded.")
        except ImportError:
            raise ImportError(
                "transformers and torch are required for the transformer backend.\n"
                "Run: pip install transformers torch"
            )

    def _predict_transformer(self, text: str) -> dict:
        raw = self._pipeline(text)[0]          # list of {label, score}
        scores = {r["label"].lower(): round(r["score"], 4) for r in raw}
        top = max(scores, key=scores.get)
        return self._build_result(top, scores[top], scores)

    def _predict_transformer_batch(self, texts: list[str], batch_size: int) -> list[dict]:
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_raw = self._pipeline(batch)
            for raw in batch_raw:
                scores = {r["label"].lower(): round(r["score"], 4) for r in raw}
                top = max(scores, key=scores.get)
                results.append(self._build_result(top, scores[top], scores))
        return results

    # ------------------------------------------------------------------
    # VADER backend
    # ------------------------------------------------------------------

    def _load_vader(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
        except ImportError:
            raise ImportError(
                "vaderSentiment is required for the vader backend.\n"
                "Run: pip install vaderSentiment"
            )

    def _predict_vader(self, text: str) -> dict:
        vs = self._vader.polarity_scores(text)
        compound = vs["compound"]
        if compound >= VADER_THRESHOLDS["positive"]:
            label = "positive"
        elif compound <= VADER_THRESHOLDS["negative"]:
            label = "negative"
        else:
            label = "neutral"

        scores = {
            "positive": round(vs["pos"], 4),
            "negative": round(vs["neg"], 4),
            "neutral":  round(vs["neu"], 4),
        }
        confidence = max(scores.values())
        return self._build_result(label, confidence, scores)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_result(self, label: str, confidence: float, scores: dict) -> dict:
        return {
            "label":      label,
            "confidence": round(confidence, 4),
            "scores":     scores,
            "emoji":      EMOTION_EMOJI.get(label, "❓"),
            "color":      EMOTION_COLOR.get(label, "#888780"),
        }

    def _empty_result(self) -> dict:
        return self._build_result("neutral", 0.0, {"neutral": 1.0})


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_texts = [
        "Had a wonderful day, everything went smoothly!",
        "I'm really frustrated with how this project is going.",
        "Woke up and just felt empty. Not sure why.",
        "The meeting was okay. Nothing special.",
        "I'm terrified about the results coming in tomorrow.",
    ]

    print("--- VADER ---")
    clf_vader = MoodClassifier(backend="vader")
    for text in test_texts:
        r = clf_vader.predict(text)
        print(f"  {r['emoji']} [{r['label']:10s} {r['confidence']:.2f}]  {text[:55]}")

    print("\n--- Transformer ---")
    clf_tf = MoodClassifier(backend="transformer")
    for text in test_texts:
        r = clf_tf.predict(text)
        print(f"  {r['emoji']} [{r['label']:10s} {r['confidence']:.2f}]  {text[:55]}")
