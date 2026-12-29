
"""Reusable banking emotion prediction module."""

import json
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class BankingSentimentPredictor:
    """Predict customer emotions using pretrained GoEmotions."""

    def __init__(self, model_dir=None, device=None):

        project_dir = Path(__file__).resolve().parents[2]

        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else project_dir / "models" / "sentiment_analysis"
        )

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        # Load model metadata

        metadata_path = self.model_dir / "model_metadata.json"

        with open(metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        self.emotion_mapping = self.metadata["emotion_mapping"]

        self.threshold = self.metadata["confidence_threshold"]

        self.max_length = self.metadata["max_length"]

        # Load locally saved model and tokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True
        )

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.model_dir,
                local_files_only=True
            ).to(self.device)
        )

        self.model.eval()

        self.label_to_id = {
            str(label).lower(): int(index)
            for index, label in self.model.config.id2label.items()
        }

    def predict(self, query):
        """Predict emotion for a single customer query."""

        if not isinstance(query, str):
            raise TypeError("Customer query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Customer query cannot be empty.")

        # Tokenize customer query

        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        # Perform emotion prediction

        with torch.inference_mode():

            logits = self.model(**inputs).logits

            probabilities = torch.sigmoid(logits)[0]

        probabilities = probabilities.cpu().tolist()

        # Convert native emotions into banking emotions

        emotion_scores = {}

        for emotion, labels in self.emotion_mapping.items():

            scores = [
                probabilities[self.label_to_id[label]]
                for label in labels
            ]

            emotion_scores[emotion] = max(scores)

        predicted_emotion = max(
            emotion_scores,
            key=emotion_scores.get
        )

        emotion_score = emotion_scores[predicted_emotion]

        # Handle uncertain predictions

        if emotion_score < self.threshold:
            predicted_emotion = "Unclear"

        return {
            "query": query,
            "emotion": predicted_emotion,
            "emotion_score": round(emotion_score, 4),
            "emotion_scores": {
                key: round(value, 4)
                for key, value in emotion_scores.items()
            }
        }

    def predict_batch(self, queries):
        """Predict emotions for multiple customer queries."""

        if not isinstance(queries, (list, tuple)):
            raise TypeError("Queries must be a list or tuple.")

        return [
            self.predict(query)
            for query in queries
        ]
