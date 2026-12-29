
import re
import joblib
import torch

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"D:\Project5_GUVI")

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "intent_classification"
)

CLASSIFIER_PATH = MODEL_DIR / "mpnet_linear_svm.joblib"

EMBEDDER_PATH = MODEL_DIR / "mpnet_embedding_model"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# INTENT CLASSIFIER
# ============================================================

class BankingIntentClassifier:

    def __init__(self):

        if not CLASSIFIER_PATH.exists():
            raise FileNotFoundError(
                f"Classifier not found: {CLASSIFIER_PATH}"
            )

        if not EMBEDDER_PATH.exists():
            raise FileNotFoundError(
                f"MPNet model not found: {EMBEDDER_PATH}"
            )

        print("Loading MPNet embedding model...")

        self.embedder = SentenceTransformer(
            str(EMBEDDER_PATH),
            device=DEVICE
        )

        self.embedder.max_seq_length = 128

        print("Loading Linear SVM classifier...")

        self.classifier = joblib.load(
            CLASSIFIER_PATH
        )

        self.classes = self.classifier.classes_.tolist()

        print("Banking intent classifier loaded successfully.")
        print("Device:", DEVICE)
        print("Supported intents:", self.classes)

    # --------------------------------------------------------
    # TEXT PREPROCESSING
    # --------------------------------------------------------

    @staticmethod
    def preprocess(text):

        if not isinstance(text, str):
            raise TypeError(
                "Input query must be a string."
            )

        text = text.strip().lower()

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        if not text:
            raise ValueError(
                "Query cannot be empty."
            )

        return text

    # --------------------------------------------------------
    # EMBEDDING EXTRACTION
    # --------------------------------------------------------

    def extract_embeddings(self, queries):

        return self.embedder.encode(
            queries,
            batch_size=8,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    # --------------------------------------------------------
    # SINGLE QUERY PREDICTION
    # --------------------------------------------------------

    def predict(self, query):

        cleaned_query = self.preprocess(query)

        embedding = self.extract_embeddings(
            [cleaned_query]
        )

        prediction = self.classifier.predict(
            embedding
        )[0]

        return {
            "query": query,
            "clean_query": cleaned_query,
            "predicted_intent": prediction
        }

    # --------------------------------------------------------
    # MULTIPLE QUERY PREDICTION
    # --------------------------------------------------------

    def predict_batch(self, queries):

        cleaned_queries = [
            self.preprocess(query)
            for query in queries
        ]

        embeddings = self.extract_embeddings(
            cleaned_queries
        )

        predictions = self.classifier.predict(
            embeddings
        )

        return [
            {
                "query": query,
                "predicted_intent": prediction
            }
            for query, prediction in zip(
                queries,
                predictions
            )
        ]
