import logging
from typing import Optional

logger = logging.getLogger(__name__)


class MLModels:
    """Singleton holding pre-loaded ML models. Loaded once at startup."""

    def __init__(self):
        self.sentence_model = None
        self.spacy_nlp = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return

        from sentence_transformers import SentenceTransformer
        import spacy

        logger.info("Loading SentenceTransformer model...")
        self.sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("SentenceTransformer loaded.")

        logger.info("Loading spaCy French model...")
        try:
            self.spacy_nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
            logger.info("spaCy model loaded.")
        except OSError:
            logger.warning(
                "spaCy fr_core_news_sm not found. Lemmatization will be skipped."
            )
            self.spacy_nlp = None

        self._loaded = True

    @property
    def is_ready(self) -> bool:
        return self._loaded


ml_models = MLModels()
