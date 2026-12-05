
from pathlib import Path
import re

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class LlamaBGEEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        revision: str | None = None,
    ):
        self.model_name = model_name
        if revision is None and model_name == DEFAULT_MODEL:
            revision = DEFAULT_REVISION
        self.model = HuggingFaceEmbedding(
            model_name=model_name, revision=revision,
        )
        # Hugging Face resolves branches/tags to a commit when loading.
        # Local models without a resolved revision bypass persistent reuse.
        self.model_revision = None
        if not Path(model_name).is_dir():
            if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
                self.model_revision = revision
            else:
                transformer = getattr(self.model._model[0], "auto_model", None)
                config = getattr(transformer, "config", None)
                self.model_revision = getattr(config, "_commit_hash", None)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        return self.model.get_text_embedding_batch(texts)

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.model.get_query_embedding(query)
