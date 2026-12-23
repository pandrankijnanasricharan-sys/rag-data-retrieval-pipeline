import hashlib
import numpy as np

class HashingEmbedder:
    """Deterministic offline baseline; useful for demos/tests, not a neural semantic model."""
    def __init__(self, dimension=384):
        self.dimension = dimension

    def embed_documents(self, texts):
        return np.vstack([self._embed(t) for t in texts]).astype("float32") if texts else np.zeros((0, self.dimension), dtype="float32")

    def embed_query(self, text):
        return self._embed(text).astype("float32")

    def _embed(self, text):
        vector = np.zeros(self.dimension, dtype="float32")
        tokens = text.lower().split()
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "little")
            index = number % self.dimension
            sign = 1.0 if (number >> 8) & 1 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

class GeminiEmbedder:
    def __init__(self, api_key, model="gemini-embedding-001", dimension=768):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini embeddings.")
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dimension = dimension

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            response = self.client.models.embed_content(
                model=self.model, contents=text,
                config={"task_type": "RETRIEVAL_DOCUMENT", "output_dimensionality": self.dimension}
            )
            vectors.append(response.embeddings[0].values)
        return np.asarray(vectors, dtype="float32")

    def embed_query(self, text):
        response = self.client.models.embed_content(
            model=self.model, contents=text,
            config={"task_type": "RETRIEVAL_QUERY", "output_dimensionality": self.dimension}
        )
        return np.asarray(response.embeddings[0].values, dtype="float32")

def build_embedder(settings):
    if settings.embedding_provider == "gemini":
        return GeminiEmbedder(settings.gemini_api_key, settings.embedding_model, settings.embedding_dimension)
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dimension)
    raise ValueError("EMBEDDING_PROVIDER must be 'gemini' or 'hashing'.")
