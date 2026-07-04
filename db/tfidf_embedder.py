"""
A minimal, dependency-light TF-IDF embedding function for ChromaDB.

Why: Chroma's default embedding function downloads an ONNX MiniLM model from
the internet on first use. In locked-down/offline environments (or restrictive
network allowlists) that download can fail or be blocked entirely. This
embedder needs no network access and no heavyweight ML dependency - it builds
a simple TF-IDF vector space from the faculty corpus itself, which is more
than sufficient for semantic-ish matching over a small, topic-clustered
document set like a faculty directory.

The vocabulary/IDF weights are fit once (at ingestion time) and persisted to
JSON alongside the Chroma store, so query-time embeddings use the exact same
vector space as the ingested documents.
"""
import json
import math
import os
import re
from collections import Counter

VOCAB_FILENAME = "tfidf_vocab.json"

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]*")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "with", "this", "that", "as", "by", "at", "be", "it", "from", "into",
    "their", "his", "her", "he", "she", "they", "we", "you", "your", "our",
    "using", "based", "via", "such", "these", "those", "was", "were", "will",
}


def _tokenize(text: str):
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOPWORDS and len(t) > 1]


class TfidfEmbeddingFunction:
    """Implements Chroma's EmbeddingFunction protocol: __call__(input) -> list[list[float]]"""

    def __init__(self):
        self.vocab = {}       # token -> index
        self.idf = []         # index -> idf weight
        self._persist_path = None

    # --- fitting / persistence ---

    def fit(self, documents):
        doc_tokens = [_tokenize(doc) for doc in documents]
        df = Counter()
        for tokens in doc_tokens:
            for tok in set(tokens):
                df[tok] += 1

        n_docs = max(1, len(documents))
        self.vocab = {tok: i for i, tok in enumerate(sorted(df.keys()))}
        self.idf = [0.0] * len(self.vocab)
        for tok, i in self.vocab.items():
            self.idf[i] = math.log((n_docs + 1) / (df[tok] + 1)) + 1.0

        if self._persist_path:
            self._save(self._persist_path)

    def try_load(self, persist_dir: str) -> bool:
        self._persist_path = os.path.join(persist_dir, VOCAB_FILENAME)
        if os.path.exists(self._persist_path):
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.vocab = data["vocab"]
            self.idf = data["idf"]
            return True
        return False

    def _save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "idf": self.idf}, f)

    # --- embedding ---

    def _embed_one(self, text: str):
        dim = len(self.vocab)
        if dim == 0:
            # Not fit yet - return a harmless zero vector of length 1 to avoid crashing.
            return [0.0]

        tokens = _tokenize(text)
        if not tokens:
            return [0.0] * dim

        tf = Counter(tokens)
        max_tf = max(tf.values())
        vec = [0.0] * dim
        for tok, count in tf.items():
            idx = self.vocab.get(tok)
            if idx is None:
                continue  # out-of-vocabulary token (e.g. in a new query) - skip
            vec[idx] = (count / max_tf) * self.idf[idx]

        # L2 normalize so cosine-like distance behaves well
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input):
        # Chroma calls this with a list of strings (docs at add-time, queries at query-time)
        return [self._embed_one(text) for text in input]

    def embed_documents(self, input):
        return self(input)

    def embed_query(self, input):
        return self(input)

    def name(self):
        return "tfidf_local"

    @staticmethod
    def is_legacy():
        return False
