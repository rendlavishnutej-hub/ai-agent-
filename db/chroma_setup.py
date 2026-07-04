"""
Loads faculty profile text files into a persistent ChromaDB collection and
exposes a get_collection() helper used by the chromadb_search tool.

Uses Chroma's built-in default embedding function (all-MiniLM-L6-v2 via
onnxruntime) so no external embedding API key is required.
"""
import os
import sys

import chromadb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from db.tfidf_embedder import TfidfEmbeddingFunction


def _parse_profile(text: str, filename: str) -> dict:
    """Very small parser that pulls out Name / Research Areas / Contact / Open Slots
    as metadata, keeping the full text as the document body for embedding."""
    meta = {"source_file": filename}
    for line in text.splitlines():
        if line.startswith("Name:"):
            meta["name"] = line.split("Name:", 1)[1].strip()
        elif line.startswith("Research Areas:"):
            meta["research_areas"] = line.split("Research Areas:", 1)[1].strip()
        elif line.startswith("Contact:"):
            meta["contact"] = line.split("Contact:", 1)[1].strip()
        elif line.startswith("Open Slots:"):
            meta["open_slots"] = line.split("Open Slots:", 1)[1].strip()
    meta.setdefault("name", filename)
    meta.setdefault("research_areas", "")
    meta.setdefault("contact", "")
    meta.setdefault("open_slots", "")
    return meta


def build_or_load_collection(force_rebuild: bool = False):
    """Creates (or loads) the persistent faculty_profiles collection.

    On first run, or if force_rebuild=True, it (re)ingests every .txt file in
    faculty_data/ into the collection.
    """
    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)

    if force_rebuild:
        try:
            client.delete_collection(config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass

    embedding_fn = TfidfEmbeddingFunction()
    embedding_fn.try_load(config.CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        _ingest_profiles(collection, embedding_fn)

    return collection


def _ingest_profiles(collection, embedding_fn):
    docs, metadatas, ids = [], [], []
    for fname in sorted(os.listdir(config.FACULTY_DATA_DIR)):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(config.FACULTY_DATA_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(text)
        metadatas.append(_parse_profile(text, fname))
        ids.append(fname)

    if docs:
        # Fit (and persist) the TF-IDF vocabulary on the full corpus BEFORE
        # embedding, so query-time vectors line up with the same vocabulary.
        embedding_fn.fit(docs)
        collection.add(documents=docs, metadatas=metadatas, ids=ids)
        print(f"[chroma_setup] Ingested {len(docs)} faculty profiles into ChromaDB.")


def get_collection():
    """Convenience accessor used by tools/chromadb_search.py"""
    return build_or_load_collection(force_rebuild=False)


if __name__ == "__main__":
    # Run this file directly to (re)build the collection from scratch:
    #   python db/chroma_setup.py
    col = build_or_load_collection(force_rebuild=True)
    print(f"Collection '{config.CHROMA_COLLECTION_NAME}' now has {col.count()} documents.")
