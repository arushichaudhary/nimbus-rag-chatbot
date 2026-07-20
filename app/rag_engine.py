"""
RAG Engine
----------
Fully local, no-API-key retrieval-augmented generation pipeline.

- Embeddings : sentence-transformers (all-MiniLM-L6-v2)   -> semantic search
- Generation : transformers (google/flan-t5-small)         -> answer synthesis
- Storage    : in-memory (numpy) vector store, ephemeral by design

Everything runs on CPU and needs no external API keys, making it free to
deploy on Render (Starter plan recommended for the extra RAM headroom).
"""

import re
import uuid
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-small"

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 120     # characters of overlap between chunks
TOP_K = 4                # chunks retrieved per query
MAX_CONTEXT_CHARS = 1600  # keep prompt small enough for flan-t5-small


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    embedding: np.ndarray


@dataclass
class Document:
    id: str
    title: str
    char_count: int
    chunk_count: int


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, breaking on sentence boundaries where possible."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            # start new chunk, carrying overlap from the end of the previous one
            overlap_text = current[-overlap:] if current else ""
            current = f"{overlap_text} {sentence}".strip()
    if current:
        chunks.append(current)

    # Fallback: if a single "sentence" is longer than size (e.g. no punctuation),
    # hard-split it.
    final_chunks = []
    for c in chunks:
        if len(c) <= size * 1.5:
            final_chunks.append(c)
        else:
            for i in range(0, len(c), size - overlap):
                final_chunks.append(c[i:i + size])
    return final_chunks


class RAGEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._embed_model = None
        self._gen_pipeline = None
        self.documents: Dict[str, Document] = {}
        self.chunks: List[Chunk] = []

    # ---------- lazy model loading (keeps server boot fast) ----------
    @property
    def embed_model(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        return self._embed_model

    @property
    def gen_pipeline(self):
        if self._gen_pipeline is None:
            from transformers import pipeline
            self._gen_pipeline = pipeline(
                "text2text-generation",
                model=GEN_MODEL_NAME,
                max_new_tokens=256,
            )
        return self._gen_pipeline

    # ---------- document management ----------
    def add_document(self, title: str, text: str) -> Document:
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError("No extractable text found in this document.")

        embeddings = self.embed_model.encode(pieces, normalize_embeddings=True)
        doc_id = str(uuid.uuid4())[:8]

        with self._lock:
            for piece, emb in zip(pieces, embeddings):
                self.chunks.append(
                    Chunk(id=str(uuid.uuid4())[:8], doc_id=doc_id, text=piece, embedding=emb)
                )
            doc = Document(id=doc_id, title=title, char_count=len(text), chunk_count=len(pieces))
            self.documents[doc_id] = doc
        return doc

    def list_documents(self) -> List[Document]:
        return list(self.documents.values())

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.documents:
                return False
            del self.documents[doc_id]
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        return True

    def clear(self):
        with self._lock:
            self.documents.clear()
            self.chunks.clear()

    # ---------- retrieval + generation ----------
    def retrieve(self, query: str, k: int = TOP_K) -> List[Chunk]:
        if not self.chunks:
            return []
        query_emb = self.embed_model.encode([query], normalize_embeddings=True)[0]
        sims = np.array([np.dot(query_emb, c.embedding) for c in self.chunks])
        top_idx = np.argsort(-sims)[:k]
        return [self.chunks[i] for i in top_idx if sims[i] > 0.05]

    def answer(self, query: str) -> Dict:
        if not self.chunks:
            return {
                "answer": "I don't have any documents to work with yet. Upload or paste some "
                          "content first, then ask me about it.",
                "sources": [],
            }

        retrieved = self.retrieve(query)
        if not retrieved:
            return {
                "answer": "I couldn't find anything relevant to that in the documents you've "
                          "shared. Try rephrasing, or add more source material.",
                "sources": [],
            }

        context = ""
        used = []
        for c in retrieved:
            if len(context) + len(c.text) > MAX_CONTEXT_CHARS:
                continue
            context += f"\n{c.text}"
            used.append(c)

        prompt = (
            "Answer the question using only the context provided. "
            "If the answer is not contained in the context, say you don't have enough "
            "information. Be concise.\n\n"
            f"Context:{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        result = self.gen_pipeline(prompt)[0]["generated_text"].strip()

        titles = []
        for c in used:
            t = self.documents.get(c.doc_id)
            if t and t.title not in titles:
                titles.append(t.title)

        return {"answer": result, "sources": titles}


# Singleton engine shared across requests
engine = RAGEngine()
