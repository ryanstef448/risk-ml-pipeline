"""Retrieval-augmented generation over the methodology docs.

Chunking   markdown split on headings, then packed into ~chunk_chars windows with overlap;
           each chunk keeps its heading path so citations are human-readable.
Embedding  provider-specific (hashing TF-IDF offline; Gemini / Vertex text embeddings online).
Store      a small NumPy cosine-similarity index persisted to .npz with a manifest. It is
           rebuilt automatically when the docs or the embedding model change.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from riskpipe.genai.llm import LLMClient


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str


def chunk_markdown(path: Path, chunk_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^(#{1,3} .+)$", text)
    chunks: list[Chunk] = []
    heading = path.stem.replace("_", " ").title()
    buf_heading, body = heading, ""
    pairs = []
    for part in sections:
        if re.match(r"^#{1,3} ", part):
            if body.strip():
                pairs.append((buf_heading, body.strip()))
            buf_heading, body = part.lstrip("# ").strip(), ""
        else:
            body += part
    if body.strip():
        pairs.append((buf_heading, body.strip()))
    for heading, body in pairs:
        start = 0
        while start < len(body):
            piece = body[start:start + chunk_chars]
            chunks.append(Chunk(f"{path.stem}#{len(chunks) + 1}", path.name, heading, piece.strip()))
            if start + chunk_chars >= len(body):
                break
            start += chunk_chars - overlap
    return chunks


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedding_model: str, docs_hash: str):
        self.chunks, self.embeddings = chunks, embeddings
        self.embedding_model, self.docs_hash = embedding_model, docs_hash

    @staticmethod
    def docs_fingerprint(docs_dir: Path) -> str:
        h = hashlib.sha256()
        for p in sorted(docs_dir.glob("*.md")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        return h.hexdigest()[:16]

    @classmethod
    def build(cls, docs_dir: Path, client: LLMClient, chunk_chars: int, overlap: int) -> VectorIndex:
        chunks = [c for p in sorted(docs_dir.glob("*.md")) for c in chunk_markdown(p, chunk_chars, overlap)]
        if not chunks:
            raise FileNotFoundError(f"no markdown documents in {docs_dir}")
        texts = [f"{c.heading}\n{c.text}" for c in chunks]
        if hasattr(client, "fit_corpus"):
            client.fit_corpus(texts)
        emb = client.embed(texts)
        return cls(chunks, emb, client.embedding_model, cls.docs_fingerprint(docs_dir))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=self.embeddings)
        path.with_suffix(".json").write_text(json.dumps({
            "embedding_model": self.embedding_model, "docs_hash": self.docs_hash,
            "chunks": [asdict(c) for c in self.chunks]}, indent=1))

    @classmethod
    def load(cls, path: Path, client: LLMClient | None = None) -> VectorIndex:
        meta = json.loads(path.with_suffix(".json").read_text())
        emb = np.load(path)["embeddings"]
        chunks = [Chunk(**c) for c in meta["chunks"]]
        if client is not None and hasattr(client, "fit_corpus"):
            client.fit_corpus([f"{c.heading}\n{c.text}" for c in chunks])
        return cls(chunks, emb, meta["embedding_model"], meta["docs_hash"])

    @classmethod
    def load_or_build(cls, docs_dir: Path, path: Path, client: LLMClient, chunk_chars: int,
                      overlap: int) -> VectorIndex:
        if path.exists() and path.with_suffix(".json").exists():
            idx = cls.load(path, client)
            if idx.embedding_model == client.embedding_model and idx.docs_hash == cls.docs_fingerprint(docs_dir):
                return idx
        idx = cls.build(docs_dir, client, chunk_chars, overlap)
        idx.save(path)
        return idx

    def search(self, query: str, client: LLMClient, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q = client.embed([query])[0]
        scores = self.embeddings @ q
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]
