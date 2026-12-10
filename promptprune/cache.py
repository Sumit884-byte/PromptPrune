"""Semantic cache: Chroma vector store + an entity guard against false hits.

A hit requires (1) the same model, system prompt and output mode, (2) cosine
similarity above the threshold and (3) the same numbers and proper nouns in the
prompt. (3) stops "capital of Austria" from being answered with the cached
"capital of Australia", which embeddings alone rate as near-identical.
"""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass

import numpy as np

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_STOP = {"what", "which", "who", "how", "why", "when", "where", "the", "a", "an", "in", "is", "of", "please",
         "can", "could", "give", "tell", "write", "explain", "name", "return", "extract", "summarize", "i", "me",
         "do", "does", "you", "and", "to", "for", "on", "it", "its", "this", "that", "be", "are", "was", "from"}


def entities(text: str) -> frozenset[str]:
    """Numbers plus capitalised words that are not sentence starters or question words."""
    out = set(_NUM.findall(text))
    for m in _WORD.finditer(text):
        w = m.group(0)
        if not w[0].isupper() or w.lower() in _STOP:
            continue
        prev = text[: m.start()].rstrip()
        sentence_start = (not prev) or prev[-1] in ".?!:\n"
        # Skip ordinary capitalised sentence starters ("Summarize", "Convert");
        # keep acronyms and mid-sentence proper nouns.
        if sentence_start and not w.isupper():
            continue
        out.add(w.lower())
    return frozenset(out)


def context_key(model: str, system: str, json_mode: bool) -> str:
    return hashlib.sha256(f"{model}\x00{system}\x00{json_mode}".encode()).hexdigest()[:24]


@dataclass
class CacheHit:
    answer: str
    similarity: float
    cached_prompt: str
    saved_tokens: int  # tokens the original upstream call used (in + out)
    saved_out: int     # of which output tokens
    saved_class: str   # size class of the model that produced the cached answer


class MemoryCache:
    """Same interface as SemanticCache, kept in process memory (numpy cosine search).
    Used on serverless hosts where Chroma is too large and the disk is not persistent."""

    def __init__(self, threshold: float, ttl_s: int):
        self.threshold, self.ttl_s = threshold, ttl_s
        self.rows: list[dict] = []
        self.mat = np.zeros((0, 0), np.float32)
        self.guard_blocks = 0

    def lookup(self, vec, prompt: str, key: str) -> CacheHit | None:
        if not self.rows:
            return None
        v = np.asarray(vec, np.float32)
        v /= np.linalg.norm(v) or 1.0
        sims = self.mat @ v
        now = time.time()
        ents = entities(prompt)
        for i in np.argsort(-sims)[:5]:
            r = self.rows[i]
            if sims[i] < self.threshold:
                break
            if r["key"] != key or r["expires"] < now:
                continue
            if entities(r["prompt"]) != ents:
                self.guard_blocks += 1
                continue
            return CacheHit(r["answer"], float(sims[i]), r["prompt"], r["tokens"], r["tokens_out"], r["cls"])
        return None

    def store(self, vec, prompt: str, key: str, answer: str, tokens: int, tokens_out: int, cls: str) -> None:
        v = np.asarray(vec, np.float32)
        v /= np.linalg.norm(v) or 1.0
        self.mat = v[None, :] if not self.rows else np.vstack([self.mat, v[None, :]])
        self.rows.append({"prompt": prompt, "key": key, "answer": answer, "tokens": tokens, "tokens_out": tokens_out,
                          "cls": cls, "expires": time.time() + self.ttl_s})

    def clear(self) -> None:
        self.rows, self.mat = [], np.zeros((0, 0), np.float32)


def make_cache(backend: str, path: str, threshold: float, ttl_s: int):
    if backend in ("auto", "chroma"):
        try:
            return SemanticCache(path, threshold, ttl_s)
        except ImportError:
            if backend == "chroma":
                raise
    return MemoryCache(threshold, ttl_s)


class SemanticCache:
    def __init__(self, path: str, threshold: float, ttl_s: int, collection: str = "prompts"):
        import chromadb

        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.guard_blocks = 0

    def lookup(self, vec: list[float], prompt: str, key: str) -> CacheHit | None:
        if self.col.count() == 0:
            return None
        now = time.time()
        res = self.col.query(query_embeddings=[vec], n_results=5,
                             where={"$and": [{"key": key}, {"expires": {"$gt": now}}]},
                             include=["metadatas", "distances", "documents"])
        if not res["ids"] or not res["ids"][0]:
            return None
        ents = entities(prompt)
        for dist, meta, doc in zip(res["distances"][0], res["metadatas"][0], res["documents"][0]):
            sim = 1.0 - dist
            if sim < self.threshold:
                break
            if entities(doc) != ents:
                self.guard_blocks += 1
                continue
            return CacheHit(meta["answer"], sim, doc, int(meta["tokens"]), int(meta.get("tokens_out", 0)), meta["cls"])
        return None

    def store(self, vec: list[float], prompt: str, key: str, answer: str, tokens: int, tokens_out: int,
              cls: str) -> None:
        self.col.add(ids=[uuid.uuid4().hex], embeddings=[vec], documents=[prompt],
                     metadatas=[{"key": key, "answer": answer, "tokens": tokens, "tokens_out": tokens_out, "cls": cls,
                                 "expires": time.time() + self.ttl_s}])

    def clear(self) -> None:
        name = self.col.name
        self.client.delete_collection(name)
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

