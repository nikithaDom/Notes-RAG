"""
read_pdfs.py  —  A simple local RAG pipeline
----------------------------------------------
Functions:
  - load_index()       : loads or builds chunks, embeddings (cached), and BM25 index
  - retrieve(question) : hybrid search (embeddings + BM25 via RRF, k=60) returning top-5
  - answer(question)   : retrieves top-5 chunks, calls Gemini, returns (answer_text, sources)

Run interactively:
    python read_pdfs.py
"""

import os
import re
import json
# pyrefly: ignore[missing-import]
import numpy as np
from pathlib import Path
# pyrefly: ignore[missing-import]
from dotenv import load_dotenv                          # read .env file
# pyrefly: ignore[missing-import]
from pypdf import PdfReader                             # open PDFs
# pyrefly: ignore[missing-import]
from sentence_transformers import SentenceTransformer   # local embeddings
# pyrefly: ignore[missing-import]
from rank_bm25 import BM25Okapi                         # BM25 keyword search
# pyrefly: ignore[missing-import]
from google import genai                                # Gemini API client
# pyrefly: ignore[missing-import]
from google.genai import types


# ── Settings ──────────────────────────────────────────────────────────────────
load_dotenv()

DATA_DIR     = Path("data")
CACHE_DIR    = Path("scratch/embed_cache")
CHUNK_SIZE   = 400
OVERLAP      = 50
TOP_K        = 5
RRF_K        = 60
EMBED_MODEL  = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "this", "that",
    "it", "its", "i", "we", "you", "he", "she", "they", "what", "which",
    "who", "how", "when", "where", "not", "no", "if", "as", "so", "then",
    "than", "into", "about", "can", "each", "their", "there", "any",
}

# Module-level state populated by load_index()
_embedder         = None
_all_chunks       = None
_chunk_embeddings = None
_bm25             = None


# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text, filename, page_num,
               chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split text into overlapping word chunks with source metadata."""
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        chunk_str = " ".join(words[start : start + chunk_size])
        chunks.append({
            "text"      : chunk_str,
            "filename"  : filename,
            "page"      : page_num,
            "chunk_idx" : len(chunks),
        })
        start += chunk_size - overlap
    return chunks


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split, and remove stop-words."""
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [w for w in clean.split() if w and w not in STOP_WORDS]


def get_embedder():
    """Return the cached SentenceTransformer embedder, loading it once if needed."""
    global _embedder
    if _embedder is None:
        print("Loading embedding model...")
        _embedder = SentenceTransformer(EMBED_MODEL)
        print(f"Model ready: {EMBED_MODEL}\n")
    return _embedder


# ── Core API: load_index, retrieve, answer ────────────────────────────────────
def load_index(force_rebuild: bool = False):
    """
    Load the embedding model, chunks, embeddings (from disk cache if present),
    and BM25 index. Returns (all_chunks, chunk_embeddings, bm25).
    """
    global _all_chunks, _chunk_embeddings, _bm25

    embedder = get_embedder()

    tag         = f"{CHUNK_SIZE}_{OVERLAP}"
    chunks_path = CACHE_DIR / f"chunks_{tag}.json"
    emb_path    = CACHE_DIR / f"embeddings_{tag}.npy"

    if not force_rebuild and chunks_path.exists() and emb_path.exists():
        print(f"Loading cached chunks and embeddings from {CACHE_DIR}...")
        _all_chunks       = json.loads(chunks_path.read_text(encoding="utf-8"))
        _chunk_embeddings = np.load(str(emb_path))
        print(f"Loaded {len(_all_chunks)} chunks from cache.\n")
    else:
        pdf_files = sorted(DATA_DIR.glob("*.pdf"))
        if not pdf_files:
            raise SystemExit("No PDF files found in the 'data' folder.")

        print(f"Found {len(pdf_files)} PDF(s). Loading and chunking...")
        _all_chunks = []
        for pdf_path in pdf_files:
            reader = PdfReader(pdf_path)
            for page_num, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text()
                if not raw_text or not raw_text.strip():
                    continue
                _all_chunks.extend(chunk_text(raw_text, pdf_path.name, page_num))

        print(f"Chunking done: {len(_all_chunks)} chunks.")
        print("Embedding all chunks (one-time setup)...")
        _chunk_embeddings = embedder.encode(
            [c["text"] for c in _all_chunks],
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        chunks_path.write_text(
            json.dumps(_all_chunks, ensure_ascii=False), encoding="utf-8"
        )
        np.save(str(emb_path), _chunk_embeddings)
        print(f"Saved cache to {CACHE_DIR}.\n")

    _bm25 = BM25Okapi([tokenize(c["text"]) for c in _all_chunks])
    return _all_chunks, _chunk_embeddings, _bm25


def retrieve(question: str, top_k: int = TOP_K, rrf_k: int = RRF_K, index=None):
    """
    Retrieve the top_k chunks for a question using hybrid search
    (embedding cosine similarity + BM25 combined via Reciprocal Rank Fusion).
    Returns a list of (chunk_dict, rrf_score) tuples.
    """
    if index is not None:
        chunks, embeddings, bm25 = index
    else:
        if _all_chunks is None or _chunk_embeddings is None or _bm25 is None:
            load_index()
        chunks, embeddings, bm25 = _all_chunks, _chunk_embeddings, _bm25

    embedder     = get_embedder()
    q_vec        = embedder.encode(question, convert_to_numpy=True)
    embed_scores = [
        cosine_similarity(q_vec, embeddings[i])
        for i in range(len(chunks))
    ]
    embed_ranked = sorted(
        range(len(chunks)), key=lambda i: embed_scores[i], reverse=True
    )

    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_ranked = sorted(
        range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True
    )

    rrf_scores = {}
    for rank, idx in enumerate(embed_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
    return [(chunks[i], rrf_scores[i]) for i in ranked[:top_k]]


def build_prompt(question: str, results) -> str:
    """Assemble the grounded prompt from the retrieved chunks and question."""
    context_block = ""
    for rank, (chunk, score) in enumerate(results, start=1):
        context_block += (
            f"[Source {rank}] File: {chunk['filename']} | Page: {chunk['page']}\n"
            f"{chunk['text']}\n\n"
        )

    return f"""You are a study assistant. Answer the question using ONLY the context below.
- Cite each source as (File: <filename>, Page: <page>) after each relevant sentence.
- If the context only partly answers the question, give what it supports and clearly state what is missing.
- Say "I don't know based on these notes." only if the context has nothing relevant.
- Do not use any outside knowledge.

CONTEXT:
{context_block}
QUESTION: {question}

ANSWER:"""


def generate(prompt: str, temperature: float | None = None) -> str:
    """Send the prompt to Gemini and return the response text."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit(
            "ERROR: Add your Gemini API key to the .env file.\n"
            "  Open .env and replace 'your_api_key_here' with your real key."
        )
    client = genai.Client(api_key=api_key)
    config = (
        types.GenerateContentConfig(temperature=temperature)
        if temperature is not None
        else None
    )
    response = client.models.generate_content(
        model    = GEMINI_MODEL,
        contents = prompt,
        config   = config,
    )
    return (response.text or "").strip()


def answer(question: str, top_k: int = TOP_K, index=None):
    """
    Retrieve top-k chunks with hybrid search, generate an answer with Gemini,
    and return (answer_text, sources) where sources is [(filename, page, text), ...].
    """
    results     = retrieve(question, top_k=top_k, index=index)
    prompt      = build_prompt(question, results)
    answer_text = generate(prompt)
    sources     = [
        (chunk["filename"], chunk["page"], chunk["text"])
        for chunk, _ in results
    ]
    return answer_text, sources


# ── Interactive CLI ───────────────────────────────────────────────────────────
def main():
    load_index()

    print("=" * 70)
    print("  NOTES RAG  —  ask questions about your PDFs  (type 'quit' to exit)")
    print("=" * 70)

    while True:
        question = input("\nYour question: ").strip()

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        print("\nSearching notes and asking Gemini...\n")
        answer_text, sources = answer(question)

        print("-" * 70)
        print("ANSWER:")
        print(answer_text)

        print("\nSOURCES RETRIEVED:")
        for rank, (filename, page, _) in enumerate(sources, start=1):
            print(f"  [{rank}] {filename}  |  Page {page}")
        print("-" * 70)


if __name__ == "__main__":
    main()
