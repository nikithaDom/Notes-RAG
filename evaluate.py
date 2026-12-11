"""
evaluate.py
-----------
Loads scratch/test_set.json (actually plain-text format), runs every question
through the same retrieval + generation pipeline as read_pdfs.py, then:

  1. Prints retrieval hit rate — was the correct page in the top-3 chunks?
  2. Prints each generated answer next to the expected answer for hand-grading.
  3. Saves a full results report to: scratch/eval_results.txt

Run:
    cd "C:\\Users\\anil\\OneDrive\\Desktop\\notes-rag"
    python evaluate.py
"""

import os
import re
import sys
import time
import json
# pyrefly: ignore[missing-import]
import numpy as np
from pathlib import Path
from datetime import datetime
# pyrefly: ignore[missing-import]
from dotenv import load_dotenv
# pyrefly: ignore[missing-import]
from pypdf import PdfReader
# pyrefly: ignore[missing-import]
from sentence_transformers import SentenceTransformer
# pyrefly: ignore[missing-import]
from google import genai
# pyrefly: ignore[missing-import]
from google.genai import errors as genai_errors
# pyrefly: ignore[missing-import]
from rank_bm25 import BM25Okapi


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Configuration
# ══════════════════════════════════════════════════════════════════════════════
CHUNK_SIZE    = 400
OVERLAP       = 50
TOP_K         = 5
EMBED_MODEL   = "all-MiniLM-L6-v2"
GEMINI_MODEL  = "gemini-3.5-flash-lite"    # switched: 3.6-flash hit daily quota (20 req/day free tier)

TEST_FILE     = Path("scratch/test_set.txt")
OUTPUT_FILE   = Path("scratch/eval_results.txt")
RESULTS_JSON  = Path("scratch/results.json")   # incremental save — one entry per question
DATA_DIR      = Path("archive/dlco")

INTER_Q_DELAY = 14      # seconds between questions → stays under 5 req/min
RETRY_BUFFER  = 2       # extra seconds added on top of the suggested retry delay
RRF_K         = 60      # constant for Reciprocal Rank Fusion

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "this", "that",
    "it", "its", "i", "we", "you", "he", "she", "they", "what", "which",
    "who", "how", "when", "where", "not", "no", "if", "as", "so", "then",
    "than", "into", "about", "can", "each", "their", "there", "any",
}


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Load API key
# ══════════════════════════════════════════════════════════════════════════════
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
    raise SystemExit("ERROR: Set GEMINI_API_KEY in your .env file.")


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Parse the test set
#
# The file uses this plain-text format per question:
#   <N>.  <question text>
#   Answer: <expected answer>
#   Source: <source description, e.g. "Unit 3 Part 2, p. 14">
#
# We extract:
#   - question  : what to ask the RAG system
#   - answer    : the expected correct answer (for hand-grading)
#   - pages     : list of page numbers that count as a retrieval hit
#   - source_raw: the original source string (shown in the report)
# ══════════════════════════════════════════════════════════════════════════════
def parse_test_set(path: Path) -> list[dict]:
    """
    Read the plain-text test file and return a list of test-case dicts.
    Each dict has keys: id, question, answer, source_raw, pages.
    """
    raw = path.read_text(encoding="utf-8")

    # Split on blank lines — each block is one test case
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]

    test_cases = []
    for block in blocks:
        lines = block.splitlines()

        # ── Question: collect lines until Answer:/Source:/Expected_phrase:, strip tags/numbers ──
        question_parts = []
        i = 0
        while i < len(lines):
            l = lines[i].strip()
            if (
                l.startswith("Answer:")
                or l.startswith("Source:")
                or l.lower().startswith("expected_phrase:")
            ):
                break
            # Remove leading "N. " number
            l = re.sub(r"^\d+\.\s*", "", l)
            # Remove any [bracketed tag] anywhere in the line
            l = re.sub(r"\[.*?\]\s*", "", l).strip()
            if l:
                question_parts.append(l)
            i += 1

        question = " ".join(question_parts).strip()

        # ── Expected answer, source, and expected_phrase ──────────────────────
        answer_lines    = []
        source_raw      = "not specified"
        expected_phrase = ""
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("Answer:"):
                answer_lines.append(stripped[len("Answer:"):].strip())
            elif stripped.startswith("Source:"):
                source_raw = stripped[len("Source:"):].strip()
            elif stripped.lower().startswith("expected_phrase:"):
                val = stripped.split(":", 1)[1].strip()
                if val.lower() != "none":
                    expected_phrase = val

        expected_answer = " ".join(answer_lines).strip()

        # ── Extract page numbers from the source string ───────────────────────
        # Matches "p. 14", "p.14", "p. 11", "(p. 15)"
        pages = [int(m) for m in re.findall(r"p\.?\s*(\d+)", source_raw)]

        test_cases.append({
            "id"              : len(test_cases) + 1,
            "question"        : question,
            "answer"          : expected_answer,
            "source_raw"      : source_raw,
            "pages"           : pages,
            "expected_phrase" : expected_phrase,
        })

    return test_cases


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — Build the chunk index (same logic as read_pdfs.py)
# ══════════════════════════════════════════════════════════════════════════════
def chunk_text(text, filename, page_num):
    words, chunks, start = text.split(), [], 0
    while start < len(words):
        chunks.append({
            "text"     : " ".join(words[start : start + CHUNK_SIZE]),
            "filename" : filename,
            "page"     : page_num,
        })
        start += CHUNK_SIZE - OVERLAP
    return chunks

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def build_index(data_dir: Path, embedder: SentenceTransformer):
    all_chunks = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text()
            if raw and raw.strip():
                all_chunks.extend(chunk_text(raw, pdf_path.name, page_num))

    embeddings = embedder.encode(
        [c["text"] for c in all_chunks],
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return all_chunks, embeddings


# ══════════════════════════════════════════════════════════════════════════════
# PART 5 — Retrieval
# ══════════════════════════════════════════════════════════════════════════════
def retrieve(query, all_chunks, embeddings, embedder, top_k=TOP_K):
    q_vec  = embedder.encode(query, convert_to_numpy=True)
    scores = [cosine_similarity(q_vec, embeddings[i]) for i in range(len(all_chunks))]
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [(all_chunks[i], scores[i]) for i in ranked[:top_k]]


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split, and remove stop-words."""
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [w for w in clean.split() if w and w not in STOP_WORDS]


def build_bm25(all_chunks):
    """Build a BM25Okapi index over tokenized chunks."""
    corpus = [tokenize(c["text"]) for c in all_chunks]
    return BM25Okapi(corpus)


def retrieve_bm25(query, all_chunks, bm25, top_k=TOP_K):
    """Score chunks with BM25 and return the top_k."""
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [(all_chunks[i], float(scores[i])) for i in ranked[:top_k]]


def retrieve_hybrid(query, all_chunks, embeddings, embedder, bm25,
                    top_k=TOP_K, rrf_k=RRF_K):
    """Combine embedding ranking and BM25 ranking using Reciprocal Rank Fusion."""
    q_vec = embedder.encode(query, convert_to_numpy=True)
    embed_scores = [cosine_similarity(q_vec, embeddings[i]) for i in range(len(all_chunks))]
    embed_ranked = sorted(range(len(all_chunks)), key=lambda i: embed_scores[i], reverse=True)

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranked = sorted(range(len(all_chunks)), key=lambda i: bm25_scores[i], reverse=True)

    rrf_scores = {}
    for rank, idx in enumerate(embed_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
    return [(all_chunks[i], rrf_scores[i]) for i in ranked[:top_k]]


# ══════════════════════════════════════════════════════════════════════════════
# PART 6 — Retrieval hit check
#
# A "hit" means: at least one of the retrieved chunks contains the
# expected_phrase (case-insensitive).
# ══════════════════════════════════════════════════════════════════════════════
def is_hit(results, expected_phrase):
    if not expected_phrase:
        return None                         # unanswerable — skip hit counting
    needle = expected_phrase.lower()
    return any(needle in chunk["text"].lower() for chunk, _ in results)


# ══════════════════════════════════════════════════════════════════════════════
# PART 7 — Prompt builder + Gemini call (same as read_pdfs.py)
# ══════════════════════════════════════════════════════════════════════════════
def build_prompt(question, results):
    context_block = ""
    for rank, (chunk, score) in enumerate(results, start=1):
        context_block += (
            f"[Source {rank}] File: {chunk['filename']} | Page: {chunk['page']}\n"
            f"{chunk['text']}\n\n"
        )
    return (
        "You are a study assistant. Answer the question using ONLY the context below.\n"
        "- Cite each source as (File: <filename>, Page: <page>) after each relevant sentence.\n"
        "- If the context only partly answers the question, give what it supports and clearly state what is missing.\n"
        '- Say "I don\'t know based on these notes." only if the context has nothing relevant.\n'
        "- Do not use any outside knowledge.\n\n"
        f"CONTEXT:\n{context_block}"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )

def generate(prompt, api_key):
    """
    Call Gemini with automatic 429 retry.

    Distinguishes two kinds of 429:
      - Per-minute rate limit  -> wait the suggested delay + RETRY_BUFFER, retry once.
      - Daily quota exhausted  -> print a clear message and exit immediately.
    """
    client = genai.Client(api_key=api_key)

    for attempt in (1, 2):
        try:
            response = client.models.generate_content(
                model    = GEMINI_MODEL,
                contents = prompt,
            )
            return response.text.strip()

        except Exception as exc:
            err_str = str(exc)

            # ── Only handle 429; re-raise everything else ─────────────────────
            if "429" not in err_str and "RESOURCE_EXHAUSTED" not in err_str:
                raise

            # ── Daily quota exhausted -> exit cleanly ─────────────────────────
            if "per day" in err_str.lower() or "per_day" in err_str.lower():
                raise SystemExit(
                    "\nDAILY QUOTA EXHAUSTED for model: " + GEMINI_MODEL + "\n"
                    "Results saved so far: " + str(RESULTS_JSON) + "\n"
                    "Options:\n"
                    "  1. Wait until tomorrow (free tier resets at midnight UTC).\n"
                    "  2. Change GEMINI_MODEL in evaluate.py to another working model.\n"
                    "  3. Re-run -- already-answered questions will be skipped.\n"
                )

            # ── Per-minute rate limit -> retry once after suggested delay ──────
            if attempt == 2:
                raise

            delay_match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+)s['\"]", err_str)
            wait_secs   = int(delay_match.group(1)) if delay_match else 60
            total_wait  = wait_secs + RETRY_BUFFER

            print(f"\n    [429] Rate limited. Waiting {total_wait}s before retry...",
                  flush=True)
            time.sleep(total_wait)


# ══════════════════════════════════════════════════════════════════════════════
# PART 8 — Format and save the results report
#
# The report has three sections:
#   A. Summary: hit rate and timestamp
#   B. Per-question detail: question / retrieved sources / generated answer /
#      expected answer — everything you need to grade by hand
#   C. Unanswerable questions listed separately
# ══════════════════════════════════════════════════════════════════════════════
def format_report(test_cases, row_results, hit_rate, total_answerable):
    lines = []
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append("=" * 72)
    lines.append("  RAG EVALUATION REPORT")
    lines.append(f"  Generated: {ts}")
    lines.append("=" * 72)
    lines.append("")
    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append(f"  Total questions    : {len(test_cases)}")
    lines.append(f"  Answerable (w/ src): {total_answerable}")
    lines.append(f"  Retrieval hit rate : {hit_rate:.1%}  "
                 f"({sum(r['hit'] for r in row_results if r['hit'] is not None)}"
                 f" / {total_answerable} matched expected phrase in top-{TOP_K})")
    lines.append("")
    lines.append("=" * 72)
    lines.append("  PER-QUESTION RESULTS  (grade the 'Generated' column by hand)")
    lines.append("=" * 72)

    for r in row_results:
        tc = r["test_case"]
        lines.append("")
        lines.append(f"Q{tc['id']:02d}. {tc['question']}")
        lines.append(f"  Expected source : {tc['source_raw']}")

        # Retrieved chunks
        lines.append("  Retrieved chunks:")
        needle = tc["expected_phrase"].lower() if tc["expected_phrase"] else ""
        for rank, (chunk, score) in enumerate(r["results"], start=1):
            hit_marker = ""
            if needle and needle in chunk["text"].lower():
                hit_marker = "  << HIT"
            lines.append(f"    [{rank}] {chunk['filename']}  Page {chunk['page']}"
                         f"  sim={score:.3f}{hit_marker}")

        # Hit/miss label
        if r["hit"] is None:
            lines.append("  Retrieval       : N/A (unanswerable question)")
        elif r["hit"]:
            lines.append("  Retrieval       : HIT")
        else:
            lines.append("  Retrieval       : MISS")

        lines.append("")
        lines.append("  Generated answer:")
        for line in r["generated"].splitlines():
            lines.append(f"    {line}")
        lines.append("")
        lines.append("  Expected answer:")
        lines.append(f"    {tc['answer']}")
        lines.append("")
        lines.append("  [ ] Correct   [ ] Partially correct   [ ] Wrong")
        lines.append("-" * 72)

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# PART 9 — Incremental JSON helpers
#
# results.json holds a list of completed result objects.
# Each entry stores the question id, hit flag, generated answer, and sources.
# We load it at startup and skip any question id already present.
# After each question we append the new result and overwrite the file.
# This means a crash or keyboard interrupt loses at most one question.
# ══════════════════════════════════════════════════════════════════════════════
def load_saved_results(path: Path) -> dict:
    """Return a dict mapping question id → saved result, or {} if file missing."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {entry["id"]: entry for entry in data}
    except (json.JSONDecodeError, KeyError):
        return {}

def save_results(path: Path, saved: dict) -> None:
    """Write all saved results (sorted by id) to the JSON file."""
    ordered = sorted(saved.values(), key=lambda e: e["id"])
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False),
                    encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# CHUNK-SIZE EXPERIMENT
#
# Run with:  python evaluate.py --chunk-experiment
#
# For each (chunk_size, overlap) pair:
#   1. Check whether a cache file already exists for that setting.
#      If yes, load chunks + embeddings from disk — no recomputation needed.
#      If no, build them fresh and save to disk for next time.
#   2. Run top-5 retrieval on every answerable question.
#   3. Print hit rate in a side-by-side table.
#
# Cache files live in scratch/eval_cache/ and are named
#   chunks_<size>_<overlap>.json   — the chunk metadata (text, filename, page)
#   embeddings_<size>_<overlap>.npy — the embedding matrix (float32, numpy)
# ══════════════════════════════════════════════════════════════════════════════
CACHE_DIR = Path("scratch/eval_cache")

EXPERIMENT_SETTINGS = [
    # (chunk_size, overlap)   overlap ≈ 15% of chunk_size
    (200,  30),
    (400,  60),
    (600,  90),
]


def _cache_paths(size: int, overlap: int):
    """Return (chunks_json_path, embeddings_npy_path) for a given setting."""
    tag = f"{size}_{overlap}"
    return (
        CACHE_DIR / f"chunks_{tag}.json",
        CACHE_DIR / f"embeddings_{tag}.npy",
    )


def _build_chunks_for(size: int, overlap: int) -> list[dict]:
    """Chunk all PDFs with the given size and overlap."""
    result = []
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text()
            if not raw or not raw.strip():
                continue
            words = raw.split()
            start = 0
            chunk_idx = 0
            while start < len(words):
                result.append({
                    "text"      : " ".join(words[start : start + size]),
                    "filename"  : pdf_path.name,
                    "page"      : page_num,
                    "chunk_idx" : chunk_idx,
                })
                start += size - overlap
                chunk_idx += 1
    return result


def _load_or_build(size: int, overlap: int, embedder: SentenceTransformer):
    """
    Return (chunks, embeddings) for this setting.
    Load from cache if available; otherwise build, embed, and save.
    """
    chunks_path, emb_path = _cache_paths(size, overlap)

    if chunks_path.exists() and emb_path.exists():
        print(f"    Cache hit  — loading from {chunks_path.name} + {emb_path.name}")
        chunks     = json.loads(chunks_path.read_text(encoding="utf-8"))
        embeddings = np.load(str(emb_path))
        return chunks, embeddings

    print(f"    Cache miss — building chunks (size={size}, overlap={overlap})...")
    chunks = _build_chunks_for(size, overlap)
    print(f"    {len(chunks)} chunks built. Embedding...")
    embeddings = embedder.encode(
        [c["text"] for c in chunks],
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(str(emb_path), embeddings)
    print(f"    Saved to cache.")

    return chunks, embeddings


def chunk_experiment():
    EVAL_K = 5      # fixed top-k for the experiment

    # ── Step 1: Parse test set ────────────────────────────────────────────────
    print(f"Loading test set from {TEST_FILE}...")
    test_cases    = parse_test_set(TEST_FILE)
    answerable    = [tc for tc in test_cases if tc["expected_phrase"]]
    total_qs      = len(test_cases)
    total_ans     = len(answerable)
    print(f"  {total_qs} total, {total_ans} answerable.\n")

    # ── Step 2: Load embedding model once ─────────────────────────────────────
    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"  Model ready: {EMBED_MODEL}\n")

    # ── Step 3: For each setting, load/build index and measure hit rate ────────
    results = []     # list of (size, overlap, hits, total_ans)

    for size, overlap in EXPERIMENT_SETTINGS:
        print(f"  Setting: chunk_size={size}, overlap={overlap}")
        chunks, embeddings = _load_or_build(size, overlap, embedder)

        hits = 0
        for tc in answerable:
            q_vec  = embedder.encode(tc["question"], convert_to_numpy=True)
            scores = [cosine_similarity(q_vec, embeddings[i])
                      for i in range(len(chunks))]
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            top_k_chunks = [(chunks[i], scores[i]) for i in ranked[:EVAL_K]]
            if is_hit(top_k_chunks, tc["expected_phrase"]):
                hits += 1

        rate = hits / total_ans if total_ans else 0.0
        results.append((size, overlap, hits, rate))
        print(f"    Hit rate @ top-{EVAL_K}: {rate:.1%}  ({hits}/{total_ans})\n")

    # ── Step 4: Print summary table ───────────────────────────────────────────
    print("=" * 55)
    print(f"  CHUNK-SIZE EXPERIMENT  (top-k={EVAL_K}, {total_ans} answerable Qs)")
    print(f"  {'chunk_size':<12}  {'overlap':<10}  {'# chunks':<10}  {'hit rate':>10}")
    print("-" * 55)

    # Also show chunk counts
    for (size, overlap), (_, _, hits, rate) in zip(
        EXPERIMENT_SETTINGS, [(s, o, h, r) for s, o, h, r in results]
    ):
        chunks_path, _ = _cache_paths(size, overlap)
        if chunks_path.exists():
            n = len(json.loads(chunks_path.read_text(encoding="utf-8")))
        else:
            n = "?"
        print(f"  {size:<12}  {overlap:<10}  {n!s:<10}  {rate:>9.1%}")

    print("=" * 55)
    best = max(results, key=lambda r: r[3])
    print(f"\n  Best setting: chunk_size={best[0]}, overlap={best[1]}"
          f"  ({best[3]:.1%})")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL-ONLY MODE
#
# Run with:  python evaluate.py --retrieval-only
#
# Skips every Gemini API call.  For each answerable question it retrieves
# chunks at top-k = 3 AND top-k = 5, checks whether the correct page appears,
# then prints both hit rates side by side.
#
# Useful for:
#   - Diagnosing retrieval quality without spending API quota.
#   - Comparing whether a larger k meaningfully improves coverage.
# ══════════════════════════════════════════════════════════════════════════════
def retrieval_only():
    # ── Step 1: Parse test set ────────────────────────────────────────────────
    print(f"Loading test set from {TEST_FILE}...")
    test_cases = parse_test_set(TEST_FILE)
    total_qs   = len(test_cases)
    print(f"  {total_qs} test cases loaded.\n")

    # ── Step 2: Load embedding model ─────────────────────────────────────────
    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"  Model ready: {EMBED_MODEL}\n")

    # ── Step 3: Build chunk index + BM25 index ───────────────────────────────
    print("Building chunk and BM25 indexes from PDFs...")
    all_chunks, embeddings = build_index(DATA_DIR, embedder)
    bm25 = build_bm25(all_chunks)
    print(f"  {len(all_chunks)} chunks indexed.\n")

    # ── Step 4: Run top-5 phrase-based retrieval for all 3 modes ─────────────
    MODES  = ("Embeddings", "BM25", "Hybrid")
    hits   = {m: 0 for m in MODES}
    misses = {m: [] for m in MODES}
    total  = 0

    print("=" * 72)
    print(f"  RETRIEVAL-ONLY  (top-5 phrase-based, {total_qs} questions, RRF k={RRF_K})")
    print(f"  {'Q':<7}  {'Embed':>6}  {'BM25':>6}  {'Hybrid':>6}  Expected phrase")
    print("-" * 72)

    for idx, tc in enumerate(test_cases, start=1):
        if not tc["expected_phrase"]:
            print(f"  Q{idx:02d}/{total_qs}  {'N/A':>6}  {'N/A':>6}  {'N/A':>6}  (unanswerable)")
            continue

        total += 1
        phrase = tc["expected_phrase"]

        res_embed  = retrieve(tc["question"], all_chunks, embeddings, embedder, top_k=5)
        res_bm25   = retrieve_bm25(tc["question"], all_chunks, bm25, top_k=5)
        res_hybrid = retrieve_hybrid(tc["question"], all_chunks, embeddings, embedder, bm25, top_k=5)

        mode_results = {
            "Embeddings": is_hit(res_embed, phrase),
            "BM25":       is_hit(res_bm25, phrase),
            "Hybrid":     is_hit(res_hybrid, phrase),
        }

        for m, ok in mode_results.items():
            if ok:
                hits[m] += 1
            else:
                misses[m].append(tc)

        labels = {m: ("HIT " if ok else "MISS") for m, ok in mode_results.items()}
        print(f"  Q{idx:02d}/{total_qs}  "
              f"{labels['Embeddings']:>6}  "
              f"{labels['BM25']:>6}  "
              f"{labels['Hybrid']:>6}  "
              f"{phrase}")

    # ── Step 5: Print summary and missed questions for each mode ──────────────
    print("=" * 72)
    print(f"\n  TOP-5 HIT RATE SUMMARY ({total} answerable questions)\n")
    print(f"  {'Mode':<15}  {'Hit rate':>10}  {'Hits':>8}")
    print(f"  {'-'*15}  {'-'*10}  {'-'*8}")
    for m in MODES:
        rate = hits[m] / total if total else 0.0
        print(f"  {m:<15}  {rate:>9.1%}  ({hits[m]}/{total})")

    print("\n  MISSED QUESTIONS BY MODE:")
    for m in MODES:
        if not misses[m]:
            print(f"    {m}: none")
        else:
            ids = ", ".join(f"Q{tc['id']:02d}" for tc in misses[m])
            print(f"    {m} ({len(misses[m])}): {ids}")
            for tc in misses[m]:
                print(f"      - Q{tc['id']:02d}: {tc['question']}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main(only_ids=None, use_hybrid=False):
    total_qs = None     # filled after parsing

    # ── Step 1: Parse test set ────────────────────────────────────────────────
    print(f"Loading test set from {TEST_FILE}...")
    test_cases = parse_test_set(TEST_FILE)
    if only_ids is not None:
        test_cases = [tc for tc in test_cases if tc["id"] in only_ids]
        print(f"  Filtered to {len(test_cases)} question(s): {sorted(only_ids)}\n")
        if not test_cases:
            raise SystemExit("ERROR: No matching question IDs found.")
    total_qs   = len(test_cases)
    print(f"  {total_qs} test cases loaded.\n")

    # ── Step 2: Load previously saved results (skip-if-done) ─────────────────
    saved = load_saved_results(RESULTS_JSON)
    if saved:
        print(f"  Resuming — {len(saved)} question(s) already saved in {RESULTS_JSON}.")
        print(f"  Skipping: {sorted(saved.keys())}\n")

    # ── Step 3: Load embedding model ─────────────────────────────────────────
    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"  Model ready: {EMBED_MODEL}\n")

    # ── Step 4: Build chunk index ─────────────────────────────────────────────
    print("Building chunk index from PDFs...")
    all_chunks, embeddings = build_index(DATA_DIR, embedder)
    bm25 = build_bm25(all_chunks) if use_hybrid else None
    print(f"  {len(all_chunks)} chunks indexed.\n")

    def _run_retrieve(q):
        if use_hybrid:
            return retrieve_hybrid(q, all_chunks, embeddings, embedder, bm25)
        return retrieve(q, all_chunks, embeddings, embedder)

    # ── Step 5: Run each test case ────────────────────────────────────────────
    row_results = []

    print("=" * 72)
    print(f"  Running {total_qs} test cases  |  {INTER_Q_DELAY}s between calls")
    print("=" * 72)

    for idx, tc in enumerate(test_cases, start=1):
        qid = tc["id"]

        # ── Progress line ─────────────────────────────────────────────────────
        print(f"\nQ{idx:02d}/{total_qs}  id={qid}  "
              f"{tc['question'][:60]}{'...' if len(tc['question']) > 60 else ''}")

        # ── Skip if already in results.json ───────────────────────────────────
        if qid in saved:
            print("  SKIPPED (already saved)")
            # Rebuild row_result from saved data for the final report
            entry   = saved[qid]
            # Re-run retrieval only (no API call needed)
            results = _run_retrieve(tc["question"])
            hit     = is_hit(results, tc["expected_phrase"])
            row_results.append({
                "test_case" : tc,
                "results"   : results,
                "hit"       : hit,
                "generated" : entry["generated"],
            })
            continue

        # ── Retrieve ──────────────────────────────────────────────────────────
        results = _run_retrieve(tc["question"])
        hit     = is_hit(results, tc["expected_phrase"])

        hit_label = "N/A" if hit is None else ("HIT" if hit else "MISS")
        print(f"  Retrieval: {hit_label}")

        # ── Generate (with 429 retry built in) ────────────────────────────────
        print(f"  Generating...", end=" ", flush=True)
        prompt    = build_prompt(tc["question"], results)
        generated = generate(prompt, GEMINI_API_KEY)
        print("done.")

        # ── Save result to JSON immediately ───────────────────────────────────
        saved[qid] = {
            "id"        : qid,
            "question"  : tc["question"],
            "generated" : generated,
            "hit"       : hit,
            "sources"   : [
                {"filename": c["filename"], "page": c["page"], "score": round(float(s), 4)}
                for c, s in results
            ],
            "expected_answer" : tc["answer"],
            "source_raw"      : tc["source_raw"],
        }
        save_results(RESULTS_JSON, saved)
        print(f"  Saved to {RESULTS_JSON}.")

        row_results.append({
            "test_case" : tc,
            "results"   : results,
            "hit"       : hit,
            "generated" : generated,
        })

        # ── Rate-limit pause (skip after the last question) ───────────────────
        if idx < total_qs:
            remaining = total_qs - idx
            print(f"  Waiting {INTER_Q_DELAY}s  ({remaining} question(s) remaining)...",
                  end=" ", flush=True)
            time.sleep(INTER_Q_DELAY)
            print("continuing.")

    # ── Step 6: Compute hit rate ──────────────────────────────────────────────
    answerable = [r for r in row_results if r["hit"] is not None]
    hits       = sum(1 for r in answerable if r["hit"])
    hit_rate   = hits / len(answerable) if answerable else 0.0

    # ── Step 7: Print summary ─────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  RESULTS SUMMARY")
    print("=" * 72)
    print(f"  Retrieval hit rate : {hit_rate:.1%}  ({hits} / {len(answerable)})")
    print()
    for r in row_results:
        tc     = r["test_case"]
        label  = "N/A  " if r["hit"] is None else ("HIT  " if r["hit"] else "MISS ")
        preview = r["generated"][:60].replace("\n", " ")
        print(f"  Q{tc['id']:02d} [{label}]  {preview}...")
    print()

    # ── Step 8: Save full human-readable report ───────────────────────────────
    report = format_report(test_cases, row_results, hit_rate, len(answerable))
    OUTPUT_FILE.write_text(report, encoding="utf-8")
    print(f"  Full report : {OUTPUT_FILE.resolve()}")
    print(f"  Raw JSON    : {RESULTS_JSON.resolve()}")
    print("=" * 72)


def _parse_id_args(argv: list[str]) -> set[int]:
    """Parse --ids 1 5 7 or --ids 1,5,7 from command-line args."""
    idx = argv.index("--ids")
    ids = set()
    for arg in argv[idx + 1 :]:
        if arg.startswith("-"):
            break
        for part in arg.split(","):
            part = part.strip()
            if part.isdigit():
                ids.add(int(part))
    if not ids:
        raise SystemExit("ERROR: Provide at least one question ID after --ids (e.g. --ids 1 5 7).")
    return ids


if __name__ == "__main__":
    use_hybrid = "--hybrid" in sys.argv
    if "--retrieval-only" in sys.argv:
        retrieval_only()
    elif "--chunk-experiment" in sys.argv:
        chunk_experiment()
    elif "--ids" in sys.argv:
        main(only_ids=_parse_id_args(sys.argv), use_hybrid=use_hybrid)
    else:
        main(use_hybrid=use_hybrid)
