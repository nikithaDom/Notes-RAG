"""
app.py
------
Streamlit UI for the persistent Notes RAG library.

Features:
  - Persistent PDF library under library/<subject>/
  - Per-file chunk + embedding cache keyed by SHA-256 file hash
  - Sidebar for uploading, subject selection, settings, and library management
  - Three tabs: Ask, Explain (placeholder), Quiz (placeholder)

Run:
    python -m streamlit run app.py
"""

import io
import re
import time
import uuid
import base64
import random
import shutil
import hashlib
from pathlib import Path
# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import streamlit as st
# pyrefly: ignore[missing-import]
from pypdf import PdfReader
# pyrefly: ignore[missing-import]
from rank_bm25 import BM25Okapi
import read_pdfs
import block_builder
import castle_voxel
import castle_painted


@st.cache_data(max_entries=101)
def get_castle_png(blocks: int) -> bytes:
    """Cache the rendered isometric pixel-art castle PNG per block count."""
    return castle_voxel.render_castle_image(min(max(0, int(blocks)), 100))


@st.cache_data(max_entries=101)
def get_painted_castle_png(blocks: int) -> bytes | None:
    """Cache the composed painted castle PNG per block count."""
    return castle_painted.render_painted_castle(max(0, int(blocks)))


LIBRARY_DIR    = Path("library")
FILE_CACHE_DIR = Path("scratch/embed_cache/files")
QUIZZES_DIR    = Path("quizzes")

st.set_page_config(page_title="Notes RAG", page_icon="📚", layout="wide")
st.title("Notes RAG Study Assistant")

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "upload_statuses" not in st.session_state:
    st.session_state.upload_statuses = []


# ── Helpers ───────────────────────────────────────────────────────────────────
def _sanitize_subject(name: str) -> str:
    """Clean a subject name so it is a safe folder name."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    return "" if cleaned in (".", "..") else cleaned


def _list_subjects() -> list[str]:
    """Return sorted subject folder names under library/."""
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in LIBRARY_DIR.iterdir() if p.is_dir())


def _file_hash(data: bytes) -> str:
    """Return SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def _index_pdf_bytes(filename: str, raw_bytes: bytes):
    """
    Load chunks and embeddings for a PDF from per-file hash cache, or
    chunk and embed once and save to cache.
    Returns (chunks, embeddings, page_count, from_cache).
    """
    fhash       = _file_hash(raw_bytes)
    chunks_path = FILE_CACHE_DIR / f"{fhash}.json"
    emb_path    = FILE_CACHE_DIR / f"{fhash}.npy"

    if chunks_path.exists() and emb_path.exists():
        meta       = read_pdfs.json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks     = meta["chunks"]
        page_count = meta["pages"]
        for c in chunks:
            c["filename"] = filename
        embeddings = np.load(str(emb_path))
        return chunks, embeddings, page_count, True

    reader     = PdfReader(io.BytesIO(raw_bytes))
    page_count = len(reader.pages)
    chunks     = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text()
        if not raw_text or not raw_text.strip():
            continue
        chunks.extend(read_pdfs.chunk_text(raw_text, filename, page_num))

    if chunks:
        embedder   = read_pdfs.get_embedder()
        embeddings = embedder.encode(
            [c["text"] for c in chunks],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)

    FILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        read_pdfs.json.dumps({"pages": page_count, "chunks": chunks}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(str(emb_path), embeddings)
    return chunks, embeddings, page_count, False


def _library_signature(subjects: tuple[str, ...]) -> str:
    """Build a signature of current files in the selected subjects."""
    hasher = hashlib.sha256()
    for subj in sorted(subjects):
        subj_dir = LIBRARY_DIR / subj
        if not subj_dir.exists():
            continue
        for pdf_path in sorted(subj_dir.glob("*.pdf")):
            stat = pdf_path.stat()
            hasher.update(f"{subj}/{pdf_path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return hasher.hexdigest()


@st.cache_resource(max_entries=3)
def build_search_index(
    signature: str,
    selected_subjects: tuple[str, ...],
):
    """Build and cache (chunks, embeddings, bm25) for selected subjects."""
    all_chunks = []
    emb_parts  = []

    for subj in selected_subjects:
        subj_dir = LIBRARY_DIR / subj
        if not subj_dir.exists():
            continue
        for pdf_path in sorted(subj_dir.glob("*.pdf")):
            chunks, embeddings, _, _ = _index_pdf_bytes(
                pdf_path.name, pdf_path.read_bytes()
            )
            if chunks:
                all_chunks.extend(chunks)
                emb_parts.append(embeddings)

    if not all_chunks:
        return None

    combined_embeddings = (
        np.vstack(emb_parts) if len(emb_parts) > 1 else emb_parts[0]
    )
    bm25 = BM25Okapi([read_pdfs.tokenize(c["text"]) for c in all_chunks])
    return (all_chunks, combined_embeddings, bm25)


EXPLAIN_STYLES = [
    "Like I'm 5",
    "Gossip",
    "Exam-ready",
    "Analogy-heavy",
    "Step by step",
]
EXPLAIN_TOP_K = 9
MAX_HISTORY_TURNS = 6


def build_explain_prompt(
    query: str,
    style: str,
    results,
    allow_outside: bool,
    history: list[dict] | None = None,
    original_topic: str | None = None,
) -> str:
    """Build an explanation or follow-up prompt grounded in retrieved chunks."""
    context_block = ""
    for rank, (chunk, _) in enumerate(results, start=1):
        context_block += (
            f"[Source {rank}] File: {chunk['filename']} | Page: {chunk['page']}\n"
            f"{chunk['text']}\n\n"
        )

    if allow_outside:
        grounding_rules = (
            "- Start with what the provided notes support and cite (File: <filename>, Page: <page>).\n"
            "- If the notes only partly cover the topic, state what is missing from the notes.\n"
            "- You may add outside knowledge to fill gaps, and you MUST label every outside part clearly with `[Outside knowledge]:`."
        )
    else:
        grounding_rules = (
            "- Use ONLY the context below. Do not use any outside knowledge.\n"
            "- Cite each source as (File: <filename>, Page: <page>).\n"
            "- If the notes only partly cover the topic, explain what they support and clearly say what is missing.\n"
            '- Say "I don\'t know based on these notes." only if the context has nothing relevant.'
        )

    history_block = ""
    if history:
        recent = history[-(MAX_HISTORY_TURNS * 2) :]
        lines = []
        for msg in recent:
            speaker = "Student" if msg["role"] == "user" else "Assistant"
            lines.append(f"{speaker}: {msg['content']}")
        history_block = "RECENT CONVERSATION:\n" + "\n".join(lines) + "\n\n"

    topic_header = (
        f"ORIGINAL TOPIC: {original_topic}\nFOLLOW-UP: {query}"
        if original_topic and history
        else f"TOPIC: {query}"
    )

    return f"""You are a study assistant. Answer and explain in this style: {style}.
{grounding_rules}

CONTEXT:
{context_block}
{history_block}{topic_header}

EXPLANATION:"""


def _show_sources(sources):
    """Render an expandable Sources section from (filename, page, text) tuples."""
    with st.expander("Sources"):
        for rank, (filename, page, chunk_text) in enumerate(sources, start=1):
            st.markdown(f"**[{rank}] {filename} — Page {page}**")
            st.write(chunk_text)
            if rank < len(sources):
                st.divider()


def _handle_api_error(exc: Exception):
    """Show a friendly UI message for 429, 503, or unexpected API errors."""
    err_str = str(exc)
    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
        st.warning(
            "The Gemini API rate limit or daily quota was reached (429). "
            "Please wait a moment or try again later."
        )
    elif "503" in err_str or "UNAVAILABLE" in err_str:
        st.warning(
            "The Gemini model is temporarily unavailable (503). "
            "Please try again in a few seconds."
        )
    else:
        st.error(f"Could not generate a response: {exc}")


QUIZ_TOP_K = 10
QUIZ_TEMPERATURE = 0.8
QUESTION_HISTORY_FILE = QUIZZES_DIR / "question_history.json"


def _sample_subject_chunks(chunks: list[dict], max_chunks: int = 12) -> list[dict]:
    """
    Stratified random sampling spread across the subject's whole page range.
    Splits chunks into max_chunks buckets and picks one random chunk per bucket.
    """
    if len(chunks) <= max_chunks:
        shuffled = list(chunks)
        random.shuffle(shuffled)
        return shuffled

    sampled = []
    for i in range(max_chunks):
        start = int(i * len(chunks) / max_chunks)
        end = int((i + 1) * len(chunks) / max_chunks)
        bucket = chunks[start:end]
        if bucket:
            sampled.append(random.choice(bucket))
    return sampled


def _load_question_history(subjects: list[str], limit: int = 25) -> list[str]:
    """Load recent previously asked questions for the given subjects."""
    if not QUESTION_HISTORY_FILE.exists():
        return []
    try:
        data = read_pdfs.json.loads(QUESTION_HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

    seen = set()
    recent = []
    for subj in subjects:
        for q_text in reversed(data.get(subj, [])):
            if q_text not in seen:
                seen.add(q_text)
                recent.append(q_text)
                if len(recent) >= limit:
                    return recent
    return recent


def _append_question_history(
    subjects: list[str],
    new_questions: list[str],
    max_per_subject: int = 50,
) -> None:
    """Append newly generated questions to each selected subject's history file."""
    QUIZZES_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data = (
            read_pdfs.json.loads(QUESTION_HISTORY_FILE.read_text(encoding="utf-8"))
            if QUESTION_HISTORY_FILE.exists()
            else {}
        )
    except Exception:
        data = {}

    for subj in subjects:
        existing = data.get(subj, [])
        for q_text in new_questions:
            if q_text and q_text not in existing:
                existing.append(q_text)
        data[subj] = existing[-max_per_subject:]

    QUESTION_HISTORY_FILE.write_text(
        read_pdfs.json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def build_quiz_prompt(
    num_questions: int,
    question_type: str,
    chunks: list[dict],
    topic: str = "",
    previous_questions: list[str] | None = None,
) -> str:
    """Build a prompt instructing Gemini to return JSON-only quiz questions."""
    context_block = ""
    for rank, chunk in enumerate(chunks, start=1):
        context_block += (
            f"[Source {rank}] File: {chunk['filename']} | Page: {chunk['page']}\n"
            f"{chunk['text']}\n\n"
        )

    if question_type == "Multiple choice":
        type_rule = 'Every question MUST have "type": "multiple_choice" with 4 options.'
    elif question_type == "Short answer":
        type_rule = 'Every question MUST have "type": "short_answer" with "options": [].'
    else:
        type_rule = 'Mix "multiple_choice" (4 options) and "short_answer" ("options": []).'

    topic_line = f"Focus on this topic: {topic}\n" if topic else ""

    history_block = ""
    if previous_questions:
        bullets = "\n".join(f"- {q}" for q in previous_questions)
        history_block = (
            "\nPREVIOUSLY ASKED QUESTIONS (do not repeat or closely paraphrase these):\n"
            f"{bullets}\n"
        )

    return f"""You are a study quiz generator. Create exactly {num_questions} questions using ONLY the context below.
{topic_line}{type_rule}
- Questions must be answerable strictly from the provided context. Do not use outside knowledge.
- Return ONLY a valid JSON array (no markdown fences, no extra text).
- Each object in the JSON array must have these exact keys:
  - "question": string
  - "type": "multiple_choice" or "short_answer"
  - "options": array of 4 option strings for multiple_choice, or [] for short_answer
  - "correct_answer": exact matching string from options for multiple_choice, or "" for short_answer
  - "model_answer": concise correct answer for short_answer, or "" for multiple_choice
  - "key_points": array of 2 to 4 short key points a full answer should contain (or [] for multiple_choice)
  - "explanation": one-line explanation citing the fact from the notes
  - "filename": exact source filename string
  - "page": integer source page number
{history_block}
CONTEXT:
{context_block}
JSON:"""


def parse_quiz_json(raw_text: str) -> list[dict] | None:
    """Safely parse the quiz JSON list. Returns None if invalid."""
    cleaned = _strip_json_fences(raw_text)
    try:
        data = read_pdfs.json.loads(cleaned)
    except Exception:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = read_pdfs.json.loads(match.group(0))
        except Exception:
            return None

    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        data = data["questions"]

    if not isinstance(data, list) or not data:
        return None

    parsed = []
    for item in data:
        if not isinstance(item, dict):
            return None
        q_text = str(item.get("question", "")).strip()
        q_type = str(item.get("type", "")).strip()
        if not q_text or q_type not in ("multiple_choice", "short_answer"):
            return None
        options = item.get("options") or []
        if q_type == "multiple_choice" and (not isinstance(options, list) or len(options) < 2):
            return None
        parsed.append({
            "question":       q_text,
            "type":           q_type,
            "options":        [str(o) for o in options],
            "correct_answer": str(item.get("correct_answer", "")).strip(),
            "model_answer":   str(item.get("model_answer", "")).strip(),
            "key_points":     [str(k).strip() for k in (item.get("key_points") or []) if str(k).strip()],
            "explanation":    str(item.get("explanation", "")).strip(),
            "filename":       str(item.get("filename", "")).strip(),
            "page":           item.get("page", ""),
        })
    return parsed


VERDICT_POINTS = {
    "correct":           1.0,
    "partially_correct": 0.5,
    "incorrect":         0.0,
}


def _normalize_verdict(raw_verdict: str) -> str:
    """Map model verdict strings to 'correct', 'partially_correct', or 'incorrect'."""
    v = str(raw_verdict or "").strip().lower().replace("-", "_").replace(" ", "_")
    if v == "correct":
        return "correct"
    if v in ("partially_correct", "partial"):
        return "partially_correct"
    return "incorrect"


def grade_short_answers(
    short_items: list[dict],
    source_chunks: list[dict],
) -> list[dict]:
    """
    Grade all short-answer questions in one Gemini API call, comparing the
    user's answer to the key points, model answer, and source text.
    Returns a list of {verdict, points, covered, missed, feedback} in order.
    """
    chunk_lookup = {
        (c["filename"], str(c["page"])): c["text"]
        for c in source_chunks
    }
    items_block = ""
    for i, item in enumerate(short_items, start=1):
        src_text = chunk_lookup.get(
            (item["filename"], str(item["page"])),
            "(source chunk text unavailable)",
        )
        kps = item.get("key_points") or []
        kp_text = "; ".join(kps) if kps else "(none listed)"
        items_block += (
            f"[Item {i}]\n"
            f"Question: {item['question']}\n"
            f"Key points: {kp_text}\n"
            f"Model answer: {item['model_answer']}\n"
            f"Source ({item['filename']} p.{item['page']}): {src_text}\n"
            f"Student answer: {item['user_answer'] or '(blank)'}\n\n"
        )

    prompt = f"""You are a fair study quiz grader.
Compare each student answer to the key points, model answer, and source text.
Return ONLY a valid JSON array of {len(short_items)} objects in the same order.
Each object must have these exact keys:
- "verdict": "correct", "partially_correct", or "incorrect"
- "covered": array of key points the student covered
- "missed": array of key points the student missed
- "feedback": one short sentence of feedback

ITEMS:
{items_block}
JSON:"""

    raw = read_pdfs.generate(prompt)
    cleaned = _strip_json_fences(raw)
    data = read_pdfs.json.loads(cleaned)
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        data = data["results"]
    if not isinstance(data, list) or len(data) != len(short_items):
        raise ValueError("Grader returned unexpected JSON shape.")

    graded = []
    for entry in data:
        verdict = _normalize_verdict(entry.get("verdict", "incorrect"))
        graded.append({
            "verdict":  verdict,
            "points":   VERDICT_POINTS[verdict],
            "covered":  [str(x).strip() for x in (entry.get("covered") or []) if str(x).strip()],
            "missed":   [str(x).strip() for x in (entry.get("missed") or []) if str(x).strip()],
            "feedback": str(entry.get("feedback", "")).strip(),
        })
    return graded


def _sanitize_quiz_id(quiz_id: str) -> str:
    """Allow only safe alphanumeric/dash/underscore quiz IDs."""
    return re.sub(r"[^a-zA-Z0-9_-]", "", str(quiz_id or ""))


def _save_quiz_state() -> None:
    """Persist the active quiz state to quizzes/<quiz_id>.json."""
    qid = _sanitize_quiz_id(st.session_state.get("quiz_id", ""))
    if not qid or st.session_state.get("quiz_questions") is None:
        return
    QUIZZES_DIR.mkdir(parents=True, exist_ok=True)
    graded = st.session_state.get("quiz_graded")
    score = sum(g["points"] for g in graded) if graded is not None else None
    payload = {
        "id":            qid,
        "questions":     st.session_state.quiz_questions,
        "source_chunks": st.session_state.get("quiz_source_chunks", []),
        "user_answers":  {
            str(k): v for k, v in st.session_state.get("quiz_user_answers", {}).items()
        },
        "current_idx":   st.session_state.get("quiz_idx", 0),
        "score":         score,
        "graded":        graded,
    }
    (QUIZZES_DIR / f"{qid}.json").write_text(
        read_pdfs.json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_quiz_state(quiz_id: str) -> bool:
    """Restore quiz state from quizzes/<quiz_id>.json into st.session_state."""
    qid = _sanitize_quiz_id(quiz_id)
    if not qid:
        return False
    path = QUIZZES_DIR / f"{qid}.json"
    if not path.exists():
        return False
    try:
        data = read_pdfs.json.loads(path.read_text(encoding="utf-8"))
        questions = data.get("questions")
        if not isinstance(questions, list) or not questions:
            return False
        st.session_state.quiz_id = qid
        st.session_state.quiz_questions = questions
        st.session_state.quiz_source_chunks = data.get("source_chunks", [])
        st.session_state.quiz_idx = int(data.get("current_idx", 0))
        st.session_state.quiz_user_answers = {
            int(k): v for k, v in (data.get("user_answers") or {}).items()
        }
        st.session_state.quiz_graded = data.get("graded")
        st.session_state.quiz_confirm_submit = False
        _clear_quiz_input_keys()
        return True
    except Exception:
        return False


def _clear_quiz_input_keys() -> None:
    """Remove cached widget input keys so restored/retried answers display cleanly."""
    for key in list(st.session_state.keys()):
        if key.startswith("quiz_input_"):
            del st.session_state[key]


def _find_last_quiz_id() -> str | None:
    """Return the quiz ID of the most recently modified file in quizzes/."""
    if not QUIZZES_DIR.exists():
        return None
    files = sorted(
        (p for p in QUIZZES_DIR.glob("*.json") if p.name != QUESTION_HISTORY_FILE.name),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0].stem if files else None


# ── Sidebar: Upload, Subject Selection, Settings & Library View ───────────────
with st.sidebar:
    st.header("Upload PDFs")

    subjects = _list_subjects()
    subject_options = subjects + ["+ New subject"]
    chosen_option = st.selectbox("Target subject", options=subject_options)

    if chosen_option == "+ New subject":
        new_subject_raw = st.text_input("New subject name", placeholder="Enter a subject name")
        target_subject = _sanitize_subject(new_subject_raw)
    else:
        target_subject = chosen_option

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    col_save, col_clear = st.columns(2)
    with col_save:
        save_clicked = st.button("Save to library", type="primary", disabled=not uploaded_files)
    with col_clear:
        if st.button("Clear", disabled=not uploaded_files):
            st.session_state.uploader_key += 1
            st.rerun()

    if save_clicked and uploaded_files:
        if not target_subject:
            st.error("Enter a valid subject name.")
        else:
            subj_dir = LIBRARY_DIR / target_subject
            subj_dir.mkdir(parents=True, exist_ok=True)
            existing_hashes = {
                _file_hash(p.read_bytes()) for p in subj_dir.glob("*.pdf")
            }

            statuses = []
            with st.spinner(f"Saving and indexing into '{target_subject}'..."):
                for uf in uploaded_files:
                    raw_bytes = uf.getvalue()
                    fhash     = _file_hash(raw_bytes)
                    if fhash in existing_hashes:
                        statuses.append(("skip", f"{uf.name}: skipped (duplicate)"))
                        continue

                    dest_path = subj_dir / Path(uf.name).name
                    if dest_path.exists():
                        stem = dest_path.stem
                        dest_path = subj_dir / f"{stem}_{fhash[:6]}.pdf"

                    dest_path.write_bytes(raw_bytes)
                    existing_hashes.add(fhash)

                    chunks, _, page_count, from_cache = _index_pdf_bytes(
                        dest_path.name, raw_bytes
                    )
                    cache_note = " (cached)" if from_cache else ""
                    if not chunks:
                        statuses.append(("warn", f"{dest_path.name}: {page_count} pages, 0 chunks (no text)"))
                    else:
                        statuses.append(("ok", f"{dest_path.name}: {page_count} pages, {len(chunks)} chunks{cache_note}"))

            st.session_state.upload_statuses = statuses
            st.session_state.uploader_key += 1
            st.rerun()

    for kind, msg in st.session_state.upload_statuses:
        if kind == "skip":
            st.info(msg)
        elif kind == "warn":
            st.warning(msg)
        else:
            st.caption(msg)

    st.divider()
    st.header("Search Settings")

    subjects = _list_subjects()
    has_any_files = any(any((LIBRARY_DIR / s).glob("*.pdf")) for s in subjects)

    selected_subjects = st.multiselect(
        "Subjects to search",
        options=subjects,
        default=subjects,
    )

    if not has_any_files:
        active_index = None
        st.info("Upload files to get started")
    else:
        sig = _library_signature(tuple(selected_subjects))
        with st.spinner("Building search index..."):
            active_index = build_search_index(sig, tuple(selected_subjects))

        if active_index is None:
            st.warning("The selected subjects have no readable chunks.")
        else:
            st.success(f"Ready: {len(active_index[0])} chunks")

    st.divider()
    with st.expander("Library View", expanded=False):
        if not subjects:
            st.caption("Library is empty.")
        else:
            for subj in subjects:
                subj_dir = LIBRARY_DIR / subj
                pdfs = sorted(subj_dir.glob("*.pdf"))
                st.markdown(f"**{subj}** ({len(pdfs)})")
                if not pdfs:
                    st.caption("  (empty)")
                for pdf_path in pdfs:
                    st.caption(f"📄 {pdf_path.name}")
                    other_subjects = [s for s in subjects if s != subj]
                    c_move, c_del = st.columns([3, 1])
                    with c_move:
                        if other_subjects:
                            dest_subj = st.selectbox(
                                "Move to",
                                options=other_subjects,
                                key=f"move_sel_{subj}_{pdf_path.name}",
                                label_visibility="collapsed",
                            )
                            if st.button("Move", key=f"move_btn_{subj}_{pdf_path.name}"):
                                target_dir = LIBRARY_DIR / dest_subj
                                target_dir.mkdir(parents=True, exist_ok=True)
                                target_path = target_dir / pdf_path.name
                                if target_path.exists():
                                    fhash = _file_hash(pdf_path.read_bytes())
                                    target_path = target_dir / f"{pdf_path.stem}_{fhash[:6]}.pdf"
                                shutil.move(str(pdf_path), str(target_path))
                                st.rerun()
                    with c_del:
                        if st.button("Delete", key=f"del_{subj}_{pdf_path.name}"):
                            pdf_path.unlink()
                            st.rerun()


# ── Main Area: Tabs ───────────────────────────────────────────────────────────
tab_ask, tab_explain, tab_quiz, tab_builder = st.tabs(
    ["Ask", "Explain", "Quiz", "Block Builder"]
)

with tab_ask:
    if not has_any_files:
        st.info("Upload files to get started")
    else:
        question = st.text_input(
            "Ask a question about your notes:",
            placeholder="Enter a question about your notes",
        )

        if st.button("Ask", type="primary"):
            if active_index is None:
                st.warning(
                    "The selected subjects have no readable chunks. "
                    "Select another subject or upload a text-based PDF."
                )
            elif not question.strip():
                st.info("Please enter a question.")
            else:
                try:
                    with st.spinner("Searching notes and asking Gemini..."):
                        answer_text, sources = read_pdfs.answer(
                            question.strip(), index=active_index
                        )

                    st.subheader("Answer")
                    st.write(answer_text)
                    _show_sources(sources)

                except Exception as exc:
                    _handle_api_error(exc)

with tab_explain:
    if "explain_messages" not in st.session_state:
        st.session_state.explain_messages = []
    if "explain_active_topic" not in st.session_state:
        st.session_state.explain_active_topic = None
    if "explain_prev_subjects" not in st.session_state:
        st.session_state.explain_prev_subjects = None

    if not has_any_files:
        st.info("Upload files to get started")
    else:
        explain_subjects = st.multiselect(
            "Subjects",
            options=subjects,
            default=selected_subjects if selected_subjects else subjects,
            key="explain_subjects",
        )

        # Clear conversation automatically when the selected subjects change
        curr_subjects_tuple = tuple(explain_subjects)
        if st.session_state.explain_prev_subjects is None:
            st.session_state.explain_prev_subjects = curr_subjects_tuple
        elif curr_subjects_tuple != st.session_state.explain_prev_subjects:
            st.session_state.explain_messages = []
            st.session_state.explain_active_topic = None
            st.session_state.explain_prev_subjects = curr_subjects_tuple

        topic = st.text_input(
            "Topic",
            placeholder="Enter a topic from your notes",
            key="explain_topic",
        )
        col_style, col_custom = st.columns(2)
        with col_style:
            dropdown_style = st.selectbox(
                "Style",
                options=EXPLAIN_STYLES,
                key="explain_style",
            )
        with col_custom:
            custom_style = st.text_input(
                "Custom style (overrides dropdown if filled)",
                placeholder="Enter a custom style (optional)",
                key="explain_custom_style",
            )

        allow_outside = st.checkbox(
            "Allow outside knowledge",
            value=False,
            key="explain_outside",
        )

        chosen_style = custom_style.strip() if custom_style.strip() else dropdown_style

        col_explain_btn, col_new_btn = st.columns([1, 1])
        with col_explain_btn:
            start_explain = st.button("Explain", type="primary", key="explain_btn")
        with col_new_btn:
            if st.button("New topic", key="new_topic_btn"):
                st.session_state.explain_messages = []
                st.session_state.explain_active_topic = None
                st.rerun()

        explain_sig = _library_signature(curr_subjects_tuple)
        explain_index = build_search_index(explain_sig, curr_subjects_tuple)

        if start_explain:
            if explain_index is None:
                st.warning(
                    "The selected subjects have no readable chunks. "
                    "Select another subject or upload a text-based PDF."
                )
            elif not topic.strip():
                st.info("Please enter a topic to explain.")
            else:
                clean_topic = topic.strip()
                try:
                    with st.spinner(f"Explaining '{clean_topic}' ({chosen_style})..."):
                        results = read_pdfs.retrieve(
                            clean_topic,
                            top_k=EXPLAIN_TOP_K,
                            index=explain_index,
                        )
                        prompt = build_explain_prompt(
                            query=clean_topic,
                            style=chosen_style,
                            results=results,
                            allow_outside=allow_outside,
                            history=[],
                            original_topic=clean_topic,
                        )
                        explanation = read_pdfs.generate(prompt)
                        sources = [
                            (c["filename"], c["page"], c["text"])
                            for c, _ in results
                        ]
                    st.session_state.explain_active_topic = clean_topic
                    st.session_state.explain_messages = [
                        {"role": "user", "content": clean_topic},
                        {"role": "assistant", "content": explanation, "sources": sources},
                    ]
                except Exception as exc:
                    _handle_api_error(exc)

        # Render chat history
        for msg in st.session_state.explain_messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    _show_sources(msg["sources"])

        # Follow-up input
        followup = st.chat_input(
            "Ask a follow-up question...",
            key="explain_chat_input",
        )
        if followup and followup.strip():
            clean_followup = followup.strip()
            if explain_index is None:
                st.warning(
                    "The selected subjects have no readable chunks. "
                    "Select another subject or upload a text-based PDF."
                )
            else:
                orig_topic = st.session_state.explain_active_topic or clean_followup
                is_first = st.session_state.explain_active_topic is None
                search_query = (
                    clean_followup if is_first else f"{orig_topic} {clean_followup}"
                )
                try:
                    with st.spinner("Searching notes and replying..."):
                        results = read_pdfs.retrieve(
                            search_query,
                            top_k=EXPLAIN_TOP_K,
                            index=explain_index,
                        )
                        prompt = build_explain_prompt(
                            query=clean_followup,
                            style=chosen_style,
                            results=results,
                            allow_outside=allow_outside,
                            history=st.session_state.explain_messages,
                            original_topic=orig_topic,
                        )
                        reply = read_pdfs.generate(prompt)
                        sources = [
                            (c["filename"], c["page"], c["text"])
                            for c, _ in results
                        ]
                    if is_first:
                        st.session_state.explain_active_topic = clean_followup
                    st.session_state.explain_messages.append(
                        {"role": "user", "content": clean_followup}
                    )
                    st.session_state.explain_messages.append(
                        {"role": "assistant", "content": reply, "sources": sources}
                    )
                    st.rerun()
                except Exception as exc:
                    _handle_api_error(exc)

with tab_quiz:
    if "quiz_id" not in st.session_state:
        st.session_state.quiz_id = None
    if "quiz_questions" not in st.session_state:
        st.session_state.quiz_questions = None
    if "quiz_source_chunks" not in st.session_state:
        st.session_state.quiz_source_chunks = []
    if "quiz_idx" not in st.session_state:
        st.session_state.quiz_idx = 0
    if "quiz_user_answers" not in st.session_state:
        st.session_state.quiz_user_answers = {}
    if "quiz_graded" not in st.session_state:
        st.session_state.quiz_graded = None
    if "quiz_confirm_submit" not in st.session_state:
        st.session_state.quiz_confirm_submit = False

    # Restore quiz from ?quiz=<id> query param on page reload
    if st.session_state.quiz_questions is None and "quiz" in st.query_params:
        _load_quiz_state(st.query_params["quiz"])

    if not has_any_files:
        st.info("Upload files to get started")
    elif st.session_state.quiz_questions is None:
        # ── Setup screen ──────────────────────────────────────────────────────
        quiz_subjects = st.multiselect(
            "Subjects",
            options=subjects,
            default=selected_subjects if selected_subjects else subjects,
            key="quiz_subjects",
        )
        quiz_topic = st.text_input(
            "Topic (optional)",
            placeholder="Enter a topic from your notes (optional)",
            key="quiz_topic",
        )
        col_num, col_type = st.columns(2)
        with col_num:
            num_questions = st.number_input(
                "Number of questions",
                min_value=1,
                max_value=15,
                value=5,
                step=1,
                key="quiz_num",
            )
        with col_type:
            quiz_type = st.selectbox(
                "Question type",
                options=["Multiple choice", "Short answer", "Mixed"],
                key="quiz_type",
            )

        last_quiz_id = _find_last_quiz_id()
        col_gen, col_resume = st.columns(2)
        with col_gen:
            gen_clicked = st.button("Generate quiz", type="primary", key="quiz_gen_btn")
        with col_resume:
            resume_clicked = st.button(
                "Resume last quiz",
                disabled=last_quiz_id is None,
                key="quiz_resume_btn",
            )

        if resume_clicked and last_quiz_id:
            if _load_quiz_state(last_quiz_id):
                st.query_params["quiz"] = last_quiz_id
                st.rerun()
            else:
                st.warning("Could not load the last saved quiz.")

        if gen_clicked:
            quiz_sig = _library_signature(tuple(quiz_subjects))
            quiz_index = build_search_index(quiz_sig, tuple(quiz_subjects))

            if quiz_index is None:
                st.warning(
                    "The selected subjects have no readable chunks. "
                    "Select another subject or upload a text-based PDF."
                )
            else:
                clean_topic = quiz_topic.strip()
                try:
                    with st.spinner("Generating quiz from your notes..."):
                        if clean_topic:
                            retrieved = read_pdfs.retrieve(
                                clean_topic,
                                top_k=QUIZ_TOP_K,
                                index=quiz_index,
                            )
                            chosen_chunks = [c for c, _ in retrieved]
                        else:
                            chosen_chunks = _sample_subject_chunks(
                                quiz_index[0], max_chunks=12
                            )

                        prev_questions = _load_question_history(quiz_subjects)
                        prompt = build_quiz_prompt(
                            num_questions=int(num_questions),
                            question_type=quiz_type,
                            chunks=chosen_chunks,
                            topic=clean_topic,
                            previous_questions=prev_questions,
                        )
                        raw_json = read_pdfs.generate(prompt, temperature=QUIZ_TEMPERATURE)
                        parsed = parse_quiz_json(raw_json)

                    if parsed is None:
                        st.warning(
                            "Could not parse the generated quiz JSON. "
                            "Please click 'Generate quiz' to try again."
                        )
                    else:
                        _append_question_history(
                            quiz_subjects, [q["question"] for q in parsed]
                        )
                        st.session_state.quiz_id = uuid.uuid4().hex[:8]
                        st.session_state.quiz_questions = parsed
                        st.session_state.quiz_source_chunks = chosen_chunks
                        st.session_state.quiz_idx = 0
                        st.session_state.quiz_user_answers = {}
                        st.session_state.quiz_graded = None
                        st.session_state.quiz_confirm_submit = False
                        _clear_quiz_input_keys()
                        st.query_params["quiz"] = st.session_state.quiz_id
                        _save_quiz_state()
                        st.rerun()
                except Exception as exc:
                    _handle_api_error(exc)

    elif st.session_state.quiz_graded is None:
        # ── Active quiz: one question at a time with Back/Next & progress row ─
        questions = st.session_state.quiz_questions
        idx = st.session_state.quiz_idx
        q = questions[idx]

        # Progress row: ● answered, ○ unanswered (click any number to jump)
        st.caption("Progress (● answered, ○ unanswered):")
        nav_cols = st.columns(len(questions))
        jump_target = None
        for q_i, col in enumerate(nav_cols):
            answered = bool(str(st.session_state.quiz_user_answers.get(q_i, "")).strip())
            marker = "●" if answered else "○"
            btn_type = "primary" if q_i == idx else "secondary"
            with col:
                if st.button(f"{marker} {q_i + 1}", key=f"quiz_jump_{q_i}", type=btn_type):
                    jump_target = q_i

        st.caption(f"Question {idx + 1} of {len(questions)}")
        st.subheader(q["question"])

        prev_ans = str(st.session_state.quiz_user_answers.get(idx, ""))
        if q["type"] == "multiple_choice":
            mc_index = q["options"].index(prev_ans) if prev_ans in q["options"] else None
            user_ans = st.radio(
                "Choose an answer:",
                options=q["options"],
                index=mc_index,
                key=f"quiz_input_{idx}",
            )
        else:
            user_ans = st.text_area(
                "Your answer:",
                value=prev_ans,
                placeholder="Type your answer here...",
                key=f"quiz_input_{idx}",
            )

        # Save jump if a progress-row button was clicked
        if jump_target is not None:
            st.session_state.quiz_user_answers[idx] = user_ans or ""
            st.session_state.quiz_idx = jump_target
            st.session_state.quiz_confirm_submit = False
            _save_quiz_state()
            st.rerun()

        is_last = idx == len(questions) - 1
        col_back, col_next = st.columns(2)
        with col_back:
            back_clicked = st.button("Back", disabled=(idx == 0), key=f"quiz_back_{idx}")
        with col_next:
            next_label = "Submit quiz" if is_last else "Next"
            next_clicked = st.button(next_label, type="primary", key=f"quiz_next_{idx}")

        if back_clicked:
            st.session_state.quiz_user_answers[idx] = user_ans or ""
            st.session_state.quiz_idx = max(0, idx - 1)
            st.session_state.quiz_confirm_submit = False
            _save_quiz_state()
            st.rerun()

        def _run_grading():
            short_indices = [
                i for i, item in enumerate(questions)
                if item["type"] == "short_answer"
            ]
            short_grades = {}
            if short_indices:
                short_payload = [
                    {
                        "question":     questions[i]["question"],
                        "key_points":   questions[i].get("key_points", []),
                        "model_answer": questions[i]["model_answer"],
                        "filename":     questions[i]["filename"],
                        "page":         questions[i]["page"],
                        "user_answer":  st.session_state.quiz_user_answers.get(i, ""),
                    }
                    for i in short_indices
                ]
                try:
                    with st.spinner("Grading your short answers..."):
                        graded_list = grade_short_answers(
                            short_payload, st.session_state.quiz_source_chunks
                        )
                    for i, g in zip(short_indices, graded_list):
                        short_grades[i] = g
                except Exception as exc:
                    _handle_api_error(exc)
                    st.stop()

            graded_all = []
            for i, item in enumerate(questions):
                u_ans = st.session_state.quiz_user_answers.get(i, "").strip()
                if item["type"] == "multiple_choice":
                    is_ok = u_ans.lower() == item["correct_answer"].strip().lower()
                    verdict = "correct" if is_ok else "incorrect"
                    graded_all.append({
                        "question":       item["question"],
                        "type":           item["type"],
                        "user_answer":    u_ans or "(blank)",
                        "expected":       item["correct_answer"],
                        "verdict":        verdict,
                        "points":         VERDICT_POINTS[verdict],
                        "covered":        [],
                        "missed":         [],
                        "explanation":    item["explanation"],
                        "feedback":       "",
                        "filename":       item["filename"],
                        "page":           item["page"],
                    })
                else:
                    g = short_grades.get(
                        i,
                        {"verdict": "incorrect", "points": 0.0, "covered": [], "missed": [], "feedback": ""},
                    )
                    graded_all.append({
                        "question":       item["question"],
                        "type":           item["type"],
                        "user_answer":    u_ans or "(blank)",
                        "expected":       item["model_answer"],
                        "verdict":        g["verdict"],
                        "points":         g["points"],
                        "covered":        g["covered"],
                        "missed":         g["missed"],
                        "explanation":    item["explanation"],
                        "feedback":       g["feedback"],
                        "filename":       item["filename"],
                        "page":           item["page"],
                    })

            st.session_state.quiz_graded = graded_all
            st.session_state.quiz_confirm_submit = False
            _save_quiz_state()
            st.rerun()

        if next_clicked:
            st.session_state.quiz_user_answers[idx] = user_ans or ""
            _save_quiz_state()

            if not is_last:
                st.session_state.quiz_idx += 1
                st.session_state.quiz_confirm_submit = False
                _save_quiz_state()
                st.rerun()
            else:
                unanswered = [
                    i + 1 for i in range(len(questions))
                    if not str(st.session_state.quiz_user_answers.get(i, "")).strip()
                ]
                if unanswered:
                    st.session_state.quiz_confirm_submit = True
                else:
                    _run_grading()

        if st.session_state.quiz_confirm_submit:
            unanswered = [
                i + 1 for i in range(len(questions))
                if not str(st.session_state.quiz_user_answers.get(i, "")).strip()
            ]
            if unanswered:
                missing_str = ", ".join(f"Q{n}" for n in unanswered)
                st.warning(
                    f"Unanswered question(s): {missing_str}. "
                    "Use Back or the progress row to answer them, or submit anyway."
                )
                if st.button("Submit anyway", type="primary", key="quiz_submit_anyway"):
                    st.session_state.quiz_user_answers[idx] = user_ans or ""
                    _run_grading()
            else:
                st.session_state.quiz_confirm_submit = False

    else:
        # ── Results screen ────────────────────────────────────────────────────
        graded = st.session_state.quiz_graded
        score = sum(g["points"] for g in graded)
        total_q = len(graded)
        pct = (score / total_q * 100) if total_q else 0.0

        st.subheader(f"Score: {score:g} / {total_q} ({pct:.0f}%)")

        verdict_badges = {
            "correct":           "✅ Correct (1 pt)",
            "partially_correct": "🟡 Partially correct (0.5 pt)",
            "incorrect":         "❌ Incorrect (0 pt)",
        }

        for i, g in enumerate(graded, start=1):
            badge = verdict_badges.get(g["verdict"], "❌ Incorrect (0 pt)")
            st.markdown(f"**Q{i}. {g['question']}** — {badge}")
            st.write(f"- Your answer: {g['user_answer']}")
            st.write(f"- Correct answer: {g['expected']}")
            if g["covered"]:
                st.write(f"- Covered key points: {', '.join(g['covered'])}")
            if g["missed"]:
                st.write(f"- Missed key points: {', '.join(g['missed'])}")
            if g["feedback"]:
                st.write(f"- Feedback: {g['feedback']}")
            if g["explanation"]:
                st.write(f"- Explanation: {g['explanation']}")
            st.caption(f"Source: {g['filename']} — Page {g['page']}")
            if i < total_q:
                st.divider()

        col_retry, col_new = st.columns(2)
        with col_retry:
            if st.button("Retake same questions", key="quiz_retry_btn"):
                st.session_state.quiz_idx = 0
                st.session_state.quiz_user_answers = {}
                st.session_state.quiz_graded = None
                st.session_state.quiz_confirm_submit = False
                _clear_quiz_input_keys()
                _save_quiz_state()
                st.rerun()
        with col_new:
            if st.button("New quiz", type="primary", key="quiz_new_btn"):
                st.session_state.quiz_id = None
                st.session_state.quiz_questions = None
                st.session_state.quiz_source_chunks = []
                st.session_state.quiz_idx = 0
                st.session_state.quiz_user_answers = {}
                st.session_state.quiz_graded = None
                st.session_state.quiz_confirm_submit = False
                _clear_quiz_input_keys()
                st.query_params.pop("quiz", None)
                st.rerun()


with tab_builder:
    if "bb_active" not in st.session_state:
        st.session_state.bb_active = False
    if "bb_subject_active" not in st.session_state:
        st.session_state.bb_subject_active = None
    if "bb_round_qs" not in st.session_state:
        st.session_state.bb_round_qs = []
    if "bb_round_idx" not in st.session_state:
        st.session_state.bb_round_idx = 0
    if "bb_end_time" not in st.session_state:
        st.session_state.bb_end_time = 0.0
    if "bb_timed_out" not in st.session_state:
        st.session_state.bb_timed_out = False
    if "bb_round_results" not in st.session_state:
        st.session_state.bb_round_results = []
    if "bb_prev_blocks" not in st.session_state:
        st.session_state.bb_prev_blocks = {}

    subjects_with_files = [
        s for s in subjects if any((LIBRARY_DIR / s).glob("*.pdf"))
    ]

    if not subjects_with_files:
        st.info("Upload files to get started")
    else:
        bb_subject = st.selectbox(
            "Subject",
            options=subjects_with_files,
            key="bb_subject_select",
        )

        # Reset active round if user switches subjects
        if (
            st.session_state.bb_subject_active is not None
            and st.session_state.bb_subject_active != bb_subject
        ):
            st.session_state.bb_active = False
            st.session_state.bb_round_qs = []
            st.session_state.bb_round_results = []
            st.session_state.bb_timed_out = False

        valid_files = {p.name for p in (LIBRARY_DIR / bb_subject).glob("*.pdf")}
        bank = block_builder.load_bank(bb_subject)
        bank, removed_stale = block_builder.prune_stale_questions(bank, valid_files)
        if removed_stale > 0:
            block_builder.save_bank(bb_subject, bank)
            st.info(f"Removed {removed_stale} stale question(s) from deleted or moved PDFs.")

        blocks = block_builder.load_castle(bb_subject)
        stage_name, next_ms = block_builder.compute_stage(blocks)

        col_castle, col_game = st.columns([1, 1])

        with col_castle:
            workshop_view = st.toggle("Workshop view", value=False, key="bb_workshop_view")
            st.subheader(f"Castle: {stage_name}")
            st.metric("Total Blocks", blocks)
            if next_ms is not None:
                prev_ms = 0
                for thresh, _ in reversed(block_builder.MILESTONES):
                    if blocks >= thresh:
                        prev_ms = thresh
                span = max(1, next_ms - prev_ms)
                st.progress(min(1.0, (blocks - prev_ms) / span))
                next_stage_name, _ = block_builder.compute_stage(next_ms)
                st.caption(f"Next milestone at {next_ms} blocks ({next_ms - blocks} to go)")
                st.markdown(
                    f'<span style="opacity: 0.45; font-size: 0.9rem;">'
                    f'Next stage teaser: {next_stage_name}</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.progress(1.0)
                st.caption("Max milestone reached (100+ blocks)!")

            if workshop_view:
                st.image(get_castle_png(blocks), use_container_width=True)
            else:
                painted_png = get_painted_castle_png(blocks)
                if painted_png is None:
                    st.info(
                        "Painted castle images not found in assets/castle/. "
                        "Showing Workshop view instead."
                    )
                    st.image(get_castle_png(blocks), use_container_width=True)
                else:
                    prev_blocks = st.session_state.bb_prev_blocks.get(bb_subject, blocks)
                    if blocks > prev_blocks:
                        prev_png = get_painted_castle_png(prev_blocks)
                        if prev_png is not None:
                            b64_prev = base64.b64encode(prev_png).decode("ascii")
                            b64_new = base64.b64encode(painted_png).decode("ascii")
                            st.markdown(
                                "<style>\n"
                                "@keyframes castleCrossfade { 0% { opacity: 0; } 100% { opacity: 1; } }\n"
                                ".castle-xfade { position: relative; width: 100%; overflow: hidden; border-radius: 8px; }\n"
                                ".castle-xfade img { width: 100%; display: block; image-rendering: pixelated; }\n"
                                ".castle-xfade img.xfade-top { position: absolute; top: 0; left: 0; animation: castleCrossfade 0.5s ease-out forwards; }\n"
                                "</style>\n"
                                '<div class="castle-xfade">\n'
                                f'<img src="data:image/png;base64,{b64_prev}" alt="Previous castle state"/>\n'
                                f'<img class="xfade-top" src="data:image/png;base64,{b64_new}" alt="Updated castle state"/>\n'
                                "</div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.image(painted_png, use_container_width=True)
                    else:
                        st.image(painted_png, use_container_width=True)
                    st.session_state.bb_prev_blocks[bb_subject] = blocks

        with col_game:
            unseen_count = block_builder.count_unseen(bank)
            wrong_count = len(bank.get("wrong_ids", []))
            total_bank = len(bank.get("questions", []))
            st.caption(
                f"Bank: {total_bank} total | {unseen_count} unseen | {wrong_count} to review"
            )

            if not st.session_state.bb_active and not st.session_state.bb_round_results:
                # ── Bank fill/refill + Round setup ────────────────────────────
                if st.button(
                    "Build / Refill bank (10 MCQs)",
                    disabled=st.session_state.bb_active,
                    key="bb_fill_btn",
                ):
                    bb_sig = _library_signature((bb_subject,))
                    bb_index = build_search_index(bb_sig, (bb_subject,))
                    if bb_index is None:
                        st.warning("This subject has no readable chunks.")
                    else:
                        try:
                            with st.spinner("Generating 10 multiple-choice questions for the bank..."):
                                sampled = _sample_subject_chunks(bb_index[0], max_chunks=15)
                                existing_qs = [q["question"] for q in bank["questions"]][-25:]
                                prompt = build_quiz_prompt(
                                    num_questions=10,
                                    question_type="Multiple choice",
                                    chunks=sampled,
                                    topic="",
                                    previous_questions=existing_qs,
                                )
                                raw_json = read_pdfs.generate(prompt, temperature=QUIZ_TEMPERATURE)
                                parsed = parse_quiz_json(raw_json)

                            if parsed is None:
                                st.warning("Could not parse bank JSON. Please try again.")
                            else:
                                mc_only = [q for q in parsed if q["type"] == "multiple_choice"]
                                block_builder.assign_question_ids(mc_only)
                                block_builder.shuffle_question_options(mc_only)
                                bank["questions"].extend(mc_only)
                                block_builder.save_bank(bb_subject, bank)
                                st.success(f"Added {len(mc_only)} questions to '{bb_subject}' bank.")
                                st.rerun()
                        except Exception as exc:
                            _handle_api_error(exc)

                sec_per_q = st.slider(
                    "Seconds per question",
                    min_value=10,
                    max_value=60,
                    value=20,
                    step=5,
                    key="bb_sec_per_q",
                )

                available_for_round = min(wrong_count, 2) + unseen_count
                if available_for_round == 0:
                    st.info("No unseen or review questions left. Click 'Build / Refill bank (10 MCQs)'.")
                else:
                    if st.button("Start round (5 questions)", type="primary", key="bb_start_btn"):
                        round_qs = block_builder.pick_round(bank, round_size=5, max_wrong=2)
                        st.session_state.bb_active = True
                        st.session_state.bb_subject_active = bb_subject
                        st.session_state.bb_round_qs = round_qs
                        st.session_state.bb_round_idx = 0
                        st.session_state.bb_end_time = time.time() + len(round_qs) * sec_per_q
                        st.session_state.bb_timed_out = False
                        st.session_state.bb_round_results = []
                        st.rerun()

            elif st.session_state.bb_active:
                # ── Active timed round ────────────────────────────────────────
                @st.fragment(run_every=1)
                def _bb_countdown():
                    rem = max(0, int(st.session_state.bb_end_time - time.time()))
                    st.metric("Time Remaining", f"{rem}s")
                    if rem <= 0 and st.session_state.bb_active:
                        st.session_state.bb_active = False
                        st.session_state.bb_timed_out = True
                        st.rerun(scope="app")

                _bb_countdown()

                round_qs = st.session_state.bb_round_qs
                r_idx = st.session_state.bb_round_idx
                q = round_qs[r_idx]

                st.caption(f"Question {r_idx + 1} of {len(round_qs)}")
                st.markdown(f"**{q['question']}**")
                choice = st.radio(
                    "Choose an answer:",
                    options=q["options"],
                    index=None,
                    key=f"bb_choice_{r_idx}_{q['id']}",
                )

                if st.button("Submit answer", type="primary", key=f"bb_submit_{r_idx}"):
                    if time.time() > st.session_state.bb_end_time:
                        st.session_state.bb_active = False
                        st.session_state.bb_timed_out = True
                        st.rerun()
                    elif choice is None:
                        st.warning("Pick an option before submitting.")
                    else:
                        bank, new_blocks, is_ok = block_builder.apply_answer(
                            bank, blocks, q, choice
                        )
                        block_builder.save_bank(bb_subject, bank)
                        block_builder.save_castle(bb_subject, new_blocks)

                        st.session_state.bb_round_results.append({
                            "question":    q["question"],
                            "user_answer": choice,
                            "correct_answer": q["correct_answer"],
                            "is_correct":  is_ok,
                            "explanation": q.get("explanation", ""),
                            "filename":    q.get("filename", ""),
                            "page":        q.get("page", ""),
                        })

                        if r_idx + 1 < len(round_qs):
                            st.session_state.bb_round_idx += 1
                        else:
                            st.session_state.bb_active = False
                        st.rerun()

            else:
                # ── Round finished / timed out ────────────────────────────────
                if st.session_state.bb_timed_out:
                    st.warning("Time is up! Round ended.")
                else:
                    st.success("Round complete!")

                r_results = st.session_state.bb_round_results
                earned = sum(1 for r in r_results if r["is_correct"])
                st.write(f"Blocks earned this round: **+{earned}** (out of {len(r_results)} answered)")

                for i, r in enumerate(r_results, start=1):
                    icon = "✅ +1 block" if r["is_correct"] else "❌ 0 blocks (saved for review)"
                    st.markdown(f"**{i}. {r['question']}** — {icon}")
                    st.caption(
                        f"Your answer: {r['user_answer']} | Correct: {r['correct_answer']} "
                        f"({r['filename']} p.{r['page']})"
                    )

                if st.button("Play another round", type="primary", key="bb_again_btn"):
                    st.session_state.bb_round_results = []
                    st.session_state.bb_round_qs = []
                    st.session_state.bb_timed_out = False
                    st.rerun()
