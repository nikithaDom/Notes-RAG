"""
block_builder.py
----------------
UI-independent game logic and storage helpers for the Block Builder tab.
"""

import json
import uuid
import random
from pathlib import Path


GAME_BANKS_DIR = Path("game_banks")
CASTLES_DIR    = Path("castles")

MILESTONES = [
    (100, "Grand Castle"),
    (50,  "Inner Keep"),
    (25,  "Watchtower"),
    (10,  "Outer Wall"),
    (0,   "Foundation"),
]


def compute_stage(blocks: int) -> tuple[str, int | None]:
    """
    Return (stage_name, next_milestone_blocks) computed from total blocks.
    Returns next_milestone_blocks = None once blocks >= 100.
    """
    b = max(0, int(blocks))
    next_ms = None
    for threshold, name in MILESTONES:
        if b >= threshold:
            return name, next_ms
        next_ms = threshold
    return "Foundation", 10


def render_castle_grid(blocks: int) -> str:
    """
    Render a 10x10 emoji castle grid filled bottom-to-top up to 100 blocks.
    """
    filled = min(max(0, int(blocks)), 100)
    grid = [["⬜" for _ in range(10)] for _ in range(10)]

    for i in range(filled):
        row_from_bottom = i // 10
        col = i % 10
        row = 9 - row_from_bottom
        if row_from_bottom <= 1:
            grid[row][col] = "🟫"
        elif row_from_bottom <= 4:
            grid[row][col] = "🧱"
        elif row_from_bottom <= 8:
            grid[row][col] = "🟦"
        else:
            grid[row][col] = "🟨"

    return "\n".join("".join(r) for r in grid)


def shuffle_question_options(questions: list[dict]) -> list[dict]:
    """Shuffle each multiple-choice question's options in place."""
    for q in questions:
        opts = list(q.get("options") or [])
        if opts:
            random.shuffle(opts)
            q["options"] = opts
    return questions


def prune_stale_questions(bank: dict, valid_filenames: set[str]) -> tuple[dict, int]:
    """
    Remove questions whose source file is no longer in valid_filenames,
    and clean their IDs from wrong_ids and asked_ids.
    Returns (updated_bank, removed_count).
    """
    questions = bank.get("questions", [])
    kept = [q for q in questions if q.get("filename") in valid_filenames]
    removed_count = len(questions) - len(kept)

    if removed_count == 0:
        return bank, 0

    kept_ids = {q["id"] for q in kept}
    bank["questions"] = kept
    bank["wrong_ids"] = [qid for qid in bank.get("wrong_ids", []) if qid in kept_ids]
    bank["asked_ids"] = [qid for qid in bank.get("asked_ids", []) if qid in kept_ids]
    return bank, removed_count


def pick_round(
    bank: dict,
    round_size: int = 5,
    max_wrong: int = 2,
) -> list[dict]:
    """
    Pick up to round_size questions for a round:
      - Up to max_wrong review questions from wrong_ids first.
      - Fill remaining slots from unseen questions (not in asked_ids or wrong_ids).
    """
    by_id = {q["id"]: q for q in bank.get("questions", [])}
    wrong_ids = [qid for qid in bank.get("wrong_ids", []) if qid in by_id]
    asked_set = set(bank.get("asked_ids", []))
    wrong_set = set(wrong_ids)

    review_pick_ids = wrong_ids[:max_wrong]
    picked = [by_id[qid] for qid in review_pick_ids]

    unseen = [
        q for q in bank.get("questions", [])
        if q["id"] not in asked_set and q["id"] not in wrong_set
    ]
    random.shuffle(unseen)

    needed = max(0, round_size - len(picked))
    picked.extend(unseen[:needed])
    random.shuffle(picked)
    return picked


def apply_answer(
    bank: dict,
    castle_blocks: int,
    question: dict,
    user_answer: str,
) -> tuple[dict, int, bool]:
    """
    Grade a multiple-choice answer and update bank + castle_blocks.
    - Correct: +1 block, remove ID from wrong_ids, add ID to asked_ids.
    - Wrong: +0 blocks, add ID to wrong_ids if not already present.
    Returns (updated_bank, new_castle_blocks, is_correct).
    """
    qid = question["id"]
    is_correct = (
        str(user_answer or "").strip().lower()
        == str(question.get("correct_answer", "")).strip().lower()
    )

    wrong_ids = list(bank.get("wrong_ids", []))
    asked_ids = list(bank.get("asked_ids", []))

    if is_correct:
        castle_blocks += 1
        if qid in wrong_ids:
            wrong_ids.remove(qid)
        if qid not in asked_ids:
            asked_ids.append(qid)
    else:
        if qid not in wrong_ids:
            wrong_ids.append(qid)

    bank["wrong_ids"] = wrong_ids
    bank["asked_ids"] = asked_ids
    return bank, castle_blocks, is_correct


def count_unseen(bank: dict) -> int:
    """Count questions not yet answered right and not in wrong_ids."""
    used = set(bank.get("asked_ids", [])) | set(bank.get("wrong_ids", []))
    return sum(1 for q in bank.get("questions", []) if q["id"] not in used)


def load_bank(subject: str) -> dict:
    """Load game_banks/<subject>.json or return an empty bank."""
    path = GAME_BANKS_DIR / f"{subject}.json"
    if not path.exists():
        return {"questions": [], "wrong_ids": [], "asked_ids": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "questions": data.get("questions", []),
            "wrong_ids": data.get("wrong_ids", []),
            "asked_ids": data.get("asked_ids", []),
        }
    except Exception:
        return {"questions": [], "wrong_ids": [], "asked_ids": []}


def save_bank(subject: str, bank: dict) -> None:
    """Save bank to game_banks/<subject>.json."""
    GAME_BANKS_DIR.mkdir(parents=True, exist_ok=True)
    path = GAME_BANKS_DIR / f"{subject}.json"
    path.write_text(
        json.dumps(bank, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_castle(subject: str) -> int:
    """Load only the integer block count from castles/<subject>.json."""
    path = CASTLES_DIR / f"{subject}.json"
    if not path.exists():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return max(0, int(data.get("blocks", 0)))
    except Exception:
        return 0


def save_castle(subject: str, blocks: int) -> None:
    """Save only the block count to castles/<subject>.json."""
    CASTLES_DIR.mkdir(parents=True, exist_ok=True)
    path = CASTLES_DIR / f"{subject}.json"
    path.write_text(
        json.dumps({"blocks": max(0, int(blocks))}, indent=2),
        encoding="utf-8",
    )


def assign_question_ids(questions: list[dict]) -> list[dict]:
    """Attach a unique id to each question dict if missing."""
    for q in questions:
        if not q.get("id"):
            q["id"] = uuid.uuid4().hex[:8]
    return questions
