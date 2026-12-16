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


def _build_castle_order() -> list[dict]:
    """
    Build the ordered list of 100 castle SVG pieces:
      0-9   : Foundation (10)
      10-24 : Outer Wall (15)
      25-49 : Watchtower (25)
      50-74 : Inner Keep (25)
      75-89 : Gate & Battlements (15)
      90-99 : Banners & Golden Spire (10)
    """
    pieces: list[dict] = []

    # 1. Foundation stones (10 pieces)
    for i in range(10):
        pieces.append({
            "shape": "rect",
            "x": 40 + i * 32,
            "y": 229,
            "w": 32,
            "h": 16,
            "color": "#64748B" if i % 2 == 0 else "#78716C",
            "stage": "Foundation",
        })

    # 2. Outer Wall (15 pieces: 3 rows x 5 wide stones)
    wall_colors = ["#94A3B8", "#A8A29E", "#CBD5E1"]
    for row in range(3):
        for col in range(5):
            pieces.append({
                "shape": "rect",
                "x": 90 + col * 44,
                "y": 211 - row * 18,
                "w": 44,
                "h": 18,
                "color": wall_colors[(row + col) % 3],
                "stage": "Outer Wall",
            })

    # 3. Watchtower (25 pieces: left & right towers, slits, cornices, roofs)
    for row in range(6):
        y = 213 - row * 16
        c_left = "#94A3B8" if row % 2 == 0 else "#64748B"
        c_right = "#64748B" if row % 2 == 0 else "#94A3B8"
        pieces.append({
            "shape": "rect", "x": 42, "y": y, "w": 44, "h": 16,
            "color": c_left, "stage": "Watchtower",
        })
        pieces.append({
            "shape": "rect", "x": 314, "y": y, "w": 44, "h": 16,
            "color": c_right, "stage": "Watchtower",
        })
    # 3 buttress stones at tower bases
    for x in (46, 326, 56):
        pieces.append({
            "shape": "rect", "x": x, "y": 221, "w": 18, "h": 8,
            "color": "#475569", "stage": "Watchtower",
        })
    # 4 cornice blocks at top of watchtowers
    for x in (38, 64, 310, 336):
        pieces.append({
            "shape": "rect", "x": x, "y": 123, "w": 26, "h": 10,
            "color": "#CBD5E1", "stage": "Watchtower",
        })
    # 4 arrow-slit windows
    for x, y in ((61, 150), (61, 186), (333, 150), (333, 186)):
        pieces.append({
            "shape": "rect", "x": x, "y": y, "w": 6, "h": 16,
            "color": "#1E293B", "stage": "Watchtower",
        })
    # 2 conical roofs
    pieces.append({
        "shape": "polygon",
        "points": "38,123 64,88 90,123",
        "color": "#B91C1C",
        "stage": "Watchtower",
    })
    pieces.append({
        "shape": "polygon",
        "points": "310,123 336,88 362,123",
        "color": "#B91C1C",
        "stage": "Watchtower",
    })

    # 4. Inner Keep (25 pieces: 5x4 blocks + 3 windows + 2 cornice beams)
    keep_colors = ["#CBD5E1", "#94A3B8"]
    for row in range(5):
        for col in range(4):
            pieces.append({
                "shape": "rect",
                "x": 134 + col * 33,
                "y": 159 - row * 16,
                "w": 33,
                "h": 16,
                "color": keep_colors[(row + col) % 2],
                "stage": "Inner Keep",
            })
    for x in (154, 196, 238):
        pieces.append({
            "shape": "rect", "x": x, "y": 116, "w": 8, "h": 18,
            "color": "#1E293B", "stage": "Inner Keep",
        })
    for x in (130, 200):
        pieces.append({
            "shape": "rect", "x": x, "y": 85, "w": 70, "h": 10,
            "color": "#E2E8F0", "stage": "Inner Keep",
        })

    # 5. Gate & Battlements (15 pieces: 5 gate pieces + 6 wall merlons + 4 keep merlons)
    pieces.extend([
        {"shape": "rect", "x": 174, "y": 190, "w": 52, "h": 55, "color": "#475569", "stage": "Gate & Battlements"},
        {"shape": "rect", "x": 180, "y": 198, "w": 40, "h": 47, "color": "#78350F", "stage": "Gate & Battlements"},
        {"shape": "rect", "x": 199, "y": 198, "w": 2,  "h": 47, "color": "#1E293B", "stage": "Gate & Battlements"},
        {"shape": "rect", "x": 180, "y": 212, "w": 40, "h": 3,  "color": "#334155", "stage": "Gate & Battlements"},
        {"shape": "rect", "x": 180, "y": 228, "w": 40, "h": 3,  "color": "#334155", "stage": "Gate & Battlements"},
    ])
    for x in (96, 132, 168, 212, 248, 284):
        pieces.append({
            "shape": "rect", "x": x, "y": 163, "w": 18, "h": 12,
            "color": "#CBD5E1", "stage": "Gate & Battlements",
        })
    for x in (136, 174, 212, 248):
        pieces.append({
            "shape": "rect", "x": x, "y": 73, "w": 16, "h": 12,
            "color": "#E2E8F0", "stage": "Gate & Battlements",
        })

    # 6. Banners & Golden Spire (10 pieces: 4 poles + 4 flags + 2 golden spire pieces)
    for pole_x, flag_points, flag_color in (
        (63,  "65,64 84,71 65,78",   "#EF4444"),
        (335, "337,64 356,71 337,78", "#EF4444"),
        (143, "145,51 163,58 145,65", "#2563EB"),
        (255, "257,51 275,58 257,65", "#2563EB"),
    ):
        pole_y = 64 if pole_x in (63, 335) else 51
        pieces.append({
            "shape": "rect", "x": pole_x, "y": pole_y, "w": 3, "h": 24,
            "color": "#334155", "stage": "Banners & Golden Spire",
        })
        pieces.append({
            "shape": "polygon", "points": flag_points,
            "color": flag_color, "stage": "Banners & Golden Spire",
        })

    pieces.append({
        "shape": "rect", "x": 192, "y": 54, "w": 16, "h": 20,
        "color": "#F59E0B", "stage": "Banners & Golden Spire",
    })
    pieces.append({
        "shape": "polygon", "points": "188,54 200,22 212,54",
        "color": "#FCD34D", "stage": "Banners & Golden Spire",
    })

    return pieces


BUILD_ORDER = _build_castle_order()


def render_castle_svg(blocks: int) -> str:
    """
    Render an SVG castle drawing the first min(blocks, 100) pieces from BUILD_ORDER
    on a sky and grass background, animating the newest piece.
    """
    count = min(max(0, int(blocks)), len(BUILD_ORDER))
    svg_parts = []

    for idx, piece in enumerate(BUILD_ORDER[:count]):
        cls = ' class="newest-piece"' if idx == count - 1 else ""
        stroke = "#1E293B"
        if piece["shape"] == "rect":
            svg_parts.append(
                f'<rect{cls} x="{piece["x"]}" y="{piece["y"]}" '
                f'width="{piece["w"]}" height="{piece["h"]}" '
                f'fill="{piece["color"]}" stroke="{stroke}" stroke-width="1.2" rx="1"/>'
            )
        else:
            svg_parts.append(
                f'<polygon{cls} points="{piece["points"]}" '
                f'fill="{piece["color"]}" stroke="{stroke}" stroke-width="1.2"/>'
            )

    pieces_markup = "\n".join(svg_parts)

    return (
        "<style>\n"
        "@keyframes blockDrop {\n"
        "  0% { opacity: 0; transform: translateY(-18px); filter: drop-shadow(0 0 8px #FCD34D); }\n"
        "  60% { opacity: 1; transform: translateY(0); filter: drop-shadow(0 0 10px #F59E0B); }\n"
        "  100% { opacity: 1; transform: translateY(0); filter: none; }\n"
        "}\n"
        ".newest-piece { animation: blockDrop 0.65s ease-out; }\n"
        ".castle-wrap { border-radius: 10px; overflow: hidden; border: 1px solid rgba(100,116,139,0.45); max-width: 440px; }\n"
        "</style>\n"
        '<div class="castle-wrap">\n'
        '<svg viewBox="0 0 400 280" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Castle progress">\n'
        '<defs><linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#7DD3FC"/>'
        '<stop offset="100%" stop-color="#E0F2FE"/>'
        '</linearGradient></defs>\n'
        '<rect x="0" y="0" width="400" height="245" fill="url(#skyGrad)"/>\n'
        '<circle cx="48" cy="42" r="18" fill="#FDE047" opacity="0.9"/>\n'
        '<ellipse cx="315" cy="46" rx="28" ry="11" fill="#FFFFFF" opacity="0.85"/>\n'
        '<ellipse cx="332" cy="42" rx="18" ry="10" fill="#FFFFFF" opacity="0.85"/>\n'
        '<rect x="0" y="245" width="400" height="35" fill="#22C55E"/>\n'
        '<rect x="0" y="245" width="400" height="6" fill="#4ADE80"/>\n'
        f'{pieces_markup}\n'
        '</svg>\n'
        '</div>'
    )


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
