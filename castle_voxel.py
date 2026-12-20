"""
castle_voxel.py
---------------
Isometric pixel-art voxel castle defined as editable ASCII layers (z = 0 upward),
grouped into 100 construction steps and rendered with Pillow using 2:1 isometric
projection, top-left lighting, subtle brick/stone texture, and a dithered backdrop.
"""

import io
from PIL import Image, ImageDraw


# ── Legend for ASCII layers ───────────────────────────────────────────────────
#   . = empty
#   S = stone (foundation, outer wall, battlements)
#   T = tower stone (watchtowers, inner keep)
#   R = roof (terracotta/red roof)
#   D = gate (dark wood gate)
#   W = window (dark arrow slit / window)
#   F = flag (banner)
#   G = gold (golden spire)

CASTLE_LAYERS: list[list[str]] = [
    # z = 0: Foundation (11x11)
    [
        "...........",
        ".SSSSSSSSS.",
        ".SSSSSSSSS.",
        ".SS..S..SS.",
        ".S.SSSSS.S.",
        ".SSSSSSSSS.",
        ".S.SSSSS.S.",
        ".SS..S..SS.",
        ".SSSSSSSSS.",
        ".SSSSSSSSS.",
        "...........",
    ],
    # z = 1: Lower outer wall, watchtower bases, inner keep base, gate
    [
        "...........",
        ".TTSSSSSTT.",
        ".TT.....TT.",
        ".S..TTT..S.",
        ".S..TTT..S.",
        ".S..TTT..S.",
        ".S.......S.",
        ".S.......S.",
        ".TT.....TT.",
        ".TT.SDD.TT.",
        "...........",
    ],
    # z = 2: Upper outer wall, watchtowers, inner keep, gate
    [
        "...........",
        ".TTSSSSSTT.",
        ".TT.....TT.",
        ".S..TWT..S.",
        ".S..TTT..S.",
        ".S..WTT..S.",
        ".S.......S.",
        ".S.......S.",
        ".TT.....TT.",
        ".TT.SDD.TT.",
        "...........",
    ],
    # z = 3: Battlements on outer wall, gate arch, watchtowers & keep rise
    [
        "...........",
        ".TTS.S.STT.",
        ".TW.....WT.",
        ".S..TTT..S.",
        "....TTT....",
        ".S..TTT..S.",
        "........... ",
        ".S.......S.",
        ".TW.....WT.",
        ".TT.SSS.TT.",
        "...........",
    ],
    # z = 4: Watchtower upper body + inner keep upper body
    [
        "...........",
        ".TT.....TT.",
        ".TT.....TT.",
        "....TWT....",
        "....TTT....",
        "....WTT....",
        "...........",
        "...........",
        ".TT.....TT.",
        ".TT.....TT.",
        "...........",
    ],
    # z = 5: Watchtower roofs + inner keep battlements/cornice
    [
        "...........",
        ".RR.....RR.",
        ".RR.....RR.",
        "....TTT....",
        "....TTT....",
        "....TTT....",
        "...........",
        "...........",
        ".RR.....RR.",
        ".RR.....RR.",
        "...........",
    ],
    # z = 6: Watchtower flags + inner keep roof
    [
        "...........",
        ".F.......F.",
        "...........",
        "....RRR....",
        "....RRR....",
        "....RRR....",
        "...........",
        "...........",
        "...........",
        ".F.......F.",
        "...........",
    ],
    # z = 7: Watchtower flag tips + inner keep upper roof / spire base
    [
        "...........",
        ".F.......F.",
        "...........",
        "...........",
        ".....G.....",
        "...........",
        "...........",
        "...........",
        "...........",
        ".F.......F.",
        "...........",
    ],
    # z = 8: Golden spire middle
    [
        "...........",
        "...........",
        "...........",
        "...........",
        ".....G.....",
        "...........",
        "...........",
        "...........",
        "...........",
        "...........",
        "...........",
    ],
    # z = 9: Golden spire peak
    [
        "...........",
        "...........",
        "...........",
        "...........",
        ".....G.....",
        "...........",
        "...........",
        "...........",
        "...........",
        "...........",
        "...........",
    ],
]

# Trim any trailing spaces in ASCII rows
CASTLE_LAYERS = [[row.strip() for row in layer] for layer in CASTLE_LAYERS]


# ── Limited Pixel-Art Palette: (top_rgb, left_rgb, right_rgb) ─────────────────
# Light comes from the top-left: top is brightest, left is medium, right is darkest.
PALETTE: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "S": ((196, 203, 212), (148, 157, 170), (102, 112, 128)),  # Stone
    "T": ((214, 206, 194), (170, 159, 146), (124, 114, 102)),  # Tower stone
    "R": ((216, 84, 74),   (174, 54, 48),   (130, 36, 34)),    # Roof
    "D": ((150, 96, 56),   (112, 68, 36),   (78, 44, 22)),     # Gate wood
    "W": ((56, 66, 82),    (38, 46, 60),    (24, 30, 42)),     # Window
    "F": ((74, 144, 226),  (48, 108, 184),  (32, 76, 138)),    # Flag
    "G": ((252, 216, 76),  (230, 174, 34),  (182, 128, 18)),   # Gold spire
}


def _split_into_n_buckets(items: list[tuple[int, int, int, str]], n: int) -> list[list[tuple[int, int, int, str]]]:
    """Split an ordered list of voxels into exactly n non-empty (when possible) buckets."""
    buckets: list[list[tuple[int, int, int, str]]] = [[] for _ in range(n)]
    if not items:
        return buckets
    for idx, item in enumerate(items):
        b = min(n - 1, (idx * n) // len(items))
        buckets[b].append(item)
    return buckets


def _build_steps() -> list[tuple[str, list[tuple[int, int, int, str]]]]:
    """
    Group every non-empty voxel in CASTLE_LAYERS into 100 ordered build steps:
      Steps  1-10 : Foundation (10)
      Steps 11-25 : Outer Wall (15)
      Steps 26-50 : Watchtower (25)
      Steps 51-75 : Inner Keep (25)
      Steps 76-90 : Gate & Battlements (15)
      Steps 91-100: Flags & Golden Spire (10)
    """
    foundation: list[tuple[int, int, int, str]] = []
    outer_wall: list[tuple[int, int, int, str]] = []
    watchtower: list[tuple[int, int, int, str]] = []
    inner_keep: list[tuple[int, int, int, str]] = []
    gate_battlements: list[tuple[int, int, int, str]] = []
    flags_spire: list[tuple[int, int, int, str]] = []

    for z, layer in enumerate(CASTLE_LAYERS):
        for y, row in enumerate(layer):
            for x, ch in enumerate(row):
                if ch == ".":
                    continue
                vox = (x, y, z, ch)
                is_corner_tower = (x in (1, 2, 8, 9)) and (y in (1, 2, 8, 9))
                is_inner_keep = (3 <= x <= 7) and (3 <= y <= 7)

                if z == 0:
                    foundation.append(vox)
                elif ch in ("F", "G"):
                    flags_spire.append(vox)
                elif ch == "D" or (z == 3 and not is_corner_tower and not is_inner_keep):
                    gate_battlements.append(vox)
                elif is_corner_tower:
                    watchtower.append(vox)
                elif is_inner_keep:
                    inner_keep.append(vox)
                else:
                    outer_wall.append(vox)

    # Sort each phase bottom-to-top, back-to-front for natural construction
    for group in (foundation, outer_wall, watchtower, inner_keep, gate_battlements, flags_spire):
        group.sort(key=lambda v: (v[2], v[0] + v[1], v[0]))

    steps: list[tuple[str, list[tuple[int, int, int, str]]]] = []
    phase_specs = [
        ("Foundation", foundation, 10),
        ("Outer Wall", outer_wall, 15),
        ("Watchtower", watchtower, 25),
        ("Inner Keep", inner_keep, 25),
        ("Gate & Battlements", gate_battlements, 15),
        ("Flags & Golden Spire", flags_spire, 10),
    ]
    for stage_name, group, count in phase_specs:
        for bucket in _split_into_n_buckets(group, count):
            steps.append((stage_name, bucket))

    return steps


BUILD_STEPS = _build_steps()


# ── 2:1 Isometric Pixel-Art Renderer ──────────────────────────────────────────
LOW_W, LOW_H = 220, 176
SCALE = 3
HALF_W = 6
HALF_H = 3
CUBE_H = 7
ORIGIN_X = LOW_W // 2
ORIGIN_Y = 74


def _iso_project(x: int, y: int, z: int) -> tuple[int, int]:
    """2:1 isometric projection returning the top-center vertex of the voxel."""
    sx = ORIGIN_X + (x - y) * HALF_W
    sy = ORIGIN_Y + (x + y) * HALF_H - z * CUBE_H
    return sx, sy


def _draw_backdrop(img: Image.Image) -> None:
    """Draw a dithered sky, grass lawn, moat ring, and pixel trees."""
    px = img.load()

    # 1. Ordered 2x2 Bayer dithered sky
    sky_bands = [
        (0,   (112, 178, 238)),
        (30,  (138, 198, 246)),
        (64,  (168, 218, 252)),
        (96,  (198, 232, 254)),
    ]
    bayer = ((0, 2), (3, 1))
    for py in range(LOW_H):
        # Find band
        band_idx = 0
        for i, (y_start, _) in enumerate(sky_bands):
            if py >= y_start:
                band_idx = i
        c1 = sky_bands[band_idx][1]
        c2 = sky_bands[min(band_idx + 1, len(sky_bands) - 1)][1]
        y_a = sky_bands[band_idx][0]
        y_b = sky_bands[min(band_idx + 1, len(sky_bands) - 1)][0]
        frac = (py - y_a) / max(1, y_b - y_a) if band_idx < len(sky_bands) - 1 else 0.0

        for px_x in range(LOW_W):
            thresh = (bayer[py % 2][px_x % 2] + 0.5) / 4.0
            px[px_x, py] = c2 if frac > thresh else c1

    draw = ImageDraw.Draw(img)

    # 2. Grass base ground (isometric diamond covering grid -3..13)
    top_pt   = _iso_project(-3, -3, -1)
    right_pt = _iso_project(14, -3, -1)
    bot_pt   = _iso_project(14, 14, -1)
    left_pt  = _iso_project(-3, 14, -1)
    draw.polygon([top_pt, right_pt, bot_pt, left_pt], fill=(84, 168, 72))

    # Fill lower horizon with grass so no sky shows under the diamond
    draw.polygon(
        [left_pt, bot_pt, right_pt, (LOW_W, right_pt[1]), (LOW_W, LOW_H), (0, LOW_H), (0, left_pt[1])],
        fill=(72, 148, 62),
    )

    # Subtle grass pixel texture inside ground
    for gx in range(-2, 14):
        for gy in range(-2, 14):
            sx, sy = _iso_project(gx, gy, -1)
            if (gx * 7 + gy * 13) % 5 == 0 and 0 <= sx < LOW_W and 0 <= sy < LOW_H:
                px[sx, sy] = (104, 190, 88)

    # 3. Moat water ring around the castle (x/y from -1..11, inner island 1..10)
    m_top   = _iso_project(-1, -1, -1)
    m_right = _iso_project(12, -1, -1)
    m_bot   = _iso_project(12, 12, -1)
    m_left  = _iso_project(-1, 12, -1)
    draw.polygon([m_top, m_right, m_bot, m_left], fill=(56, 134, 198), outline=(42, 102, 158))

    # Inner grass island for the castle (x=1..10, y=1..10)
    i_top   = _iso_project(1, 1, -1)
    i_right = _iso_project(10, 1, -1)
    i_bot   = _iso_project(10, 10, -1)
    i_left  = _iso_project(1, 10, -1)
    draw.polygon([i_top, i_right, i_bot, i_left], fill=(92, 178, 78))

    # Bridge across the moat at the front gate (y=10..12, x=4..6)
    b1 = _iso_project(4, 10, -1)
    b2 = _iso_project(6, 10, -1)
    b3 = _iso_project(6, 12, -1)
    b4 = _iso_project(4, 12, -1)
    draw.polygon([b1, b2, b3, b4], fill=(150, 96, 56), outline=(92, 54, 28))

    # 4. A few pixel-art trees outside the moat
    for tx, ty in ((-2, 4), (-2, 9), (13, 3), (13, 10), (3, -2)):
        sx, sy = _iso_project(tx, ty, 0)
        # Trunk
        draw.rectangle([sx - 1, sy - 4, sx + 1, sy + 2], fill=(108, 66, 34))
        # Layered foliage
        draw.rectangle([sx - 5, sy - 11, sx + 5, sy - 4], fill=(46, 124, 52))
        draw.rectangle([sx - 3, sy - 14, sx + 3, sy - 7], fill=(66, 154, 68))
        if 0 <= sx - 1 < LOW_W and 0 <= sy - 12 < LOW_H:
            px[sx - 1, sy - 12] = (104, 190, 88)


def _draw_voxel(
    img: Image.Image,
    x: int,
    y: int,
    z: int,
    kind: str,
    highlight: bool = False,
) -> None:
    """Draw one 2:1 isometric voxel with 3 shaded faces and subtle pixel texture."""
    top_col, left_col, right_col = PALETTE.get(kind, PALETTE["S"])
    if highlight:
        top_col   = tuple(min(255, c + 36) for c in top_col)
        left_col  = tuple(min(255, c + 30) for c in left_col)
        right_col = tuple(min(255, c + 24) for c in right_col)

    draw = ImageDraw.Draw(img)
    cx, cy = _iso_project(x, y, z)

    # Top diamond vertices
    t_top   = (cx, cy)
    t_right = (cx + HALF_W, cy + HALF_H)
    t_bot   = (cx, cy + 2 * HALF_H)
    t_left  = (cx - HALF_W, cy + HALF_H)

    # Bottom vertices (CUBE_H below top)
    b_right = (t_right[0], t_right[1] + CUBE_H)
    b_bot   = (t_bot[0],   t_bot[1]   + CUBE_H)
    b_left  = (t_left[0],  t_left[1]  + CUBE_H)

    edge = (248, 208, 64) if highlight else (36, 42, 52)

    draw.polygon([t_top, t_right, t_bot, t_left], fill=top_col, outline=edge)
    draw.polygon([t_left, t_bot, b_bot, b_left], fill=left_col, outline=edge)
    draw.polygon([t_bot, t_right, b_right, b_bot], fill=right_col, outline=edge)

    # Subtle brick/stone pixel texture on stone & tower stone
    if kind in ("S", "T") and not highlight:
        px = img.load()
        seed = (x * 17 + y * 31 + z * 43) % 7
        tx, ty = cx - 2 + (seed % 3), cy + 2 * HALF_H + 2 + (seed % 2)
        if 0 <= tx < LOW_W and 0 <= ty < LOW_H:
            px[tx, ty] = tuple(max(0, c - 26) for c in left_col)


def render_castle_image(blocks: int) -> bytes:
    """
    Render the isometric pixel-art castle for `blocks` (0..100) steps,
    upscaled with nearest-neighbor filtering, and return PNG bytes.
    """
    step_count = min(max(0, int(blocks)), len(BUILD_STEPS))
    img = Image.new("RGB", (LOW_W, LOW_H))
    _draw_backdrop(img)

    # Collect visible voxels tagged with whether they belong to the newest step
    to_draw: list[tuple[int, int, int, str, bool]] = []
    for step_idx in range(step_count):
        is_newest = (step_idx == step_count - 1)
        _, voxels = BUILD_STEPS[step_idx]
        for x, y, z, ch in voxels:
            to_draw.append((x, y, z, ch, is_newest))

    # Painter's order: back-to-front (x + y ascending), then bottom-to-top (z ascending)
    to_draw.sort(key=lambda v: (v[0] + v[1], v[2], v[0]))

    for x, y, z, ch, is_newest in to_draw:
        _draw_voxel(img, x, y, z, ch, highlight=is_newest)

    upscaled = img.resize((LOW_W * SCALE, LOW_H * SCALE), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    upscaled.save(buf, format="PNG")
    return buf.getvalue()
