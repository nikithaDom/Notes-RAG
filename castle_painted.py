"""
castle_painted.py
-----------------
Composes the painted castle view from assets/castle/stage_0.png .. stage_4.png
for milestones 0, 10, 25, 50, and 100 blocks using pixel-aligned tiles ordered
with a seeded bottom-to-top biased shuffle, sparkle on newly revealed tiles,
and nearest-neighbor scaling.
"""

import io
import random
from pathlib import Path
# pyrefly: ignore[missing-import]
from PIL import Image, ImageDraw


ASSETS_DIR = Path("assets/castle")
STAGE_MILESTONES = [0, 10, 25, 50, 100]
DEFAULT_TILE_SIZE = 16


def stage_paths() -> list[Path]:
    """Return the expected paths for stage_0.png through stage_4.png."""
    return [ASSETS_DIR / f"stage_{i}.png" for i in range(len(STAGE_MILESTONES))]


def missing_stages() -> list[Path]:
    """Return any missing stage image paths."""
    return [p for p in stage_paths() if not p.exists()]


def _upscale_nearest(img: Image.Image, min_width: int = 600) -> Image.Image:
    """Scale up by an integer factor using nearest-neighbor so pixels stay crisp."""
    w, h = img.size
    if w >= min_width:
        return img
    scale = max(2, (min_width + w - 1) // w)
    return img.resize((w * scale, h * scale), Image.Resampling.NEAREST)


def _ordered_tiles(
    w: int,
    h: int,
    tile_size: int,
    seed: int,
) -> list[tuple[int, int, int, int]]:
    """
    Split (w, h) into pixel-aligned tiles and order them by a seeded shuffle
    biased toward bottom-to-top (-y0 + jitter).
    """
    rng = random.Random(seed)
    tiles: list[tuple[float, tuple[int, int, int, int]]] = []
    jitter_span = h * 0.25

    for y0 in range(0, h, tile_size):
        y1 = min(h, y0 + tile_size)
        for x0 in range(0, w, tile_size):
            x1 = min(w, x0 + tile_size)
            key = -float(y0) + rng.uniform(-jitter_span, jitter_span)
            tiles.append((key, (x0, y0, x1, y1)))

    tiles.sort(key=lambda item: item[0])
    return [box for _, box in tiles]


def _draw_sparkle(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int = 4) -> None:
    """Draw a small 4-point pixel sparkle at (cx, cy)."""
    draw.line([(cx - r, cy), (cx + r, cy)], fill=(254, 240, 138, 220), width=1)
    draw.line([(cx, cy - r), (cx, cy + r)], fill=(254, 240, 138, 220), width=1)
    draw.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=(255, 255, 255, 245))


def render_painted_castle(blocks: int, tile_size: int | None = None) -> bytes | None:
    """
    Compose the painted castle PNG for `blocks`.
    Returns None if any of stage_0.png .. stage_4.png is missing.
    """
    if missing_stages():
        return None

    paths = stage_paths()
    b = max(0, int(blocks))

    if b >= STAGE_MILESTONES[-1]:
        with Image.open(paths[-1]) as im:
            out = _upscale_nearest(im.convert("RGBA"))
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue()

    # Find the two surrounding stages
    lo_idx = 0
    for i, thresh in enumerate(STAGE_MILESTONES[:-1]):
        if b >= thresh:
            lo_idx = i
    hi_idx = lo_idx + 1

    lo_thresh = STAGE_MILESTONES[lo_idx]
    hi_thresh = STAGE_MILESTONES[hi_idx]
    span = max(1, hi_thresh - lo_thresh)
    frac = (b - lo_thresh) / span
    prev_frac = max(0.0, (b - 1 - lo_thresh) / span) if b > lo_thresh else 0.0

    with Image.open(paths[lo_idx]) as im_lo, Image.open(paths[hi_idx]) as im_hi:
        base = im_lo.convert("RGBA")
        nxt = im_hi.convert("RGBA")
        if nxt.size != base.size:
            nxt = nxt.resize(base.size, Image.Resampling.NEAREST)

        w, h = base.size
        ts = tile_size if tile_size is not None else (8 if w < 300 else DEFAULT_TILE_SIZE)
        tiles = _ordered_tiles(w, h, ts, seed=1000 + lo_idx)

        n_reveal = int(round(len(tiles) * frac))
        prev_reveal = int(round(len(tiles) * prev_frac))

        for x0, y0, x1, y1 in tiles[:n_reveal]:
            base.paste(nxt.crop((x0, y0, x1, y1)), (x0, y0))

        # Highlight newly revealed tiles with a short sparkle
        new_tiles = tiles[prev_reveal:n_reveal]
        if new_tiles:
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            step = max(1, len(new_tiles) // 24)
            for idx, (x0, y0, x1, y1) in enumerate(new_tiles):
                if idx % step == 0:
                    _draw_sparkle(draw, (x0 + x1) // 2, (y0 + y1) // 2, r=max(2, ts // 3))
            base = Image.alpha_composite(base, overlay)

        out = _upscale_nearest(base)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()
