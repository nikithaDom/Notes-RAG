"""
castle_preview.py
-----------------
Generates:
  1. castle_preview.png — contact sheet for 0, 5, 10, 17, 25, 40, 50, 75, 100 blocks
  2. castle_strip_10_15.png — horizontal strip for 10, 11, 12, 13, 14, 15 blocks

Uses the painted castle view when assets/castle/stage_0..4.png exist,
or falls back to the voxel view if any stage image is missing.

Run:
    python castle_preview.py
"""

import io
from pathlib import Path
from PIL import Image, ImageDraw
import castle_painted
import castle_voxel
import block_builder


COUNTS = [0, 5, 10, 17, 25, 40, 50, 75, 100]
STRIP_COUNTS = [10, 11, 12, 13, 14, 15]
OUTPUT_PATH = Path("castle_preview.png")
STRIP_PATH = Path("castle_strip_10_15.png")


def _render_panel(n: int, use_painted: bool) -> Image.Image:
    png_bytes = (
        castle_painted.render_painted_castle(n)
        if use_painted
        else castle_voxel.render_castle_image(n)
    )
    return Image.open(io.BytesIO(png_bytes)).convert("RGB")


def _save_grid(counts: list[int], cols: int, rows: int, out_path: Path, use_painted: bool) -> None:
    panels = [(n, _render_panel(n, use_painted)) for n in counts]
    pw, ph = panels[0][1].size
    pad = 16
    header_h = 28

    sheet_w = cols * pw + (cols + 1) * pad
    sheet_h = rows * (ph + header_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)

    for idx, (n, im) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x = pad + c * (pw + pad)
        y = pad + r * (ph + header_h + pad)
        stage, _ = block_builder.compute_stage(n)
        draw.text((x + 4, y + 6), f"{n} blocks - {stage}", fill=(240, 244, 248))
        sheet.paste(im, (x, y + header_h))

    sheet.save(out_path)
    print(f"Saved: {out_path.resolve()}")


def main():
    missing = castle_painted.missing_stages()
    use_painted = len(missing) == 0
    if not use_painted:
        print(
            "Painted castle images missing in assets/castle/ — "
            "falling back to voxel Workshop view."
        )

    _save_grid(COUNTS, cols=3, rows=3, out_path=OUTPUT_PATH, use_painted=use_painted)
    _save_grid(STRIP_COUNTS, cols=len(STRIP_COUNTS), rows=1, out_path=STRIP_PATH, use_painted=use_painted)


if __name__ == "__main__":
    main()
