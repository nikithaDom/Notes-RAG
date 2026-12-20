"""
castle_preview.py
-----------------
Generates a contact sheet (castle_preview.png) showing the isometric pixel-art
castle at 0, 10, 25, 50, 75, and 100 blocks.

Run:
    python castle_preview.py
"""

import io
from pathlib import Path
from PIL import Image, ImageDraw
import castle_voxel
import block_builder


COUNTS = [0, 10, 25, 50, 75, 100]
OUTPUT_PATH = Path("castle_preview.png")


def main():
    panels = []
    for n in COUNTS:
        png_bytes = castle_voxel.render_castle_image(n)
        panels.append((n, Image.open(io.BytesIO(png_bytes))))

    pw, ph = panels[0][1].size
    cols, rows = 3, 2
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
        draw.text((x + 4, y + 6), f"{n} blocks — {stage}", fill=(240, 244, 248))
        sheet.paste(im, (x, y + header_h))

    sheet.save(OUTPUT_PATH)
    print(f"Saved contact sheet to: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
