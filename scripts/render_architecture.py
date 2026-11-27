#!/usr/bin/env python3
"""Draw assets/architecture.png. Boxes and arrows only; no measured numbers."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "architecture.png"

NAVY = (31, 78, 121)
ORANGE = (224, 122, 61)
INK = (30, 30, 30)
PALE = (244, 247, 250)
LINE = (90, 100, 110)


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def box(draw: ImageDraw.ImageDraw, xy, text: str, fill, font) -> None:
    draw.rounded_rectangle(xy, radius=10, fill=fill, outline=NAVY, width=2)
    x0, y0, x1, y1 = xy
    draw.multiline_text(((x0 + x1) / 2, (y0 + y1) / 2), text, fill="white", font=font, anchor="mm", align="center")


def arrow(draw: ImageDraw.ImageDraw, start, end) -> None:
    draw.line([start, end], fill=LINE, width=2)
    ex, ey = end
    sx, sy = start
    if abs(ex - sx) >= abs(ey - sy):
        sign = 1 if ex > sx else -1
        head = [(ex, ey), (ex - 8 * sign, ey - 5), (ex - 8 * sign, ey + 5)]
    else:
        sign = 1 if ey > sy else -1
        head = [(ex, ey), (ex - 5, ey - 8 * sign), (ex + 5, ey - 8 * sign)]
    draw.polygon(head, fill=LINE)


def main() -> None:
    image = Image.new("RGB", (1100, 620), "white")
    draw = ImageDraw.Draw(image)
    title = _font(22)
    body = _font(15)
    small = _font(13)
    draw.text((40, 24), "Inspection desk", fill=INK, font=title)
    draw.text(
        (40, 56),
        "Upload or camera goes through one API. The heatmap is a model output. The savings box is a calculator.",
        fill=LINE,
        font=small,
    )

    box(draw, (40, 120, 230, 190), "Camera\nor upload", NAVY, body)
    box(draw, (40, 250, 230, 320), "Gradio demo", NAVY, body)
    box(draw, (320, 180, 540, 270), "FastAPI\n/predict  /health", ORANGE, body)
    box(draw, (640, 110, 900, 190), "PatchCore\nmemory bank", NAVY, body)
    box(draw, (640, 230, 900, 310), "SQLite\ninspections", NAVY, body)
    box(draw, (640, 350, 900, 450), "Alerts\nwebhook, Slack,\nemail, or log", NAVY, body)
    box(draw, (960, 230, 1070, 330), "Streamlit\ndashboard", ORANGE, body)
    box(draw, (300, 470, 560, 560), "Savings calculator\n(estimate, not measured)", (90, 90, 90), small)

    arrow(draw, (230, 155), (320, 205))
    arrow(draw, (230, 285), (320, 235))
    arrow(draw, (540, 210), (640, 150))
    arrow(draw, (540, 230), (640, 270))
    arrow(draw, (540, 250), (640, 390))
    arrow(draw, (900, 270), (960, 270))
    arrow(draw, (430, 270), (430, 470))

    draw.rounded_rectangle((40, 580, 1060, 605), radius=6, fill=PALE)
    draw.text(
        (50, 585),
        "Live counts come only from /predict. Benchmark AUROCs stay in results/ and are not rewritten by the dashboard.",
        fill=INK,
        font=small,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
