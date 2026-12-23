"""Contact-sheet rendering."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]


def _font(size: int):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def contact_sheet(images: list[tuple[Path, str]], dest: Path, cols: int = 5,
                  cell_width: int = 380, label_height: int = 26,
                  title: str | None = None) -> Path:
    """Grid of labelled images. `images` is [(path, label), ...]."""
    if not images:
        raise ValueError("no images to place on the sheet")

    with Image.open(images[0][0]) as probe:
        aspect = probe.height / probe.width
    cell_h = int(cell_width * aspect)

    rows = (len(images) + cols - 1) // cols
    title_h = 40 if title else 0
    pad = 4

    sheet = Image.new(
        "RGB",
        (cols * (cell_width + pad) + pad,
         title_h + rows * (cell_h + label_height + pad) + pad),
        (18, 18, 20),
    )
    draw = ImageDraw.Draw(sheet)
    label_font, title_font = _font(15), _font(22)

    if title:
        draw.text((pad + 6, 10), title, fill=(235, 235, 235), font=title_font)

    for i, (path, label) in enumerate(images):
        r, c = divmod(i, cols)
        x = pad + c * (cell_width + pad)
        y = title_h + pad + r * (cell_h + label_height + pad)

        with Image.open(path) as im:
            sheet.paste(im.convert("RGB").resize((cell_width, cell_h),
                                                 Image.LANCZOS), (x, y))
        draw.text((x + 4, y + cell_h + 5), label,
                  fill=(200, 200, 205), font=label_font)

    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=92)
    return dest


def pair_sheet(groups: list[tuple[str, str, list[tuple[Path, str]]]],
               dest: Path, cell_width: int = 340, label_height: int = 26,
               band_height: int = 34, title: str | None = None) -> Path:
    """Two banded rows for comparing your own extremes side by side.

    `groups` is [(band title, band subtitle, [(path, label), ...]), ...].

    A flat grid will not do this job. `contact_sheet` fills row by row, so
    with six worst and three best on a six-wide sheet the best serves land in
    a second row that looks like a continuation of the first, and with any
    other column count the two groups interleave. Reading "is my worst
    different from my best" then means checking each caption, which is the
    comparison the sheet exists to make obvious.

    Here each group is its own row under its own coloured band, and every row
    is laid out on the same column pitch so serve 1 sits above serve 1.
    """
    if not any(g[2] for g in groups):
        raise ValueError("no images to place on the sheet")

    first = next(p for _, _, items in groups for p, _ in items)
    with Image.open(first) as probe:
        aspect = probe.height / probe.width
    cell_h = int(cell_width * aspect)

    cols = max(len(items) for _, _, items in groups)
    pad = 4
    title_h = 40 if title else 0
    row_h = band_height + cell_h + label_height + pad

    sheet = Image.new("RGB",
                      (cols * (cell_width + pad) + pad,
                       title_h + len(groups) * row_h + pad),
                      (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    label_font, band_font, title_font = _font(15), _font(18), _font(22)

    if title:
        draw.text((pad + 6, 10), title, fill=(235, 235, 235), font=title_font)

    # Warm for the end you want fewer of, cool for the end you want more of.
    tints = [(70, 40, 40), (38, 58, 44)]

    for r, (band, sub, items) in enumerate(groups):
        y0 = title_h + pad + r * row_h
        draw.rectangle([pad, y0, sheet.width - pad, y0 + band_height - 4],
                       fill=tints[r % len(tints)])
        draw.text((pad + 8, y0 + 6), band, fill=(240, 240, 240), font=band_font)
        if sub:
            draw.text((pad + 12 + draw.textlength(band, font=band_font),
                       y0 + 9), sub, fill=(180, 180, 185), font=label_font)

        y = y0 + band_height
        for c, (path, label) in enumerate(items):
            x = pad + c * (cell_width + pad)
            with Image.open(path) as im:
                sheet.paste(im.convert("RGB").resize((cell_width, cell_h),
                                                     Image.LANCZOS), (x, y))
            draw.text((x + 4, y + cell_h + 5), label,
                      fill=(200, 200, 205), font=label_font)

    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=92)
    return dest
