"""A small Markdown-to-HTML renderer, enough for this repo's own notes.

Deliberately not a dependency. The pipeline installs mediapipe, numpy, scipy,
opencv and soundfile, all of which earn their place by doing something hard;
turning `## heading` into `<h2>` is not that, and a build that can be run from
a fresh clone with nothing extra is worth more than full CommonMark.

Supports what the notes actually use: headings, fenced code, tables, ordered
and unordered lists, horizontal rules, paragraphs, and inline bold, italic,
code and links. Anything else passes through as text, escaped.
"""
from __future__ import annotations

import html
import re

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"(?<![*\w])\*([^*\n]+)\*(?!\*)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
# Images, which the notes started using once findings needed to show the
# measurement rather than describe it. Must be substituted before _LINK, or
# the link rule eats the bracket pair and leaves a stray "!" behind.
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def _inline(text: str) -> str:
    """Escape first, then mark up. The order matters: doing it the other way
    round would let a stray < in the source eat the tags we just made."""
    out = html.escape(text)
    # Code spans are protected from the other rules -- an asterisk inside
    # `--force` is not emphasis.
    spans: list[str] = []

    def stash(m):
        spans.append(m.group(1))
        return f"\x00{len(spans) - 1}\x00"

    out = _INLINE_CODE.sub(stash, out)
    out = _IMAGE.sub(r'<img src="\2" alt="\1">', out)
    out = _LINK.sub(r'<a href="\2">\1</a>', out)
    out = _BOLD.sub(r"<strong>\1</strong>", out)
    out = _ITALIC.sub(r"<em>\1</em>", out)
    for i, s in enumerate(spans):
        out = out.replace(f"\x00{i}\x00", f"<code>{s}</code>")
    return out


def _table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    # Row 1 is the alignment rule (|---|---|) and carries no content.
    head, body = cells[0], cells[2:] if len(cells) > 2 else []
    out = ["<table><thead><tr>"]
    out += [f"<th>{_inline(c)}</th>" for c in head]
    out.append("</tr></thead><tbody>")
    for row in body:
        out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row)
                   + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def render(md: str) -> str:
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    i = 0

    def flush():
        if not para:
            return
        body = _inline(" ".join(para))
        # A paragraph that is nothing but one image becomes a figure, so the
        # alt text renders as a visible caption. That is how a findings note
        # says what the picture is evidence of, rather than leaving a bare
        # image the reader has to interpret.
        m = re.fullmatch(r'<img src="([^"]+)" alt="([^"]*)">', body.strip())
        if m:
            cap = (f"<figcaption>{m.group(2)}</figcaption>"
                   if m.group(2) else "")
            # Linked to itself: these are wide comparison sheets shown
            # scaled down, and the detail is the point of them.
            out.append(f'<figure><a href="{m.group(1)}" target="_blank">'
                       f'<img src="{m.group(1)}" alt="{m.group(2)}"></a>'
                       f'{cap}</figure>')
        else:
            out.append("<p>" + body + "</p>")
        para.clear()

    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(block))
                       + "</code></pre>")
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
            i += 1
            continue

        if re.match(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$", line):
            flush()
            out.append("<hr>")
            i += 1
            continue

        if line.lstrip().startswith("|") and i + 1 < len(lines) \
                and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            flush()
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(_table(rows))
            continue

        m = re.match(r"^\s*([-*+]|\d+\.)\s+(.*)$", line)
        if m:
            flush()
            ordered = not m.group(1) in ("-", "*", "+")
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < len(lines):
                mm = re.match(r"^\s*([-*+]|\d+\.)\s+(.*)$", lines[i])
                if mm:
                    items.append(mm.group(2))
                    i += 1
                # A wrapped continuation line belongs to the item above it.
                elif items and lines[i].startswith("  ") and lines[i].strip():
                    items[-1] += " " + lines[i].strip()
                    i += 1
                else:
                    break
            out.append(f"<{tag}>"
                       + "".join(f"<li>{_inline(x)}</li>" for x in items)
                       + f"</{tag}>")
            continue

        if not line.strip():
            flush()
            i += 1
            continue

        para.append(line.strip())
        i += 1

    flush()
    return "\n".join(out)
