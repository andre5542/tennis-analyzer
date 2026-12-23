"""Per-session facts that are set by hand and must be read from one place.

Two of these: whether a session is trustworthy, and which of its serves are
not serves. They live here rather than inlined at each call site for the same
reason `events.offset_for` does: several scripts need the answer, and a
disagreement between them is silent. The index would drop a session from its
medians while the report still drew conclusions from it, and nothing would
say so.
"""
from __future__ import annotations

from pathlib import Path

SET_ASIDE = "setaside.txt"
REJECT = "reject.txt"


def rejected(out_dir: str | Path, extra: str = "") -> set[int]:
    """Serve numbers to leave out of this session, from `reject.txt` and a flag.

    So the list is a per-session fact on disk, unioned with whatever `--reject`
    adds. The flag stays, because a one-off exclusion while looking at
    something should not need a file.

    Format: serve numbers, comma- or whitespace-separated, over as many lines
    as you like. Anything after a `#` on a line is a note and is ignored --
    write down *why* a serve is out, because in six months the number alone
    says nothing.
    """
    text = ""
    try:
        text = (Path(out_dir) / REJECT).read_text()
    except OSError:
        pass
    out: set[int] = set()
    for chunk in (text + "\n" + extra).replace(",", " ").splitlines():
        for tok in chunk.split("#", 1)[0].split():
            try:
                out.add(int(tok))
            except ValueError:
                continue
    return out


def set_aside(out_dir: str | Path) -> str | None:
    """Why this session is excluded from analysis, or None if it is fine.

    A set-aside session keeps everything: its report page, its stills, its
    strips and its slow-motion clips all stay exactly where they were, and it
    stays linked from the front page. What it loses is its vote -- it is out
    of every median, trend, delta and correlation that pools sessions.

    The file holds the reason in plain text, one or two lines, written by
    hand. An empty file counts as set aside with no reason given; be kind to
    whoever reads the front page in six months and write the sentence.
    """
    p = Path(out_dir) / SET_ASIDE
    try:
        return p.read_text().strip() or "no reason recorded"
    except OSError:
        return None


def usable(sessions, key=lambda s: s) -> list:
    """Filter summary dicts down to the ones that may be pooled.

    `key` pulls the summary dict out of whatever the caller is iterating, so
    a list of (name, path) pairs can be filtered without unpacking first.
    """
    return [s for s in sessions if not key(s).get("set_aside")]
