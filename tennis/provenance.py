"""Does this file predate the code that produces it?

`report._stale` already asks exactly this question about an annotated still
against the still it was drawn from, and its docstring says "anything derived
and cached on disk here needs the same question asked of it". This is that,
generalised: one registry of what each artefact is derived from, and one
function to ask.

**Advisory, never a refusal.** During development every artefact is stale by
this test the moment a module is touched, and that is the correct reading, not
an error. `analyse.py` is the exception -- it acts on the answer, because
re-running a stage is what it is for.

Only source *files* are tracked, by mtime. A git revision would survive a
checkout where an mtime does not, but nothing here is distributed: the outputs
live in a gitignored `output/` beside the code that wrote them, on one
machine. Adding a revision stamp would be measuring something this failure
mode never touched.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What each derived artefact is derived from, keyed by file name.
#
# A plain name is a repo file -- a module the artefact's numbers actually come
# from, not every import, or a change to `videoio` would mark the whole tree
# stale and the signal would be ignored.
#
# A name prefixed `./` is a **sibling artefact in the same output directory**.
#
# `slowmo` is a directory, and that is deliberate: it is the stage's output as
# a whole, so re-rendering one clip does not mark the rest current.
SOURCES: dict[str, tuple[str, ...]] = {
    "toss.csv": ("toss.py", "tennis/ball.py", "tennis/events.py",
                 "tennis/stature.py", "./height.txt", "./timing.json"),
    "timing.json": ("tennis/timing.py", "tennis/ball.py"),
    "ballspeed.csv": ("ballspeed.py", "tennis/ballspeed.py",
                      "tennis/events.py", "./toss.csv", "./checkpoints.csv"),
    "slowmo": ("slowmo.py",),
    "metrics.csv": ("metrics.py", "tennis/events.py", "tennis/pose.py",
                    "tennis/legs.py", "tennis/racket.py", "tennis/readings.py",
                    "tennis/stats.py", "./toss.csv", "./readings.csv",
                    "./timing.json"),
    "summary.json": ("report.py", "tennis/events.py", "tennis/pose.py",
                     "tennis/legs.py", "tennis/racket.py", "./readings.csv", "./timing.json",
                     "tennis/serve_type.py", "tennis/stats.py",
                     "./toss.csv", "./ballspeed.csv", "./outcomes.csv"),
    # A groundstroke session writes a summary.json too, from a different
    # script entirely -- `wall.py`, not `report.py`. Keying purely on the file
    # name told the front page that every wall session predated `report.py`,
    # which is true and irrelevant. Callers that know better pass `name`.
    "wall-summary.json": ("wall.py", "tennis/strokes.py", "tennis/stats.py"),
    # Missed on the first pass here, which is the same omission this module
    # documents for `./toss.csv`: the code dependency is easy to see and the
    # data one is not.
    "outcomes.csv": ("outcomes.py", "tennis/gesture.py", "./checkpoints.csv"),
    "checkpoints.csv": ("pass2.py", "tennis/events.py", "tennis/legs.py",
                        "tennis/racket.py",
                        "./timing.json"),
}


def sources_for(name: str, out_dir: Path | None = None) -> tuple[Path, ...]:
    """The existing source files `name` is derived from.

    `out_dir` resolves the `./` sibling entries; without it they are skipped,
    so a caller that only cares about code staleness need not supply one.
    """
    paths = []
    for s in SOURCES.get(name, ()):
        if s.startswith("./"):
            if out_dir is None:
                continue
            paths.append(Path(out_dir) / s[2:])
        else:
            paths.append(ROOT / s)
    return tuple(p for p in paths if p.exists())


def outdated(dst: Path, name: str | None = None) -> str:
    """The newest source `dst` predates, as a repo-relative path, or "".

    `name` overrides the `SOURCES` key, for the case where two scripts write
    the same file name -- `summary.json` comes from `report.py` for a serve
    session and from `wall.py` for a groundstroke one.

    A missing `dst` is not outdated -- it is absent, which every caller
    already handles, and reporting it as stale would be a second name for the
    same thing.
    """
    dst = Path(dst)
    if not dst.exists():
        return ""
    made = dst.stat().st_mtime
    newer = [p for p in sources_for(name or dst.name, dst.parent)
             if p.stat().st_mtime > made and p != dst]
    if not newer:
        return ""
    worst = max(newer, key=lambda p: p.stat().st_mtime)
    try:
        return str(worst.relative_to(ROOT))
    except ValueError:
        return worst.name


def stamp(name: str, generator: str, out_dir: Path | None = None) -> dict:
    """A provenance block to embed in an artefact that can hold one.

    `summary.json` can; `metrics.csv` cannot without breaking every
    `csv.DictReader` that reads it, and it does not need to -- `outdated`
    answers the same question from mtimes. Kept as one function so that if a
    second JSON artefact appears it records the same fields.
    """
    from . import pose
    return {
        "generator": generator,
        # Which torso every torso-normalised number here was divided by.
        # "legacy" is the one every number before the fix was written with.
        "torso": "true" if pose.TRUE_TORSO else "legacy",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "sources": {p.name: int(p.stat().st_mtime)
                    for p in sources_for(name, out_dir)},
    }
