#!/usr/bin/env python
"""Build the front page: every session, and what changed between them.

Reads the summary.json each session's report.py writes, so it needs no video,
no landmarks and no pose -- it is instant, and safe to re-run any time.

The one rule it enforces is the one that matters: **sessions are grouped by
camera angle and never compared across it.** One camera gives two of three
axes, so the same serve reads less contact extension from behind than
from the side, purely from foreshortening. A front page that showed
one trend line per metric would turn that into an apparent improvement or
collapse every time the camera moved. Each angle gets its own block, and
deltas are only ever taken against the previous session at the same angle.

    .venv/bin/python index.py            # -> output/index.html
"""
from __future__ import annotations

import argparse
import html
import json
import webbrowser
from pathlib import Path

from tennis import ball, mdlite, provenance, stats

ROOT = Path(__file__).parent

# Notes to fold into the page as tabs, in menu order. Missing files are
# skipped rather than erroring: most of these are gitignored as one player's
# analysis, so a fresh clone legitimately has only some of them.
DOCS = [
    # First, because it is the tab that has something new in it: whatever was
    # put there for the player to look at since last time.
    ("review", "For review", "REVIEW.md"),
    ("next", "Next session", "NEXT_SESSION.md"),
    ("filming", "Filming", "FILMING.md"),
    ("findings", "Findings", "FINDINGS.md"),
    ("ideas", "Ideas", "IDEAS.md"),
    ("readme", "How it works", "README.md"),
]

# Which way is better, per metric, and how big a change is worth noticing.
# `good` is the sign of an improvement; None means there is no better
# direction and the number is context, not a score.
#
# The thresholds are deliberately blunt. Nothing here knows the session-to-
# session noise floor yet -- that needs several sessions or a split-half
# estimate -- so these mark "worth a look", never "significant".
#
# Below MIN_N serves a "median and IQR" is not one. Shown, because a small
# sample is still worth seeing -- but marked, and never used for a
# session-to-session delta.
MIN_N = 5

DIRECTION = {
    "trophy_elbow": (+1, 0.05, "elbow higher at trophy"),
    "swing": (-1, 0.03, "quicker to contact"),
    "drop": (-1, 5.0, "deeper racket drop"),
    "drop_depth": (-1, 0.08, "deeper racket drop"),
    "drop_speed": (+1, 5.0, "faster racket head"),
    "contact_ext": (+1, 5.0, "straighter at contact"),
    "contact_h": (+1, 0.05, "higher contact"),
    "front": (None, 0.05, ""),
    "across": (None, 0.05, ""),
    "knee": (-1, 5.0, "more knee bend"),
    "toss": (-1, 0.05, "lower toss"),
    "ball": (+1, 3.0, "faster ball"),
    "speed": (None, 1.0, ""),
}


# IQR at or below the first number is a groove; above the second is
# inconsistency. In each metric's own units, because there is no unit-free
# shortcut that survives a median near zero -- see tendencies().
SPREAD = {
    "trophy_elbow": (0.12, 0.25, "torso"),
    "swing": (0.08, 0.15, "s"),
    "drop": (12.0, 22.0, "deg"),
    "contact_ext": (10.0, 20.0, "deg"),
    "contact_h": (0.25, 0.45, "torso"),
    "front": (0.15, 0.30, "torso"),
    "across": (0.15, 0.30, "torso"),
    "knee": (10.0, 20.0, "deg"),
    "toss": (0.15, 0.30, "m"),
    "ball": (12.0, 22.0, "km/h"),
    "speed": (3.0, 6.0, "torso/s"),
}


def _read_as(s: dict) -> tuple:
    """What a session's landmarks depend on besides the player: the box pose
    looked in and the model. Two that differ are never compared."""
    return s.get("roi_pad"), s.get("pose_model", "full")


def _when(s: dict) -> str:
    """Date and clock time, because a date alone no longer identifies a session.

    Two sessions on one day would be indistinguishable on the front page, and
    any comparison drawn between them reads as one session against itself.
    The time is already in the stem and in summary.json.
    """
    d, t = s.get("date"), s.get("time")
    if d and t:
        return f"{d} {t}"
    return d or s.get("stem", "")


# `summary.json` kinds that come from `wall.py`; "wall" is the pre-machine
# spelling.
GROUND = ("groundstroke", "wall")


def load() -> list[dict]:
    out = []
    for p in sorted((ROOT / "output").glob("*/summary.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (ValueError, OSError):
            continue
    out.sort(key=lambda s: (s.get("date", ""), s.get("time", "")))
    return out


def _delta_cell(key: str, cur: dict, prev: dict | None) -> str:
    if not prev or key not in prev.get("metrics", {}):
        return ""
    # Neither end of a comparison may be a value its own session disowns.
    if (cur["metrics"][key].get("warning")
            or prev["metrics"][key].get("warning")):
        return ""
    if (cur["metrics"][key]["n"] < MIN_N
            or prev["metrics"][key]["n"] < MIN_N):
        return ""
    a = cur["metrics"][key]["median"]
    b = prev["metrics"][key]["median"]
    d = a - b
    sign, thresh, why = DIRECTION.get(key, (None, 0, ""))
    dp = 2 if abs(a) < 20 else 0
    txt = f"{d:+.{dp}f}"
    if not stats.moved(cur["metrics"][key], prev["metrics"][key], thresh):
        return (f'<span class="d flat" title="within the margin of error">'
                f'{txt}</span>')
    if sign is None:
        return (f'<span class="d" title="a change, neither better nor worse">'
                f'{txt}</span>')
    better = (d * sign) > 0
    cls = "up" if better else "down"
    title = why if better else f"not {why}"
    return f'<span class="d {cls}" title="{html.escape(title)}">{txt}</span>'


def _tend_rows(subject: dict, base: dict | None, labels: dict) -> str:
    """The Tendencies table body for one session against one baseline.

    Kept as its own function because the selector's script builds exactly
    these rows client-side. The two renderers must agree; if you change the
    verdict wording or the ordering here, change `TEND_JS` too.
    """
    items = []
    for key, m in subject.get("metrics", {}).items():
        # Same rule as the session table: an IQR over fewer than MIN_N values
        # is not a spread, and calling one a "habit" on the strength of two
        # measurements is exactly the wrong advice.
        if key not in SPREAD or m["n"] < MIN_N or m.get("warning"):
            continue
        # Rank by how far the spread sits between the two thresholds, so the
        # ordering is comparable across metrics with different units.
        tight, wide = SPREAD[key][:2]
        items.append(((m["iqr"] - tight) / max(wide - tight, 1e-9), key, m))
    items.sort()

    cells = []
    for _rel, key, m in items:
        lab, unit = labels.get(key, (key, ""))
        tight, wide = SPREAD[key][:2]
        if m["iqr"] <= tight:
            cls, verdict = "habit", ("a habit — tight enough that a real "
                                     "change shows up within one session")
        elif m["iqr"] <= wide:
            cls, verdict = "mid", "moderately grooved"
        else:
            cls, verdict = "loose", ("inconsistent — usually downstream of "
                                     "something else, so hard to coach directly")
        dp = 2 if abs(m["median"]) < 20 else 0
        trend = ""
        b = (base or {}).get("metrics", {}).get(key)
        if b and b["n"] >= MIN_N and not b.get("warning"):
            d = m["median"] - b["median"]
            trend = f"<span class='iqr'>{d:+.{dp}f} vs that</span>"
        cells.append(
            f"<tr><td class='sess'>{html.escape(lab)}"
            f"<span class='sub'>n={m['n']}</span></td>"
            f"<td><span class='v'>{m['median']:.{dp}f}</span>"
            f"<span class='iqr'>{html.escape(unit)}</span></td>"
            f"<td><span class='v'>&plusmn;{m['iqr']:.{dp}f}</span>{trend}</td>"
            f"<td class='left'><span class='tag {cls}'>"
            f"{html.escape(SPREAD[key][2])}</span> "
            f"{html.escape(verdict)}</td></tr>")
    # A session with too few serves for any spread used to render an empty
    # table, which reads as a broken page. Say why instead. `TEND_JS` emits
    # the same row, byte for byte.
    return "".join(cells) or _too_few_row()


def _too_few_row() -> str:
    return (f"<tr><td class='left' colspan='4'>Fewer than {MIN_N} serves in "
            f"this session for any metric, so it has no spread to read.</td></tr>")


def tendencies(sessions: list[dict]) -> str:
    """What is a habit and what is inconsistency, per angle.

    The distinction is the useful one and it is not obvious from a median. A
    metric with a tight spread is a motor habit: worth changing, and a real
    change shows up almost immediately. A wide one means the pattern is not
    grooved at all, and coaching it directly tends not to stick -- the thing
    to fix is usually upstream of it.
    """
    from report import SUMMARY_METRICS
    labels = {k: (lab, unit) for k, lab, unit in SUMMARY_METRICS}

    # Set-aside sessions are dropped here rather than dimmed. This block reads
    # the most recent session at each angle as the current state of the
    # technique, and there is no honest way to show a session whose contact
    # frame is nine frames out as "where you are now".
    by_angle: dict[str, list[dict]] = {}
    for s in sessions:
        if s.get("set_aside"):
            continue
        by_angle.setdefault(s.get("angle", "?"), []).append(s)
    # Only what was read the way the latest was: see `_read_as`.
    by_angle = {a: [r for r in rows
                    if _read_as(r) == _read_as(rows[-1])]
                for a, rows in by_angle.items()}

    blocks = []
    for angle in sorted(by_angle):
        rows = by_angle[angle]
        latest = rows[-1]
        base = rows[-2] if len(rows) > 1 else None
        body = _tend_rows(latest, base, labels)

        # Both menus list only this angle's sessions. That is the whole
        # cross-angle rule expressed as a UI constraint: there is no sequence
        # of clicks that puts a rear median next to a side one, because the
        # other angle's sessions are not in the menu to choose.
        opts = "".join(
            f"<option value='{html.escape(s['stem'])}'"
            f"{' selected' if s is latest else ''}>{html.escape(_when(s))}"
            f" &middot; {s['n_serves']} serves</option>" for s in reversed(rows))
        base_opts = "".join(
            f"<option value='{html.escape(s['stem'])}'"
            f"{' selected' if base is not None and s is base else ''}>"
            f"{html.escape(_when(s))}</option>" for s in reversed(rows))
        blocks.append(
            f"<h2>{html.escape(angle)} view <span class='n'>"
            f"{len(rows)} session{'s' if len(rows) != 1 else ''}</span></h2>"
            f"<div class='pick'>"
            f"<label>showing <select class='tsel' data-angle="
            f"'{html.escape(angle)}' data-role='subject'>{opts}</select></label>"
            f"<label>compared with <select class='tsel' data-angle="
            f"'{html.escape(angle)}' data-role='base'>"
            f"<option value='__avg__'>the average of the others</option>"
            f"{base_opts}</select></label></div>"
            f"<div class='scroll'><table><thead><tr>"
            f"<th>metric</th><th>median</th><th>IQR</th>"
            f"<th class='left'>reading</th></tr></thead>"
            f"<tbody id='tb-{html.escape(angle)}'>{body}</tbody>"
            f"</table></div>")

    # Payload for the selectors. Carries the thresholds rather than letting the
    # script hold its own copy, so SPREAD stays the single place they are set.
    # `</` is escaped because this sits inside a <script> element and a stem
    # containing it would end the tag early.
    payload = json.dumps({
        "minN": MIN_N,
        "spread": {k: [v[0], v[1], v[2]] for k, v in SPREAD.items()},
        "labels": {k: list(v) for k, v in labels.items()},
        "angles": {angle: [{"stem": s["stem"], "when": _when(s),
                            "n_serves": s["n_serves"],
                            "metrics": {k: {"median": m["median"],
                                            "iqr": m["iqr"], "n": m["n"]}
                                        for k, m in s.get("metrics", {}).items()
                                        if k in SPREAD
                                        and not m.get("warning")}}
                           for s in rows]
                   for angle, rows in by_angle.items()},
    }).replace("</", "<\\/")

    return ("<h1>Tendencies</h1><p class='sub'>Ordered from most grooved to "
            "least. Pick any session and compare it with another at the "
            "<em>same angle</em>, or with the average of the rest.</p>"
            "<p class='warn'>A tight spread means the pattern is <em>consistent"
            "</em>, not that it is <em>good</em> &mdash; read this next to "
            "Findings. And the thresholds were set from side-on data, so on "
            "the rear view, where angles are foreshortened, treat them as "
            "indicative only.</p>"
            + "".join(blocks)
            + f"<script type='application/json' id='tend-data'>{payload}"
              f"</script>")


def build(sessions: list[dict]) -> str:
    from report import SUMMARY_METRICS

    by_angle: dict[str, list[dict]] = {}
    for s in sessions:
        by_angle.setdefault(s.get("angle", "?"), []).append(s)

    n_aside = sum(1 for s in sessions if s.get("set_aside"))
    total_serves = sum(s["n_serves"] for s in sessions
                       if not s.get("set_aside"))
    blocks = []
    for angle in sorted(by_angle):
        rows = by_angle[angle]
        cols = [(k, lab, unit) for k, lab, unit in SUMMARY_METRICS
                if any(k in r.get("metrics", {}) for r in rows)]
        head = "".join(f"<th>{html.escape(lab)}<span class='u'>"
                       f"{html.escape(unit)}</span></th>" for _, lab, unit in cols)
        body = []
        for i, s in enumerate(rows):
            # A set-aside session neither gets a delta nor supplies one. Both
            # halves matter: letting it be somebody's `prev` would put its bad
            # numbers back into the trend through the arrow on the next row,
            # which is exactly the leak the exclusion is for.
            aside = bool(s.get("set_aside"))
            # Nor is it one read inside another box: see `_read_as`.
            prev = next((r for r in reversed(rows[:i])
                         if not r.get("set_aside")
                         and _read_as(r) == _read_as(s)), None)
            cells = []
            for key, _, _ in cols:
                m = s.get("metrics", {}).get(key)
                if not m:
                    cells.append("<td>-</td>")
                    continue
                dp = 2 if abs(m["median"]) < 20 else 0
                spread = (f"<span class='iqr'>&plusmn;{m['iqr']:.{dp}f}</span>"
                          if m["n"] >= MIN_N else
                          f"<span class='iqr thin' title='too few to quote a "
                          f"spread'>n={m['n']}</span>")
                delta = "" if aside else _delta_cell(key, s, prev)
                if m.get("warning"):
                    delta += (f" <span class='tag warnt' title='"
                              f"{html.escape(m['warning'])}'>{ball.how_sure(m['warning'], short=True)}</span>")
                cells.append(
                    f"<td><span class='v'>{m['median']:.{dp}f}</span>"
                    f"{delta}{spread}</td>")
            types = " ".join(f"<span class='tag'>{html.escape(k)} {v}</span>"
                             for k, v in sorted(s.get("types", {}).items()))
            oc = {k: v for k, v in s.get("outcomes", {}).items()
                  if k != "unknown"}
            marks = (" ".join(f"<span class='tag oc'>{html.escape(k)} {v}</span>"
                              for k, v in sorted(oc.items()))
                     or "<span class='tag none'>unmarked</span>")
            # A session where the racket never got behind the back reads, from
            # the median alone, as one with a merely shallow drop. It is a
            # different thing and worth saying out loud.
            n_sh = s.get("n_shallow_drop", 0)
            if n_sh:
                marks += (f" <span class='tag warnt'>no racket drop "
                          f"{n_sh}/{s['n_serves']}</span>")
            if aside:
                # First line of the reason only: the front page needs the
                # verdict, and the report page carries the whole explanation.
                why = s["set_aside"].split("\n")[0]
                marks += (f" <span class='tag aside' title='"
                          f"{html.escape(why)}'>set aside</span>")
            body.append(
                f"<tr class='{'aside' if aside else ''}'>"
                f"<td class='sess'><a href='{html.escape(s['report'])}'>"
                f"{html.escape(_when(s))}</a>"
                f"<span class='sub'>{s['n_serves']} serves &middot; "
                f"{s.get('fps', 0):g} fps</span>"
                f"<span class='sub'>{types} {marks}</span></td>"
                + "".join(cells) + "</tr>")
        blocks.append(
            f"<h2>{html.escape(angle)} view <span class='n'>"
            f"{len(rows)} session{'s' if len(rows) != 1 else ''}</span></h2>"
            f"<div class='scroll'><table><thead><tr><th>session</th>{head}"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table></div>")

    aside_note = (f" &middot; {n_aside} set aside and not counted" if n_aside
                  else "")
    return f"""<h1>Serve sessions</h1>
<p class="sub">{len(sessions)} session{'s' if len(sessions) != 1 else ''}
&middot; {total_serves} serves{aside_note} &middot; median and &plusmn;IQR per
metric, with the change since your previous session <em>at the same
angle</em>.</p>
<p class="warn"><strong>Angles are never compared.</strong> One camera sees two
of three axes, so the same serve reads about 147&deg; contact extension from
behind and 172&deg; from the side purely from foreshortening. A trend line
spanning both would show a change in camera position as a change in
technique.</p>
{''.join(blocks)}
<p class="foot">Arrows mark movement past a blunt threshold, not statistical
significance &mdash; nothing here knows the session-to-session noise floor yet.
Click a session to open it.</p>"""


CSS = """
:root { color-scheme: light dark; }
nav { display: flex; gap: 2px; flex-wrap: wrap; margin: 0 auto 20px;
      max-width: 1180px; padding: 0 24px; border-bottom: 1px solid #8883; }
nav button { font: inherit; font-size: 13px; background: none; border: 0;
             border-bottom: 2px solid transparent; padding: 9px 13px;
             color: inherit; opacity: .6; cursor: pointer; }
nav button:hover { opacity: .9; }
nav button.on { opacity: 1; font-weight: 600; border-bottom-color: #d9822b; }
section { margin: 0 auto; max-width: 1180px; padding: 0 24px 40px; }
section h1 { margin-top: 0; }
section h3 { font-size: 14px; margin: 20px 0 6px; }
/* Tendencies selectors. Wraps rather than scrolls: on a phone the two menus
   go one per line, which is also the order you read them in. */
.pick { display: flex; flex-wrap: wrap; gap: 8px 18px; margin: 0 0 10px;
        font-size: 13px; opacity: .85; align-items: center; }
.pick label { display: inline-flex; gap: 6px; align-items: center; }
.pick select { font: inherit; font-size: 13px; padding: 3px 6px;
               border-radius: 5px; border: 1px solid #8886;
               background: #8881; color: inherit; max-width: 62vw; }
section pre { background: #8881; padding: 10px 12px; border-radius: 6px;
              overflow-x: auto; font-size: 12px; line-height: 1.45; }
section code { background: #8881; padding: 1px 4px; border-radius: 3px;
               font-size: 12px; }
section pre code { background: none; padding: 0; }
section li { margin: 3px 0; }
section hr { border: 0; border-top: 1px solid #8883; margin: 22px 0; }
/* Figures in the notes. Images are wide comparison sheets, so they scroll
   their own overflow rather than forcing the page sideways, and click-through
   opens the full-size file. */
section h3.sesshead { font-size: 15px; margin: 18px 0 4px; }
section figure { margin: 18px 0; }
section figure img { max-width: 100%; height: auto; display: block;
                     border: 1px solid #8884; border-radius: 6px; }
section figcaption { font-size: 13px; opacity: .75; margin-top: 6px;
                     line-height: 1.45; }
section p img { max-width: 100%; height: auto; }
td.left, th.left { text-align: left; white-space: normal; }
.tag.habit { border-color: #2e9e5b; color: #2e9e5b; }
.tag.loose { border-color: #d9534f; color: #d9534f; }
.tag.mid { opacity: .7; }
body { font: 14px/1.5 system-ui, sans-serif; margin: 0; padding: 0; }
h1 { margin: 0 0 4px; font-size: 21px; }
h2 { margin: 28px 0 8px; font-size: 15px; font-weight: 600;
     text-transform: uppercase; letter-spacing: .06em; opacity: .75; }
h2 .n { text-transform: none; letter-spacing: 0; font-weight: 400;
        opacity: .6; margin-left: 8px; }
.sub { margin: 0 0 14px; opacity: .7; }
.warn { border-left: 3px solid #d9822b; padding: 8px 12px; margin: 0 0 18px;
        font-size: 13px; opacity: .9; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid #8883;
         white-space: nowrap; }
th { font-weight: 600; font-size: 12px; opacity: .75; vertical-align: bottom; }
th .u { display: block; font-weight: 400; opacity: .6; }
th:first-child, td:first-child { text-align: left; }
td.sess a { font-weight: 600; text-decoration: none; }
td.sess a:hover { text-decoration: underline; }
td.sess .sub { display: block; margin: 0; font-size: 11px; opacity: .6; }
.v { font-weight: 600; }
.iqr { opacity: .45; margin-left: 5px; font-size: 11px; }
.d { margin-left: 6px; font-size: 11px; font-weight: 600; }
.d.up { color: #2e9e5b; }
.d.down { color: #d9534f; }
.d.flat { opacity: .35; }
.tag { font-size: 10px; padding: 1px 6px; border: 1px solid #8886;
       border-radius: 9px; opacity: .8; margin-right: 3px; }
.tag.oc { border-color: #2e9e5b; }
.tag.none { opacity: .45; }
.iqr.thin { opacity: .5; font-style: italic; }
.tag.warnt { border-color: #d9534f; color: #d9534f; }
.tag.aside { border-color: #d9534f; background: #d9534f; color: #fff;
             opacity: 1; }
tr.aside { opacity: .45; }
tr.aside:hover { opacity: .8; }
tr.aside .v { text-decoration: line-through; text-decoration-thickness: 1px; }
.foot { margin-top: 22px; font-size: 12px; opacity: .6; }
"""


# The Tendencies selectors. Mirrors `_tend_rows`; keep the two in step.
#
# The baseline "average of the others" is the median of the other sessions'
# medians at this angle, not a pooled median over their serves. Sessions under
# MIN_N serves are left out of it entirely, for the same reason they get no
# spread quoted.
TEND_JS = """
const TEND = (() => {
  const el = document.getElementById('tend-data');
  return el ? JSON.parse(el.textContent) : null;
})();
function tendFmt(v, dp){ return v.toFixed(dp); }
function tendBaseline(angle, subjectStem, baseStem){
  const rows = TEND.angles[angle] || [];
  if (baseStem !== '__avg__'){
    const s = rows.find(r => r.stem === baseStem);
    return s ? s.metrics : null;
  }
  const others = rows.filter(r => r.stem !== subjectStem);
  const out = {};
  for (const key of Object.keys(TEND.spread)){
    const vals = others
      .filter(r => r.metrics[key] && r.metrics[key].n >= TEND.minN)
      .map(r => r.metrics[key].median)
      .sort((a, b) => a - b);
    if (!vals.length) continue;
    const mid = Math.floor(vals.length / 2);
    out[key] = {n: TEND.minN,
                median: vals.length % 2 ? vals[mid]
                                        : (vals[mid - 1] + vals[mid]) / 2};
  }
  return out;
}
function tendRender(angle){
  if (!TEND) return;
  const tb = document.getElementById('tb-' + angle);
  const subSel = document.querySelector(
    ".tsel[data-angle='" + angle + "'][data-role='subject']");
  const baseSel = document.querySelector(
    ".tsel[data-angle='" + angle + "'][data-role='base']");
  if (!tb || !subSel || !baseSel) return;
  const rows = TEND.angles[angle] || [];
  const subject = rows.find(r => r.stem === subSel.value);
  if (!subject) return;
  const base = tendBaseline(angle, subject.stem, baseSel.value);
  const baseWord = baseSel.value === '__avg__' ? 'vs avg' : 'vs that';

  const items = [];
  for (const key of Object.keys(subject.metrics)){
    const m = subject.metrics[key], sp = TEND.spread[key];
    if (!sp || m.n < TEND.minN) continue;
    items.push([(m.iqr - sp[0]) / Math.max(sp[1] - sp[0], 1e-9), key, m]);
  }
  items.sort((a, b) => a[0] - b[0]);

  let out = '';
  for (const [, key, m] of items){
    const sp = TEND.spread[key];
    const lab = (TEND.labels[key] || [key, ''])[0];
    const unit = (TEND.labels[key] || [key, ''])[1];
    let cls, verdict;
    if (m.iqr <= sp[0]){
      cls = 'habit';
      verdict = 'a habit \\u2014 tight enough that a real change shows up ' +
                'within one session';
    } else if (m.iqr <= sp[1]){
      cls = 'mid'; verdict = 'moderately grooved';
    } else {
      cls = 'loose';
      verdict = 'inconsistent \\u2014 usually downstream of something else, ' +
                'so hard to coach directly';
    }
    const dp = Math.abs(m.median) < 20 ? 2 : 0;
    let trend = '';
    const b = base && base[key];
    if (b && b.n >= TEND.minN){
      const d = m.median - b.median;
      trend = "<span class='iqr'>" + (d >= 0 ? '+' : '') + tendFmt(d, dp) +
              ' ' + baseWord + '</span>';
    }
    out += "<tr><td class='sess'>" + lab + "<span class='sub'>n=" + m.n +
           "</span></td><td><span class='v'>" + tendFmt(m.median, dp) +
           "</span><span class='iqr'>" + unit + "</span></td>" +
           "<td><span class='v'>&plusmn;" + tendFmt(m.iqr, dp) + '</span>' +
           trend + "</td><td class='left'><span class='tag " + cls + "'>" +
           sp[2] + '</span> ' + verdict + '</td></tr>';
  }
  if (!out)
    out = "<tr><td class='left' colspan='4'>Fewer than " + TEND.minN +
          " serves in this session for any metric, so it has no spread to " +
          "read.</td></tr>";
  tb.innerHTML = out;
}
document.querySelectorAll('.tsel').forEach(sel => {
  sel.onchange = () => {
    const angle = sel.dataset.angle;
    // Comparing a session with itself is not a comparison. Rather than
    // refuse the choice, drop back to the average, which is the one baseline
    // that is always available and never degenerate.
    const sub = document.querySelector(
      ".tsel[data-angle='" + angle + "'][data-role='subject']");
    const base = document.querySelector(
      ".tsel[data-angle='" + angle + "'][data-role='base']");
    if (sub && base && sub.value === base.value) base.value = '__avg__';
    tendRender(angle);
  };
});
"""


def _check_js(js: str) -> None:
    """Syntax-check the tab script, for the reason report.py does.

    A broken script here does not blank the page -- the first panel still
    renders -- it just silently kills every tab but one, which is harder to
    notice, not easier.
    """
    import shutil
    import subprocess
    import sys
    import tempfile

    node = shutil.which("node")
    if not node:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(js)
        tmp = fh.name
    r = subprocess.run([node, "--check", tmp], capture_output=True, text=True)
    if r.returncode:
        print("  ! the tab script does not parse; tabs will not switch:",
              file=sys.stderr)
        for line in r.stderr.strip().splitlines()[:5]:
            print("    " + line, file=sys.stderr)


WALL_METRICS = [("contact_h", "contact height", "torso"),
                ("contact_reach", "reach past front foot", "torso"),
                ("peak_speed", "peak hand speed", "torso/s")]


# What each groundstroke prefix means, for the heading above its sessions.
# The ball arrives differently, so the two are shown apart and never summed.
SOURCES = [
    ("machine", "Ball machine",
     "A set feed, so rhythm is the machine's and not yours."),
    ("wall", "Against a wall",
     "The wall returns what you gave it, so pace compounds shot to shot."),
]


def _wall_session(s: dict) -> str:
    """One session: a table of stroke type against the metrics."""
    rows = []
    for kind, st in s.get("stats", {}).items():
        cells = []
        for key, _, _ in WALL_METRICS:
            m = st.get(key)
            if not m:
                cells.append("<td>-</td>")
                continue
            spread = (f"<span class='iqr'>&plusmn;{m['iqr']:.2f}</span>"
                      if m.get("iqr") is not None else
                      f"<span class='iqr thin'>n={m['n']}</span>")
            cells.append(f"<td><span class='v'>{m['median']:+.2f}</span>"
                         f"{spread}</td>")
        rows.append(f"<tr><td class='sess'>{html.escape(kind)}"
                    f"<span class='sub'>{st['n']} shots</span></td>"
                    + "".join(cells) + "</tr>")
    head = "".join(f"<th>{html.escape(lab)}<span class='u'>"
                   f"{html.escape(u)}</span></th>"
                   for _, lab, u in WALL_METRICS)

    # This session's own classifier agreement, rather than one hardcoded
    # number quoted at every session the page ever shows.
    n_gs, unsure = s.get("n_groundstrokes"), s.get("n_unsure")
    note = ""
    if n_gs:
        agree = n_gs - (unsure or 0)
        note = (f"<p class='sub'>Forehand/backhand agreed by both proxies on "
                f"{agree} of {n_gs}."
                + (" The rest are shown unlabelled rather than guessed."
                   if unsure else "") + "</p>")

    return (f"<h3 class='sesshead'><a href='{html.escape(s['report'])}'>"
            f"{html.escape(s['stem'])}</a> <span class='n'>"
            f"{s.get('n_shots', 0)} shots</span></h3>{note}"
            f"<div class='scroll'><table><thead><tr><th>stroke</th>{head}"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def wall_block(walls: list[dict]) -> str:
    """Groundstroke sessions, grouped by where the ball came from.

    Headed by source rather than lumped together. A ball-machine session filed
    under a heading that reads "wall hitting" is how the first machine import
    became invisible on this page -- it was there, under the wrong word.
    """
    known = {k for k, _, _ in SOURCES}
    groups = [(title, blurb, [w for w in walls if w.get("angle") == key])
              for key, title, blurb in SOURCES]
    rest = [w for w in walls if w.get("angle") not in known]
    if rest:
        groups.append(("Other groundstroke sessions", "", rest))

    blocks = []
    for title, blurb, group in groups:
        if not group:
            continue
        blocks.append(f"<h2>{html.escape(title)}</h2>"
                      + (f"<p class='sub'>{html.escape(blurb)}</p>"
                         if blurb else ""))
        blocks += [_wall_session(s) for s in
                   sorted(group, key=lambda x: x["stem"])]

    return ("<h1>Groundstrokes</h1><p class='sub'>Forehands and backhands, "
            "filmed side-on &mdash; ball machine and wall sessions. A separate "
            "pipeline from the serves, and never compared with them.</p>"
            "<p class='warn'>Contact height and reach lie in the image plane "
            "and are real. <strong>How far across the body the ball was is "
            "not measurable here</strong> &mdash; that is the depth axis, and "
            "it is also what separates a forehand from a backhand, so the "
            "stroke labels rest on two proxies. Each session reports how far "
            "they agreed.</p>"
            + "".join(blocks))


def split(everything: list[dict]) -> tuple[list[dict], list[dict]]:
    return ([s for s in everything if s.get("kind") not in GROUND],
            [s for s in everything if s.get("kind") in GROUND])


def page(everything: list[dict]) -> str:
    """The whole front page as HTML. Split from `main` so tests can render a
    synthetic set of sessions without touching output/."""
    # Wall sessions are a different sport as far as this page is concerned:
    # different metrics, different units, nothing that can be put in the same
    # table as a serve without inviting a comparison that means nothing. They
    # get their own tab, on the same principle that keeps side and rear apart.
    sessions, walls = split(everything)

    panels = []
    if sessions:
        panels += [("sessions", "Sessions", build(sessions)),
                   ("tendencies", "Tendencies", tendencies(sessions))]
    if walls:
        panels.append(("wall", "Groundstrokes", wall_block(walls)))
    for key, title, fname in DOCS:
        src = ROOT / fname
        if src.exists():
            # The page is one folder down, in output/.
            md = src.read_text().replace("](docs/", "](../docs/")
            panels.append((key, title, mdlite.render(md)))

    nav = "".join(
        f"<button data-p='{k}'{' class=on' if i == 0 else ''}>"
        f"{html.escape(t)}</button>" for i, (k, t, _) in enumerate(panels))
    body = "".join(
        f"<section id='p-{k}'{'' if i == 0 else ' hidden'}>{h}</section>"
        for i, (k, _, h) in enumerate(panels))

    # Deliberately NOT an f-string, and neither is TEND_JS below. The report's
    # script is built inside one and a literal \\n in the JS is eaten by Python
    # before the browser ever sees it, which blanks the page; report.py grew a
    # guard after that happened twice. Data reaches this script through a JSON
    # <script> tag instead, so there is nothing to interpolate.
    #
    # Tabs rather than separate files: the notes are small, and one file that
    # works from disk with no server beats five that need navigating between.
    script = TEND_JS + """
const tabs=[...document.querySelectorAll('nav button')];
function show(k){
  tabs.forEach(b=>b.classList.toggle('on', b.dataset.p===k));
  document.querySelectorAll('section').forEach(s=>
    s.hidden = s.id !== 'p-'+k);
  history.replaceState(null,'','#'+k);
  window.scrollTo({top:0});
}
tabs.forEach(b=>b.onclick=()=>show(b.dataset.p));
if(location.hash) show(location.hash.slice(1));
document.onkeydown=e=>{
  if(e.target.tagName==='INPUT'||e.metaKey||e.ctrlKey) return;
  const i=tabs.findIndex(b=>b.classList.contains('on'));
  if(e.key==='ArrowRight'&&i<tabs.length-1) show(tabs[i+1].dataset.p);
  if(e.key==='ArrowLeft'&&i>0) show(tabs[i-1].dataset.p);
};
"""
    _check_js(script)
    return (
        f"<!doctype html><meta charset=utf-8>"
        f"<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>Serve sessions</title><style>{CSS}</style>"
        f"<nav>{nav}</nav>{body}<script>{script}</script>")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    everything = load()
    sessions, walls = split(everything)
    if not everything:
        print("no output/*/summary.json yet — run report.py on a session")
        return 1
    dest = ROOT / "output" / "index.html"
    dest.write_text(page(everything))

    for s in sessions:
        mark = "  [set aside]" if s.get("set_aside") else ""
        print(f"  {_when(s):16s} {s['angle']:5} {s['n_serves']:3d} serves"
              f"  {s['stem']}{mark}")
    print(f"\n  {dest}")

    # Advisory, and on the terminal rather than the page: during development
    # every summary.json is stale by this test the moment a module is touched,
    # and a permanent banner on the front page would be trained away within a
    # day. See `tennis/provenance.py`.
    stale = [(s["stem"], w) for s in everything
             for w in (provenance.outdated(
                 ROOT / "output" / s["stem"] / "summary.json",
                 name=("wall-summary.json" if s.get("kind") in GROUND
                       else "summary.json")),) if w]
    if stale:
        print(f"\n  ! {len(stale)} session(s) have a summary.json older than "
              f"the code that writes it.\n    Re-run report.py on them; the "
              f"numbers above are from the older code.")
        for stem, why in stale:
            print(f"      {stem:<24} predates {why}")
    if args.open:
        webbrowser.open(dest.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
