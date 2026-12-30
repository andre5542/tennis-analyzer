#!/usr/bin/env python
"""Run the report's JavaScript against a stub DOM and drive the controls.

`report.py:_check_js` only parses the script. Parsing has never been the
problem: the failures in this project have all been runtime and silent -- a
guard clause that made three key handlers unreachable, a pair of key names
that did not match so nothing was ever drawn, an element id that did not
exist. A blank or half-dead page is indistinguishable from a working one
until someone opens it.

So this loads the emitted script into node behind a small fake DOM and
actually clicks things: open a serve, switch the comparison on, drag the
scrubber, press every documented hotkey. Two rules make it catch real bugs
rather than merely running:

  - getElementById returns null for an id the page never declares, so a
    typo raises instead of silently doing nothing.
  - any exception, anywhere, fails the test.

    .venv/bin/python test_report_js.py [report.html ...]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent

# A stub DOM, deliberately small. It knows only what the report uses, and it
# is strict about ids: those are collected from the markup the page actually
# emits, including markup written later into innerHTML.
STUB = r"""
const DECLARED = new Set(__IDS__);
const nodes = new Map();
let failures = [];
let statNodeCache = {html: null, nodes: []};

// Registers ids written into innerHTML, and carries across the attributes the
// page then reads back off the element. `max` matters: the arrow keys clamp
// the scrubber to sl.max, so a stub that left it at 0 would report the keys
// as broken when they are fine.
function parseIds(html) {
  const re = /<(\w+)([^>]*?)>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const attrs = m[2];
    const id = /id="([^"]+)"/.exec(attrs);
    if (!id) continue;
    DECLARED.add(id[1]);
    const el = byId(id[1]);
    for (const k of ["max", "min", "value", "type"]) {
      const a = new RegExp(k + '="([^"]*)"').exec(attrs);
      if (a) el[k] = a[1];
    }
  }
}
function parseCells(html) {
  const out = [];
  const re = /<td[^>]*>([\s\S]*?)<\/td>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const el = mkNode("td");
    el.textContent = m[1].replace(/<[^>]*>/g, "").trim();
    out.push(el);
  }
  return out;
}
function parseAnchors(html) {
  const out = [];
  const re = /<a href="#" data-f="(\d+)" class="cp">([^<]*)<\/a>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const el = mkNode("a");
    el.dataset = {f: m[1]};
    out.push(el);
  }
  return out;
}

function mkNode(tag) {
  const el = {
    tagName: (tag || "div").toUpperCase(),
    dataset: {}, style: {}, children: [], value: "", textContent: "",
    checked: true, disabled: false, src: "", href: "", max: "0",
    _html: "", _cls: new Set(),
    classList: null,
    setAttribute() {}, removeAttribute() {}, focus() {},
    // Canvas stub that counts strokes, so a skeleton that silently draws
    // nothing is distinguishable from one that draws.
    strokes: 0, fills: 0,
    getContext() {
      return {
        clearRect: () => { el.strokes = 0; el.fills = 0; },
        beginPath() {}, moveTo() {}, lineTo() {}, arc() {},
        stroke: () => { el.strokes++; }, fill: () => { el.fills++; },
        set lineWidth(v) {}, set lineCap(v) {},
        set strokeStyle(v) {}, set fillStyle(v) {},
      };
    },
    appendChild(c) { this.children.push(c); return c; },
    // Both download buttons build an <a>, set .download and .href, and click
    // it. Without this the whole path is unreachable from the harness and a
    // broken CSV builder would ship silently -- which is what happened: the
    // labels.csv download has never once been exercised here.
    click() { this._clicked = true; },
    querySelector(sel) {
      if (sel.startsWith('option[value=')) return mkNode("option");
      if (sel === "#t tbody") return nodes.get("__tbody");
      return null;
    },
    querySelectorAll(sel) {
      if (sel === "a.cp") return parseAnchors(this._html);
      return [];
    },
    get parentElement() { return mkNode("div"); },
  };
  el.classList = {
    add: c => el._cls.add(c), remove: c => el._cls.delete(c),
    contains: c => el._cls.has(c), toggle: c => el._cls.add(c),
  };
  // An id assigned imperatively counts as declared. The wall report builds
  // its shot buttons with createElement and sets .id on each, so without this
  // every later lookup of one reported a missing id -- a limitation of the
  // stub, not a fault in the page.
  Object.defineProperty(el, "id", {
    get() { return el._id || ""; },
    set(v) { el._id = String(v); DECLARED.add(el._id); nodes.set(el._id, el); },
  });
  Object.defineProperty(el, "innerHTML", {
    get() { return el._html; },
    set(v) {
      el._html = String(v);
      // render() builds table rows this way, and the serve-navigation keys
      // read the first cell back out of them.
      if (el.tagName === "TR") el.children = parseCells(el._html);
      else parseIds(el._html);
    },
  });
  return el;
}

function byId(id) {
  if (!DECLARED.has(id)) {
    failures.push("getElementById(" + id + ") -- no such id in the markup");
    return null;
  }
  if (!nodes.has(id)) nodes.set(id, mkNode("div"));
  return nodes.get(id);
}

nodes.set("__tbody", mkNode("tbody"));

const document = {
  getElementById: byId,
  createElement: t => mkNode(t),
  querySelector(sel) {
    if (sel === "#t tbody") return nodes.get("__tbody");
    return mkNode("div");
  },
  querySelectorAll(sel) {
    // The stat rows are written into #dstats by innerHTML, so they only
    // exist as markup. Returning [] here would let wireStatHelp() bind its
    // handlers to nothing and still "pass" -- the exact failure this file
    // was written for.
    if (sel === "#dstats .stat") {
      const html = (nodes.get("dstats") || {})._html || "";
      // Cached on the markup itself. Returning fresh objects each call would
      // hand wireStatHelp() one set of nodes to bind and the test another to
      // click, so every handler would look missing when it was fine.
      if (statNodeCache.html !== html) {
        const out = [];
        const re = /data-k="([^"]+)"/g;
        let m;
        while ((m = re.exec(html)) !== null) {
          const e = mkNode("div");
          e.dataset = {k: m[1]};
          out.push(e);
        }
        statNodeCache = {html, nodes: out};
      }
      return statNodeCache.nodes;
    }
    if (sel === "#t th") {
      return ["n","t","label","trophy_elbow","drop","contact_ext",
              "contact_h","toss","speed"].map(k => {
        const e = mkNode("th"); e.dataset = {k}; return e;
      });
    }
    if (sel === "#t tbody tr") {
      return nodes.get("__tbody").children;
    }
    return [];
  },
  onkeydown: null,
  body: mkNode("body"),
};
const store = {};
const localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
};
function Image() { return {set src(v) {}}; }
function confirm() { return true; }
const URL = {createObjectURL: () => "blob:x"};
let blobText = "";                 // what the last download would have saved
function Blob(parts) { blobText = parts.join(""); }
// window IS the global object, as in a browser. The page assigns
// window.stopPlay and then calls a bare stopPlay(), which only resolves if
// the two are the same object -- node's module scope would not give it that.
globalThis.window = globalThis;
globalThis.scrollTo = function () {};
globalThis.document = document;
globalThis.localStorage = localStorage;
globalThis.Image = Image;
globalThis.confirm = confirm;
globalThis.URL = URL;
globalThis.Blob = Blob;
let timers = 0;
function setInterval() { return ++timers; }
function clearInterval() {}
globalThis.setInterval = setInterval;
globalThis.clearInterval = clearInterval;
// A location whose hash actually notifies, so the deep-link path is exercised
// rather than stubbed away. The page writes location.hash to publish which
// serve is open and listens for hashchange to be navigated to one.
const _listeners = {};
globalThis.addEventListener = (ev, fn) => {
  (_listeners[ev] = _listeners[ev] || []).push(fn);
};
let _hash = "";
Object.defineProperty(globalThis, "location", {
  value: {
    get hash() { return _hash; },
    set hash(v) {
      const next = v ? (v[0] === "#" ? v : "#" + v) : "";
      if (next === _hash) return;
      _hash = next;
      (_listeners.hashchange || []).forEach(f => f());
    },
  },
});
"""

# The driver. Runs after the page script, exercising it the way a person does.
DRIVE = r"""
function key(k) {
  if (!document.onkeydown) throw new Error("no key handler installed");
  document.onkeydown({key: k, target: {tagName: "BODY"},
                      preventDefault() {}});
}

const results = [];
function check(name, fn) {
  try { fn(); results.push(["PASS", name, ""]); }
  catch (e) { results.push(["FAIL", name, String(e && (e.stack || e.message) || e)]); }
}

const withStrip = SERVES.filter(s => s.strip);
const withCoach = SERVES.filter(s => s.strip && s.coach && COACH[s.coach]
                                     && COACH[s.coach].strip);
// The comparison value for a reference clip. One option per reference now,
// keyed by name -- there is no bare "coach" any more, because a second flat
// reference used to overwrite the first.
const REFVAL = withCoach.length ? "ref:" + withCoach[0].coach : "ref:none";

check("a serve opens", () => {
  if (!withStrip.length) throw new Error("no serve has a frame strip");
  openDetail(withStrip[0].n);
  if (!document.getElementById("sim").src) throw new Error("no frame shown");
});

check("scrubbing changes the frame", () => {
  const s = withStrip[0];
  openDetail(s.n);
  const im = document.getElementById("sim"), sl = document.getElementById("ssl");
  const before = im.src;
  sl.value = Math.min(10, s.strip.paths.length - 1);
  sl.oninput();
  if (im.src === before) throw new Error("frame did not advance");
});

check("comparison pane appears and tracks the scrubber", () => {
  if (!withCoach.length) throw new Error("no serve has a coach clip");
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  const cim = document.getElementById("cim");
  if (!cim.src) throw new Error("comparison frame not set");
  if (document.getElementById("cpane")._cls.has("hidden"))
    throw new Error("comparison pane still hidden");
  // Scan the strip rather than testing one position. The reference is a
  // finite clip, so where the rate is high the mapping runs off its end and
  // the pane legitimately holds its first or last frame. What must be true is that the
  // comparison follows SOMEWHERE, not at every index.
  const sl = document.getElementById("ssl");
  const seen = new Set();
  for (let i = 0; i < s.strip.paths.length; i++) {
    sl.value = i;
    sl.oninput();
    seen.add(cim.src);
    if (seen.size > 1) break;
  }
  if (seen.size < 2)
    throw new Error("comparison frame never followed the scrubber");
});

check("the anchor checkpoint lines the two up exactly", () => {
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  const anchor = document.getElementById("sanchor").value;
  const cps = COACH[s.coach].checkpoints;
  const sl = document.getElementById("ssl");
  sl.value = s.checkpoints[anchor] - s.strip.first;
  sl.oninput();
  const want = COACH[s.coach].strip.paths[cps[anchor]
                 - COACH[s.coach].strip.first];
  const got = document.getElementById("cim").src;
  if (got !== want)
    throw new Error("at " + anchor + " showed " + got + ", wanted " + want);
});

check("nudge shifts the comparison by one frame", () => {
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  const sl = document.getElementById("ssl");
  sl.value = Math.floor(s.strip.paths.length / 2);
  sl.oninput();
  const paths = COACH[s.coach].strip.paths;
  const before = paths.indexOf(document.getElementById("cim").src);
  key(".");
  const after = paths.indexOf(document.getElementById("cim").src);
  if (after !== before + 1)
    throw new Error("index went " + before + " -> " + after);
  key(",");
  if (paths.indexOf(document.getElementById("cim").src) !== before)
    throw new Error("comma did not undo it");
});

check("reset restores the automatic sync", () => {
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  key("."); key("."); key(".");
  document.getElementById("sauto").onclick();
  if (+document.getElementById("soff").value !== 0)
    throw new Error("nudge not cleared");
});

check("every documented hotkey does something and none throws", () => {
  const s = withStrip[0];
  openDetail(s.n);
  const sl = document.getElementById("ssl");
  sl.value = 5; sl.oninput();
  const start = sl.value;
  key("ArrowRight");
  if (+sl.value <= +start) throw new Error("ArrowRight did not advance");
  key("ArrowLeft");
  if (+sl.value !== +start) throw new Error("ArrowLeft did not go back");
  const stepEl = document.getElementById("sstep");
  key("+");
  if (stepEl.textContent === "1") throw new Error("+ did not grow the step");
  key("-");
  if (String(stepEl.textContent) !== "1")
    throw new Error("- did not shrink the step back");
  ["ArrowUp", "ArrowDown", "[", "]", "n", "b", "PageUp", "PageDown",
   " ", "k", "f", "s", "x"].forEach(key);
});

check("typing in a field does not fire the hotkeys", () => {
  openDetail(withStrip[0].n);
  const sl = document.getElementById("ssl");
  sl.value = 5; sl.oninput();
  const before = sl.value;
  document.onkeydown({key: ".", target: {tagName: "INPUT"},
                      preventDefault() { throw new Error("swallowed"); }});
  if (sl.value !== before) throw new Error("scrubber moved while typing");
});

check("comparison off hides the second pane", () => {
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  document.getElementById("cmp").value = "";
  document.getElementById("cmp").onchange();
  if (!document.getElementById("cpane")._cls.has("hidden"))
    throw new Error("pane still shown");
});

check("skeleton is off until asked for, then draws on both panes", () => {
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  const sl = document.getElementById("ssl");
  sl.value = s.checkpoints.contact - s.strip.first;
  sl.oninput();
  const mine = document.getElementById("scan");
  const theirs = document.getElementById("ccan");
  if (document.getElementById("skel").checked)
    throw new Error("skeleton on by default");
  if (mine.strokes) throw new Error("drew while switched off");
  key("o");
  if (!document.getElementById("skel").checked)
    throw new Error("o did not tick the box");
  if (mine.strokes < 8) throw new Error("only " + mine.strokes + " bones on yours");
  if (theirs.strokes < 8)
    throw new Error("only " + theirs.strokes + " bones on the reference");
  if (mine.width !== s.pose.w) throw new Error("canvas not in crop coordinates");
  key("o");
  if (mine.strokes) throw new Error("did not clear when switched off");
});

check("the skeleton choice survives moving to the next serve", () => {
  openDetail(withStrip[0].n);
  key("o");
  openDetail(withStrip[1 % withStrip.length].n);
  if (!document.getElementById("skel").checked)
    throw new Error("forgot the setting");
  key("o");
});

check("landmarks line up with the frames they belong to", () => {
  for (const s of SERVES) {
    if (!s.strip) continue;
    if (!s.pose) throw new Error("serve " + s.n + " has a strip but no pose");
    if (s.pose.j.length !== s.strip.paths.length)
      throw new Error("serve " + s.n + ": " + s.pose.j.length +
                      " landmark rows for " + s.strip.paths.length + " frames");
  }
  for (const k in COACH) {
    const st = COACH[k].strip;
    if (st && (!st.pose || st.pose.j.length !== st.paths.length))
      throw new Error(k + ": landmark rows do not match frames");
  }
});

// The player's landmarks hang off the serve and the coach's hang off the
// strip, so a comparison target assembled from one shape does not have them
// where drawSkeleton looks. That mismatch is invisible -- the toggle just
// quietly does nothing on the right-hand pane -- which is why it is asserted.
check("both comparison modes carry landmarks for the skeleton", () => {
  const own = withStrip.find(x => x.ref &&
                             SERVES.some(y => y.n === x.ref && y.strip));
  const cases = [];
  if (own) cases.push(["mine", own]);
  if (withCoach.length) cases.push([REFVAL, withCoach[0]]);
  if (!cases.length) throw new Error("no comparison target of either kind");
  for (const [mode, s] of cases) {
    openDetail(s.n);
    document.getElementById("cmp").value = mode;
    document.getElementById("cmp").onchange();
    const t = cmpTarget(s);
    if (!t) throw new Error(mode + ": no target");
    if (!t.strip.pose)
      throw new Error(mode + ": target has no landmarks, so the skeleton " +
                      "toggle would silently do nothing");
    if (t.strip.pose.j.length !== t.strip.paths.length)
      throw new Error(mode + ": " + t.strip.pose.j.length +
                      " landmark rows for " + t.strip.paths.length + " frames");
  }
});

check("opening a serve publishes it in the URL", () => {
  const n = SERVES[0].n;
  openDetail(n);
  if (location.hash !== "#serve" + n)
    throw new Error("hash is " + JSON.stringify(location.hash));
  if (!document.getElementById("browse").classList.contains("hidden"))
    throw new Error("the serve table is still showing behind the detail");
  if (document.getElementById("detail").classList.contains("hidden"))
    throw new Error("detail did not open");
});

check("a pasted link opens that serve", () => {
  const target = SERVES[SERVES.length - 1].n;
  location.hash = "#serve" + target;
  if (current !== target)
    throw new Error("navigated to " + current + ", wanted " + target);
  if (!document.getElementById("dtitle").textContent.includes("#" + target))
    throw new Error("title says " + document.getElementById("dtitle").textContent);
});

check("a link to a serve that does not exist does not blank the page", () => {
  const before = current;
  location.hash = "#serve999999";
  if (current !== before) throw new Error("current moved to " + current);
});

check("going back to the table clears the URL and restores it", () => {
  openDetail(SERVES[0].n);
  closeDetail();
  if (location.hash) throw new Error("hash left as " + location.hash);
  if (document.getElementById("browse").classList.contains("hidden"))
    throw new Error("table did not come back");
  if (!document.getElementById("detail").classList.contains("hidden"))
    throw new Error("detail did not close");
});

// The session name in the detail header is now the ONLY way back inside the
// page -- the "back to all serves" button was removed with it. An unwired
// crumb looks exactly like a wired one and would strand every serve view on
// the browser's back button.
check("the session crumb goes back to the table", () => {
  openDetail(SERVES[0].n);
  const a = document.getElementById("dsession");
  if (typeof a.onclick !== "function")
    throw new Error("the crumb has no click handler");
  let prevented = false;
  a.onclick({preventDefault: () => { prevented = true; }});
  if (!prevented) throw new Error("the crumb let the href navigate");
  if (document.getElementById("browse").classList.contains("hidden"))
    throw new Error("table did not come back");
  if (!document.getElementById("detail").classList.contains("hidden"))
    throw new Error("detail did not close");
});

check("prev and next walk serves without throwing", () => {
  openDetail(SERVES[0].n);
  const first = current;
  step(1);
  if (SERVES.length > 1 && current === first)
    throw new Error("next did not move off serve " + first);
  step(-1);
  if (current !== first)
    throw new Error("prev did not come back to " + first + ", at " + current);
});

check("the real-time readout reports both panes", () => {
  if (!withCoach.length) return;
  const s = withCoach[0];
  openDetail(s.n);
  document.getElementById("cmp").value = REFVAL;
  document.getElementById("cmp").onchange();
  const spd = document.getElementById("sspd");
  spd.value = "15";
  spd.onchange();
  const txt = document.getElementById("srt").textContent;
  // Your pane steps one frame of your OWN footage per tick, so 15 fps of
  // FPS-fps footage is 15/FPS of real time, whatever the reference is doing.
  // Derived from FPS rather than hardcoded: this was written as a literal
  // 0.50x when every session in the repo was 30 fps, and it then failed on
  // the first 60 fps one against a
  // report whose maths was right.
  const want = (15 / FPS).toFixed(2);
  if (!txt.includes(want + "x real time"))
    throw new Error("expected " + want + "x for the player at " +
                    FPS.toFixed(3) + " fps, got " + JSON.stringify(txt));
  if (!/x$|x \(estimated\)$|at [0-9.]+x/.test(txt))
    throw new Error("no reference figure in " + JSON.stringify(txt));
});

check("the readout clears when nothing is being compared", () => {
  if (!withCoach.length) return;
  openDetail(withCoach[0].n);
  document.getElementById("cmp").value = "";
  document.getElementById("cmp").onchange();
  const txt = document.getElementById("srt").textContent;
  if (txt) throw new Error("stale readout left behind: " + JSON.stringify(txt));
});

check("the rate box can hold a slow-motion reference rate", () => {
  const max = +document.getElementById("srate").max;
  // a heavily slowed clip needs more; at max=3 the control clamped it.
  if (!(max >= 5))
    throw new Error("rate max is " + max + ", too low for a slowed reference");
});

check("every serve opens without error", () => {
  for (const s of SERVES) {
    openDetail(s.n);
    document.getElementById("cmp").value = REFVAL;
    document.getElementById("cmp").onchange();
    document.getElementById("cmp").value = "mine";
    document.getElementById("cmp").onchange();
  }
});

check("every stat opens an explanation naming its unit", () => {
  // Groundstroke reports have no serve stats, and a report.html built before
  // the popup existed has no #statpop. Skip those rather than fail them --
  // but skip on the page not declaring the feature, never on the stats
  // coming back empty, which is the failure being tested for.
  if (!DECLARED.has("statpop")) return "skipped: no stat popup on this page";
  openDetail(SERVES[0].n);
  const stats = document.querySelectorAll("#dstats .stat");
  if (!stats.length)
    throw new Error("no clickable stats were rendered into #dstats");
  let opened = 0;
  for (const st of stats) {
    if (typeof st.onclick !== "function")
      throw new Error("stat " + st.dataset.k + " has no click handler");
    st.onclick();
    const title = document.getElementById("statpoptitle").textContent;
    const unit = document.getElementById("statpopunit").textContent;
    const what = document.getElementById("statpopwhat").textContent;
    if (!title) throw new Error("stat " + st.dataset.k + " opened an untitled popup");
    if (!/measured in \S/.test(unit))
      throw new Error("stat " + st.dataset.k + " named no unit: " + unit);
    if (!what) throw new Error("stat " + st.dataset.k + " explained nothing");
    if (document.getElementById("statpop")._cls.has("hidden"))
      throw new Error("the popup stayed hidden for " + st.dataset.k);
    opened++;
  }
  // Every declared stat must have an entry; a key present in COLS but absent
  // from STAT_HELP would open a blank box, which is worse than no button.
  for (const st of stats)
    if (!STATHELP[st.dataset.k])
      throw new Error("no explanation exists for stat " + st.dataset.k);
  document.getElementById("statclose").onclick();
  if (!document.getElementById("statpop")._cls.has("hidden"))
    throw new Error("the close button did not hide the popup");
  return opened + " stats";
});

// A reference serve is chosen for being the best one, not for having the same
// checkpoints. Nothing guarantees it has a trophy when the serve looking at it
// does, and the failure is total rather than partial: the grid is built in one
// map, so one missing checkpoint used to yield zero stills.
check("a checkpoint the reference serve lacks costs only that one pane", () => {
  const pairs = [];
  for (const s of SERVES) {
    const m = s.ref ? SERVES.find(x => x.n === s.ref) : null;
    if (m) pairs.push([s, m]);
  }
  if (!pairs.length) return;                 // nothing to check in this session
  for (const [s, m] of pairs) {
    openDetail(s.n);
    document.getElementById("cmp").value = "mine";
    document.getElementById("cmp").onchange();
    const html = document.getElementById("dshots").innerHTML;
    for (const name in s.frames)
      if (!html.includes(name))
        throw new Error("serve " + s.n + ": no pane for " + name);
    // The ones the reference is missing are shown alone, not dropped.
    for (const name in s.frames)
      if (!m.frames[name] && html.includes("you (left) vs") &&
          html.split(name)[1].startsWith(" &middot; you (left)"))
        throw new Error("serve " + s.n + ": " + name +
                        " claims a comparison the reference does not have");
  }
});

// The outcome the detector reads is wrong on a couple of serves a session and
// cannot be made right -- a hand raised to a cap is the same landmarks as a
// fault signal -- so correcting it by hand is part of the workflow, not a
// fallback. That makes these handlers load-bearing.
check("an outcome can be corrected and read back", () => {
  const s = SERVES[0];
  openDetail(s.n);
  setOutcome("fault");
  if (outcomeOf(s) !== "fault")
    throw new Error("correction did not stick, got " + outcomeOf(s));
  setOutcome("good");
  if (outcomeOf(s) !== "good")
    throw new Error("second correction did not take, got " + outcomeOf(s));
});

check("'no signal' overrides a detected outcome instead of clearing it", () => {
  // The distinction that matters: "none" means the detector invented a
  // signal, and must survive rather than falling back to the auto label.
  const s = SERVES.find(x => x.outcome) || SERVES[0];
  openDetail(s.n);
  setOutcome("none");
  if (outcomeOf(s) !== "")
    throw new Error("none should read as empty, got " + outcomeOf(s));
  setOutcome(null);
  if (outcomeOf(s) !== (s.outcome_read ?? s.outcome ?? ""))
    throw new Error("clearing should restore the auto value, got "
                    + outcomeOf(s));
});

check("outcome corrections survive a reload", () => {
  const s = SERVES[0];
  openDetail(s.n);
  setOutcome("exceptional");
  const stored = JSON.parse(localStorage.getItem("outcomes:" + VIDEO) || "{}");
  if (stored[s.n] !== "exceptional")
    throw new Error("not persisted: " + JSON.stringify(stored));
  setOutcome(null);
});

check("outcome hotkeys are wired and none throws", () => {
  openDetail(SERVES[0].n);
  for (const k of ["1", "2", "3", "0", "9"]) {
    document.onkeydown({key: k, target: {tagName: "DIV"},
                        preventDefault: () => {}});
  }
});

// `source` is what stops outcomes.py from reading a corrected serve again, so
// a correction that leaves without it is lost at the next analysis.
check("the downloaded outcomes.csv says which rows are yours", () => {
  const row = n => blobText.split("\n").find(l => l.startsWith(n + ","));
  const s = SERVES.find(x => typeof x.outcome_read !== "string");
  openDetail(s.n);
  setOutcome("none");
  document.getElementById("dlo").onclick();
  if (!blobText.startsWith("serve,outcome,source,read\n"))
    throw new Error("header is " + blobText.split("\n")[0]);
  if (row(s.n) !== `${s.n},,manual,${s.outcome || ""}`)
    throw new Error("corrected row is " + row(s.n));
  setOutcome(null);
  document.getElementById("dlo").onclick();
  if (row(s.n) !== `${s.n},${s.outcome},auto,${s.outcome}`)
    throw new Error("uncorrected row is " + row(s.n));
});

check("a correction from an earlier outcomes.csv is still yours", () => {
  const s = SERVES.find(x => typeof x.outcome_read === "string");
  if (!s) return "skipped: no corrected serve in this session";
  const row = () => { document.getElementById("dlo").onclick();
    return blobText.split("\n").find(l => l.startsWith(s.n + ",")); };
  delete MYOUT[s.n];                          // a browser that never saw it
  openDetail(s.n);
  if (!document.getElementById("doutcome").textContent.includes("(yours)"))
    throw new Error("shown as read from the video");
  if (row() !== `${s.n},${s.outcome},manual,${s.outcome_read}`)
    throw new Error("downloaded as " + row());
  key("9");                                   // back to auto
  if (outcomeOf(s) !== s.outcome_read || outcomeByHand(s))
    throw new Error("9 did not go back to what was read");
  if (row() !== `${s.n},${s.outcome_read},auto,${s.outcome_read}`)
    throw new Error("then downloaded as " + row());
  delete MYOUT[s.n];
});

// The shading is scaled by an IQR the page computes itself, and the number
// the session summary quotes comes from `tennis/stats.py`. There is no way to
// import one into the other, so pin the JS to values numpy produced: a table
// shaded on a different estimator from the one the front page reasons about
// is exactly the disagreement `stats.py` exists to end.
check("the page's quartiles are numpy's", () => {
  const cases = [[[1,2,3,4],1.75,3.25], [[1,2,3,4,5],2,4],
                 [[0,10,20],5,15], [[1,1,2,3,4,5,6,9],1.75,5.25]];
  for (const [v, q1, q3] of cases) {
    const a = quantile(v, 0.25), b = quantile(v, 0.75);
    if (Math.abs(a - q1) > 1e-9 || Math.abs(b - q3) > 1e-9)
      throw new Error(JSON.stringify(v) + ": got " + a + "," + b +
                      " want " + q1 + "," + q3);
  }
});

console.log(JSON.stringify({results, failures}));
"""


# The wall report is a different page with a different UI, so the serve
# drive script does not apply to it. It still gets checked -- an unreachable
# handler or a missing id blanks that page just as thoroughly.
WALL_DRIVE = r"""
const results = [];
function check(name, fn) {
  try { fn(); results.push(["PASS", name, ""]); }
  catch (e) { results.push(["FAIL", name, String(e && (e.stack || e.message) || e)]); }
}

check("the page knows about some shots", () => {
  if (!D.shots.length) throw new Error("no shots in the data");
  if (!Object.keys(D.strips).length) throw new Error("no frame strips");
});

check("opening a shot shows a frame and can be scrubbed", () => {
  const n = D.shots.map(s => s.n).find(n => D.strips[n]);
  open_(n);
  const im = document.getElementById("im"), sl = document.getElementById("sl");
  if (!im || !im.src) throw new Error("no frame shown");
  const before = im.src;
  sl.value = Math.min(5, D.strips[n].paths.length - 1);
  sl.oninput();
  if (im.src === before) throw new Error("frame did not advance");
});

check("every shot opens without error", () => {
  for (const s of D.shots) if (D.strips[s.n]) open_(s.n);
});

check("arrow keys step frames", () => {
  const n = D.shots.map(s => s.n).find(n => D.strips[n]);
  open_(n);
  const im = document.getElementById("im");
  const before = im.src;
  document.onkeydown({key: "ArrowRight", preventDefault() {}});
  if (im.src === before) throw new Error("right arrow did nothing");
});

check("j and k step from shot to shot", () => {
  const withStrip = D.shots.map(s => s.n).filter(n => D.strips[n]);
  if (withStrip.length < 2) return;          // nothing to step between
  open_(withStrip[0]);
  document.onkeydown({key: "j", preventDefault() {}});
  if (cur !== withStrip[1]) {
    throw new Error("j did not advance: cur is " + cur +
                    ", expected " + withStrip[1]);
  }
  document.onkeydown({key: "k", preventDefault() {}});
  if (cur !== withStrip[0]) throw new Error("k did not go back");
  // The frame keys must still work after a shot step, which is where a
  // stale scrubber reference would show up.
  const im = document.getElementById("im"), before = im.src;
  document.onkeydown({key: "ArrowRight", preventDefault() {}});
  if (im.src === before) throw new Error("frame keys dead after a shot step");
});

check("shot stepping stops at both ends instead of throwing", () => {
  const withStrip = D.shots.map(s => s.n).filter(n => D.strips[n]);
  if (!withStrip.length) return;
  open_(withStrip[0]);
  document.onkeydown({key: "ArrowUp", preventDefault() {}});
  if (cur !== withStrip[0]) throw new Error("stepped off the front");
  open_(withStrip[withStrip.length - 1]);
  document.onkeydown({key: "ArrowDown", preventDefault() {}});
  if (cur !== withStrip[withStrip.length - 1]) {
    throw new Error("stepped off the end");
  }
});

check("strip frame counts match what the slider allows", () => {
  for (const n in D.strips) {
    const st = D.strips[n];
    if (st.contact < st.first || st.contact >= st.first + st.paths.length)
      throw new Error("shot " + n + ": contact frame outside its own strip");
  }
});

console.log(JSON.stringify({results, failures}));
"""


def check_strip_geometry(report: Path) -> bool:
    """The canvas, the JPEG and the box that cut it must be the same size."""
    doc = report.read_text()
    m = re.search(r"const SERVES = (\[.*?\]);\n", doc, re.S)
    if not m:
        return True                       # wall report, no strips
    out = report.parent
    bad: list[str] = []
    for s in json.loads(m.group(1)):
        strip, ps = s.get("strip"), s.get("pose")
        if not strip or not ps:
            continue
        first = out / strip["paths"][0]
        size = _jpeg_size(first)
        if size is None:
            continue
        if size != (ps["w"], ps["h"]):
            bad.append(f"{s['n']}:canvas{ps['w']}x{ps['h']}!=frame"
                       f"{size[0]}x{size[1]}")
            continue
        bp = first.parent / "box.json"
        if not bp.exists():
            bad.append(f"{s['n']}:no-box")
            continue
        x0, y0, x1, y1 = json.loads(bp.read_text())
        if (x1 - x0, y1 - y0) != size:
            bad.append(f"{s['n']}:box{x1-x0}x{y1-y0}!=frame{size[0]}x{size[1]}")
    if not bad:
        print("  PASS  strip frames, their box and the skeleton canvas agree")
        return True
    print(f"  FAIL  {len(bad)} strips whose frames and skeleton disagree; "
          f"re-run report.py on this session")
    print("        " + ", ".join(bad[:6]) + (" ..." if len(bad) > 6 else ""))
    return False


def _jpeg_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the JPEG header. No new dependency for this."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


def run(report: Path) -> bool:
    doc = report.read_text()
    js = doc.split("<script>")[1].split("</script>")[0]
    # Ids present in the static markup, before any innerHTML runs.
    body = doc.split("<script>")[0]
    ids = sorted(set(re.findall(r'id="([^"]+)"', body)))

    drive = WALL_DRIVE if "const SERVES" not in js else DRIVE
    src = (STUB.replace("__IDS__", json.dumps(ids)) + "\n" + js + "\n" + drive)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(src)
        tmp = fh.name

    print(f"{report.parent.name}")
    r = subprocess.run(["node", tmp], capture_output=True, text=True)
    if r.returncode != 0:
        print("  the script threw before any check could run:")
        for line in r.stderr.strip().splitlines()[:12]:
            print("    " + line)
        return False

    data = json.loads(r.stdout.strip().splitlines()[-1])
    ok = True
    for status, name, msg in data["results"]:
        print(f"  {status}  {name}" + (f"  -- {msg}" if msg else ""))
        ok = ok and status == "PASS"
    for f in data["failures"]:
        print(f"  FAIL  {f}")
        ok = False
    return check_strip_geometry(report) and ok


TEND_DRIVE = r"""
const location = {hash: ''};
const history = {replaceState: () => {}};
const window = {scrollTo: () => {}};
let fail = [];
const nodes = new Map();
function mk(id){ return {id, innerHTML: '', value: '', dataset: {},
                         onchange: null,
                         textContent: id === 'tend-data' ? PAYLOAD : ''}; }
function byId(id){
  if (!DECLARED.has(id)) throw new Error('id the page never declares: ' + id);
  if (!nodes.has(id)) nodes.set(id, mk(id));
  return nodes.get(id);
}
const selNodes = SELECTS.map(s => {
  const n = mk('sel-' + s[0] + '-' + s[1]);
  n.dataset = {angle: s[0], role: s[1]};
  n.value = s[2];
  return n;
});
const document = {
  getElementById: byId,
  querySelector: (q) => {
    const a = /data-angle='([^']+)'/.exec(q), r = /data-role='([^']+)'/.exec(q);
    if (!a || !r) return null;
    return selNodes.find(n => n.dataset.angle === a[1] &&
                              n.dataset.role === r[1]) || null;
  },
  querySelectorAll: (q) => q === '.tsel' ? selNodes : [],
  onkeydown: null,
};
const PAYLOAD_OBJ = JSON.parse(PAYLOAD);
__JS__
const results = [];
// The client must reproduce the server's own markup exactly. This is what
// stops _tend_rows and TEND_JS drifting apart: they render the same table
// from the same numbers, so any wording or ordering change to one shows up
// here as a mismatch rather than as two different-looking pages.
for (const angle of Object.keys(PAYLOAD_OBJ.angles)) {
  tendRender(angle);
  const got = byId('tb-' + angle).innerHTML.replace(/\s+/g, ' ').trim();
  const want = (SERVER[angle] || '').replace(/\s+/g, ' ').trim();
  if (!got.length) fail.push(angle + ': rendered an empty table');
  else if (want && got !== want)
    fail.push(angle + ': client render differs from the server render');
}
results.push(['PASS', 'client render matches the server render', '']);

// A session that can carry a table: some metric with MIN_N serves. A small
// one renders the "too few serves" row instead, which is right for the page
// but cannot show a redraw or a delta, so the drive picks a session that can.
const big = r => Object.values(r.metrics).some(m => m.n >= PAYLOAD_OBJ.minN);
const anyAngle = Object.keys(PAYLOAD_OBJ.angles)
  .find(a => PAYLOAD_OBJ.angles[a].filter(big).length > 1);
for (const angle of Object.keys(PAYLOAD_OBJ.angles)) {
  const small = PAYLOAD_OBJ.angles[angle].find(r => !big(r));
  if (!small) continue;
  const sub = document.querySelector(
    ".tsel[data-angle='" + angle + "'][data-role='subject']");
  const keep = sub.value;
  sub.value = small.stem;
  sub.onchange();
  if (!/Fewer than/.test(byId('tb-' + angle).innerHTML))
    fail.push(angle + ': a session with too few serves rendered no explanation');
  sub.value = keep;
  sub.onchange();
  results.push(['PASS', 'a small session says why it has no table', angle]);
}
if (anyAngle) {
  const sub = document.querySelector(
    ".tsel[data-angle='" + anyAngle + "'][data-role='subject']");
  const base = document.querySelector(
    ".tsel[data-angle='" + anyAngle + "'][data-role='base']");
  const before = byId('tb-' + anyAngle).innerHTML;
  const bigs = PAYLOAD_OBJ.angles[anyAngle].filter(big);
  sub.value = (bigs[0].stem === sub.value ? bigs[1] : bigs[0]).stem;
  sub.onchange();
  const after = byId('tb-' + anyAngle).innerHTML;
  if (before === after) fail.push('changing the subject session changed nothing');
  if (!after.length) fail.push('subject switch produced an empty table');
  results.push(['PASS', 'switching the subject session redraws', anyAngle]);

  base.value = '__avg__';
  base.onchange();
  if (!/vs avg/.test(byId('tb-' + anyAngle).innerHTML))
    fail.push('the average baseline produced no deltas');
  results.push(['PASS', 'the average baseline produces deltas', '']);

  base.value = sub.value;
  base.onchange();
  if (base.value !== '__avg__')
    fail.push('comparing a session with itself was not redirected');
  results.push(['PASS', 'self-comparison falls back to the average', '']);

  // The cross-angle rule, as a property of the data rather than the markup.
  const stems = new Set(PAYLOAD_OBJ.angles[anyAngle].map(r => r.stem));
  for (const other of Object.keys(PAYLOAD_OBJ.angles)) {
    if (other === anyAngle) continue;
    for (const r of PAYLOAD_OBJ.angles[other])
      if (stems.has(r.stem)) fail.push('a session appears under two angles');
  }
  results.push(['PASS', 'no session is reachable from another angle', '']);
}
console.log(JSON.stringify({results, failures: fail}));
"""


def run_tendencies(index_html: Path) -> bool:
    """Drive the front page's Tendencies selectors.

    Separate from `run` because the front page is a different document with a
    different script, and because its failure mode is quieter: a broken
    selector leaves the server-rendered table sitting there looking correct
    while every menu choice does nothing.
    """
    if not index_html.exists():
        print("no output/index.html; run index.py first")
        return True

    doc = index_html.read_text()
    m = re.search(r"<script type='application/json' id='tend-data'>(.*?)</script>",
                  doc, re.S)
    if not m:
        print("index.html has no tendencies payload")
        return False
    payload = m.group(1)
    js = re.search(r"<script>(.*?)</script>\s*$", doc, re.S).group(1)
    bodies = dict(re.findall(r"<tbody id='tb-([^']+)'>(.*?)</tbody>", doc, re.S))
    sels = re.findall(
        r"<select class='tsel' data-angle='([^']+)' data-role='([^']+)'>(.*?)</select>",
        doc, re.S)
    picked = []
    for angle, role, opts in sels:
        hit = (re.search(r"<option value='([^']+)'[^>]*selected", opts)
               or re.search(r"<option value='([^']+)'", opts))
        picked.append([angle, role, hit.group(1)])

    src = ("const DECLARED = new Set(" + json.dumps(list(bodies and
           [f"tb-{a}" for a in bodies]) + ["tend-data"]) + ");\n"
           "const PAYLOAD = " + json.dumps(payload) + ";\n"
           "const SERVER = " + json.dumps(bodies) + ";\n"
           "const SELECTS = " + json.dumps(picked) + ";\n"
           + TEND_DRIVE.replace("__JS__", js))
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(src)
        tmp = fh.name

    print("index.html (tendencies)")
    r = subprocess.run(["node", tmp], capture_output=True, text=True)
    if r.returncode != 0:
        print("  the script threw before any check could run:")
        for line in r.stderr.strip().splitlines()[:12]:
            print("    " + line)
        return False
    data = json.loads(r.stdout.strip().splitlines()[-1])
    ok = True
    for status, name, msg in data["results"]:
        print(f"  {status}  {name}" + (f"  -- {msg}" if msg else ""))
        ok = ok and status == "PASS"
    for f in data["failures"]:
        print(f"  FAIL  {f}")
        ok = False
    return ok


def synthetic_sessions() -> list[dict]:
    """Fake summary.json records, so the front page's script is exercised in CI where
there is no footage.
    """
    import random
    from report import SUMMARY_METRICS
    rnd = random.Random(7)
    out = []
    for i, (angle, n) in enumerate([("side", 30), ("side", 4), ("side", 22),
                                    ("rear", 18), ("rear", 25)]):
        metrics = {}
        for key, label, unit in SUMMARY_METRICS:
            med = rnd.uniform(0.2, 150)
            metrics[key] = {"label": label, "unit": unit, "n": n,
                            "median": med, "iqr": abs(med) * rnd.uniform(0.02, 0.3),
                            "min": med * 0.7, "max": med * 1.3}
        out.append({"stem": f"{angle}_2030090{i + 1}_1000", "angle": angle,
                    "date": f"2030-01-0{i + 1}", "time": "10:00",
                    "fps": 60.0, "width": 1080, "height": 1920,
                    "n_serves": n, "n_shallow_drop": 0, "types": {},
                    "outcomes": {}, "metrics": metrics,
                    "report": f"{angle}_2030090{i + 1}_1000/report.html"})
    return out


def run_synthetic_report() -> bool:
    """The serve page on made-up serves, for the same reason."""
    import types
    import numpy as np
    import report
    from tennis import pose
    xy = np.random.default_rng(7).uniform(50, 350, (40, 33, 2)).astype(np.float32)
    marks = {"trophy": 112, "racket_drop": 120, "contact": 130, "follow_through": 136}
    frames = {k: [f"{k}.jpg"] for k in marks}

    def strip(who: str) -> dict:
        return {"first": 100, "paths": [f"{who}/f_{i}.jpg" for i in range(100, 140)]}

    def landmarks() -> dict:
        return pose.strip_landmarks(xy, 100, list(range(100, 140)),
                                    (0, 0, 400, 400), (400, 400))

    serves = []
    for n in range(1, 9):
        s = {k: 1.0 + n / 10 for k, _, _ in report.SUMMARY_METRICS}
        serves.append({**s, "n": n, "t": 10.0 * n, "label": "", "shallow": False,
                       "outcome": ["good", "fault", ""][n % 3], "outcome_read": None,
                       "checkpoints": marks, "frames": frames, "annotated": {},
                       "strip": strip(f"s{n}"), "pose": landmarks(), "slowmo": None,
                       "ref": None, "ref_group": "", "export": None, "coach": "pro"})
    serves[3].update(outcome="fault", outcome_read="good")      # corrected earlier
    report._pick_references(serves)
    coach = {"name": "pro", "type": "", "slow_known": False, "caveat": "",
             "source": "", "note": "", "slow": 1.0, "real_fps": 30.0,
             "checkpoints": marks, "strip": {**strip("pro"), "pose": landmarks()},
             "frames": {k: {"plain": f"{k}.jpg", "annotated": f"{k}_a.jpg"}
                        for k in marks}}
    info = types.SimpleNamespace(stem="side_20300105_1200", angle="side", fps=30.0,
                                 width=1080, height=1920)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "synthetic"
        out.mkdir()
        return run(report._write_html(info, out, serves, {"pro": coach}))


def run_synthetic_index() -> bool:
    import index
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "index.html"
        page.write_text(index.page(synthetic_sessions()))
        print("synthetic front page")
        return run_tendencies(page)


def main(argv: list[str]) -> int:
    reports = ([Path(a) for a in argv[1:]] or
               sorted(ROOT.glob("output/*/report.html")))
    if not __import__("shutil").which("node"):
        print("node not installed; skipping")
        return 0
    # The front page's script needs no footage, so it always runs, on a
    # synthetic set of sessions as well as on the real one when present.
    ok = run_synthetic_index()
    ok = run_synthetic_report() and ok
    if not reports:
        # Reports are built from footage, which is never in the repo, so a
        # fresh checkout or CI has nothing to drive. That is a skip, not a
        # failure; point it at a report.html to run it.
        print("SKIP: no report.html found; run report.py on a session first")
        print("\nall passed" if ok else "\nFAILURES")
        return 0 if ok else 1
    ok = all([run(p) for p in reports]) and ok
    ok = run_tendencies(ROOT / "output" / "index.html") and ok
    print("\nall passed" if ok else "\nFAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
