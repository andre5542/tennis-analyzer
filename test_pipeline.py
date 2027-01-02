#!/usr/bin/env python
"""Smoke tests on synthetic data. No video, no MediaPipe, runs in a second.

These cover the logic that was actually got wrong during development, so a
regression in any of them means a real bug, not a style change:

  - checkpoint ordering and the audio offset
  - trophy hysteresis (it must not fire on the pre-serve ready stance)
  - the no-drop rejection
  - pose cache round-trip with unequal track lengths
  - toss parabola fit, including the gravity self-calibration

    .venv/bin/python test_pipeline.py
"""
from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np

from tennis import ball, crop, events, pose

ROOT = Path(__file__).parent
FPS = 30.0
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def synth_serve(start=6000, T=105, contact_i=75, drop_i=65, trophy_i=53,
                ready_fold=True) -> pose.PoseTrack:
    """A serve with known checkpoint positions.

    `ready_fold` reproduces the pre-serve stance where the elbow is already
    bent — the case that broke the first two trophy definitions.
    """
    xy = np.full((T, 33, 2), np.nan, np.float32)
    t = np.arange(T)

    for j, (x, y) in {
        pose.R_SHOULDER: (900.0, 300.0), pose.L_SHOULDER: (860.0, 300.0),
        pose.R_HIP: (895.0, 372.0), pose.L_HIP: (865.0, 372.0),
        pose.R_KNEE: (893.0, 450.0), pose.L_KNEE: (867.0, 450.0),
        pose.R_ANKLE: (890.0, 520.0), pose.L_ANKLE: (870.0, 520.0),
        pose.NOSE: (880.0, 250.0),
    }.items():
        xy[:, j] = np.stack([np.full(T, x), np.full(T, y)], 1)

    # Elbow angle profile: folded at rest, extends at toss release, then folds
    # monotonically into the drop, then extends through contact.
    ang = np.full(T, 175.0)
    if ready_fold:
        ang[:trophy_i - 20] = 120.0
    rise = np.linspace(120.0, 178.0, 10)
    ang[trophy_i - 20:trophy_i - 10] = rise
    ang[trophy_i - 10:drop_i] = np.linspace(178.0, 25.0, drop_i - trophy_i + 10)
    ang[drop_i:contact_i] = np.linspace(25.0, 175.0, contact_i - drop_i)

    sh = xy[:, pose.R_SHOULDER]
    elbow_y = 300 + 40 * np.cos(np.radians(ang))
    xy[:, pose.R_ELBOW] = np.stack([np.full(T, 905.0), elbow_y], 1)
    # Wrist placed so the shoulder-elbow-wrist angle tracks `ang`.
    wr_y = elbow_y - 70 * np.cos(np.radians(ang / 2))
    wr_x = 905 + 70 * np.sin(np.radians(ang / 2)) + 3 * t
    xy[:, pose.R_WRIST] = np.stack([wr_x, wr_y], 1)
    # Whip through contact so peak wrist speed clears the gate.
    burst = 260 * np.exp(-((t - contact_i) / 4.0) ** 2)
    xy[:, pose.R_WRIST, 1] -= burst

    xy[:, pose.L_WRIST] = np.stack(
        [np.full(T, 850.0), 300 - 110 * np.exp(-((t - 47) / 12.0) ** 2)], 1)

    return pose.PoseTrack(7, start, FPS, xy, np.ones((T, 33), np.float32),
                          (700, 150, 1150, 750))


def test_checkpoints() -> None:
    tr = synth_serve()
    ev = events.detect(tr, audio_frame=6000 + 75)
    check("serve accepted", not ev.rejected, ev.rejected)
    if ev.rejected:
        return

    check("contact = audio - offset", ev.contact == 6075, f"got {ev.contact}")
    order = [ev.frames[k] for k in
             ("trophy", "racket_drop", "contact", "follow_through")
             if k in ev.frames]
    check("checkpoints in chronological order", order == sorted(order),
          str(order))

    ti = ev.frames.get("trophy", -1) - 6000
    # Must land in the folding phase, never on the pre-serve ready stance.
    check("trophy after toss release, not ready stance", 30 < ti < 70,
          f"idx {ti}")
    di = ev.frames.get("racket_drop", -1) - 6000
    check("racket drop between the deepest fold and contact", 65 <= di < 75, f"idx {di}")


def test_the_drop_is_where_the_forearm_hangs_lowest() -> None:
    """Not where the elbow is most folded, which comes well before it."""
    for fps, low in ((30.0, -4), (60.0, -8), (240.0, -31)):
        contact, n = int(2 * fps), int(3 * fps)
        t = (np.arange(n) - contact) / fps
        below = -np.abs(t - low / fps)
        got = events._lowest_forearm(below, contact, fps, 0) - contact
        check(f"the lowest forearm is the drop at {fps:.0f} fps", got == low, str(got))
        usual = -round(events.DROP_S * fps)
        for way, y in (("rises", -t), ("falls", t)):
            i = events._lowest_forearm(y, contact, fps, 0) - contact
            check(f"a forearm that only {way} has the usual one", i == usual, str(i))
        gone = events._lowest_forearm(below * np.nan, contact, fps, 0) - contact
        check("and so has one nobody saw", gone == usual, str(gone))
    late = events._lowest_forearm(below, contact, fps, contact - 10)
    check("never before the trophy", late >= contact - 10, str(late))


def test_a_struck_ball_leaves_its_curve() -> None:
    """The last picture on the curve is the one before the strike."""
    from fixtures import tossed
    from tennis import timing

    rng = np.random.default_rng(5)

    def end(fps, strike, **kw):
        s, first, hand = tossed(rng, fps, strike, **{"seen": 1.0, **kw})
        return timing.toss_end(s, first, fps, hand, 60.0, 1080)

    for fps in (25, 30, 60):
        got = [end(fps, 1000 + p) for p in (0.1, 0.4, 0.6, 0.9)]
        check(f"found at {fps} fps, wherever the strike falls between pictures",
              all(e and e.frame == 1000 for e in got),
              str([e and e.frame for e in got]))
    e = end(30, 1000.5, fence=True)
    check("a ball stuck in the fence is not the toss", e and e.frame == 1000, str(e))
    e = end(60, 1000.5, junk=10)
    check("nor are the leaves", e and e.frame == 1000, str(e))
    e = end(60, 1000.5, off=2.0)
    check("a flight that ends out of reach was not struck", e is None, str(e))
    e = end(30, 1000.5, seen=0.0)
    check("no ball, no answer", e is None, str(e))


def test_a_video_s_serves_agree_on_one_delay() -> None:
    from tennis import timing

    rng = np.random.default_rng(6)

    def heard(fps, delay, n, slips=0):
        strike = rng.uniform(100, 9000, n)
        last = np.floor(strike).astype(int)
        last[:slips] -= rng.integers(2, 8, slips)
        return strike, list(zip(strike + delay * fps, last))

    for fps, delay in ((30, 0.012), (30, 0.17), (60, 0.0), (60, 0.12), (25, -0.02)):
        strike, ends = heard(fps, delay, 15, slips=4)
        d = timing.agree(ends, fps)
        check(f"a {delay * 1000:.0f} ms delay at {fps} fps, four tosses lost early",
              abs(d.seconds - delay) < 0.25 / fps, f"{d.seconds:.4f}")
        off = [abs(events.Clock(fps, lag_s=d.seconds).contact(
            {"frame": 0, "time": h / fps}) - s) for s, (h, _) in zip(strike, ends)]
        check("which puts contact in the nearest picture", max(off) < 0.8,
              f"{max(off):.2f}")
    _, ends = heard(30, 0.15, 2)
    check("two serves are not proof of an odd one",
          timing.agree(ends, 30).seconds == timing.DEFAULT_S)
    check("and no serve at all is the usual one",
          timing.agree([], 30) == timing.Delay(timing.DEFAULT_S, 0, 0))


def test_the_clock_is_one_file_that_every_script_reads() -> None:
    from tennis import timing

    row = {"frame": "300", "time": "10.0"}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        check("nothing measured: the usual delay",
              events.clock_for(d, 30).contact(row) == 300)
        # A microphone that started late: serves.csv counts from its first sound.
        timing.write(d, timing.Delay(0.01, 5, 6), 0.166)
        check("a late sound track is put back in place",
              events.clock_for(d, 30).contact(row) == 305)
        timing.write(d, timing.Delay(0.01, 0, 6), 0.166)
        check("but not on the file's word alone",
              events.clock_for(d, 30).contact(row) == 300)
        (d / "offset.txt").write_text("2")
        check("a hand-set offset still wins, and is still whole frames",
              events.clock_for(d, 30).contact(row) == 298)


def _exact_angle_serve(ready: float, drop_min: float) -> pose.PoseTrack:
    """A serve whose elbow angle really is the profile it is asked for.

    `synth_serve` places the elbow and wrist with expressions that only
    approximate the angle they name, which is fine for "is the drop roughly
    here" but useless when the test turns on the difference between two
    minima. Here the wrist is placed by rotating a fixed forearm about the
    elbow, so the shoulder-elbow-wrist angle is exact to a rounding error.

    The contact whip is kept -- without it the swing fails MIN_PEAK_SPEED --
    but narrowed to sigma 2.5 so it does not reach back into the drop window
    and flatten the very minimum under test.
    """
    base = synth_serve()
    xy, t = base.xy.copy(), np.arange(base.xy.shape[0])
    contact_i, drop_i, trophy_i = 75, 65, 53

    ang = np.full(t.size, 175.0)
    ang[:trophy_i - 20] = ready
    ang[trophy_i - 20:trophy_i - 10] = np.linspace(ready, 178.0, 10)
    ang[trophy_i - 10:drop_i] = np.linspace(178.0, drop_min,
                                            drop_i - trophy_i + 10)
    ang[drop_i:contact_i] = np.linspace(drop_min, 175.0, contact_i - drop_i)

    sh = xy[:, pose.R_SHOULDER]
    el = np.stack([sh[:, 0], sh[:, 1] + 80.0], 1)
    th = np.radians(ang)
    wr = np.stack([el[:, 0] + 70 * np.sin(th),
                   el[:, 1] - 70 * np.cos(th)], 1)
    wr[:, 1] -= 260.0 * np.exp(-((t - contact_i) / 2.5) ** 2)
    xy[:, pose.R_ELBOW], xy[:, pose.R_WRIST] = el, wr
    return pose.PoseTrack(base.serve_index, base.start_frame, base.fps, xy,
                          base.visibility, base.roi)


def test_drop_angle_comes_from_the_frame_it_reports() -> None:
    """The quoted drop angle must be measured at the frame that is shown.

    The two were computed over different windows: the frame from the window
    that opens after the arm's first full extension, the angle from the raw
    one that still contains the ready stance. So a serve could quote a deep
    fold taken from before the toss and illustrate it with a shallow one.

    The fixture puts the ready stance deeper than the real drop, which is the
    only arrangement that tells the two windows apart. On the old code it
    quotes 86 deg against a frame showing 130.
    """
    tr = _exact_angle_serve(ready=40.0, drop_min=130.0)
    ev = events.detect(tr, audio_frame=6000 + 75)
    check("serve accepted", not ev.rejected, ev.rejected)
    if ev.rejected or ev.fold is None:
        return

    sh = events._smooth(tr.xy[:, pose.R_SHOULDER])
    el = events._smooth(tr.xy[:, pose.R_ELBOW])
    wr = events._smooth(tr.xy[:, pose.R_WRIST])
    angle = events._elbow_angle(sh, el, wr)
    at_frame = angle[ev.fold - tr.start_frame]

    # The fixture is only meaningful while the two windows still disagree; if
    # a future change makes them identical this stops testing anything, so
    # assert the trap is still set.
    contact_i = ev.contact - tr.start_frame
    d_lo = max(0, contact_i - int(1.3 * tr.fps))
    d_hi = max(d_lo + 1, contact_i - int(0.1 * tr.fps))
    raw_min = float(np.nanmin(angle[d_lo:d_hi]))
    check("the fixture still contains a deeper pre-serve fold",
          raw_min < at_frame - 20.0,
          f"raw window min {raw_min:.1f} vs {at_frame:.1f} at the fold")

    check("the reported angle is the angle at the reported frame",
          abs(at_frame - ev.drop_angle) < 1.0,
          f"quoted {ev.drop_angle:.1f} deg, frame shows {at_frame:.1f} deg")


def test_no_drop_rejected() -> None:
    tr = synth_serve()
    # Elbow never folds: straight arm throughout. The whip has to be sideways
    # rather than vertical -- a vertical one swings the wrist up past the
    # elbow and manufactures an acute angle inside the drop window, which is
    # a flaw in the fixture, not a drop.
    tr.xy[:, pose.R_ELBOW, 1] = 340.0
    tr.xy[:, pose.R_WRIST, 1] = 380.0
    tr.xy[:, pose.R_WRIST, 0] = 905.0 + 300 * np.exp(
        -((np.arange(tr.n_frames) - 75) / 4.0) ** 2)
    ev = events.detect(tr, audio_frame=6075)
    check("a flat arm swung below head height is rejected",
          ev.rejected.startswith(("not-overhead", "slow-swing")),
          ev.rejected or "kept")


def test_shallow_drop_kept_when_overhead() -> None:
    """See the module docstring."""
    tr = synth_serve()
    # Same flat arm as above, lifted so the hand is over the head at contact.
    tr.xy[:, pose.R_ELBOW, 1] = 250.0
    tr.xy[:, pose.R_WRIST, 1] = 180.0          # nose is at 250, torso is 72 px
    tr.xy[:, pose.R_WRIST, 0] = 905.0 + 300 * np.exp(
        -((np.arange(tr.n_frames) - 75) / 4.0) ** 2)

    ev = events.detect(tr, audio_frame=6075)
    check("a shallow drop with an overhead contact is kept",
          not ev.rejected, ev.rejected or "kept")
    check("and is flagged shallow rather than silently normal",
          ev.shallow_drop and ev.drop_angle > events.MAX_DROP_ANGLE,
          f"shallow={ev.shallow_drop} deepest={ev.drop_angle:.0f}deg")
    check("and still reports where the deepest flexion was",
          "racket_drop" in ev.frames)


def test_drop_needs_a_turnover_not_just_a_lowest_tracked_point() -> None:
    """A racket track that stops mid-descent has no drop to report."""
    from tennis import racket

    class Ev:
        contact = 100
        frames = {"racket_drop": 90}

    def track(frames, ys):
        f = np.array(frames)
        return racket.RacketTrack(0, f, np.full(len(f), 500.0),
                                  np.array(ys, dtype=float),
                                  np.full(len(f), 0.5))

    # Descends and comes back up: a real turnover, interior to its run.
    good = track([80, 81, 82, 83, 84, 85], [600, 640, 680, 700, 660, 620])
    check("a tracked turnover reports the frame it turned at",
          racket.refine_drop(Ev(), good) == 83,
          str(racket.refine_drop(Ev(), good)))

    # Same descent, tracking stops at the bottom. Nothing was seen coming
    # back up, so "lowest tracked" means "where tracking stopped".
    cut = track([80, 81, 82, 83], [600, 640, 680, 700])
    check("a track that stops mid-descent reports no drop",
          racket.refine_drop(Ev(), cut) is None,
          str(racket.refine_drop(Ev(), cut)))

    # A later cluster past the fill limit does not supply the turnover: the
    # racket was unobserved in between, which is the 30 fps failure exactly.
    split = track([80, 81, 82, 83, 96, 97], [600, 640, 680, 700, 500, 480])
    check("a disconnected later cluster does not count as coming back up",
          racket.refine_drop(Ev(), split) is None,
          str(racket.refine_drop(Ev(), split)))

    # Tracking that begins at the bottom is still a turnover.
    opens = track([83, 84, 85, 86], [700, 660, 620, 580])
    check("a run that opens on the argmax is still accepted",
          racket.refine_drop(Ev(), opens) == 83,
          str(racket.refine_drop(Ev(), opens)))


def test_slow_swing_rejected() -> None:
    tr = synth_serve()
    tr.xy[:, pose.R_WRIST, 1] += 260 * np.exp(
        -((np.arange(tr.n_frames) - 75) / 4.0) ** 2)   # cancel the whip
    ev = events.detect(tr, audio_frame=6075)
    check("slow swing rejected", ev.rejected.startswith("slow-swing"),
          ev.rejected or "kept")


def test_contact_frame_must_have_been_seen() -> None:
    """A contact metric read off a landmark MediaPipe did not see is a number
    with nothing behind it.

    Both have a hitting-wrist confidence near 0.1 at that frame while a real
    contact sits at 0.99.

    The gate must key on the confidence and not on where the wrist is: a low
    contact is a fault this pipeline measures, so rejecting serves for it
    would be the elbow-flexion drop gate all over again.
    """
    tr = synth_serve()
    ev = events.detect(tr, audio_frame=6075)
    check("a confidently tracked contact is kept", not ev.rejected,
          ev.rejected or "kept")

    blind = synth_serve()
    blind.visibility[75, pose.R_WRIST] = 0.12     # contact frame only
    ev = events.detect(blind, audio_frame=6075)
    check("an unseen wrist at contact is rejected",
          ev.rejected.startswith("contact-not-visible"),
          ev.rejected or "kept")
    check("and the rejection names the confidence, not the pose",
          "0.12" in ev.rejected, ev.rejected)

    # Position must not enter into it: the same serve with the wrist dragged
    # far below the shoulder, but confidently tracked, is a measurement.
    low = synth_serve()
    low.xy[:, pose.R_WRIST, 1] += 200.0
    ev = events.detect(low, audio_frame=6075)
    check("a confidently tracked LOW contact is still measured",
          not ev.rejected.startswith("contact-not-visible"),
          ev.rejected or "kept")


def test_follow_through_window_is_the_one_the_code_uses() -> None:
    """A constant nothing reads drifts away from the code and is then
    believed. `FOLLOW_THROUGH_LAG = 0.40` had no caller while `detect()`
    searched 0.15-0.45 s longhand, and its comment said the follow-through
    was sampled at a fixed delay rather than searched for -- which is not
    what happens. Same shape as the frame-denominated `DEFAULT_AUDIO_OFFSET`
    that also had no caller and cost a session's contact frames.
    """
    lo, hi = events.FOLLOW_THROUGH_WINDOW
    tr = synth_serve()
    ev = events.detect(tr, audio_frame=6075)
    f = ev.frames.get("follow_through", -1) - ev.contact
    check("follow-through lands inside the declared window",
          int(lo * FPS) <= f <= int(hi * FPS),
          f"{f} frames after contact, window {int(lo*FPS)}..{int(hi*FPS)}")

    widened = dict(events.__dict__)
    check("and the window is a pair of seconds, not a lone lag",
          isinstance(events.FOLLOW_THROUGH_WINDOW, tuple)
          and not hasattr(events, "FOLLOW_THROUGH_LAG"),
          str(widened.get("FOLLOW_THROUGH_WINDOW")))


def test_pose_cache_roundtrip() -> None:
    tracks = [synth_serve(start=6000, T=105), synth_serve(start=9000, T=105),
              synth_serve(start=14448, T=86)]   # truncated end-of-video window
    dest = Path(tempfile.mkdtemp()) / "pose.npz"
    back = pose.load(pose.save(tracks, dest))
    check("cache preserves unequal lengths",
          [t.n_frames for t in back] == [105, 105, 86],
          str([t.n_frames for t in back]))
    check("cache round-trips values exactly",
          all(np.allclose(a.xy, b.xy, equal_nan=True)
              for a, b in zip(tracks, back)))
    check("empty cache round-trips",
          pose.load(pose.save([], Path(tempfile.mkdtemp()) / "e.npz")) == [])


def test_crop_geometry() -> None:
    tr = synth_serve()
    ev = events.detect(tr, audio_frame=6075)
    box = crop.compute(tr, 1920, 1080, frames=[f for _, f in ev.ordered()])
    aspect = box.width / box.height
    check("crop aspect is 3:4 portrait", abs(aspect - 0.75) < 0.02,
          f"{aspect:.3f}")
    check("crop inside frame",
          0 <= box.x0 and 0 <= box.y0 and box.x1 <= 1920 and box.y1 <= 1080,
          str(box.as_tuple()))


def test_toss_fit() -> None:
    # Ball in free flight: 190 px/m, apex at frame 6015, struck at 6028.
    px_per_m = 190.0
    a = px_per_m * ball.GRAVITY / (2 * FPS ** 2)
    f = np.arange(5998, 6028)
    y = a * (f - 6015.0) ** 2 + 180.0
    x = 950 - 0.9 * (f - 5998)
    track = ball.BallTrack(f, x, y)

    m = ball.measure(track, 1, 6028, FPS, torso=72.0, midline_x=880.0)
    check("toss arc measured", not m.rejected, m.rejected)
    if m.rejected:
        return
    check("apex frame recovered", abs(m.apex_frame - 6015) < 1.0,
          f"{m.apex_frame:.1f}")
    check("gravity self-calibration recovers scale",
          abs(m.px_per_m - px_per_m) < 5.0, f"{m.px_per_m:.0f} px/m")
    expected_m = (a * (6028 - 6015.0) ** 2) / px_per_m
    check("apex height correct", abs(m.apex_height_m - expected_m) < 0.02,
          f"{m.apex_height_m:.2f} m vs {expected_m:.2f}")

    # A straight line is not a toss.
    flat = ball.BallTrack(f, x, np.full(len(f), 300.0))
    check("non-parabolic track rejected",
          bool(ball.measure(flat, 1, 6028, FPS, 72.0, 880.0).rejected))


def test_toss_survives_junk_glued_to_the_seed() -> None:
    """One stationary blob in the seed run must not cost the whole arc."""
    fps = 60.0
    px_per_m = 220.0
    a = px_per_m * ball.GRAVITY / (2 * fps ** 2)
    apex_f, contact = 6528.0, 6550

    def arc(fr):
        return a * (fr - apex_f) ** 2 + 388.0

    rise = np.arange(6496, 6522)
    fall = np.arange(6535, 6551)
    f = np.concatenate([rise, fall])
    y = arc(f)
    x = 405.0 - 0.15 * (f - 6496)

    # The junk, at its measured coordinates: the tossing arm below the
    # shoulder line, and the floodlight fixture at the end. It is what
    # splits the track -- the apex gap alone does not, because run-splitting
    # scales its step limit by the frame gap and 14 frames buys 840 px of
    # slack. The arm blobs join the ascent, the real ball points after them
    # are then a 149 px jump away and split off, and the longest surviving
    # run is the descent with the floodlight glued to its end.
    junk = [(6458, 395.0, 772.0), (6463, 359.0, 778.0), (6505, 378.0, 682.0),
            (6507, 371.0, 693.0), (6524, 337.0, 750.0), (6527, 434.0, 778.0),
            (6534, 318.0, 778.0)]

    def with_junk(extra=()):
        pts = list(junk) + list(extra)
        fg = np.concatenate([f, [p[0] for p in pts]])
        xg = np.concatenate([x, [p[1] for p in pts]])
        yg = np.concatenate([y, [p[2] for p in pts]])
        o = np.argsort(fg)
        return ball.BallTrack(fg[o], xg[o], yg[o])

    kept0 = ball._reject_outliers(with_junk(), fps=fps)
    m = ball.measure(kept0, 15, contact, fps, torso=210.0, midline_x=560.0)
    check("arc split at its own apex is rejoined", not m.rejected, m.rejected)

    # ... and now with the floodlight glued to the end of the seed run.
    kept = ball._reject_outliers(with_junk([(6552, 515.0, 547.0)]), fps=fps)
    check("junk in the seed does not cost the far half of the arc",
          kept.n >= len(f) - 2, f"kept {kept.n} of {len(f)} real points")
    mj = ball.measure(kept, 15, contact, fps, torso=210.0, midline_x=560.0)
    check("and the arc still measures", not mj.rejected, mj.rejected)
    if not (m.rejected or mj.rejected):
        check("to the same height", abs(mj.apex_height_m - m.apex_height_m) < 0.03,
              f"{mj.apex_height_m:.2f} m vs {m.apex_height_m:.2f} m")


def test_run_splitting_is_a_speed_not_a_step() -> None:
    """The same real motion must split the same way at 30 fps and at 60.

    So the fixture is a ball crossing the frame at a fixed px/second, sampled
    at both rates, with one piece of scenery a fixed pixel distance off the
    arc. Both must reach the same verdict on it. Deliberately not a test that
    the constant equals 1800: that is a number to be re-measured, this is the
    invariant it has to satisfy.
    """
    SPEED_PX_S = 900.0                 # comfortably inside the gate
    JUNK_JUMP_PX = 1200.0              # comfortably outside it, at either rate

    def track(fps, junk):
        n = int(round(1.0 * fps))
        f = np.arange(1000, 1000 + n)
        x = 200.0 + SPEED_PX_S / fps * (f - 1000)
        y = np.full(n, 400.0)
        if junk:
            f = np.append(f, f[-1] + 1)
            x = np.append(x, x[-1] + JUNK_JUMP_PX)
            y = np.append(y, 400.0)
        return ball.BallTrack(f.astype(np.int64), x, y)

    for fps in (30.0, 60.0):
        clean = ball._reject_outliers(track(fps, junk=False), fps=fps)
        check(f"a ball at {SPEED_PX_S:.0f} px/s survives intact at {fps:g} fps",
              clean.n == track(fps, False).n,
              f"kept {clean.n} of {track(fps, False).n}")
        split = ball._reject_outliers(track(fps, junk=True), fps=fps)
        check(f"and a {JUNK_JUMP_PX:.0f} px jump is cut off at {fps:g} fps",
              split.n == track(fps, False).n,
              f"kept {split.n}, expected {track(fps, False).n}")

    # The failure the denomination fixes: a step that is real motion at 30 fps
    # is impossible at 60, because the ball has had half the time to make it.
    # Under the old per-frame gate both were accepted.
    borderline = 45.0                  # px per frame
    for fps, want_split in ((30.0, False), (60.0, True)):
        t = ball.BallTrack(np.array([1000, 1001, 1002], np.int64),
                           np.array([200.0, 200.0 + borderline,
                                     200.0 + 2 * borderline]),
                           np.array([400.0, 400.0, 400.0]))
        got = ball._reject_outliers(t, fps=fps)
        split = got.n < 3
        check(f"{borderline:.0f} px/frame is "
              f"{'too fast' if want_split else 'plausible'} at {fps:g} fps",
              split == want_split, f"kept {got.n} of 3")



def test_a_landing_is_timed_by_its_sound() -> None:
    import soundfile as sf

    import soundspeed

    rng = np.random.default_rng(1)
    sr = 44100
    x = rng.normal(0, 0.01, sr * 6)

    def click(t, loud, hz):
        k = np.arange(int(0.2 * sr))
        x[int(t * sr):][:len(k)] += (loud * np.exp(-k / sr / 0.02)
                                     * np.sin(2 * np.pi * hz * k / sr))

    click(1.0, 0.8, 3500)                       # the strike
    click(1.55, 0.05, 500)                      # a thud sixteen times fainter
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        sf.write(wav, x, sr)
        on, step = soundspeed.onsets(wav)
    sharp, after = soundspeed.loudest(on[0], step, 1.0)
    quiet, _ = soundspeed.loudest(on[0], step, 1.0 + soundspeed.QUIET_S)
    check("the thud is found where it is", abs(after - 0.55) < 0.02, f"{after}")
    check("and stands out from the same wait with no thud", sharp > 2 * quiet,
          f"{sharp:.2f} against {quiet:.2f}")
    check("a later landing is a slower serve",
          soundspeed.speed_kmh(0.5, 6) > soundspeed.speed_kmh(0.7, 6))
    check("and a phone further from the player hears the landing sooner",
          soundspeed.speed_kmh(0.5, 12) < soundspeed.speed_kmh(0.5, 6))


def test_a_fast_ball_is_seen_where_it_is_not_where_it_was() -> None:
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        written, at = {}, {}
        for i in range(10):
            img = np.full((400, 300, 3), (90, 110, 60), np.uint8)
            at[i] = 30 + 30 * i                  # three times its own width
            cv2.circle(img, (150, at[i]), 5, (70, 225, 205), -1)
            written[i] = Path(tmp) / f"{i}.png"
            cv2.imwrite(str(written[i]), img)
        t = ball.detect(None, 0, 10, tmp, search_below=400, written=written)
    check("a fast ball is found in every picture that has one either side",
          list(t.frames) == list(range(1, 9)), str(t.frames))
    check("and never where it was a picture earlier",
          all(abs(y - at[int(f)]) < 1.5 for f, y in zip(t.frames, t.y)),
          str(list(t.y)))


def test_colour_finds_the_ball_where_motion_cannot() -> None:
    """The second toss detector, on frames where differencing has nothing.

    Motion differencing needs the ball to move against a still background, and
    it goes blind at the apex where the vertical speed passes through zero. A
    ball painted at a fixed position in consecutive frames is the extreme of
    that case: `detect` sees no difference at all and returns nothing, while
    `detect_colour` finds it every frame, because it reads the pixel rather
    than the change in it.
    """
    import cv2

    tmp = Path(tempfile.mkdtemp())
    written = {}
    for i in range(8):
        img = np.full((240, 320, 3), 0, np.uint8)
        img[:, :, 0] = 200                       # BGR: a blue sky
        # Stationary on purpose: this is the apex, where motion-diff fails.
        cv2.circle(img, (150, 60), 5, (60, 220, 230), -1)   # yellow-green ball
        p = tmp / f"t_{i:06d}.jpg"
        cv2.imwrite(str(p), img)
        written[i] = p

    info = types.SimpleNamespace(path=tmp, fps=FPS, width=320, height=240)
    moving = ball.detect(info, 0, 8, tmp, search_below=200, written=written)
    coloured = ball.detect_colour(info, 0, 8, tmp, search_below=200,
                                  written=written)
    check("motion differencing sees nothing at the apex", moving.n == 0,
          f"{moving.n} sightings")
    check("colour finds the ball on every frame", coloured.n == 8,
          f"{coloured.n} sightings")
    check("and puts it where it is",
          coloured.n and abs(coloured.x[0] - 150) < 3
          and abs(coloured.y[0] - 60) < 3,
          f"({coloured.x[0]:.0f}, {coloured.y[0]:.0f})" if coloured.n else "-")

    # Below the search line is body, hopper and loose balls, all yellow.
    high = ball.detect_colour(info, 0, 8, tmp, search_below=40,
                              written=written)
    check("and ignores everything below the shoulder line", high.n == 0,
          f"{high.n} sightings")

    # Motion is the incumbent and must win ties, so adding this detector
    # changes nothing on the sessions that already worked.
    good = ball.TossMeasurement(1, 0, 0, 0.8, 0, 0, 0, 200, 9, 3.0)
    bad = ball.TossMeasurement(1, 0, 0, 0.9, 0, 0, 0, 200, 9, 1.0,
                               rejected="poor-fit")

    def pick(m, c):
        return ball.first_measured([("motion", [m]), ("colour", [c])])
    check("motion wins when both measure", pick(good, good)[1][1] == "motion")
    check("colour is used only when motion fails",
          pick(bad, good)[1][1] == "colour")
    check("and a serve neither can measure stays rejected",
          pick(bad, bad)[0][0].rejected == "poor-fit" and pick(bad, bad)[1][1] == "")


def test_gesture_signals() -> None:
    """Arms raised after the serve, read back as an outcome label."""
    from tennis import gesture

    def track_with(raise_left: bool, raise_right: bool) -> pose.PoseTrack:
        contact_i = 75
        # Long enough to hold the whole signalling window. The default 105
        # frames leaves only 1.0 s after contact, which was fine while the
        # window was 0.55-2.2 s and silently collapsed it to nothing when
        # START moved to 1.0 -- the fixture has to follow gesture's own
        # constants rather than a length that happened to fit.
        tr = synth_serve(T=contact_i + int((gesture.END + 0.5) * FPS))
        lo = contact_i + int(gesture.START * FPS)
        hi = contact_i + int(gesture.END * FPS)
        xy = tr.xy.copy()
        # Put the head somewhere definite, then park the wrists above or
        # below it for the whole signalling window.
        xy[:, pose.NOSE] = [500.0, 300.0]
        for j, el, sh, up in ((pose.L_WRIST, pose.L_ELBOW, pose.L_SHOULDER,
                               raise_left),
                              (pose.R_WRIST, pose.R_ELBOW, pose.R_SHOULDER,
                               raise_right)):
            xy[lo:hi, j, 0] = 500.0
            xy[lo:hi, j, 1] = 200.0 if up else 400.0
            # Elbow on the shoulder-wrist line, i.e. a straight arm. A signal
            # is "arm straight up"; a folded arm over the head is a hand
            # through the hair, and gesture.MIN_ARM_EXTENSION rejects it.
            xy[lo:hi, el] = (xy[lo:hi, sh] + xy[lo:hi, j]) / 2
        return pose.PoseTrack(tr.serve_index, tr.start_frame, tr.fps, xy,
                              np.ones((tr.n_frames, 33), np.float32), tr.roi)

    contact = 6000 + 75
    g = gesture.read(track_with(False, True), contact)
    check("racket arm up means the serve went in",
          g.label == gesture.GOOD, g.label)
    g = gesture.read(track_with(True, True), contact)
    check("both arms up means exceptional",
          g.label == gesture.EXCEPTIONAL, g.label)
    # Both arms is a superset of one arm, so order of testing matters: get it
    # wrong and every exceptional serve is filed as merely good.
    g = gesture.read(track_with(True, False), contact)
    check("tossing arm alone means fault", g.label == gesture.FAULT, g.label)
    g = gesture.read(track_with(False, False), contact)
    check("no gesture records nothing", g.label == "", repr(g.label))

    # A half-raise must not count, or a serve that went in reads as a fault.
    tr = track_with(False, True)
    xy = tr.xy.copy()
    lo = 75 + int(gesture.START * FPS)
    hi = 75 + int(gesture.END * FPS)
    torso = float(np.nanmedian(tr.torso_length()))
    xy[lo:hi, pose.R_WRIST, 1] = xy[lo:hi, pose.NOSE, 1] \
        - gesture.MIN_RAISE * torso * 0.4
    xy[lo:hi, pose.R_ELBOW] = (xy[lo:hi, pose.R_SHOULDER]
                               + xy[lo:hi, pose.R_WRIST]) / 2
    half = pose.PoseTrack(tr.serve_index, tr.start_frame, tr.fps, xy,
                          np.ones((tr.n_frames, 33), np.float32), tr.roi)
    check("a half-raise is not a signal",
          gesture.read(half, contact).label == "")

    # The same gesture reads about half as far from behind, so the rear view
    # carries its own threshold. A raise sized between the two must be read as
    # a signal from the rear and ignored from the side -- if these ever agree,
    # one of the two calibrations has been lost.
    tr = track_with(False, True)
    xy = tr.xy.copy()
    lo = 75 + int(gesture.START * FPS)
    hi = 75 + int(gesture.END * FPS)
    torso = float(np.nanmedian(tr.torso_length()))
    mid = (gesture.MIN_RAISE + gesture.MIN_RAISE_REAR) / 2
    shoulder_y = np.nanmean([xy[lo:hi, pose.L_SHOULDER, 1],
                             xy[lo:hi, pose.R_SHOULDER, 1]], axis=0)
    xy[lo:hi, pose.R_WRIST, 1] = shoulder_y - mid * torso
    xy[lo:hi, pose.R_ELBOW] = (xy[lo:hi, pose.R_SHOULDER]
                               + xy[lo:hi, pose.R_WRIST]) / 2
    between = pose.PoseTrack(tr.serve_index, tr.start_frame, tr.fps, xy,
                             np.ones((tr.n_frames, 33), np.float32), tr.roi)
    check("a rear-sized raise counts from behind",
          gesture.read(between, contact, angle="rear").label == gesture.GOOD,
          gesture.read(between, contact, angle="rear").label)
    check("and the same raise is too small from the side",
          gesture.read(between, contact, angle="side").label == "",
          repr(gesture.read(between, contact, angle="side").label))

    # The three signals are named for the *racket* arm and the *tossing* arm.
    # `read` was hard-coded to R_WRIST -> good, L_WRIST -> fault, so for a
    # left-handed player every label inverted -- a complete, plausible,
    # exactly-wrong outcomes.csv, and correlations fitted from it pointing the
    # wrong way. Nothing said so; `outcomes.py` had no --left-handed flag to
    # say it with.
    lefty_racket = track_with(raise_left=True, raise_right=False)
    check("a left-hander's racket arm means the serve went in",
          gesture.read(lefty_racket, contact,
                       right_handed=False).label == gesture.GOOD,
          gesture.read(lefty_racket, contact, right_handed=False).label)
    lefty_toss = track_with(raise_left=False, raise_right=True)
    check("and their tossing arm means fault",
          gesture.read(lefty_toss, contact,
                       right_handed=False).label == gesture.FAULT,
          gesture.read(lefty_toss, contact, right_handed=False).label)
    check("both arms still means exceptional either way",
          gesture.read(track_with(True, True), contact,
                       right_handed=False).label == gesture.EXCEPTIONAL)

    # And the printed requirement must be the applied one.
    check("the quoted hold is the one the rear view applies",
          gesture.hold_for("rear") == gesture.HOLD_REAR
          and gesture.hold_for("side") == gesture.HOLD)
    check("and so is the quoted raise",
          gesture.min_raise_for("rear") == gesture.MIN_RAISE_REAR
          and gesture.min_raise_for("side") == gesture.MIN_RAISE)




def test_ballspeed_direction_gate() -> None:
    """A track heading the wrong way is dropped, the consistent ones kept."""
    from tennis.ballspeed import SpeedMeasurement, enforce_direction

    good = [SpeedMeasurement(i, speed_kmh=105 + i, n_points=4,
                             direction_deg=5 + i) for i in range(5)]
    wrong = SpeedMeasurement(99, speed_kmh=190, n_points=4,
                             direction_deg=-155)
    rows = good + [wrong]
    dropped = enforce_direction(rows)
    check("wrong-way track dropped", dropped == 1 and bool(wrong.rejected),
          f"dropped={dropped} rejected={wrong.rejected!r}")
    check("consistent tracks kept",
          all(not m.rejected for m in good))

    # With nothing to compare against it must not invent a consensus.
    lone = [SpeedMeasurement(1, n_points=4, direction_deg=10)]
    check("no consensus from one track", enforce_direction(lone) == 0)


def _synthetic_ball(fps: float, px_per_m: float, contact: int,
                    wrist: tuple[float, float], torso: float,
                    speed_ms: float, n_sightings: int = 6) -> dict:
    """Blob detections for a ball leaving the racket head at `speed_ms`.

    One true ball per frame, on a straight near-horizontal line starting a
    racket's length from the wrist, plus a lump of stationary scenery so the
    fit has something to reject.
    """
    step = speed_ms * px_per_m / fps
    start = (wrist[0] + 3.0 * torso, wrist[1] - 0.4 * torso)
    out = {}
    for k in range(-1, n_sightings + 6):
        f = contact + k
        blobs = [(300.0 + 7 * j, 900.0 + 11 * j) for j in range(8)]  # scenery
        if 0 <= k < n_sightings:
            blobs.append((start[0] + step * k, start[1] + 0.1 * step * k))
        out[f] = blobs
    return out


def test_ballspeed_gates_are_denominated_in_time_not_frames() -> None:
    """The same real serve must measure the same at 30 fps and at 60 fps."""
    from tennis import ballspeed

    real = ballspeed._candidates
    px_per_m, torso, wrist, contact = 200.0, 80.0, (500.0, 800.0), 1000
    try:
        for speed_ms in (19.5, 30.0):          # 70 km/h and 108 km/h
            got = {}
            for fps in (30.0, 60.0):
                cand = _synthetic_ball(fps, px_per_m, contact, wrist, torso,
                                       speed_ms)
                ballspeed._candidates = lambda *a, **k: cand
                info = types.SimpleNamespace(fps=fps, width=1920, height=1080)
                m = ballspeed.measure(info, 1, contact, np.array(wrist),
                                      torso, px_per_m, Path("."))
                got[fps] = m
            for fps, m in got.items():
                check(f"a {speed_ms * 3.6:.0f} km/h serve measures at {fps:.0f} fps",
                      not m.rejected and abs(m.speed_ms - speed_ms) < 1.0,
                      f"{m.rejected or f'{m.speed_ms:.1f} m/s'}")
            if all(not m.rejected for m in got.values()):
                spread = abs(got[30.0].speed_ms - got[60.0].speed_ms)
                check(f"and agrees across frame rates at {speed_ms * 3.6:.0f} km/h",
                      spread < 1.0, f"{spread:.2f} m/s apart")
    finally:
        ballspeed._candidates = real


def test_ballspeed_reports_recession_without_correcting_for_it() -> None:
    """The receding component is measured, recorded, and left out of the speed."""
    from tennis import ballspeed

    # The fit itself, on an exactly-known shrinkage.
    for want in (0.00, 0.03):
        s, hits = 0.0, []
        for k in range(6):
            hits.append((1000 + k, np.array([500.0 + s, 800.0])))
            s += 200.0 * (1 - want) ** k
        got, n = ballspeed._step_decay(hits, np.array([200.0, 0.0]), 1000)
        check(f"a {want:.0%}/frame shrinkage reads back as itself",
              got is not None and abs(got - want) < 0.004,
              f"{got!r} from {n} points")

    # Three points fit a quadratic exactly, so noise comes back as curvature
    # with nothing left over to reveal it. Four is the fewest with any slack.
    short = [(1000 + k, np.array([500.0 + 200.0 * k, 800.0])) for k in range(3)]
    got, _ = ballspeed._step_decay(short, np.array([200.0, 0.0]), 1000)
    check("three sightings are not enough to fit a curvature", got is None,
          repr(got))

    # And end to end: a constant-velocity ball must not acquire speed from it.
    real = ballspeed._candidates
    px_per_m, torso, wrist, contact = 200.0, 80.0, (500.0, 800.0), 1000
    try:
        cand = _synthetic_ball(60.0, px_per_m, contact, wrist, torso, 30.0)
        ballspeed._candidates = lambda *a, **k: cand
        info = types.SimpleNamespace(fps=60.0, width=1920, height=1080)
        m = ballspeed.measure(info, 1, contact, np.array(wrist), torso,
                              px_per_m, Path("."))
        check("a ball with no shrinkage reports no recession",
              not m.rejected and abs(m.decay) < 0.004,
              f"{m.rejected or f'decay {m.decay:+.4f}'}")
        check("and the reported speed is the in-plane one, unmodified",
              not m.rejected and abs(m.speed_ms - 30.0) < 1.0,
              f"{m.speed_ms:.1f} m/s")
    finally:
        ballspeed._candidates = real


def test_ballspeed_run_must_start_at_contact() -> None:
    """Scattered agreement is not a ball track, however much of it there is."""
    from tennis.ballspeed import _contiguous_run

    check("consecutive sightings from contact count",
          _contiguous_run([100, 101, 102, 103], 100) == 4)
    check("one dropped frame is forgiven",
          _contiguous_run([100, 101, 103, 104], 100) == 4)
    check("a run that starts long after contact is not the struck ball",
          _contiguous_run([108, 109, 110, 111, 112], 100) == 0)
    check("scattered scenery does not out-vote a ball",
          _contiguous_run([100, 105, 110, 115], 100) == 1)
    check("no sightings is no track", _contiguous_run([], 100) == 0)



def test_index_never_compares_angles() -> None:
    """The front page must not diff a side session against a rear one."""
    import index

    def sess(stem, angle, date, toss, ext):
        return {"stem": stem, "angle": angle, "date": date, "time": "12:00",
                "fps": 30.0, "n_serves": 40, "types": {}, "outcomes": {},
                "report": f"{stem}/report.html",
                "metrics": {
                    "toss": {"label": "toss above contact", "unit": "m",
                             "n": 40, "median": toss, "iqr": 0.2,
                             "min": toss, "max": toss},
                    "contact_ext": {"label": "contact extension",
                                    "unit": "deg", "n": 40, "median": ext,
                                    "iqr": 5.0, "min": ext, "max": ext}}}

    # Interleaved in time, so a naive "previous session" would pair them up.
    # The 147-vs-172 gap is projection, not technique.
    rows = [sess("side_a", "side", "2030-01-07", 0.94, 172),
            sess("rear_a", "rear", "2030-01-08", 0.90, 147),
            sess("side_b", "side", "2030-01-09", 0.71, 171)]
    doc = index.build(rows)
    check("no delta on the first session of an angle",
          doc.count("class='d") == 2 * 1 or "+0" not in doc.split("rear")[0],
          "")
    # The only deltas that may appear are side_b vs side_a: -0.23 and -1.
    check("a rear session never lands between two side ones",
          "-25" not in doc and "+25" not in doc,
          "a side-vs-rear extension delta leaked in")
    check("the lower toss reads as an improvement",
          "d up' title='lower toss'" in doc.replace('"', "'"),
          "")

    # And with a single session there is nothing to compare against at all.
    solo = index.build([sess("side_a", "side", "2030-01-07", 0.94, 172)])
    check("a lone session shows no deltas", "class='d" not in solo)



def test_rear_serve_type_is_judged_against_its_own_session() -> None:
    """A fixed threshold on the rear finish classifies the camera, not the serve."""
    from tennis import serve_type

    def call(n, x):
        return serve_type.ServeTypeCall(n, x, "")

    # Made-up numbers with the shape that matters: most of the session finishes
    # well to one side, one clear kick, and the last dozen come back to the
    # middle.
    made_up = [
        (1, 0.93), (2, 0.83), (3, 1.11), (4, 0.79), (6, 1.04), (7, 0.95),
        (9, 0.78), (10, 1.03), (12, 0.77), (13, 0.99), (14, 0.79), (15, 0.80),
        (16, 0.98), (18, 1.20), (19, 0.82), (20, 0.87), (21, 1.10), (22, 1.27),
        (23, 1.07), (25, 0.97), (26, 1.29), (27, 0.78), (28, 1.22), (30, 0.91),
        (33, 0.83), (34, 0.81), (35, 0.92), (40, 1.20), (42, 0.85), (45, 1.07),
        (46, 1.10), (47, 0.95), (48, 1.05), (49, 0.78), (50, 0.78), (52, 0.86),
        (54, 1.12), (56, 1.25), (59, 0.92), (61, 1.07), (62, 1.00), (63, 0.91),
        (64, 1.19), (66, 1.13), (68, 0.15), (69, 0.51), (71, 0.38), (73, 0.55),
        (75, 0.49), (76, 0.04), (78, 0.40), (80, 0.22), (82, 0.47), (83, 0.09),
        (84, 0.29), (86, 0.52), (88, 0.21)]
    shifted = [call(n, x) for n, x in made_up]

    out = serve_type.classify_rear_session(shifted)
    check("the known kick is still a kick", out[56].label == "kick",
          out[56].label)
    for n in (68, 75, 84):
        check(f"serve {n} is no longer called kick",
              out[n].label != "kick", out[n].label)
    late = [c.label for n, c in out.items() if n > 68]
    check("and nothing after serve 68 is called kick",
          "kick" not in late, f"{late.count('kick')} of {len(late)}")
    # The fixed rule calls nearly all of them kick and never calls one flat,
    # which is the failure: it has no way to reach that label from behind.
    late_x = [x for n, x in made_up if n > 68]
    check("the fixed rule could not call any of them flat",
          not any(x < -serve_type.DEADBAND for x in late_x)
          and sum(x > serve_type.DEADBAND for x in late_x) == 10,
          f"{sum(x > serve_type.DEADBAND for x in late_x)}/{len(late_x)} kick, "
          f"{sum(x < -serve_type.DEADBAND for x in late_x)} flat")

    # A session already centred on zero must not be disturbed by this.
    centred = [call(i, v) for i, v in enumerate(
        [-0.8, -0.6, -0.5, -0.4, 0.4, 0.5, 0.6, 0.8, -0.7, 0.7])]
    got = serve_type.classify_rear_session(centred)
    check("a centred session still splits the same way",
          all(got[i].label == "flat-or-slice" for i in (0, 1, 2, 3, 8))
          and all(got[i].label == "kick" for i in (4, 5, 6, 7, 9)))

    # Too few serves to have a centre: leave the absolute call alone.
    few = [serve_type.ServeTypeCall(i, 1.0, "kick") for i in range(4)]
    kept = serve_type.classify_rear_session(few)
    check("a handful of serves is left to the absolute rule",
          all(c.label == "kick" for c in kept.values()))


def test_drop_is_not_found_in_the_ready_stance() -> None:
    """The deepest elbow fold before contact is not always in the swing."""
    import numpy as np

    from tennis import events

    # Laid out so the 1.3 s window opens *inside* the ready stance, which is
    # the only way this fires: on a quick service motion there is still stance
    # in frame 1.3 s before contact.
    fps = 60.0
    T, contact_i = 200, 150
    ang = np.full(T, 175.0)
    ang[:80] = 110.0                          # ready stance, elbow folded
    ang[80:100] = np.linspace(110, 178, 20)   # straightens at toss release
    ang[100:135] = np.linspace(178, 118, 35)  # the real drop, and shallower
    ang[135:] = np.linspace(118, 168, T - 135)

    d_lo = max(0, contact_i - int(1.3 * fps))
    d_hi = max(d_lo + 1, contact_i - int(0.1 * fps))
    seg = ang[d_lo:d_hi]

    raw = d_lo + int(np.nanargmin(seg))
    ext = np.nonzero(seg >= events.EXTENSION_ANGLE)[0]
    after = int(ext[0]) if ext.size else 0
    guarded = d_lo + after + int(np.nanargmin(seg[after:]))

    check("the raw minimum lands in the ready stance",
          raw < 80, f"frame {raw}")
    check("the guarded one lands in the swing",
          100 <= guarded <= 135, f"frame {guarded}")
    # The stance is DEEPER than the real drop, so this can never be fixed by
    # lowering a threshold -- only by refusing to look before toss release.
    check("and it is not merely a shallower minimum",
          ang[raw] < ang[guarded],
          f"stance {ang[raw]:.0f} deg vs drop {ang[guarded]:.0f} deg")


def test_set_aside_session_is_excluded_but_still_linked() -> None:
    """A session can lose its vote without losing its page."""
    import index

    def sess(stem, date, ext, aside=None):
        s = {"stem": stem, "angle": "rear", "date": date, "time": "09:00",
             "fps": 60.0, "n_serves": 10, "types": {}, "outcomes": {},
             "report": f"{stem}/report.html",
             "metrics": {"contact_ext": {
                 "label": "contact extension", "unit": "deg", "n": 10,
                 "median": ext, "iqr": 5.0, "min": ext, "max": ext}}}
        if aside:
            s["set_aside"] = aside
        return s

    rows = [sess("rear_a", "2030-01-07", 150),
            sess("rear_bad", "2030-01-08", 132, "audio 166 ms late"),
            sess("rear_c", "2030-01-09", 152)]
    doc = index.build(rows)

    check("the set-aside session is still linked",
          "rear_bad/report.html" in doc)
    check("and says so on the front page", "set aside" in doc)
    # rear_c is +2 on rear_a and +20 on rear_bad. The second must not appear.
    check("the next session is diffed against the last GOOD one",
          "+2<" in doc.replace("</span>", "<") and "+20" not in doc,
          "a set-aside session supplied a baseline")
    check("its own row carries no delta",
          doc.split("rear_bad")[1].split("</tr>")[0].count("class='d") == 0)
    # 10 + 10, not 30.
    check("its serves are out of the total", "20 serves" in doc)

    # Tendencies reads the latest session as "where you are now", so a
    # set-aside session must never be the one it picks.
    tend = index.tendencies(rows)
    check("tendencies skips it as the latest session",
          "2030-01-09" in tend and "2030-01-08" not in tend)
    # And an angle with nothing but set-aside sessions simply has no block.
    # Matched on the heading markup, not on the words "rear view" -- the
    # fixed preamble says those about foreshortening and always will.
    only_bad = index.tendencies([sess("rear_bad", "2030-01-08", 132, "x")])
    check("an angle with only set-aside sessions is dropped entirely",
          "<h2>" not in only_bad)


def test_audio_start_is_read_and_flagged() -> None:
    """See the module docstring."""
    import subprocess

    from tennis import videoio

    with tempfile.TemporaryDirectory() as td:
        clean = Path(td) / "clean.mp4"
        late = Path(td) / "late.mp4"
        vid = ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=60:duration=3"]
        snd = ["-f", "lavfi", "-i", "sine=frequency=1000:duration=3"]
        head = ["ffmpeg", "-v", "error", "-y"]
        subprocess.run(head + vid + snd + ["-shortest", str(clean)], check=True)
        # -itsoffset before the *audio* input delays that stream against the
        # video, which is what a phone that starts its microphone late writes
        # into the container. The muxer quantises the result to a whole AAC
        # frame, so 0.166 comes back as about 0.142 -- close enough for a
        # threshold test, and a reminder that this field is coarse.
        subprocess.run(head + vid + ["-itsoffset", "0.166"] + snd
                       + ["-shortest", str(late)], check=True)

        ok, bad = videoio.probe(clean), videoio.probe(late)
        check("a healthy file reads under the threshold",
              ok.audio_start <= videoio.AUDIO_START_MAX,
              f"{ok.audio_start*1000:.0f} ms")
        check("a late audio track is caught",
              bad.audio_start > videoio.AUDIO_START_MAX,
              f"{bad.audio_start*1000:.0f} ms")
        check("and is reported in frames, since that is what it costs",
              8 <= bad.audio_lag_frames <= 11,
              f"{bad.audio_lag_frames:.1f} frames at {bad.fps:g} fps")


def test_markdown_renderer() -> None:
    """mdlite handles what the notes actually contain."""
    from tennis import mdlite

    h = mdlite.render("# Title\n\nSome **bold** and `--force` text.")
    check("heading and inline markup",
          "<h1>Title</h1>" in h and "<strong>bold</strong>" in h
          and "<code>--force</code>" in h, h[:80])

    h = mdlite.render("| a | b |\n|---|---|\n| 1 | 2 |")
    check("table", "<th>a</th>" in h and "<td>2</td>" in h, h[:80])

    h = mdlite.render("- one\n- two\n\n1. first\n2. second")
    check("both list kinds",
          h.count("<li>") == 4 and "<ul>" in h and "<ol>" in h, h[:80])

    h = mdlite.render("```\nx = 1 < 2 & 3\n```")
    check("fenced code is escaped, not marked up",
          "<pre><code>" in h and "&lt;" in h and "&amp;" in h, h[:80])

    # An asterisk inside a code span is not emphasis, and raw HTML in the
    # source must not survive into the page.
    h = mdlite.render("Use `a*b*c` and <script>bad()</script> here.")
    check("code spans and escaping survive contact",
          "<em>" not in h and "<script>" not in h, h[:120])


def test_index_tendencies_survive_a_median_near_zero() -> None:
    """The habit/variance call must not hinge on where zero happens to be."""
    import index

    def sess(angle, median, iqr):
        return {"stem": f"{angle}_x", "angle": angle, "date": "2030-01-07",
                "time": "12:00", "fps": 30.0, "n_serves": 40, "types": {},
                "outcomes": {}, "report": "x/report.html",
                "metrics": {"trophy_elbow": {
                    "label": "trophy elbow vs shoulder", "unit": "torso",
                    "n": 40, "median": median, "iqr": iqr,
                    "min": median - iqr, "max": median + iqr}}}

    # Same tight spread, medians far apart. A ratio-based rule called the
    # second one 141% spread and the first 18%.
    tight_far = index.tendencies([sess("side", -0.50, 0.09)])
    tight_near = index.tendencies([sess("side", -0.05, 0.09)])
    check("a tight spread reads as a habit wherever the median sits",
          "habit" in tight_far and "habit" in tight_near)

    wide = index.tendencies([sess("side", -0.50, 0.40)])
    check("a wide spread still reads as inconsistent", "loose" in wide)


def test_probe_reports_displayed_size() -> None:
    """A rotated stream must report the size ffmpeg will actually decode to.

    A phone held upright stores 1920x1080 plus a "quarter turn" display
    matrix. Reading the stored size on such a file puts every crop box on the
    wrong axis and makes iter_gray reshape the raw pipe to the wrong stride.
    """
    from tennis import videoio

    portrait = {"width": 1920, "height": 1080,
                "side_data_list": [{"side_data_type": "Display Matrix",
                                    "rotation": -90}]}
    landscape = {"width": 1920, "height": 1080}
    legacy = {"width": 1920, "height": 1080, "tags": {"rotate": "270"}}
    upside_down = {"width": 1920, "height": 1080,
                   "side_data_list": [{"rotation": 180}]}

    check("a -90 display matrix reads as a quarter turn",
          videoio.rotation(portrait) == 270)
    check("an unrotated stream reads as 0", videoio.rotation(landscape) == 0)
    check("the legacy rotate tag is still read",
          videoio.rotation(legacy) == 270)
    check("180 is a rotation but not a transposition",
          videoio.rotation(upside_down) % 180 == 0)

    # The swap itself, without touching ffprobe: probe() is a thin wrapper
    # around these two facts and the swap is the part that has been wrong.
    for stream, want in ((portrait, (1080, 1920)), (landscape, (1920, 1080)),
                         (legacy, (1080, 1920)), (upside_down, (1920, 1080))):
        w, h = stream["width"], stream["height"]
        if videoio.rotation(stream) % 180 == 90:
            w, h = h, w
        check(f"{stream['width']}x{stream['height']} rot "
              f"{videoio.rotation(stream)} -> {w}x{h}", (w, h) == want)


def test_annotated_still_is_the_checkpoint_frame() -> None:
    """The annotated still must be the frame the skeleton was measured on.

    Both ways this broke put the pixels and the pose on different frames:
    contact's window is asymmetric by design, (-4, +2), so the middle of the
    list is contact-1; and a stale still left by an earlier offset widens the
    list so the middle drifts further still. On this footage the ball crosses
    the strings within one frame, so either error renders a racket that has
    not arrived yet.
    """
    from report import _primary_still

    out = Path("/nowhere")

    # A clean contact window: 4 before, 2 after, exactly as pass2 writes it.
    paths = [f"frames/serve003/contact_{f:06d}.jpg" for f in range(1327, 1334)]
    got = _primary_still(out, paths, 1331)
    check("the asymmetric window still resolves to the primary frame",
          got == out / "frames/serve003/contact_001331.jpg")
    check("the middle of the list is NOT the primary frame",
          paths[len(paths) // 2].endswith("001330.jpg"))

    # Two orphans from the previous offset widen the glob.
    stale = [f"frames/serve003/contact_{f:06d}.jpg" for f in (1325, 1326)]
    got = _primary_still(out, stale + paths, 1331)
    check("stale stills from an earlier run do not shift the pick",
          got == out / "frames/serve003/contact_001331.jpg")

    # A frame number that is a suffix of another must not match loosely.
    got = _primary_still(out, ["frames/s/contact_011331.jpg"], 1331)
    check("a longer frame number is not a match", got is None)

    check("a missing frame reports itself rather than guessing",
          _primary_still(out, paths, 9999) is None)

    # An annotation must not outlive the still it was drawn from. analyse.py
    # never passes --rebuild, so "the file exists" kept stale pictures alive
    # across every re-run -- which is what made the offset correction
    # invisible in the report.
    import os
    import tempfile

    from report import _DRAWN_BY, ROOT as REPORT_ROOT, _stale

    # Newer than every module that draws, so "current" means current against
    # the code as well as against the still. Reading the real mtimes rather
    # than pinning a number: the drawing modules are edited constantly and a
    # literal here would rot within a day.
    code = max((REPORT_ROOT / m).stat().st_mtime for m in _DRAWN_BY)

    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "contact_001331.jpg", Path(td) / "contact.jpg"
        check("a never-drawn annotation is stale", _stale(dst, src))
        dst.write_bytes(b"x")
        src.write_bytes(b"x")
        os.utime(dst, (code + 1, code + 1))
        os.utime(src, (code + 2, code + 2))
        check("a still rewritten after the annotation is stale",
              _stale(dst, src))
        os.utime(dst, (code + 3, code + 3))
        check("an annotation newer than its still and the code is kept",
              not _stale(dst, src))

        # The other half, and the reason `_DRAWN_BY` exists: changing a marker,
        # a target or a label rewrites no source frame, so mtime against `src`
        # alone cannot see it. Adding the `racket_drop` target left every
        # racket-drop annotation on disk with no target on it and nothing
        # saying so -- the `contact`-declared-but-not-drawn failure arriving
        # by a different route.
        os.utime(dst, (code - 1, code - 1))
        os.utime(src, (code - 2, code - 2))
        check("an annotation older than the code that draws it is stale",
              _stale(dst, src))


def synth_rally(T=180, contacts=(40, 90, 140), two_handed=(False, True, False),
                fps=30.0) -> pose.PoseTrack:
    """A rally with known contacts, hitting toward image right.

    The hand sweeps through with a tanh, whose velocity peaks exactly at the
    contact frame, so the fixture tests the classifier rather than the
    detector's timing. The non-hitting wrist is the point of the fixture: it
    rides the grip on a two-hander and stays out of the way on a forehand.
    """
    xy = np.full((T, 33, 2), np.nan, np.float32)
    t = np.arange(T).astype(float)
    for j, (x, y) in {
        pose.R_SHOULDER: (900.0, 300.0), pose.L_SHOULDER: (860.0, 300.0),
        pose.R_HIP: (895.0, 400.0), pose.L_HIP: (865.0, 400.0),
        pose.R_KNEE: (893.0, 520.0), pose.L_KNEE: (867.0, 520.0),
        pose.R_ANKLE: (890.0, 640.0), pose.L_ANKLE: (870.0, 640.0),
        pose.NOSE: (880.0, 240.0),
    }.items():
        xy[:, j] = np.stack([np.full(T, x), np.full(T, y)], 1)

    # Build the hand's x from its velocity: a Gaussian burst per shot, so the
    # speed peak sits exactly on the contact frame. Cutting the position
    # instead leaves a step at the seam, which the detector duly found as
    # three extra shots apiece.
    v = np.zeros(T)
    for c in contacts:
        v += 95.0 * np.exp(-((t - c) / 3.0) ** 2)
    v -= v.mean()                     # so the hand drifts back between shots
    rx = 880.0 + np.cumsum(v)

    lx = np.full(T, rx.min() - 150.0)  # one-handed: parked, well clear
    for c, two in zip(contacts, two_handed):
        if two:
            near = np.abs(t - c) < 20
            lx = np.where(near, rx - 30.0, lx)   # riding the grip
    xy[:, pose.R_WRIST] = np.stack([rx, np.full(T, 400.0)], 1)
    xy[:, pose.L_WRIST] = np.stack([lx, np.full(T, 380.0)], 1)
    return pose.PoseTrack(0, 0, fps, xy, np.ones((T, 33), np.float32),
                          (700, 150, 1150, 750))


def test_every_declared_target_is_actually_drawn() -> None:
    """A target listed in `TARGETS` must change pixels, or it is not a target.

    Deliberately not a check that `TARGETS` has a particular set of keys: it
    should be free to grow. The invariant is that whatever is in it draws.
    """
    import cv2  # noqa: F401  (overlay imports it lazily; fail here if absent)

    from tennis import overlay

    # A pose with room to draw into for every target: elbow below the shoulder
    # at trophy, arm bent at contact, and the shoulder line offset from the hip
    # line so the groundstroke lean target has somewhere to point too. Each
    # target needs its own defect present or it correctly draws nothing, and
    # then this test cannot tell that apart from a missing branch.
    xy = np.full((33, 2), np.nan, np.float64)
    xy[pose.R_SHOULDER] = (300.0, 300.0)
    xy[pose.L_SHOULDER] = (260.0, 300.0)   # shoulder mid x = 280
    xy[pose.R_ELBOW] = (320.0, 380.0)      # 80 px BELOW the shoulder
    xy[pose.R_WRIST] = (360.0, 330.0)      # arm folded, not overhead
    xy[pose.R_HIP] = (275.0, 372.0)
    xy[pose.L_HIP] = (245.0, 372.0)        # hip mid x = 260, so 20 px of lean
    crop_box = (100, 100, 600, 700)
    blank = np.zeros((600, 500, 3), np.uint8)

    # `racket_drop` measures a position, not a joint angle, so it needs the
    # racket tip and the session's target depth as well. Every target gets the
    # full set; the ones that do not read them must be unaffected by it.
    TORSO = 80.0
    shallow_tip = (330.0, 340.0)              # 0.50 torso below the shoulder
    extra = dict(racket_tip=shallow_tip, target_depth_torso=-1.0,
                 torso_px=TORSO)

    for checkpoint in overlay.TARGETS:
        out = overlay.draw_target(blank.copy(), xy, crop_box, checkpoint,
                                  **extra)
        drawn = bool(np.any(out != blank))
        check(f"the {checkpoint} target draws something", drawn,
              "" if drawn else "declared in TARGETS, no branch in draw_target")

    # The other half of the contract: say nothing when there is nothing to
    # say. A joint already at its target draws no zero-length arrow.
    at_target = xy.copy()
    at_target[pose.R_ELBOW] = (320.0, 300.0)          # elbow AT shoulder height
    out = overlay.draw_target(blank.copy(), at_target, crop_box, "trophy",
                              **extra)
    check("a joint already at its target draws nothing",
          not np.any(out != blank))

    # Same for the racket: a tip already at or past the target depth draws
    # nothing. Depth is (shoulder_y - tip_y) / torso, so 1.2 torso *below* the
    # shoulder is deeper than a -1.0 target.
    deep = dict(extra, racket_tip=(330.0, 300.0 + 1.2 * TORSO))
    out = overlay.draw_target(blank.copy(), xy, crop_box, "racket_drop", **deep)
    check("a racket already deeper than the target draws nothing",
          not np.any(out != blank))

    # And it must not invent a target out of nothing: the drop is the one
    # checkpoint whose target needs values the caller may not have, and a
    # session under MIN_TARGET_N serves, or a serve with no racket track, has
    # to come back untouched rather than pointing somewhere arbitrary.
    for missing in ("racket_tip", "target_depth_torso", "torso_px"):
        partial = dict(extra, **{missing: None})
        out = overlay.draw_target(blank.copy(), xy, crop_box, "racket_drop",
                                  **partial)
        check(f"no racket-drop target without {missing}",
              not np.any(out != blank))

    # And an unknown checkpoint is left alone rather than half-drawn.
    out = overlay.draw_target(blank.copy(), xy, crop_box, "follow_through",
                              **extra)
    check("a checkpoint with no declared target is left untouched",
          not np.any(out != blank))


def test_audio_transients_and_the_hf_ratio() -> None:
    """`audio.find_transients`, which had no tests and starts the pipeline.

    Two claims in its docstring carry real weight downstream and neither was
    checked: that the onset measure ignores sustained loudness, and that
    `hf_ratio` separates a racket impact from a ball bounce. The second is
    what `gesture.py` cites when it rules out a racket tap as an outcome
    signal, quoting 0.71-0.77 against 0.31-0.45.
    """
    import tempfile

    try:
        import soundfile as sf
    except ImportError:                       # pragma: no cover
        check("soundfile available for the audio test", False, "not installed")
        return

    from tennis import audio

    SR = 44100
    dur = 6.0
    n = int(SR * dur)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    x = 0.002 * rng.standard_normal(n).astype(np.float32)

    # Sustained wind: loud, but no attack. It must not read as an impact.
    x += (0.15 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    def ping(at, hi_amp, lo_amp, decay):
        i = int(at * SR)
        k = np.arange(SR // 20)
        env = np.exp(-k / (decay * SR))
        seg = (hi_amp * np.sin(2 * np.pi * 5000 * k / SR)
               + lo_amp * np.sin(2 * np.pi * 500 * k / SR)) * env
        x[i:i + len(k)] += seg.astype(np.float32)

    racket = [1.5, 3.5]        # broadband, HF-dominant
    bounce = [2.5]             # low-frequency thud
    for a in racket:
        ping(a, hi_amp=0.7, lo_amp=0.2, decay=0.004)
    for a in bounce:
        ping(a, hi_amp=0.05, lo_amp=0.7, decay=0.010)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.wav"
        sf.write(str(p), x, SR)
        found, diag = audio.find_transients(p)

    check("the sample rate is read from the file, not assumed",
          diag["sample_rate"] == SR, str(diag["sample_rate"]))

    want = sorted(racket + bounce)
    matched = [min(found, key=lambda tr: abs(tr.time - w)) for w in want]
    err = [abs(m.time - w) for m, w in zip(matched, want)]
    check("every impact is found within a hop of where it was put",
          found and max(err) < 3 * diag["hop_seconds"],
          f"worst {max(err) * 1000:.1f} ms" if found else "none found")

    # This stage is deliberately tuned for recall and thresholds on the 97th
    # percentile of onset strength, so it always returns roughly 3% of hops
    # whatever is in them -- the fixture yields 15 that are nowhere near an
    # impact. The contract is not that they do not exist; it is that they sit
    # far below the floor `segment.MIN_STRENGTH` applies, so a loud sustained
    # tone cannot become a serve.
    from tennis import segment as _seg

    spurious = [tr for tr in found
                if min(abs(tr.time - w) for w in want) > 0.05]
    check("the real impacts are the strongest things in the clip",
          sorted(found, key=lambda tr: -tr.strength)[:len(want)] == matched
          or {round(tr.time, 2) for tr in
              sorted(found, key=lambda tr: -tr.strength)[:len(want)]}
          == {round(w, 2) for w in want},
          str([round(tr.time, 2) for tr in
               sorted(found, key=lambda tr: -tr.strength)[:len(want)]]))
    worst = max((tr.strength for tr in spurious), default=0.0)
    check("and a sustained tone stays well under the serve floor",
          worst < _seg.MIN_STRENGTH / 2,
          f"loudest non-impact {worst:.3f} against "
          f"MIN_STRENGTH {_seg.MIN_STRENGTH}")

    hf = {w: m.hf_ratio for w, m in zip(want, matched)}
    check("a racket impact reads higher on hf_ratio than a bounce",
          min(hf[a] for a in racket) > max(hf[a] for a in bounce),
          " ".join(f"{k}s={v:.2f}" for k, v in hf.items()))

    # `min_separation` is seconds, and is the one knob that could silently
    # become a hop count.
    close = np.array(x)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b.wav"
        sf.write(str(p), close, SR)
        wide, _ = audio.find_transients(p, min_separation=2.0)
    check("a wider minimum separation returns fewer transients",
          len(wide) <= len(found), f"{len(wide)} vs {len(found)}")


def test_motion_trace_indexes_by_time() -> None:
    """`MotionTrace.window`/`at` convert seconds to frames, and must clamp."""
    from tennis.motion import MotionTrace

    fps = 60.0
    n = 600
    a = np.arange(n, dtype=float)
    tr = MotionTrace(energy=a, centroid_y=a, centroid_x=a, top_y=a,
                     bottom_y=a, box_h=a, box_w=a, fps=fps)

    w = tr.window(1.0, 2.0)
    check("a window is [t0*fps, t1*fps)", w[0] == 60 and w[-1] == 119,
          f"{w[0]}..{w[-1]} ({len(w)} frames)")
    check("a window starting before the clip is clamped, not wrapped",
          tr.window(-5.0, 1.0)[0] == 0, str(tr.window(-5.0, 1.0)[:3]))
    check("a window past the end stops at the end",
          tr.window(9.0, 999.0)[-1] == n - 1)
    check("an entirely out-of-range window is empty, not an error",
          tr.window(100.0, 200.0).size == 0)
    check("at() averages a radius of frames around the time",
          tr.at(5.0, "energy", radius=2) == 300.0,
          str(tr.at(5.0, "energy", radius=2)))

    # The same clip at half the frame rate must answer the same question in
    # seconds -- the trap this repo is named for.
    half = MotionTrace(energy=a[::2], centroid_y=a[::2], centroid_x=a[::2],
                       top_y=a[::2], bottom_y=a[::2], box_h=a[::2],
                       box_w=a[::2], fps=fps / 2)
    check("the same second maps to the same content at half the frame rate",
          half.window(1.0, 2.0)[0] == tr.window(1.0, 2.0)[0],
          f"{half.window(1.0, 2.0)[0]} vs {tr.window(1.0, 2.0)[0]}")


def _synth_motion(duration_s: float, fps: float, serves: list[float],
                  toss_top: float = 0.10):
    """A MotionTrace with a toss reaching high over each serve and nothing else.

    `top_y` is the highest moving pixel, normalised with 0 at the top of the
    frame, so a low number is a high reach. `segment` keys its overhead test on
    it, and its own docstring records why: reach peaks at the *toss apex*, not
    at contact, because the tossed ball is the highest moving object in frame.
    """
    from tennis.motion import MotionTrace

    n = int(duration_s * fps)
    t = np.arange(n) / fps
    top = np.full(n, 0.90)
    energy = np.full(n, 0.02)
    for s in serves:
        near = np.abs(t - (s - 0.8)) < 0.35        # toss apex, before contact
        top[near] = toss_top
        energy[np.abs(t - s) < 1.0] = 0.12
    return MotionTrace(
        energy=energy, centroid_y=np.full(n, 0.5), centroid_x=np.full(n, 0.5),
        top_y=top, bottom_y=np.full(n, 0.80), box_h=np.full(n, 0.4),
        box_w=np.full(n, 0.2), fps=fps)


def test_segmentation_finds_and_times_serves() -> None:
    """The first stage of the pipeline, which had no tests at all.

    It decides what counts as a serve, so everything downstream inherits its
    mistakes -- and the two questions it answers need different signals, which
    is the part most likely to be broken by a well-meaning edit. See
    `tennis/segment.py`: reach detects that a serve happened, onset strength
    times it.
    """
    from tennis.audio import Transient
    from tennis import segment

    FPS = 60.0
    # Each is a bounce, then contact (the sharpest), then the ball landing --
    # the burst the module docstring describes.
    contacts = [4.0, 10.0, 16.0]
    # Contact strengths deliberately differ. Real footage never looks like
    # that, but a fixture easily can.
    #
    # It clears `select_serves`' 0.45 floor only if the toss got genuinely high
    # -- reach saturates at top_y <= 0.10 -- and that is the whole reason
    # `framing.py` exists.
    ts = []
    for c, strength in zip(contacts, (0.80, 0.95, 0.88)):
        ts += [Transient(c - 1.10, 0.55, 0.35),      # pre-serve bounce
               Transient(c, strength, 0.75),         # contact
               Transient(c + 0.70, 0.60, 0.40)]      # ball landing
    # Court noise under the floor, which must not split or create a cluster.
    ts += [Transient(x, 0.20, 0.30) for x in np.arange(0.2, 18.0, 0.37)]
    ts.sort(key=lambda t: t.time)

    motion = _synth_motion(20.0, FPS, contacts)
    cands = segment.score_transients(ts, motion, FPS)
    kept = segment.select_serves(cands)

    check("one candidate per serve", len(cands) == 3, f"{len(cands)} clusters")
    check("and all three survive selection", len(kept) == 3,
          f"{len(kept)}: {[c.rejected for c in cands]}")
    got = [round(c.time, 3) for c in kept]
    check("contact is the sharpest transient, not the first",
          got == contacts, f"{got} vs {contacts}")
    check("each cluster reports how many impacts it held",
          all(c.n_transients == 3 for c in kept),
          str([c.n_transients for c in kept]))
    check("serves are renumbered from 1 in time order",
          [c.index for c in kept] == [1, 2, 3], str([c.index for c in kept]))

    # Sub-threshold noise is what makes clustering possible at all: the module
    # docstring records ~2.7 transients/second on this footage, so without the
    # floor there is never 1.6 s of quiet and everything merges into one.
    # `_group` and not `_cluster`, because this is a claim about the quiet
    # between serves; `_cluster` then splits that one run back up by strength,
    # which is a different question and would mask this one.
    noisy = segment._group(ts, min_strength=0.0)
    check("without the strength floor everything merges into one run",
          len(noisy) == 1, f"{len(noisy)} runs")

    # And the split is what gets a serve back out of a run that merged anyway.
    bridged = [Transient(0.0, 0.62, 0.45),      # serve 1 contact, quieter
               Transient(1.2, 0.50, 0.20),      # bounce bridging the quiet
               Transient(2.4, 0.80, 0.55)]      # serve 2 contact, louder
    one = segment._group(bridged, min_strength=0.45)
    check("a bridging bounce merges two serves into one run",
          len(one) == 1, f"{len(one)} runs")
    two = segment._cluster(bridged, min_strength=0.45)
    picks = sorted(max(g, key=lambda t: t.strength).time for g in two)
    check("and the split recovers both", picks == [0.0, 2.4], str(picks))
    check("no two picks land closer together than the cluster gap",
          all(b - a >= segment.CLUSTER_GAP
              for a, b in zip(picks, picks[1:])), str(picks))

    # Frame rate must not move a decision. Everything in `segment` is
    # denominated in seconds -- CLUSTER_GAP included -- and the only thing fps
    # is for is turning a time into a frame number.
    for fps in (30.0, 120.0):
        k = segment.select_serves(
            segment.score_transients(ts, _synth_motion(20.0, fps, contacts),
                                     fps))
        check(f"the same audio gives the same serves at {fps:g} fps",
              [round(c.time, 3) for c in k] == contacts,
              str([round(c.time, 3) for c in k]))
        check(f"and the frame number follows the fps at {fps:g}",
              [c.frame for c in k] == [int(round(c * fps)) for c in contacts],
              str([c.frame for c in k]))

    # The two rejections, each on the signal it is supposed to key on.
    flat = _synth_motion(20.0, FPS, contacts, toss_top=0.90)   # nothing high
    why = [c.rejected for c in segment.score_transients(ts, flat, FPS)]
    check("a swing that never got overhead is rejected as such",
          why == ["no-overhead"] * 3, str(why))

    close = _synth_motion(20.0, FPS, contacts)
    close.bottom_y = np.full(len(close.bottom_y), 0.80)
    close.bottom_y[int(3.9 * FPS):int(4.1 * FPS)] = 0.99      # feet far down
    why = [c.rejected for c in segment.score_transients(ts, close, FPS)]
    check("a player walking toward the camera is rejected as too-close",
          why[0] == "too-close" and why[1:] == ["", ""], str(why))


def test_a_bad_metre_scale_is_flagged_wherever_it_is_used() -> None:
    """`toss.py` measures px_per_m; three other things divide by it."""
    from tennis import ball

    check("a plausible scale says nothing",
          ball.scale_warning(torso_px=80.0, px_per_m=210.0) == "",
          ball.scale_warning(80.0, 210.0))
    # And a believable rear one, 0.43 m -- the bands differ by projection.
    check("the rear band is inside the same bounds",
          ball.scale_warning(torso_px=90.0, px_per_m=209.0) == "")

    # The two live failures, at their measured values.
    for torso, scale, label in ((108.0, 93.0, "1.16 m, one floodlit arc"),
                                (68.0, 294.0, "0.23 m, two arcs")):
        why = ball.scale_warning(torso, scale)
        check(f"an implausible scale is called out ({label})", bool(why),
              why or "reported believable")
        check("and the warning names the units it invalidates",
              "km/h" in why and "m/s" in why, why)

    # It must never raise on the inputs a thin session actually produces.
    for torso, scale in ((float("nan"), 200.0), (80.0, float("nan")),
                         (80.0, 0.0), (80.0, -5.0)):
        check(f"missing or nonsense inputs say nothing rather than throw "
              f"({torso}, {scale})",
              ball.scale_warning(torso, scale) == "")


def test_provenance_sees_both_kinds_of_source() -> None:
    """An artefact is stale against its code AND against its sibling artefacts."""
    import os

    from tennis import provenance

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        toss = d / "toss.csv"
        metrics = d / "metrics.csv"
        code = max(p.stat().st_mtime for p in provenance.sources_for("metrics.csv"))

        check("a file that does not exist is absent, not stale",
              provenance.outdated(metrics) == "")

        toss.write_text("x")
        metrics.write_text("x")
        os.utime(toss, (code + 1, code + 1))
        os.utime(metrics, (code + 2, code + 2))
        check("current against its code and its siblings is not stale",
              provenance.outdated(metrics) == "",
              provenance.outdated(metrics))

        os.utime(toss, (code + 3, code + 3))
        check("a re-run toss.csv makes metrics.csv stale",
              provenance.outdated(metrics) == "toss.csv",
              provenance.outdated(metrics) or "reported current")

        os.utime(metrics, (code - 1, code - 1))
        os.utime(toss, (code - 2, code - 2))
        why = provenance.outdated(metrics)
        check("and so does a newer module",
              why.endswith(".py"), why or "reported current")

        # An artefact must never count as its own source, or `summary.json`
        # listing `./ballspeed.csv` today and something listing itself
        # tomorrow would report every file as permanently stale.
        for name in provenance.SOURCES:
            check(f"{name} is not listed as its own source",
                  f"./{name}" not in provenance.SOURCES[name])

        # `stamp` records what it was built against, so the answer survives
        # the file being moved somewhere the mtimes no longer mean anything.
        s = provenance.stamp("metrics.csv", "metrics.py", d)
        check("the stamp names its generator and its sources",
              s["generator"] == "metrics.py" and "toss.csv" in s["sources"]
              and "metrics.py" in s["sources"], str(sorted(s["sources"])))


def test_reject_list_is_a_session_fact() -> None:
    """`reject.txt` plus `--reject`, read from one place by every script.

    Five scripts took `--reject` and `report.py` -- the one that writes the
    front page and the summary `index.py` reads -- did not, so the only
    documented case could not reach the report at all and had to be retyped on
    every other command line. That is the same silent-disagreement shape the
    audio offset had before `events.clock_for`.
    """
    from tennis import session

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        check("no file and no flag rejects nothing",
              session.rejected(d) == set())
        check("a flag alone still works",
              session.rejected(d, "36,50") == {36, 50})

        # Free-form on purpose: this is written by hand, months apart, and a
        # parser that demands one exact layout will be got wrong.
        (d / session.REJECT).write_text(
            "# side_20300102_1000: standing at address, not serving\n"
            "36, 50\n"
            "  7   # ball dropped\n")
        check("numbers, commas, whitespace and notes all parse",
              session.rejected(d) == {7, 36, 50},
              str(sorted(session.rejected(d))))
        check("the file and the flag are unioned, not either/or",
              session.rejected(d, "12") == {7, 12, 36, 50},
              str(sorted(session.rejected(d, "12"))))

        # A note that happens to contain digits must not become a serve.
        (d / session.REJECT).write_text("3  # cf. note 8, 2030-01-02\n")
        check("digits inside a comment are not serve numbers",
              session.rejected(d) == {3}, str(sorted(session.rejected(d))))


def test_one_quartile_estimator() -> None:
    """There must be exactly one, and no script may roll its own.

    So this test has two halves. The estimator is numpy's, and no module has
    a second one written out by hand.
    """
    import re

    from tennis import stats

    for v in ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 10.0, 20.0],
              [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0], [7.0, 7.0, 7.0]):
        want = np.percentile(sorted(v), [25, 75])
        got = stats.quartiles(sorted(v))
        check(f"quartiles of {len(v)} values match numpy",
              np.allclose(got, want), f"{got} vs {tuple(want)}")

    check("iqr is q3 - q1 and never negative",
          stats.iqr([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]) == 5.25 - 1.75
          and stats.iqr([7.0, 7.0]) == 0.0)

    # Nearest-rank, written out by hand, in any form the four sites used.
    handrolled = re.compile(r"\[\s*(?:len\()?\w+\)?\s*(?://|\*\s*3\s*//)\s*4\s*\]"
                            r"|3\s*\*\s*len\(\w+\)\s*//\s*4"
                            r"|Math\.floor\([^)]*0\.(?:25|75)\)")
    offenders = []
    for p in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("tennis/*.py")):
        if p.name in ("test_pipeline.py", "stats.py"):
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            # `//` as well as `#`: report.py's JavaScript lives inside a
            # Python f-string, so its comments are Python source lines too.
            if line.lstrip().startswith(("#", "//")):
                continue
            if handrolled.search(line):
                offenders.append(f"{p.name}:{i}")
    check("no module rolls its own quartile", not offenders,
          ", ".join(offenders) or "all route through tennis.stats")


def test_strokes_find_and_classify() -> None:
    from tennis import strokes

    tr = synth_rally()
    r = strokes.Rally(tr)
    shots = strokes.find_shots(r)
    check("finds one shot per swing", len(shots) == 3, f"got {len(shots)}")
    if len(shots) != 3:
        return

    wall = strokes.wall_direction(r, shots)
    check("wall direction taken from the swing, not assumed", wall == +1,
          f"got {wall:+d}")
    strokes.classify(r, shots, wall)
    kinds = [s.kind for s in shots]
    check("hands together reads as a backhand, apart as a forehand",
          kinds == ["forehand", "backhand", "forehand"], str(kinds))


def test_strokes_scale_survives_a_collapsed_torso() -> None:
    """A wrist speed divided by a noise-collapsed torso read as 50 torso/s.

    Three times a real serve, off landmarks that were simply wrong for a few
    frames. The scale has to come from a long baseline and be clipped.
    """
    from tennis import strokes

    tr = synth_rally()
    # Collapse the shoulder-hip distance to nothing over a short run, exactly
    # the failure seen on the wall clip.
    tr.xy[70:80, pose.L_HIP, 1] = 302.0
    tr.xy[70:80, pose.R_HIP, 1] = 302.0
    torso = strokes.robust_torso(tr)
    med = float(np.median(torso))
    check("a collapsed torso cannot drive the scale to zero",
          torso[70:80].min() > med * 0.4,
          f"min {torso[70:80].min():.0f} against median {med:.0f}")


def test_strokes_rejects_the_implausible() -> None:
    from tennis import strokes

    tr = synth_rally()
    r = strokes.Rally(tr)
    shots = strokes.find_shots(r)
    strokes.classify(r, shots, +1)
    for s in shots:
        if not s.rejected:
            check("contact height stays inside what a body can reach",
                  strokes.CONTACT_H_RANGE[0] <= s.contact_h
                  <= strokes.CONTACT_H_RANGE[1], f"{s.contact_h:+.2f} torso")
            break


def test_strokes_rhythm_splits_rallies() -> None:
    from tennis import strokes

    fps = 30.0
    shots = [strokes.Shot(index=i, contact=f) for i, f in
             enumerate([0, 30, 60, 90, 400, 430, 460])]
    r = strokes.rhythm(shots, fps)
    check("a long gap breaks the rally rather than counting as a shot interval",
          r["rallies"] == [4, 3], str(r["rallies"]))


def test_ingest_reads_the_phone_timestamp() -> None:
    """A Pixel filename carries milliseconds, and the parser must survive them.

    The first regex ended in (\\d{6})(?!\\d) and so matched none of the real
    filenames -- every import fell through to the container creation time
    without saying so. Harmless straight off the phone, where the two agree;
    wrong for an edited export, whose creation time is when it was exported.
    """
    from ingest import guess_angle, parse_utc

    got = parse_utc("PXL_20300702_024158169.mp4")
    check("milliseconds after the seconds field still parse",
          got is not None and got.strftime("%Y%m%d_%H%M%S") == "20300702_024158",
          str(got))
    check("a name with no milliseconds still parses",
          str(parse_utc("PXL_20300702_024158.mp4")) == "2030-07-02 02:41:58")
    check("a timestamp buried in a longer name is found",
          str(parse_utc("ball-machine-PXL_20300704_120000123~2.mp4"))
          == "2030-07-04 12:00:00")
    check("a date with no time does not half-parse",
          parse_utc("clip_20300702.mp4") is None)

    # Summer and winter differ by an hour, and near midnight that is a day.
    import os
    import time

    from ingest import to_local

    was = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "America/New_York"
        time.tzset()
        check("a summer evening is filed on its own evening",
              str(to_local(parse_utc("PXL_20300702_024158169.mp4"), None))
              == "2030-07-01 22:41:58")
        check("a winter evening is too",
              str(to_local(parse_utc("PXL_20300115_043000000.mp4"), None))
              == "2030-01-14 23:30:00")
        check("a given offset still wins",
              str(to_local(parse_utc("PXL_20300115_043000000.mp4"), 1.0))
              == "2030-01-15 05:30:00")
    finally:
        if was is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = was
        time.tzset()

    # The prefix decides which pipeline runs, so the more specific word wins.
    check("a ball-machine clip is not read as a plain side view",
          guess_angle("ball-machine-PXL_1.mp4") == "machine")
    check("wall still wins over side", guess_angle("wall-side.mp4") == "wall")
    check("an unmarked name gets no angle", guess_angle("PXL_1.mp4") == "")


def test_strokes_contact_is_not_the_transient() -> None:
    """The audio transient arrives after the strike; the offset must come off."""
    from tennis import strokes

    fps = 30.0
    # Peak wrist speed a little before the transient, as it is in real footage.
    shots = [strokes.Shot(index=0, contact=790)]
    strokes.snap_to_audio(shots, np.array([791 / fps]), fps)
    check("contact sits the audio offset before the transient, not on it",
          shots[0].contact == 789, f"got {shots[0].contact}")
    check("and it is still marked as audio-timed", shots[0].timed_by_audio)

    # A transient beyond SNAP_S is a bounce: leave the pose timing alone.
    far = [strokes.Shot(index=0, contact=790)]
    strokes.snap_to_audio(far, np.array([(790 + 8) / fps]), fps)
    check("a distant transient does not move the contact",
          far[0].contact == 790 and not far[0].timed_by_audio)

    # The offset must not push an early shot below frame zero.
    edge = [strokes.Shot(index=0, contact=0)]
    strokes.snap_to_audio(edge, np.array([0.0]), fps)
    check("an offset at the very start cannot go negative",
          edge[0].contact == 0, f"got {edge[0].contact}")

    # A dominant transient beats a merely nearer one.
    t = np.array([1194.2, 1199.9]) / fps
    st = np.array([0.064, 0.429])
    two = [strokes.Shot(index=0, contact=1197)]
    strokes.snap_to_audio(two, t, fps, transient_strengths=st)
    check("a clearly louder transient in the window wins over the nearest",
          two[0].contact == 1198, f"got {two[0].contact}")

    # ...but only when it is clearly louder, or a window of uniformly quiet
    # candidates gets dragged onto whichever noise happened to be loudest.
    quiet = [strokes.Shot(index=0, contact=1197)]
    strokes.snap_to_audio(quiet, t, fps,
                          transient_strengths=np.array([0.080, 0.100]))
    check("two similar transients leave the nearest alone",
          quiet[0].contact == 1192, f"got {quiet[0].contact}")

    # Without strengths it must behave exactly as before.
    old = [strokes.Shot(index=0, contact=1197)]
    strokes.snap_to_audio(old, t, fps)
    check("no strengths means nearest-wins, unchanged",
          old[0].contact == 1192, f"got {old[0].contact}")


def _standing_pose(T: int, facing: str, fps: float = 30.0,
                   overhead_at: tuple[float, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """A player 300 px tall, seen from `facing` ('side', 'front', 'rear').

    Built so the shoulder line is edge-on from the side and square-on from
    the front or back, with MediaPipe's body-relative left/right labels: a
    person facing the lens has their LEFT shoulder on the image RIGHT.
    """
    xy = np.full((T, 33, 2), np.nan, np.float32)
    vis = np.full((T, 33), 0.9, np.float32)
    cx, nose_y, sh_y, hip_y, ank_y = 500.0, 200.0, 250.0, 350.0, 500.0
    half = {"side": 5.0, "front": 40.0, "rear": 40.0}[facing]
    sign = {"side": 1.0, "front": 1.0, "rear": -1.0}[facing]
    xy[:, 0] = (cx, nose_y)
    xy[:, 11] = (cx + sign * half, sh_y)     # left shoulder
    xy[:, 12] = (cx - sign * half, sh_y)
    xy[:, 23] = (cx + sign * half * 0.8, hip_y)
    xy[:, 24] = (cx - sign * half * 0.8, hip_y)
    xy[:, 27] = (cx + 15, ank_y)
    xy[:, 28] = (cx - 15, ank_y)
    xy[:, 15] = (cx + sign * half, 330.0)    # wrists at the hips
    xy[:, 16] = (cx - sign * half, 330.0)
    for t0 in overhead_at:                   # arm up for 0.6 s
        a, b = int(t0 * fps), int((t0 + 0.6) * fps)
        xy[a:b, 16, 1] = nose_y - 80
    if facing == "rear":
        vis[:, 0] = 0.3
    return xy, vis


def test_sample_probe_reads_the_angle_off_the_pose() -> None:
    """samples.py must not trust a stock caption for the camera angle.

    The angle decides which metrics mean anything, and a clip filed under the
    wrong prefix produces plausible numbers that mean nothing -- the failure
    CLAUDE.md says every forgotten-angle mistake turned into.
    """
    import samples

    for facing, want in (("side", "side"), ("front", "front"), ("rear", "rear")):
        xy, vis = _standing_pose(90, facing)
        d = samples.describe_track(xy, vis, 30.0, 1080)
        check(f"a {facing}-on player reads as {want}", d["guess"] == want,
              f"got {d['guess']} (width {d['shoulder_width']:.2f})")

    # Half-turned, as a server is at the trophy: neither band. It must say
    # so rather than pick the nearer one.
    xy, vis = _standing_pose(90, "front")
    xy[:, 11, 0] = 500 + 22
    xy[:, 12, 0] = 500 - 22
    d = samples.describe_track(xy, vis, 30.0, 1080)
    check("a half-turned player is unclear, not guessed",
          d["guess"] == "unclear", f"got {d['guess']}")

    xy, vis = _standing_pose(90, "side")
    xy[:] = np.nan
    d = samples.describe_track(xy, vis, 30.0, 1080)
    check("no detections reads as no player", d["guess"] == "no-player",
          f"got {d['guess']}")

    # The width uses the true torso. The repo's own torso_length reads ~0.68
    # of it, which would push a square-on player over the side threshold's
    # opposite edge and a side-on one toward unclear.
    xy, vis = _standing_pose(90, "front")
    d = samples.describe_track(xy, vis, 30.0, 1080)
    true = 80.0 / 100.0
    check("shoulder width is over the true shoulder-to-hip distance",
          abs(d["shoulder_width"] - true) < 1e-3,
          f"got {d['shoulder_width']:.3f}, want {true:.3f}")


def test_sample_probe_counts_swings_in_seconds() -> None:
    """Overhead swings are separated by time, so 30 and 60 fps agree."""
    import samples

    for fps in (30.0, 60.0):
        xy, vis = _standing_pose(int(10 * fps), "side", fps=fps,
                                 overhead_at=(1.0, 4.0, 7.0))
        n = samples.overhead_swings(xy, fps)
        check(f"three serves count as three at {fps:g} fps", n == 3, f"got {n}")

    # Toss arm then hitting arm 0.2 s apart is one serve, not two.
    fps = 30.0
    xy, vis = _standing_pose(int(5 * fps), "side", fps=fps,
                             overhead_at=(1.0,))
    xy[int(1.8 * fps):int(2.3 * fps), 15, 1] = 120
    n = samples.overhead_swings(xy, fps)
    check("toss then swing close together is one serve", n == 1, f"got {n}")


def test_silent_clip_finds_serves_from_the_hitting_arm() -> None:
    """A clip with no audio gets its serves, and contacts, from pose.

    Every public serve clip found is silent, and pass 1 used to refuse them.
    The pose path must watch the hitting arm (the tossing arm goes up too)
    and time contact at the wrist's highest point, not at its first frame up.
    """
    from tennis import segment

    fps = 25.0
    xy, vis = _standing_pose(int(12 * fps), "side", fps=fps)
    nose = 200.0
    contacts = []
    for t0 in (2.0, 7.0):
        a = int(t0 * fps)
        # Hitting (right) wrist rises over 0.4 s to a peak, then falls back.
        prof = np.concatenate([np.linspace(nose - 10, nose - 150, 10),
                               np.linspace(nose - 150, nose - 10, 8)[1:]])
        xy[a:a + len(prof), 16, 1] = prof
        contacts.append(1000 + a + 9)
        # The toss arm goes up first and must not become its own serve.
        xy[a - 15:a - 2, 15, 1] = nose - 120
    found = segment.serves_from_pose(xy, fps, 1080, start_frame=1000)
    check("two serves found in a silent clip", len(found) == 2,
          f"got {len(found)}")
    check("contact is the hitting wrist's highest frame",
          [c.frame for c in found] == contacts,
          f"got {[c.frame for c in found]}, want {contacts}")
    check("candidate time is the contact frame in seconds",
          all(abs(c.time - c.frame / fps) < 1e-9 for c in found))

    # The wrist peaks with the racket still behind; the ball is hit as the arm opens.
    late = xy.copy()
    k = contacts[0] - 1000
    late[k + 1, 16, 1] = late[k, 16, 1] + 60
    late[:, 12], late[:, 14] = (500.0, nose + 30), (560.0, nose - 40)
    late[k + 1, 14] = (late[k + 1, 16] + late[k + 1, 12]) / 2
    check("contact waits for the arm to open",
          segment.serves_from_pose(late, fps, 1080, start_frame=1000)[0].frame
          == contacts[0] + 1)

    only_toss, _ = _standing_pose(int(5 * fps), "side", fps=fps)
    only_toss[25:40, 15, 1] = nose - 120
    check("a raised tossing arm alone is not a serve",
          segment.serves_from_pose(only_toss, fps, 1080) == [])
    check("but it is the hitting arm of a left-hander",
          len(segment.serves_from_pose(only_toss, fps, 1080,
                                       right_handed=False)) == 1)

    # A dip below the nose mid-swing must not split one serve into two.
    flicker = xy.copy()
    a = int(2.0 * fps)
    flicker[a + 4, 16, 1] = nose + 5
    n = len(segment.serves_from_pose(flicker, fps, 1080))
    check("a one-frame dip does not split a serve", n == 2, f"got {n}")


def test_toss_that_leaves_the_frame_still_gives_a_scale() -> None:
    """A toss whose apex is above the picture says so, and keeps gravity.

    Both public samples throw the ball out of the top of the frame. That used
    to read `apex-extrapolated`, a tracking-sounding reason for a framing
    problem, and threw away the one thing the rise does measure: the scale.
    """
    from tennis import ball

    fps, ppm = 25.0, 320.0
    a = ppm * ball.GRAVITY / (2 * fps ** 2)
    f = np.arange(200, 218)
    apex_f = 218.0                                 # after the last sighting
    y = a * (f - apex_f) ** 2 + 2.0                # 2 px from the top at apex
    seen = y >= 8
    tr = ball.BallTrack(f[seen], np.full(seen.sum(), 500.0), y[seen])
    m = ball.measure(tr, 1, 225, fps, torso=120.0, midline_x=500.0)
    check("a rising arc that exits the top is named as such",
          m.rejected == "left-frame-top", m.rejected)
    check("and its curvature still gives the scale",
          abs(m.px_per_m - ppm) / ppm < 0.02, f"{m.px_per_m:.1f}")

    s, why = ball.session_scale([], [m.px_per_m])
    check("a session with no clean arc falls back on it", s is not None, why)
    s, _ = ball.session_scale([300.0, 310.0], [m.px_per_m])
    check("but one with a clean arc or two is left exactly as before",
          s is None)
    s, _ = ball.session_scale([300.0, 310.0, 305.0], [m.px_per_m])
    check("and three clean arcs decide, as always", s == 305.0, f"{s}")

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "toss.csv"
        p.write_text("serve,px_per_m,rejected\n1,300,\n2,900,left-frame-top\n")
        check("readers prefer clean rows", ball.scale_from_toss_csv(p) == 300.0)
        p.write_text("serve,px_per_m,rejected\n1,nan,apex-extrapolated\n"
                     "2,320,left-frame-top\n")
        check("and use a kept rise only when there is no clean row",
              ball.scale_from_toss_csv(p) == 320.0)
        p.write_text("serve,px_per_m,rejected\n2,nan,left-frame-top\n")
        check("a refused rise leaves no scale",
              ball.scale_from_toss_csv(p) is None)


def test_legs_do_not_change_places_on_the_ground() -> None:
    """A player who turns with both feet down has their legs exchanged by the
    model, and drawn on top of each other on the way: right at contact."""
    from fixtures import turning
    from tennis import legs
    ankles, hitting = [pose.L_ANKLE, pose.R_ANKLE], [pose.R_HIP, pose.R_KNEE, pose.R_ANKLE]

    def off(tr, true, js=ankles):      # the worst distance from where they were, px
        return float(np.nanmax(np.linalg.norm(tr.xy[:, js] - true[:, js], axis=2)))

    for name in ("changed over", "at once", "and back", "over and back again"):
        for fps in (30.0, 59.94):
            tr, true = turning(name, fps)
            raw = tr.xy.copy()
            got = legs.mend(tr)
            check(f"{name} at {fps:g}: the feet are where they stood",
                  off(tr, true) > 30 and off(got, true) < 14,
                  f"{off(tr, true):.0f} px -> {off(got, true):.0f} px")
            check("  and the knee and hip go with them", off(got, true, hitting) < 14,
                  f"{off(got, true, hitting):.0f} px")
            check("  and what was read is left alone",
                  np.array_equal(tr.xy, raw, equal_nan=True))
            check("  and a second time changes nothing",
                  np.allclose(legs.mend(got).xy, got.xy, equal_nan=True))

    for name in ("jumps", "one foot drawn up"):
        for fps in (30.0, 59.94):
            tr, _ = turning(name, fps)
            check(f"{name} at {fps:g}: a real move is not touched",
                  np.array_equal(legs.mend(tr).xy, tr.xy, equal_nan=True))

    # Tangled, and then gone: nobody knows where the legs were.
    tr, _ = turning("steps off")
    got = legs.mend(tr)
    lost = np.flatnonzero(np.isnan(got.xy[:, pose.R_ANKLE, 0]))
    check("legs nobody can place are taken out", 1 <= len(lost) <= 8, str(lost))
    check("  and are not seen either", (got.visibility[lost][:, ankles] == 0).all())
    check("  while the hips stay", np.isfinite(got.xy[lost, pose.R_HIP]).all())


def test_a_lost_leg_gives_no_number() -> None:
    """Smoothing fills gaps, so a leg that was refused came back as a guess."""
    import metrics
    tr, ev = _serve_with_legs()
    whole = {k: [] for k in metrics.METRIC_KEYS}
    metrics.serve_values(tr, ev, True, None, None, None, whole)
    check("with both legs there is a lean at contact", len(whole["contact_x_lean"]) == 1)
    i = ev.contact - tr.start_frame
    tr.xy[i - 1:i + 2, [pose.R_KNEE, pose.R_ANKLE]] = np.nan
    less = {k: [] for k in metrics.METRIC_KEYS}
    metrics.serve_values(tr, ev, True, None, None, None, less)
    check("without the leg there is none", less["contact_x_lean"] == [])
    check("and the other numbers stand",
          less["contact_wrist_h"] == whole["contact_wrist_h"]
          and len(less["min_knee_ang"]) == 1)


def _serve_with_legs():
    from fixtures import _synth_serve
    tr, contact = _synth_serve(30, seed=71)
    ev = events.detect(tr, tr.start_frame + contact, right_handed=True,
                       audio_offset=0)
    return tr, ev


def _figure(T: int = 60, knee: float = 0.0, lean: float = 0.0, fps: float = 30.0,
            leg_seen: float = 0.9) -> pose.PoseTrack:
    """A side-on body whose segments add up to 300 px, bent at the knee and the
    hip by `knee` and `lean` degrees."""
    k, a = np.radians(knee), np.radians(lean)
    xy = np.zeros((T, 33, 2), np.float32)
    knees = np.array([500.0 + 80 * np.sin(k), 420.0 - 0.0])
    ankle = np.array([500.0, 420.0 + 80 * np.cos(k)])
    hip = knees + 70 * np.array([-np.sin(k), -np.cos(k)])
    shoulder = hip + 100 * np.array([np.sin(a), -np.cos(a)])
    ear = shoulder + 40 * np.array([np.sin(a), -np.cos(a)])
    for js, at in (((25, 26), knees), ((27, 28), ankle), ((23, 24), hip),
                   ((11, 12), shoulder), ((7, 8), ear), ((0,), ear + (8, 0)),
                   ((29, 30), ankle + (0, 10))):
        xy[:, list(js)] = at
    vis = np.full((T, 33), leg_seen, np.float32)
    return pose.PoseTrack(1, 100, fps, xy, vis, (0, 0, 0, 0))


def test_a_bent_player_is_as_tall_as_a_straight_one() -> None:
    """The defect in nose-to-ankle: it calls a player who bends smaller."""
    from tennis import stature

    straight = stature.body_px(_figure(), 150)
    bent = stature.body_px(_figure(knee=50, lean=40), 150)
    check("the body adds up along its segments", abs(straight - 300) < 0.5, f"{straight:.1f}")
    check("and bending takes nothing off it", abs(bent / straight - 1) < 0.05,
          f"{bent:.1f} against {straight:.1f}")
    pose.TRUE_TORSO = True
    try:
        tall = [float(np.nanmedian(_figure(knee=k, lean=a).body_height()))
                for k, a in ((0, 0), (50, 40))]
    finally:
        pose.TRUE_TORSO = False
    check("where nose to ankle loses a fifth of it", tall[1] < 0.8 * tall[0],
          f"{tall[1]:.0f} against {tall[0]:.0f}")

    check("legs out of the picture are no body at all",
          np.isnan(stature.body_px(_figure(leg_seen=0.2), 150)))
    one = _figure()
    one.visibility[:, 25] = 0.1
    one.xy[:, 25] += 400
    check("one leg is enough, and the guessed one stays out",
          abs(stature.body_px(one, 150) - 300) < 0.5)
    few = _figure()
    few.visibility[: 45, [25, 26]] = 0.1
    check("a few whole pictures out of many are not",
          np.isnan(stature.body_px(few, 150)))


def test_a_height_is_typed_in_any_usual_way() -> None:
    from tennis import stature

    for text in ("1.78", "1,78", "178", "178 cm", "1.78m", " 178 CM\n"):
        check(f"{text!r} is 1.78 m", stature.parse(text) == 1.78)
    for text in ("5.10", "17.8", "0", "tall", ""):
        try:
            stature.parse(text)
            check(f"{text!r} is refused", False)
        except ValueError:
            check(f"{text!r} is refused", True)
    with tempfile.TemporaryDirectory() as tmp:
        check("no height kept is no height", stature.read(tmp) is None)
        stature.write(tmp, 1.78)
        made = (Path(tmp) / stature.FILE).stat().st_mtime_ns
        stature.write(tmp, 1.78)
        check("the same height again touches nothing",
              (Path(tmp) / stature.FILE).stat().st_mtime_ns == made
              and stature.read(tmp) == 1.78)
        stature.write(tmp, None)
        check("and it can be forgotten", stature.read(tmp) is None)

        import analyse
        root, analyse.ROOT = analyse.ROOT, Path(tmp)
        try:
            out = Path(tmp) / "output" / "side_x"
            stature.write(out, 1.78)
            stature.write(Path(tmp) / "data", 1.78)
            (out / "ballspeed.csv").write_text("serve,speed_kmh\n1,74.5\n")
            analyse.forget_height(out)
        finally:
            analyse.ROOT = root
        check("and the speeds it gave go with it",
              stature.read(out) is None and stature.read(Path(tmp) / "data") is None
              and not (out / "ballspeed.csv").exists())


def test_the_height_checks_the_toss_and_stands_in_for_it() -> None:
    from tennis import ball, stature
    import toss

    fps, torso = 60.0, 87.0          # a legacy torso of 0.38 m at 230 px/m

    def session(px_per_m, last_y=None, n=4):
        """Tosses falling at `px_per_m`; seen only below `last_y` when given."""
        out = []
        for i in range(n):
            contact = 1000 + 500 * i
            f = np.arange(contact - 60, contact)
            y = 100 + 0.5 * 9.81 * px_per_m * ((f - contact) / fps + 0.36) ** 2
            keep = np.ones(len(f), bool) if last_y is None else (
                (y > last_y) & (f < contact - 22))
            t = ball.BallTrack(f[keep], np.full(keep.sum(), 700.0), y[keep])
            out.append(({"motion": t, "colour": t}, i + 1, contact, torso, 700.0))
        return out

    def told(d, **kw):
        return ball.resolve(d, fps, [torso] * len(d), **kw)

    good = session(230.0)
    plain, checked = told(good), told(good, body_scale=245.0)
    check("a toss the height agrees with is left alone",
          vars(plain) == vars(checked) or repr(plain) == repr(checked))

    # 31% too few pixels a metre: speeds 31% too high, and the torso, at
    # 0.49 m, still inside the band made for every adult.
    fast = session(176.0)
    r = told(fast)
    check("a speed 31% too high passes the torso check", r.scale is not None
          and ball.scale_flag(torso, r.scale) == "", f"{r.scale}")
    r = told(fast, body_scale=230.0)
    check("and not the height", r.by_height and r.scale == 230.0, r.source)

    off = [(t, i, c, tor, m) for t, i, c, tor, m in session(230.0, last_y=170)]
    check("tosses lost on the way up give no scale", told(off).scale is None,
          f"{told(off).scale}")
    r = told(off, body_scale=230.0)
    check("the height gives one", r.by_height and r.scale == 230.0)
    check("but no toss is made up", all(m.rejected for m in r.results))

    r = told(good, slowed=2.0, body_scale=100.0)
    check("slow motion is not patched: its seconds are wrong too",
          not r.by_height and r.scale != 100.0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        p = toss._write(tmp, plain.results, plain.detectors)
        head = p.read_text().splitlines()[0]
        check("without a height toss.csv has the columns it had",
              head.endswith("rejected,warning"), head)
        check("and the torso is what judges", ball.scale_verdict(p, 200.0, 230.0)
              .startswith("implausible-scale(torso"))
        check("as when there is no file", ball.scale_verdict("", torso, 230.0) == "")
        toss._write(tmp, checked.results, checked.detectors, "", 245.0)
        check("a small player is not called wrong once the height is known",
              ball.scale_verdict(p, 60.0, 230.0) == ""
              and ball.scale_flag(60.0, 230.0) != "")
        check("nor a wrong scale right", ball.scale_verdict(p, torso, 180.0)
              .startswith("implausible-scale("))
        r = told(off, body_scale=230.0)
        toss._write(tmp, r.results, r.detectors, ball.FROM_HEIGHT, 230.0, True)
        check("every reader gets the height's scale",
              ball.scale_from_toss_csv(p) == 230.0)
        w = ball.scale_verdict(p, torso, 230.0)
        check("and says so", w == ball.FROM_HEIGHT and ball.how_sure(w) == "approximate"
              and ball.how_sure("implausible-scale(x)") == "not believable")

    check("two scales agree up to a fifth", stature.agree(230.0, 275.0)
          and stature.agree(275.0, 230.0) and not stature.agree(230.0, 290.0)
          and not stature.agree(230.0, None))
    check("no height, no second scale", stature.scale([300.0], None) is None
          and stature.scale([float("nan")], 1.8) is None)


def test_pose_parity_compares_like_with_like() -> None:
    """pose_parity.py measures distance only where both tracks saw a player,
    over the true torso, and pairs checkpoints serve by serve."""
    import pose_parity as pp

    a, _ = _standing_pose(40, "side")
    b = a.copy()
    b[:, :, 0] += 3.0                       # a 3 px offset everywhere
    b[10:15] = np.nan                       # the desktop missed five frames
    c = pp.compare_tracks(a, b)
    check("only frames both found are compared", c["both_found"] == 35,
          f"{c['both_found']}")
    check("the distance is the offset", abs(c["median_px"] - 3.0) < 1e-4,
          f"{c['median_px']}")
    check("and is reported over the true torso",
          abs(c["median_torso"] - 3.0 / 100.0) < 1e-4, f"{c['median_torso']}")

    dev = [{"frame": 101, "frames": {"contact": 101, "trophy": 90}},
           {"frame": 400, "frames": {"contact": 400}}]
    desk = [{"frame": 100, "frames": {"contact": 100, "trophy": 87}}]
    m = pp.match_checkpoints(dev, desk)
    check("serves are paired by nearest contact", m["paired"] == 1)
    check("a frame apart agrees, three apart does not",
          (m["agree"], m["checkpoints"]) == (1, 2), f"{m['agree']}/{m['checkpoints']}")


def test_toss_leaving_frame_judged_by_its_own_apex() -> None:
    """See the module docstring."""
    from tennis import ball
    fps, ppm = 30.0, 320.0
    a = ppm * ball.GRAVITY / (2 * fps ** 2)
    f = np.arange(200, 216)
    y = a * (f - 220.0) ** 2 - 40.0        # apex 40 px above the frame
    keep = y >= 28
    tr = ball.BallTrack(f[keep], np.full(keep.sum(), 500.0), y[keep])
    check("last sighting below the edge band", float(y[keep][-1]) > ball.LEFT_FRAME_PX,
          f"{y[keep][-1]:.1f}")
    m = ball.measure(tr, 1, 225, fps, torso=120.0, midline_x=500.0)
    check("an apex above row 0 is left-frame-top", m.rejected == "left-frame-top",
          m.rejected)


def test_a_toss_lost_mid_picture_did_not_leave_the_frame() -> None:
    """The curve's apex was above row 0, which says the fit went astray, not where
the ball went.
    """
    from tennis import ball

    def rising(fps, ppm, apex_y, last_y, n=12):
        """A toss seen only on the way up, last at `last_y` px."""
        a = ppm * ball.GRAVITY / (2 * fps ** 2)
        back = np.sqrt((last_y - apex_y) / a)          # frames before its apex
        f = np.arange(200, 200 + n)
        y = a * (f - (f[-1] + back)) ** 2 + apex_y
        tr = ball.BallTrack(f, np.full(n, 500.0), y)
        return ball.measure(tr, 1, int(f[-1] + 0.55 * fps), fps, 120.0, 500.0)

    for fps in (30.0, 60.0):
        m = rising(fps, 230.0, apex_y=-60.0, last_y=460.0)
        check(f"last seen 460 px down is not off-frame at {fps:.0f} fps",
              m.rejected == "apex-extrapolated", m.rejected)
        check("and it lends the session no scale", not np.isfinite(m.px_per_m))
        m = rising(fps, 230.0, apex_y=-60.0, last_y=28.0)
        check(f"last seen 28 px down still is at {fps:.0f} fps",
              m.rejected == "left-frame-top", m.rejected)
    m = rising(30.0, 230.0, apex_y=-1.0, last_y=28.0)
    check("even when it only just cleared the edge",
          m.rejected == "left-frame-top", m.rejected)


def test_fill_in_detectors_only_ever_add() -> None:
    """`ball.resolve`: the still-ball filter helps a floodlit session and hurts
    a day one, so it may fill gaps or rescue a session, never replace."""
    from tennis import ball

    fps, ppm, torso = 60.0, 215.0, 82.0                 # a 0.38 m torso
    none = ball.BallTrack(np.array([]), np.array([]), np.array([]))
    rng = np.random.default_rng(3)

    def arc(c, scale=ppm, h=0.6):
        a = scale * ball.GRAVITY / (2 * fps ** 2)
        f = np.arange(c - 45, c)
        y = 400 + a * (f - (c - np.sqrt(h * scale / a))) ** 2
        return ball.BallTrack(f, np.full(len(f), 500.0),
                              y + rng.normal(0, 0.5, len(f)))

    def drift(c):
        """Moves a little, does not fall: flicker, a leaf, a lamp."""
        f = np.arange(c - 30, c - 8)
        return ball.BallTrack(f, np.full(len(f), 300.0), 300.0 + 0.2 * (f - f[0]))

    def rows(n, motion, still):
        return [({"motion": motion(i, 200 * i), "colour": none,
                  "colour-still": still(i, 200 * i)}, i, 200 * i, torso, 480.0)
                for i in range(1, n + 1)]

    def without(ds):
        return [({k: v for k, v in d[0].items() if k != "colour-still"}, *d[1:])
                for d in ds]

    def measured(r):
        return {m.serve_index: m for m in r.results if not m.rejected}

    day = rows(10, lambda i, c: arc(c) if i <= 8 else none,
               lambda i, c: arc(c) if i <= 9 else drift(c))
    old, new = ball.resolve(without(day), fps, [torso]), ball.resolve(day, fps, [torso])
    check("a working session keeps its scale to the last digit",
          old.scale is not None and new.scale == old.scale)
    check("and every measurement it had",
          len(measured(old)) == 8
          and all(measured(new)[i] == m for i, m in measured(old).items()))
    check("a gap is filled, and says by what", new.detectors[9] == "colour-still")
    # The trap this gate is for: at a pinned scale the drift passes as a toss.
    d = day[9]
    fooled = ball.measure(d[0]["colour-still"], 10, d[2], fps, torso, 480.0,
                          fixed_px_per_m=old.scale)
    check("a pinned fit alone would have called the drift a toss",
          not fooled.rejected, fooled.rejected)
    check("something that does not fall is refused", 10 not in measured(new))

    # Its fill-ins disagree with it: the day session the filter made worse.
    worse = rows(8, lambda i, c: arc(c) if i <= 4 else none,
                 lambda i, c: arc(c, scale=90.0))
    old, new = ball.resolve(without(worse), fps, [torso]), ball.resolve(worse, fps, [torso])
    check("fill-ins at another scale are all refused",
          measured(new) == measured(old) and new.scale == old.scale)

    def stray(i, c):
        return arc(c, scale=68.0) if i == 1 else none
    night = rows(10, stray, lambda i, c: arc(c) if i > 4 else none)
    old, new = ball.resolve(without(night), fps, [torso]), ball.resolve(night, fps, [torso])
    check("a floodlit session is rescued", len(measured(old)) == 1
          and sorted(measured(new)) == [5, 6, 7, 8, 9, 10],
          f"{len(measured(old))} -> {sorted(measured(new))}")
    check("at the right scale", new.scale and abs(new.scale / ppm - 1) < 0.03,
          f"{new.scale}")
    check("the stray arc does not survive it",
          bool(new.results[0].rejected), new.results[0].rejected)
    check("and it is announced", any("rescued" in n for n in new.notes))

    # The ways a rescue must not happen.
    bad = rows(10, stray, lambda i, c: arc(c, scale=90.0))
    check("not at a scale the torso contradicts",
          measured(ball.resolve(bad, fps, [torso])).keys() == {1})
    check("not without a torso to check it against",
          measured(ball.resolve(night, fps, [])).keys() == {1})
    check("not on slowed footage",
          measured(ball.resolve(night, fps, [torso], slowed=2.0)).keys() == {1})
    fewer = rows(10, lambda i, c: arc(c, scale=90.0),
                 lambda i, c: arc(c) if i <= 4 else none)
    check("not when it would leave fewer tosses than there were",
          len(measured(ball.resolve(fewer, fps, [torso]))) == 10)


def test_bright_detector_follows_a_grey_streak_at_night() -> None:
    """Generated floodlit frames: a grey streak, two lamps, a black sky. No
    hue for one detector and no roundness for the other."""
    import cv2
    from tennis import ball

    def frames(tmp, sky, streak):
        out = {}
        for i in range(30):
            img = np.full((420, 600, 3), sky, np.uint8)
            for lamp in ((120, 80), (520, 90)):
                cv2.circle(img, lamp, 8 + i % 2, (240, 245, 250), -1)
            y = 380 - 10 * i
            cv2.line(img, (300, y), (300, y - 14), streak, 7)
            p = Path(tmp) / f"{sky[0]}_{i:03d}.png"
            cv2.imwrite(str(p), img)
            out[i] = p
        return out

    with tempfile.TemporaryDirectory() as tmp:
        night = frames(tmp, (20, 18, 16), (150, 155, 155))
        got = ball.detect_bright(night, 400)
        check("the streak is followed, not the lamps",
              got.n >= 28 and np.all(np.abs(got.x - 300) < 3), f"{got.n}")
        check("colour cannot see it", ball.detect_colour_both(night, 400)[0].n == 0)
        day = frames(tmp, (205, 150, 95), (240, 250, 250))
        check("by day it answers nothing at all",
              ball.detect_bright(day, 400).n == 0)


def test_an_unbelievable_speed_is_flagged_in_every_saved_file() -> None:
    """See the module docstring."""
    import contextlib
    import csv
    import io
    import json
    import ballspeed as bs
    import index
    import metrics
    import progress
    import report
    import toss
    from tennis import racket

    m = {"racket_head_speed_kmh": [370.0, 383.0, 390.0],
         "contact_elbow_ang": [170.0, 172.0, 171.0]}
    warn = metrics.warnings_for(m, 82.0, 98.8)
    check("a bad scale flags the km/h row and nothing else",
          list(warn) == ["racket_head_speed_kmh"]
          and "torso 0.83 m" in warn["racket_head_speed_kmh"], str(warn))
    check("a healthy session has nothing to flag",
          metrics.warnings_for({"racket_head_speed_kmh": [120.0, 131.6]},
                               82.0, 215.0) == {})
    one = metrics.warnings_for({"racket_head_speed_kmh": [120.0, 130.0, 260.0]},
                               82.0, 215.0)
    check("one impossible serve is flagged even at a good scale",
          "1 of 3 over 198 km/h" in one.get("racket_head_speed_kmh", ""), str(one))

    quiet = contextlib.redirect_stdout(io.StringIO())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # metrics.csv
        a, b = metrics.write_csv(tmp / "a.csv", m), metrics.write_csv(tmp / "b.csv", m, {})
        check("with no warning metrics.csv is byte for byte what it was",
              a.read_bytes() == b.read_bytes()
              and b.read_bytes().startswith(b"metric,median,iqr,min,max,n\r\n"))
        rows = {r["metric"]: r for r in csv.DictReader(
            metrics.write_csv(tmp / "c.csv", m, warn).open())}
        check("metrics.csv keeps the number and carries the warning",
              rows["Racket head speed (km/h)"]["median"] == "383.0"
              and "implausible-scale" in rows["Racket head speed (km/h)"]["warning"]
              and rows["Contact arm extension"]["warning"] == "")

        # toss.csv
        good = ball.TossMeasurement(1, 9, 1, 0.6, 0, 0, .4, 98.8, 20, 1.0)
        lost = ball.TossMeasurement(2, 9, 1, 0.6, 0, 0, .4, 98.8, 20, 1.0,
                                    rejected="poor-fit")
        rs = list(csv.DictReader(toss._write(
            tmp, [good, lost], {1: "motion"}, "implausible-scale(x)").open()))
        check("toss.csv flags its measured rows",
              [r["warning"] for r in rs] == ["implausible-scale(x)", ""])
        check("and still gives its readers the scale",
              ball.scale_from_toss_csv(tmp / "toss.csv") == 98.8)

        # ballspeed.csv, through its own main() with the tracker stubbed out
        stem = "side_20300105_1200"
        out = tmp / "output" / stem
        out.mkdir(parents=True)
        (out / "toss.csv").write_text((tmp / "toss.csv").read_text())
        (out / "checkpoints.csv").write_text(
            "serve,checkpoint,frame\n7,contact,6075\n")
        tr = synth_serve()
        pose.save([tr], tmp / "cache" / stem / "pose.npz")
        info = types.SimpleNamespace(path=tmp / f"{stem}.mp4", stem=stem,
                                     angle="side", fps=30.0)
        fake = types.SimpleNamespace(
            serve_index=7, speed_kmh=250.0, speed_ms=69.4, speed_torso=90.0,
            decay=0.0, decay_points=0, v_z_ms=0.0, n_points=6, residual=1.0,
            anchor_err=0.1, direction_deg=-5.0, contact_lag=0.0,
            head_torso=2.0, rejected="")
        saved = bs.ROOT, bs.videoio.probe, bs.ballspeed.measure, \
            bs.ballspeed.enforce_direction, sys.argv
        try:
            bs.ROOT, bs.videoio.probe = tmp, lambda _: info
            bs.ballspeed.measure = lambda *a, **k: fake
            bs.ballspeed.enforce_direction = lambda rs: 0
            sys.argv = ["ballspeed.py", f"{stem}.mp4"]
            with quiet:
                bs.main()
            first = next(csv.DictReader((out / "ballspeed.csv").open()))
            sys.argv += ["--px-per-m", "215"]
            with quiet:
                bs.main()
            given = next(csv.DictReader((out / "ballspeed.csv").open()))
        finally:
            (bs.ROOT, bs.videoio.probe, bs.ballspeed.measure,
             bs.ballspeed.enforce_direction, sys.argv) = saved
        check("ballspeed.csv flags its measured rows",
              "implausible-scale" in first["warning"], first["warning"])
        check("but not when the scale was given by hand", given["warning"] == "")

        # summary.json and serve_metrics.csv
        info = types.SimpleNamespace(stem=stem, angle="side", fps=60.0,
                                     width=1080, height=1920)
        serves = [{"n": i, "t": 1.0, "label": "", "outcome": "",
                   "drop_speed": 383.0, "contact_ext": 171.0}
                  for i in range(1, 7)]
        why = {"drop_speed": "implausible-scale(torso 0.83 m)"}
        report._write_summary(info, out, serves, why)
        bad = json.loads((out / "summary.json").read_text())
        check("summary.json flags the metric",
              bad["metrics"]["drop_speed"].get("warning") == why["drop_speed"]
              and "warning" not in bad["metrics"]["contact_ext"])
        row = next(csv.DictReader(
            report._write_serve_metrics(out, serves, why).open()))
        check("serve_metrics.csv names the column on the row",
              row["warning"].startswith("drop_speed: "), row["warning"])

        # The front page marks it, and compares nothing with it.
        for s in serves:
            s["drop_speed"] = 120.0
        info.stem = "side_20300106_1200"
        report._write_summary(info, out, serves)
        ok = json.loads((out / "summary.json").read_text())
        doc = index.build([bad, ok])
        check("the front page marks it", doc.count(">unreliable<") == 1)
        check("and draws no change from it", "-263" not in doc)

        # progress.py: flagged first session, two sound ones after it.
        names = ["side_1", "side_2", "side_3"]
        for n, v, w in zip(names, (383.0, 120.0, 126.0), (warn, None, None)):
            metrics.write_csv(tmp / n / "metrics.csv",
                              {"racket_head_speed_kmh": [v] * 6}, w)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            progress._report([(n, tmp / n / "metrics.csv") for n in names],
                             types.SimpleNamespace(metric="head speed (km/h)"))
        text = text.getvalue()
        def r(median, n=20, iqr=4.0):
            return {"median": median, "iqr": iqr, "n": n}
        same = progress.verdict("Trophy elbow height vs shoulder",
                                r(0.004, iqr=0.02), r(0.0, iqr=0.02))
        check("a change under the bar is not called better",
              same.strip() == "about the same", same)
        noisy = progress.verdict("Contact arm extension",
                                 r(158.0, iqr=30.0), r(150.0, iqr=30.0))
        check("nor one inside the margin of error",
              noisy.strip() == "about the same", noisy)
        few = progress.verdict("Contact arm extension", r(150.0, n=3),
                               r(163.2, n=3))
        check("three serves are not enough for a verdict",
              "too few" in few, few)
        check("a real change still gets its word",
              progress.verdict("Deepest knee bend", r(110.0), r(118.0)).strip()
              == "better")
        check("progress.py says it is not believable",
              "not believable: implausible-scale" in text)
        check("and measures change from the first sound session",
              "(+6.00)  better" in text and "-257" not in text, text)
    check("no head speed is no warning", racket.head_speed_flag([None]) == "")


def _track(xy, fps: float, start: int):
    from tennis import pose
    return pose.PoseTrack(1, start, fps, xy.astype(np.float32),
                          np.ones(xy.shape[:2], np.float32), (0, 0, 9, 9))


def test_a_serve_is_read_again_and_the_odd_reading_loses() -> None:
    import metrics
    from tennis import readings, stats
    good = {k: 100.0 if t > 1 else 0.5 for k, t in readings.TOL.items()}
    near = {**good, "contact_elbow_ang": 103.0}
    wild = {**good, "drop_elbow_ang": 40.0, "contact_elbow_ang": 101.0}
    check("two readings that agree are enough",
          not readings.disagree(good, near))
    check("a wild one calls for a third", readings.disagree(good, wild))
    check("the reading kept is the one nearest the others",
          readings.central([wild, good, near]) in (1, 2)
          and readings.central([good, near]) == 0)
    check("a reading that lost its landmarks is not the nearest",
          readings.central([good, {"min_knee_ang": 100.0}, wild]) == 0
          and not readings.disagree({"min_knee_ang": 90.0},
                                    {"contact_elbow_ang": 10.0}))

    full = _track(np.zeros((60, 33, 2)), 60.0, 100)
    part = _track(np.ones((20, 33, 2)), 60.0, 150)
    whole = readings.splice(full, part)
    check("a reading replaces the frames it covers and no others",
          whole.n_frames == 60 and whole.xy[49, 0, 0] == 0
          and whole.xy[50, 0, 0] == 1 and full.xy[50, 0, 0] == 0)
    lo, n = readings.window(300, 60.0, 0)
    check("an extra reading holds what the metrics look at",
          300 - lo >= 1.3 * 60 + 9 and lo + n - 300 >= 0.5 * 60 + 5)

    with tempfile.TemporaryDirectory() as tmp:
        p = readings.write_csv(Path(tmp) / "readings.csv",
                               {4: [good, near], 7: [good, wild, good]},
                               {4: 0, 7: 0})
        got = readings.read_csv(p)
        want = readings.margins([[good, near], [good, wild, good]])
        check("readings.csv gives back the same margins",
              all(abs(got[k] - want[k]) < 1e-6 for k in want), str(got))
        check("serves taken out take their readings with them",
              readings.read_csv(p, {4})["drop_elbow_ang"] == 0)
        check("no file, no margin",
              readings.read_csv(Path(tmp) / "none.csv") == {})
        d = metrics.write_csv(Path(tmp) / "m.csv",
                              {"contact_elbow_ang": [150.0, 151.0, 152.0]},
                              reading=got).read_text().splitlines()
        check("metrics.csv carries it in a column of its own",
              d[0].endswith("n,reading") and d[1].endswith("3,3.109"), d[1])

    # The rule this replaced called half of these a change.
    rng = np.random.default_rng(5)
    def session(n, at=0.0):
        v = rng.normal(at, 1.0, n)
        return {"median": float(np.median(v)), "iqr": stats.iqr(v), "n": n}
    for n in (5, 12, 40):
        wrong = np.mean([stats.moved(session(n), session(n))
                         for _ in range(3000)])
        check(f"two sessions of {n} alike serves are rarely told apart",
              wrong < 0.10, f"{wrong:.3f}")
    seen = np.mean([stats.moved(session(40), session(40, 1.0))
                    for _ in range(1000)])
    check("a change as big as the spread is seen with 40", seen > 0.85, f"{seen}")
    check("serves that agree better than they can be read are not believed",
          stats.margin(0.0, 9, 6.0) == 2.5)


def test_landmarks_from_a_narrower_box_are_not_mixed_in() -> None:
    import index
    from tennis import pose
    with tempfile.TemporaryDirectory() as tmp:
        p = pose.save([_track(np.zeros((9, 33, 2)), 60.0, 0)], Path(tmp) / "p.npz")
        check("a cache knows the box it was read in", pose.current(p))
        z = dict(np.load(p)); z.pop("roi_pad")
        np.savez(Path(tmp) / "old.npz", **z)
        check("one from before is not current",
              not pose.current(Path(tmp) / "old.npz")
              and not pose.current(Path(tmp) / "none.npz"))
        check("from behind, the usual model's landmarks are not current",
              not pose.current(p, "rear"))
        pose.save([_track(np.zeros((9, 33, 2)), 60.0, 0)], p, "heavy")
        check("and the larger model's are, there only",
              pose.current(p, "rear") and not pose.current(p))
    m = lambda v: {"contact_ext": {"label": "", "unit": "", "n": 20,  # noqa: E731
                                   "median": v, "iqr": 2.0, "min": v, "max": v}}
    base = {"angle": "side", "n_serves": 20, "types": {},
            "time": "10:00", "report": "x"}
    page = index.build([
        {**base, "stem": "side_a", "date": "2030-01-01", "metrics": m(160.0)},
        {**base, "stem": "side_b", "date": "2030-01-02", "metrics": m(148.0),
         "roi_pad": 1.8}])
    check("the front page compares nothing across the two", "-12" not in page)
    page = index.build([
        {**base, "angle": "rear", "stem": "rear_a", "date": "2030-01-01",
         "metrics": m(160.0), "roi_pad": 1.8},
        {**base, "angle": "rear", "stem": "rear_b", "date": "2030-01-02",
         "metrics": m(148.0), "roi_pad": 1.8, "pose_model": "heavy"}])
    check("nor across two pose models", "-12" not in page)


def test_still_ball_filter_is_opt_in() -> None:
    import cv2
    from tennis import ball
    with tempfile.TemporaryDirectory() as tmp:
        written = {}
        for i in range(30):
            img = np.full((400, 600, 3), (200, 120, 40), np.uint8)
            cv2.circle(img, (100, 300), 9, (40, 230, 220), -1)          # lying still
            cv2.circle(img, (400, 350 - 10 * i), 5, (40, 230, 220), -1)  # the toss
            pth = Path(tmp) / f"t_{i:06d}.png"
            cv2.imwrite(str(pth), img)
            written[1000 + i] = pth
        off = ball.detect_colour(None, 1000, 30, Path(tmp), 400, written=written)
        on = ball.detect_colour(None, 1000, 30, Path(tmp), 400, written=written,
                                ignore_still=True)
    check("by default the bigger still ball wins, as before",
          np.all(np.abs(off.x - 100) < 3), f"{off.x[:3]}")
    check("with --ignore-still the toss is followed",
          on.n >= 25 and np.all(np.abs(on.x - 400) < 3), f"{on.n}")


def test_real_files_in_every_format_the_phones_produce() -> None:
    """probe, iter_gray and extract_frames on real encoded files."""
    import shutil
    import subprocess
    from tennis import videoio

    if not shutil.which("ffmpeg"):
        print("  skip  no ffmpeg")
        return
    have = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                          capture_output=True, text=True).stdout
    cases = [  # name, encoder args, stored size, fps, rotate, container
        ("h264-portrait", ["-c:v", "libx264"], (108, 192), 30, None, "mp4"),
        ("hevc-rotated", ["-c:v", "libx265", "-x265-params", "log-level=error"],
         (192, 108), 30, 90, "mp4"),
        ("vp9-60fps", ["-c:v", "libvpx-vp9", "-deadline", "realtime"],
         (192, 108), 60, None, "webm"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for name, enc, (w, h), fps, rot, ext in cases:
            if enc[1] not in have:
                print(f"  skip  {name}: no {enc[1]}")
                continue
            raw = Path(tmp) / f"{name}_raw.{ext}"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc=size={w}x{h}:rate={fps}", "-t", "1",
                            *enc, "-pix_fmt", "yuv420p", str(raw)], check=True)
            clip = raw
            if rot:
                clip = Path(tmp) / f"side_{name}.{ext}"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation",
                                str(rot), "-i", str(raw), "-c", "copy", str(clip)],
                               check=True)
            info = videoio.probe(clip)
            want = (h, w) if rot in (90, 270) else (w, h)
            check(f"{name}: displayed size {want}", (info.width, info.height) == want,
                  f"{info.width}x{info.height}")
            check(f"{name}: {fps} fps", abs(info.fps - fps) < 0.5, f"{info.fps}")
            check(f"{name}: frame count", abs(info.n_frames - fps) <= 1,
                  f"{info.n_frames}")
            g = next(videoio.iter_gray(info, width=64))
            exp_h = round(64 * info.height / info.width)
            check(f"{name}: iter_gray keeps the displayed aspect",
                  g.shape[1] == 64 and abs(g.shape[0] - exp_h) <= 2, f"{g.shape}")
            got = videoio.extract_frames(info, [5], Path(tmp) / name)
            import cv2
            im = cv2.imread(str(got[5]))
            check(f"{name}: an extracted frame is upright",
                  im is not None and (im.shape[1], im.shape[0]) == want,
                  f"{None if im is None else im.shape}")
def test_true_torso_is_behind_a_flag() -> None:
    """The torso fix is prepared but off: by default the legacy value, which
    every published number was divided by; with the flag, the real distance."""
    a, _ = _standing_pose(10, "front")     # shoulders 80 apart, 100 above hips
    tr = pose.PoseTrack(serve_index=1, start_frame=0, fps=30.0, xy=a,
                        visibility=np.ones(a.shape[:2], np.float32),
                        roi=(0, 0, 0, 0))
    legacy = float(np.nanmedian(tr.torso_length()))
    pose.TRUE_TORSO = True
    try:
        true = float(np.nanmedian(tr.torso_length()))
        height = float(np.nanmedian(tr.body_height()))
    finally:
        pose.TRUE_TORSO = False
    check("off by default: the legacy torso, unchanged",
          abs(legacy - float(np.nanmedian(tr.torso_length()))) < 1e-6)
    check("with the flag, shoulder to hip midpoint", abs(true - 100.0) < 1e-3,
          f"{true:.2f}")
    check("and nose to ankle midpoint", abs(height - 300.0) < 1e-3, f"{height:.2f}")
    check("the two really differ", abs(legacy - true) > 5, f"{legacy:.1f} vs {true:.1f}")


def test_gates_follow_the_torso_they_are_written_in() -> None:
    """With the true torso on, a slow real serve is still a serve.

    Its measured speed drops by the ratio between the two torsos, so a gate
    left in legacy units rejects it as slow-swing.
    """
    from tennis import events
    tr, at = synth_serve(), dict(audio_frame=6075, audio_offset=0)
    pose.TRUE_TORSO = False
    base = events.detect(tr, **at)
    # A floor this serve only just clears in legacy torsos.
    torso = float(np.nanmedian(tr.torso_length()))
    try:
        pose.TRUE_TORSO = True
        ratio = torso / float(np.nanmedian(tr.torso_length()))
        ev = events.detect(tr, **at, min_peak_speed=base.peak_speed
                           * ratio / events.LEGACY_TORSO_RATIO * 0.98)
        check("a serve just over the speed gate stays over it",
              not base.rejected and not ev.rejected, f"{base.rejected} / {ev.rejected}")
        check("its speed did shrink", ev.peak_speed < 0.95 * base.peak_speed,
              f"{base.peak_speed:.1f} -> {ev.peak_speed:.1f}")
    finally:
        pose.TRUE_TORSO = False
    check("off, the gates are exactly what they were", events.gate_unit() == 1.0)


def test_trunk_tilt_is_the_hip_to_shoulder_line() -> None:
    """Trophy trunk lean: hip midpoint to shoulder midpoint against vertical,
    either way, from the real midpoints (not the legacy torso)."""
    import metrics
    from tennis import events
    for lean in (10.0, -10.0, 0.0):
        a, _ = _standing_pose(40, "side")
        dx = 100.0 * np.tan(np.radians(lean))   # shoulders 100 px above hips
        a[:, [pose.L_SHOULDER, pose.R_SHOULDER], 0] += dx
        a[:, [pose.L_ELBOW, pose.R_ELBOW]] = a[:, [pose.L_SHOULDER, pose.R_SHOULDER]]
        tr = pose.PoseTrack(serve_index=1, start_frame=100, fps=30.0, xy=a,
                            visibility=np.ones(a.shape[:2], np.float32),
                            roi=(0, 0, 0, 0))
        ev = events.ServeEvents(serve_index=1, contact=125,
                                frames={"trophy": 115, "contact": 125})
        m = {k: [] for k in metrics.METRIC_KEYS}
        metrics.serve_values(tr, ev, True, None, None, None, m)
        got = m["trophy_trunk_tilt"]
        check(f"a {lean:+.0f} deg lean reads {abs(lean):.0f}",
              len(got) == 1 and abs(got[0] - abs(lean)) < 0.5, f"{got}")


def test_analyse_runs_without_a_venv() -> None:
    """analyse.py runs each stage with a Python that exists.

    It hard-coded .venv/bin/python, so in CI -- which installs into the
    runner's Python and has no venv -- every stage failed with no such file.
    """
    import importlib
    import analyse
    importlib.reload(analyse)
    check("analyse.py's interpreter exists", Path(analyse.PY).exists(),
          analyse.PY)


def test_a_corrected_outcome_outlives_the_next_analysis() -> None:
    """The report says to drop a corrected outcomes.csv in the session folder,
    and analyse.py wrote over it."""
    import contextlib
    import csv
    import io
    import outcomes
    from tennis import gesture

    stem, contact = "side_20300105_1200", 6075
    saved = outcomes.ROOT, outcomes.videoio.probe, outcomes.gesture.read, sys.argv
    # Serve n's signal, by the hand the player holds the racket in.
    reads = {1: ("good", "fault"), 2: ("fault", "good"), 3: ("", ""), 4: ("good", "fault")}

    def read(tr, frame, next_contact_frame=None, angle="side", right_handed=True):
        return gesture.Gesture(tr.serve_index,
                               reads[tr.serve_index][0 if right_handed else 1],
                               held_s=0.3)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "output" / stem
        out.mkdir(parents=True)
        dest = out / "outcomes.csv"
        (out / "checkpoints.csv").write_text("serve,checkpoint,frame,is_primary\n" + "".join(
            f"{n},contact,{contact + 900 * n},1\n" for n in reads))
        tracks = []
        for n in reads:
            tr = synth_serve(start=6000 + 900 * n)
            tr.serve_index = n
            tracks.append(tr)
        pose.save(tracks, tmp / "cache" / stem / "pose.npz")

        def run(*flags) -> dict[int, tuple[str, str]]:
            sys.argv = ["outcomes.py", f"{stem}.mp4", *flags]
            with contextlib.redirect_stdout(io.StringIO()):
                outcomes.main()
            return {int(r["serve"]): (r["outcome"], r.get("source", ""))
                    for r in csv.DictReader(dest.open())}

        try:
            outcomes.ROOT = tmp
            outcomes.videoio.probe = lambda _: types.SimpleNamespace(
                path=tmp / f"{stem}.mp4", stem=stem, angle="side", fps=FPS)
            outcomes.gesture.read = read
            check("nothing corrected, everything is the detector's",
                  run() == {1: ("good", "auto"), 2: ("fault", "auto"),
                            3: ("", "auto"), 4: ("good", "auto")})
            dest.write_text("serve,outcome,source,read\n1,fault,manual,good\n"
                            "2,good,auto,good\n3,exceptional,manual,\n4,,manual,good\n"
                            "9,good,manual,\n")
            want = {1: ("fault", "manual"), 2: ("fault", "auto"),
                    3: ("exceptional", "manual"), 4: ("", "manual"),
                    9: ("good", "manual")}
            check("corrected rows are kept, the others read again", run() == want)
            check("and still are the time after", run() == want)
            row = next(csv.DictReader(dest.open()))
            check("what the video said is kept beside it",
                  row["read"] == "good" and row["racket_arm_held_s"] == "0.3", str(row))
            # What the report downloaded before there was a `source`.
            dest.write_text("serve,outcome\n1,fault\n2,fault\n3,\n4,\n")
            check("in an older download the rows that differ are yours",
                  run() == {1: ("fault", "manual"), 2: ("fault", "auto"),
                            3: ("", "auto"), 4: ("", "manual")})
            # A left-hander's was read with the wrong hand: no correction there.
            dest.write_text("serve,outcome\n1,good\n2,fault\n3,\n4,exceptional\n")
            check("a left-hander's older download is not taken for corrections",
                  run("--left-handed") == {1: ("fault", "auto"), 2: ("good", "auto"),
                                           3: ("", "auto"), 4: ("exceptional", "manual")})
        finally:
            (outcomes.ROOT, outcomes.videoio.probe, outcomes.gesture.read,
             sys.argv) = saved


def test_analyse_passes_the_hand_to_every_stage() -> None:
    """outcomes.py was the one stage that never got --left-handed, so a
    left-hander's serves in and faults came out swapped."""
    import contextlib
    import io
    import analyse

    ran: dict[str, list[str]] = {}
    saved = analyse.run, analyse.ROOT, analyse.videoio.probe, sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "side_20300105_1200.mp4"
        video.touch()
        (Path(tmp) / "output" / video.stem).mkdir(parents=True)
        try:
            analyse.run = lambda label, args, *a, **k: ran.update({args[0]: args}) or True
            analyse.ROOT = Path(tmp)
            analyse.videoio.probe = lambda _: types.SimpleNamespace(
                path=video, stem=video.stem, angle="side", fps=FPS, width=1080,
                height=1920, duration=60.0, has_audio=True)
            sys.argv = ["analyse.py", str(video), "--left-handed"]
            with contextlib.redirect_stdout(io.StringIO()):
                analyse.main()
        finally:
            analyse.run, analyse.ROOT, analyse.videoio.probe, sys.argv = saved
    takes = [s for s in ran if '"--left-handed"' in (ROOT / s).read_text()]
    missed = [s for s in takes if "--left-handed" not in ran[s]]
    check("every stage that asks for the hand is told", len(takes) >= 6 and not missed,
          f"not told: {missed}")


def test_the_page_shows_the_knees_and_where_the_ball_was_met() -> None:
    """A made-up session through report.build, seen from each camera."""
    import contextlib
    import copy
    import csv
    import io
    import json

    import fixtures
    import index
    import metrics
    import report
    from tennis import ball, events

    def track(n: int, mirror: bool):
        tr, contact = fixtures._synth_serve(60.0, seed=n)
        tr = copy.copy(tr)
        tr.serve_index, tr.start_frame = n, 1000 * n
        if mirror:
            tr.xy = tr.xy * np.float32([-1, 1]) + np.float32([1080, 0])
        return tr, 1000 * n + contact

    saved = report.ROOT
    quiet = contextlib.redirect_stdout(io.StringIO())
    try:
        with tempfile.TemporaryDirectory() as tmp:
            report.ROOT = Path(tmp)

            def page(stem: str, angle: str, mirror: bool = False):
                out = Path(tmp) / "output" / stem
                out.mkdir(parents=True)
                made = [track(n, mirror) for n in range(1, 7)]
                pose.save([t for t, _ in made], Path(tmp) / "cache" / stem / "pose.npz")
                with (out / "serves.csv").open("w") as fh:
                    fh.write("index,frame,time\n")
                    fh.writelines(f"{t.serve_index},{c},{c / 60}\n" for t, c in made)
                # The ball half a torso to the right of the picture's middle of
                # the body at contact; on serve 6 the toss was not tracked.
                with (out / "toss.csv").open("w") as fh:
                    fh.write("serve,apex_height_m,apex_x_torso,x_at_contact_torso,"
                             "px_per_m,rejected\n")
                    fh.writelines(f"{n},0.4,0.6,{0.5 + n / 100},300,\n" for n in range(1, 6))
                    fh.write("6,,,,,poor-fit\n")
                info = types.SimpleNamespace(stem=stem, angle=angle, fps=60.0,
                                             width=1080, height=1920)
                args = types.SimpleNamespace(
                    left_handed=False, reject="", frames=False, no_annotate=True,
                    rebuild=False, no_export=True, lead=1.0, trail=0.3,
                    overlay=False, width=400)
                with quiet:
                    html = report.build(info, args).read_text()
                rows = list(csv.DictReader((out / "serve_metrics.csv").open()))
                return html, rows, json.loads((out / "summary.json").read_text()), made

            html, rows, side, made = page("side_20300101_1000", "side")
            check("every made-up serve is on the page", len(rows) == 6, str(len(rows)))
            knees = [float(r["knee"]) for r in rows]
            # The same number metrics.csv has for the same serve.
            tr, contact = made[0]
            ev = events.detect(tr, contact)
            m = {k: [] for k in metrics.METRIC_KEYS}
            metrics.serve_values(tr, ev, True, None, None, None, m)
            check("the knee bend is the one in metrics.csv",
                  abs(knees[0] - m["min_knee_ang"][0]) < 1e-6
                  and all(60 < k < 175 for k in knees), str(knees))
            net = ball.netward([(t, events.detect(t, c).frames["contact"]) for t, c in made])
            check("the net is where the hand goes on its way up", abs(net) == 1)
            check("the ball is in front, counted towards the net",
                  [r["front"] for r in rows][:2] == [str(0.51 * net), str(0.52 * net)]
                  and rows[5]["front"] == "", str([r["front"] for r in rows]))
            check("the side page has both columns, and not the other camera's",
                  'data-k="front"' in html and 'data-k="knee"' in html
                  and 'data-k="across"' not in html and "across" not in side["metrics"])
            check("the front page has them", all(
                w in index.build([side]) for w in ("deepest knee bend", "ball in front at contact")))

            _, turned, _, _ = page("side_20300102_1000", "side", mirror=True)
            check("filmed from the other side of the court, the sign turns",
                  float(turned[0]["front"]) == -float(rows[0]["front"]))

            html, rows, rear, _ = page("rear_20300101_1000", "rear")
            check("from behind it is how far across, and no knee",
                  rows[0]["across"] == "0.51" and not rows[0]["front"] and not rows[0]["knee"]
                  and 'data-k="across"' in html and 'data-k="knee"' not in html
                  and "knee" not in rear["metrics"], str(rows[0]))
    finally:
        report.ROOT = saved

    # Which way is better is not known for the ball, so a change is only said.
    m = lambda v: {"front": {"median": v, "iqr": 0.02, "n": 20}}  # noqa: E731
    moved = index._delta_cell("front", {"metrics": m(0.9)}, {"metrics": m(0.3)})
    same = index._delta_cell("front", {"metrics": m(0.31)}, {"metrics": m(0.3)})
    check("a change without a better way is neither green nor red",
          "neither better nor worse" in moved and "up" not in moved and "down" not in moved
          and "margin of error" in same, moved)
    check("serves that do not agree have no side for the net", ball.netward([]) == 0)


def test_correlate_against_a_word() -> None:
    """--against outcome died on float("fault")."""
    import contextlib
    import io
    import correlate
    import report

    stem = "side_20300105_1200"
    serves = [{"n": i, "t": 1.0, "label": "", "shallow": i > 9,
               "outcome": ["fault", "good", "exceptional"][(i - 1) // 4],
               "contact_h": 1.0 + i / 100, "drop": 90.0 - i} for i in range(1, 13)]
    serves.append({"n": 13, "t": 1.0, "label": "", "outcome": "", "shallow": True,
                   "contact_h": 0.1})
    saved = correlate.ROOT, sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "output" / stem
        out.mkdir(parents=True)

        def run(against: str) -> tuple[int, str]:
            sys.argv = ["correlate.py", f"{stem}.mp4", "--against", against]
            text = io.StringIO()
            with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
                code = correlate.main()
            return code, text.getvalue()

        try:
            correlate.ROOT = Path(tmp)
            report._write_serve_metrics(out, serves)
            _, text = run("outcome")
            lines = {l.split("  ")[1]: l for l in text.splitlines() if "beyond" in l}
            check("outcomes rank fault, in, one to reproduce",
                  "12 of 13" in text and "+0.9" in lines.get("contact height vs shoulder", "")
                  and "-0.9" in lines.get("racket drop depth (elbow angle)", ""), text)
            check("and nothing is said of faster balls", "faster" not in text
                  and "Ball speed" not in text, text)
            _, text = run("shallow")
            check("so does a yes or no", "13 of 13" in text and "shallow" in text, text)
            code, text = run("label")
            check("a column with no order is refused by name",
                  code == 1 and "outcome" in text, text)
            for s in serves:
                s["outcome"] = "good"
            report._write_serve_metrics(out, serves)
            check("one result all session is nothing to compare",
                  "nothing to compare" in run("outcome")[1])
        finally:
            correlate.ROOT, sys.argv = saved


def test_the_export_says_what_is_true_of_this_session() -> None:
    import report
    info = types.SimpleNamespace(stem="side_1", fps=59.94)
    bare = {"n": 3, "t": 1.0, "label": "", "outcome": "", "drop": 95.0}
    full = {**bare, "outcome": "good", "outcome_read": None, "drop_depth": -0.42}
    med = report.medians_for_export([bare, full])
    a, b = (report._export_readme(info, r, med) for r in (bare, full))
    check("it gives the frame rate of the footage", "59.94 fps" in a
          and "(17 ms)" in a and "30 fps" not in a, a)
    check("a serve with no signal says nothing records it",
          "Nothing records whether" in a and "outcome:" not in a, a)
    check("one with a signal says how it ended", "outcome: it went in" in b
          and "hand signal" in b and "Nothing records" not in b, b)
    check("and whether that was corrected", "set by hand" in report._export_readme(
        info, {**full, "outcome_read": "fault"}, med))
    check("a drop with no racket is only the elbow", "elbow flexion, not" in a, a)
    check("a tracked racket gives its depth", "(torso lengths, - = below): -0.42" in b
          and "elbow flexion, not" not in b, b)


def main() -> int:
    print("checkpoints");            test_checkpoints()
    print("racket drop");            test_the_drop_is_where_the_forearm_hangs_lowest()
    print("contact");                test_a_struck_ball_leaves_its_curve()
    print("       ");                test_a_video_s_serves_agree_on_one_delay()
    print("       ");                test_the_clock_is_one_file_that_every_script_reads()
    print("drop angle/frame");       test_drop_angle_comes_from_the_frame_it_reports()
    print("rejections");             test_no_drop_rejected(); test_slow_swing_rejected()
    print("          ");             test_contact_frame_must_have_been_seen()
    print("follow-through");         test_follow_through_window_is_the_one_the_code_uses()
    print("shallow drop");           test_shallow_drop_kept_when_overhead()
    print("pose cache");             test_pose_cache_roundtrip()
    print("crop");                   test_crop_geometry()
    print("toss");                   test_toss_fit()
    print("            ");           test_toss_survives_junk_glued_to_the_seed()
    print("            ");           test_run_splitting_is_a_speed_not_a_step()
    print("            ");           test_colour_finds_the_ball_where_motion_cannot()
    print("              ");         test_a_fast_ball_is_seen_where_it_is_not_where_it_was()
    print("landing by ear");        test_a_landing_is_timed_by_its_sound()
    print("outcome gestures");       test_gesture_signals()
    print("ball speed");             test_ballspeed_direction_gate()
    print("            ");           test_ballspeed_gates_are_denominated_in_time_not_frames()
    print("            ");           test_ballspeed_run_must_start_at_contact()
    print("            ");           test_ballspeed_reports_recession_without_correcting_for_it()
    print("session index");          test_index_never_compares_angles()
    print("tendencies");             test_index_tendencies_survive_a_median_near_zero()
    print("rear serve type");        test_rear_serve_type_is_judged_against_its_own_session()
    print("racket drop");            test_drop_is_not_found_in_the_ready_stance()
    print("           ");            test_drop_needs_a_turnover_not_just_a_lowest_tracked_point()
    print("set aside");              test_set_aside_session_is_excluded_but_still_linked()
    print("audio sync");             test_audio_start_is_read_and_flagged()
    print("markdown");               test_markdown_renderer()
    print("rotated video");          test_probe_reports_displayed_size()
    print("             ");          test_real_files_in_every_format_the_phones_produce()
    print("annotated stills");       test_annotated_still_is_the_checkpoint_frame()
    print("targets");                test_every_declared_target_is_actually_drawn()
    print("audio transients");       test_audio_transients_and_the_hf_ratio()
    print("motion trace");           test_motion_trace_indexes_by_time()
    print("segmentation");           test_segmentation_finds_and_times_serves()
    print("metre scale");            test_a_bad_metre_scale_is_flagged_wherever_it_is_used()
    print("provenance");             test_provenance_sees_both_kinds_of_source()
    print("reject list");            test_reject_list_is_a_session_fact()
    print("one estimator");          test_one_quartile_estimator()
    print("ingest naming");          test_ingest_reads_the_phone_timestamp()
    print("groundstrokes");          test_strokes_find_and_classify()
    print("                ");       test_strokes_scale_survives_a_collapsed_torso()
    print("                ");       test_strokes_rejects_the_implausible()
    print("                ");       test_strokes_rhythm_splits_rallies()
    print("                ");       test_strokes_contact_is_not_the_transient()
    print("sample footage");         test_sample_probe_reads_the_angle_off_the_pose()
    print("              ");         test_sample_probe_counts_swings_in_seconds()
    print("              ");         test_silent_clip_finds_serves_from_the_hitting_arm()
    print("              ");         test_analyse_runs_without_a_venv()
    print("pose parity");            test_pose_parity_compares_like_with_like()
    print("torso flag");             test_true_torso_is_behind_a_flag()
    print("              ");         test_gates_follow_the_torso_they_are_written_in()
    print("trunk tilt");             test_trunk_tilt_is_the_hip_to_shoulder_line()
    print("toss off-frame");         test_toss_that_leaves_the_frame_still_gives_a_scale()
    print("              ");         test_toss_leaving_frame_judged_by_its_own_apex()
    print("              ");         test_a_toss_lost_mid_picture_did_not_leave_the_frame()
    print("legs");                   test_legs_do_not_change_places_on_the_ground()
    print("    ");                   test_a_lost_leg_gives_no_number()
    print("readings");               test_a_serve_is_read_again_and_the_odd_reading_loses()
    print("              ");         test_landmarks_from_a_narrower_box_are_not_mixed_in()
    print("              ");         test_still_ball_filter_is_opt_in()
    print("fill-in detectors");      test_fill_in_detectors_only_ever_add()
    print("              ");         test_bright_detector_follows_a_grey_streak_at_night()
    print("player's height");        test_a_bent_player_is_as_tall_as_a_straight_one()
    print("              ");         test_a_height_is_typed_in_any_usual_way()
    print("              ");         test_the_height_checks_the_toss_and_stands_in_for_it()
    print("corrected outcomes");     test_a_corrected_outcome_outlives_the_next_analysis()
    print("which hand");             test_analyse_passes_the_hand_to_every_stage()
    print("knees and contact");      test_the_page_shows_the_knees_and_where_the_ball_was_met()
    print("correlate");              test_correlate_against_a_word()
    print("export notes");           test_the_export_says_what_is_true_of_this_session()
    print("speed warnings");         test_an_unbelievable_speed_is_flagged_in_every_saved_file()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
