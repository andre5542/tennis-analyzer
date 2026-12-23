"""Draw skeleton and reference geometry onto checkpoint frames.

A number in a CSV tells you the trophy elbow sits 0.2 torso-lengths below the
shoulder. A horizontal line through the shoulder with the elbow marked below
it tells you the same thing without translation. For a metric you are trying
to change, the second is what you want to look at between serves.
"""
from __future__ import annotations

import numpy as np

from . import pose as P

SKELETON_COLOUR = (90, 200, 255)
ACCENT = (255, 90, 90)
REFERENCE = (120, 255, 140)
INK = (250, 250, 250)
TARGET = (120, 220, 255)
RACKET_TIP = (255, 0, 255)
RACKET_TIP_INTERP = (0, 255, 0)

# What "ideal" means per checkpoint, in the player's own geometry. Deliberately
# not a pose copied from someone else: limb proportions differ, so a borrowed
# silhouette compares body shape as much as technique. These place a target
# using the player's own joints and a textbook angle.
TARGETS = {
    # Trophy: hitting elbow at shoulder height rather than below it.
    "trophy": "elbow_at_shoulder",
    # Contact: arm straight; the target is the wrist directly above the shoulder.
    "contact": "arm_straight",
    # Needs `racket_tip` and `target_depth_torso` -- see draw_target.
    "racket_drop": "racket_tip_depth",
    # Groundstroke contact: shoulders stacked over the hips rather than hung
    # back behind them. Not a serve checkpoint -- `wall.py` has no checkpoints
    # -- so nothing in the serve pipeline reaches this key; it is here because
    # this is where targets live and because it is built the same way, out of
    # the player's own torso length.
    "groundstroke_contact": "torso_upright",
    # Needs `target_depth_torso` and `torso_px`, with the same sign convention
    # as `racket_drop` -- NEGATIVE is lower on screen. They shared the
    # parameter and disagreed about its sign for one commit, which the TARGETS
    # test caught.
    "groundstroke_load": "hip_height",
}

# What geometry explains each checkpoint's headline number, so the drawing
# shows what was measured rather than decorating the frame.
CHECKPOINT_GEOMETRY = {
    "trophy": "trophy_elbow",       # elbow height against the shoulder line
    "racket_drop": "drop_angle",    # shoulder-elbow-wrist chain
    "contact": "contact",           # arm chain + height above shoulder
    "follow_through": "midline",    # wrist offset from the body midline
}


def draw(image: np.ndarray, xy: np.ndarray, crop: tuple[int, int, int, int],
         highlight: str = "", right_handed: bool = True) -> np.ndarray:
    """Draw onto a cropped BGR frame. `xy` is (33, 2) in full-frame pixels."""
    import cv2

    out = image.copy()
    x0, y0 = crop[0], crop[1]

    def pt(j):
        p = xy[j]
        if not np.all(np.isfinite(p)):
            return None
        return int(p[0] - x0), int(p[1] - y0)

    for a, b in P.SKELETON:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            cv2.line(out, pa, pb, SKELETON_COLOUR, 2, cv2.LINE_AA)
    for j in (P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW,
              P.L_WRIST, P.R_WRIST, P.L_HIP, P.R_HIP):
        p = pt(j)
        if p:
            cv2.circle(out, p, 4, SKELETON_COLOUR, -1, cv2.LINE_AA)

    S = P.R_SHOULDER if right_handed else P.L_SHOULDER
    E = P.R_ELBOW if right_handed else P.L_ELBOW

    if highlight == "trophy_elbow":
        sh, el = pt(S), pt(E)
        if sh and el:
            # Horizontal through the shoulder: the elbow's position relative to
            # this line is the whole metric, so make the line the reference and
            # the gap explicit.
            cv2.line(out, (0, sh[1]), (out.shape[1], sh[1]), REFERENCE, 1,
                     cv2.LINE_AA)
            cv2.line(out, (el[0], sh[1]), el, ACCENT, 2, cv2.LINE_AA)
            cv2.circle(out, el, 7, ACCENT, 2, cv2.LINE_AA)
            label = "elbow above shoulder" if el[1] < sh[1] else "elbow BELOW"
            cv2.putText(out, label, (6, max(16, sh[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, REFERENCE, 1, cv2.LINE_AA)

    elif highlight == "midline":
        hips = xy[[P.L_HIP, P.R_HIP]]
        if np.isfinite(hips).any():
            mx = int(np.nanmean(hips[:, 0]) - x0)
            # Span the player, not the frame. A midline means nothing outside
            # the body it bisects, so it is bounded by the shoulders and the
            # ankles.
            ends = [xy[j][1] for j in (P.L_SHOULDER, P.R_SHOULDER,
                                       P.L_ANKLE, P.R_ANKLE)
                    if np.all(np.isfinite(xy[j]))]
            if ends:
                top = int(min(ends) - y0)
                bot = int(max(ends) - y0)
            else:
                top, bot = 0, out.shape[0]
            top = max(0, min(top, out.shape[0]))
            bot = max(0, min(bot, out.shape[0]))
            cv2.line(out, (mx, top), (mx, bot), REFERENCE, 1, cv2.LINE_AA)
            wr = pt(P.R_WRIST if right_handed else P.L_WRIST)
            if wr:
                cv2.line(out, (mx, wr[1]), wr, ACCENT, 2, cv2.LINE_AA)
                cv2.circle(out, wr, 7, ACCENT, 2, cv2.LINE_AA)

    elif highlight in ("drop_angle", "contact_ext"):
        sh, el = pt(S), pt(E)
        wr = pt(P.R_WRIST if right_handed else P.L_WRIST)
        if sh and el and wr:
            cv2.line(out, sh, el, ACCENT, 3, cv2.LINE_AA)
            cv2.line(out, el, wr, ACCENT, 3, cv2.LINE_AA)
            cv2.circle(out, el, 8, ACCENT, 2, cv2.LINE_AA)

    return out


def draw_racket_tip(image: np.ndarray, tip_xy: tuple[float, float],
                    crop: tuple[int, int, int, int],
                    interpolated: bool = False) -> np.ndarray:
    """Mark the racket tip found by `tennis.racket`, in the player's own
    frame -- a full-frame (x, y) point, not a landmark index, since the
    racket is not a pose landmark.
    """
    import cv2

    x0, y0 = crop[0], crop[1]
    p = (int(tip_xy[0] - x0), int(tip_xy[1] - y0))
    colour = RACKET_TIP_INTERP if interpolated else RACKET_TIP
    cv2.circle(image, p, 16, colour, 3, cv2.LINE_AA)
    cv2.drawMarker(image, p, colour, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    return image


def _text(img, lines, org, scale=0.46):
    """Draw small text with a dark plate behind it, so it reads on sky."""
    import cv2

    x, y = org
    for i, line in enumerate(lines):
        yy = y + int(i * 17 * (scale / 0.46))
        (w, h), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (x - 3, yy - h - 3), (x + w + 3, yy + 4),
                      (18, 18, 20), -1)
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    INK, 1, cv2.LINE_AA)


def annotate(image: np.ndarray, xy: np.ndarray,
             crop: tuple[int, int, int, int], checkpoint: str,
             values: dict[str, float] | None = None,
             right_handed: bool = True) -> np.ndarray:
    """Draw a checkpoint's own geometry and its numbers onto the frame.

    The point is to make a number legible as a shape: "trophy elbow -0.49
    torso" means nothing until you see the elbow sitting below a line through
    the shoulder.
    """
    import cv2

    out = draw(image, xy, crop,
               highlight=CHECKPOINT_GEOMETRY.get(checkpoint, ""),
               right_handed=right_handed)
    x0, y0 = crop[0], crop[1]

    def pt(j):
        p = xy[j]
        return None if not np.all(np.isfinite(p)) else (int(p[0] - x0),
                                                        int(p[1] - y0))

    S = P.R_SHOULDER if right_handed else P.L_SHOULDER
    E = P.R_ELBOW if right_handed else P.L_ELBOW
    W = P.R_WRIST if right_handed else P.L_WRIST

    if checkpoint == "contact":
        sh, wr = pt(S), pt(W)
        if sh and wr:
            cv2.line(out, (0, sh[1]), (out.shape[1], sh[1]), REFERENCE, 1,
                     cv2.LINE_AA)
            cv2.arrowedLine(out, (wr[0], sh[1]), wr, ACCENT, 2, cv2.LINE_AA,
                            tipLength=0.12)

    values = values or {}
    lines = [checkpoint.replace("_", " ")]
    for k, fmt in (("trophy_elbow", "elbow vs shoulder {:+.2f} torso"),
                   ("drop_angle", "elbow {:.0f} deg"),
                   ("racket_drop_depth", "racket tip {:+.2f} torso vs shoulder"),
                   ("contact_ext", "arm {:.0f} deg"),
                   ("contact_height", "wrist {:+.2f} torso above sh"),
                   ("toss_height", "toss apex {:.2f} m above contact")):
        v = values.get(k)
        if v is not None and np.isfinite(v):
            lines.append(fmt.format(v))
    _text(out, lines, (8, 20))
    return out


def draw_target(image: np.ndarray, xy: np.ndarray,
                crop: tuple[int, int, int, int], checkpoint: str,
                right_handed: bool = True,
                racket_tip: tuple[float, float] | None = None,
                target_depth_torso: float | None = None,
                torso_px: float | None = None) -> np.ndarray:
    """An arrow from where they are to where the reference says they should be.
    Using their own limb lengths keeps the comparison about technique; a
    silhouette borrowed from another player would also encode their build.

    `racket_tip` (full-frame pixels), `target_depth_torso` and `torso_px` are
    only read by the `racket_drop` target, which is a position rather than a
    joint angle and so cannot be built out of landmarks alone.
    """
    import cv2

    out = image
    x0, y0 = crop[0], crop[1]
    S = P.R_SHOULDER if right_handed else P.L_SHOULDER
    E = P.R_ELBOW if right_handed else P.L_ELBOW

    kind = TARGETS.get(checkpoint)
    if kind is None:
        return out

    def pt(j):
        p = xy[j]
        return None if not np.all(np.isfinite(p)) else (int(p[0] - x0),
                                                        int(p[1] - y0))

    def pt_mid(a, b):
        p = np.nanmean(xy[[a, b]], axis=0)
        return None if not np.all(np.isfinite(p)) else (int(p[0] - x0),
                                                        int(p[1] - y0))

    if kind == "elbow_at_shoulder":
        sh, el = pt(S), pt(E)
        if not (sh and el):
            return out
        target = (el[0], sh[1])
        gap_px = el[1] - sh[1]
        if gap_px <= 2:
            return out                      # already there; nothing to show
        cv2.circle(out, target, 9, TARGET, 2, cv2.LINE_AA)
        cv2.line(out, (target[0] - 13, target[1]), (target[0] + 13, target[1]),
                 TARGET, 1, cv2.LINE_AA)
        cv2.arrowedLine(out, el, target, TARGET, 2, cv2.LINE_AA, tipLength=0.25)
        _text(out, ["target: elbow at shoulder height"],
              (max(4, target[0] - 60), max(14, target[1] - 14)), scale=0.4)

    elif kind == "arm_straight":
        # Borrowing a silhouette from someone else would encode their build as
        # well as their technique.
        #
        # TARGETS has declared this since the targets were added, but there
        # was no branch for it, so draw_target returned the frame untouched
        # and the contact stills carried no target at all. Nothing failed
        # loudly; the marker was simply absent.
        W = P.R_WRIST if right_handed else P.L_WRIST
        sh, el, wr = pt(S), pt(E), pt(W)
        if not (sh and el and wr):
            return out
        reach = (np.hypot(el[0] - sh[0], el[1] - sh[1])
                 + np.hypot(wr[0] - el[0], wr[1] - el[1]))
        target = (sh[0], int(sh[1] - reach))
        if np.hypot(wr[0] - target[0], wr[1] - target[1]) <= 6:
            return out                      # already there; nothing to show
        cv2.circle(out, target, 9, TARGET, 2, cv2.LINE_AA)
        cv2.line(out, (target[0] - 13, target[1]), (target[0] + 13, target[1]),
                 TARGET, 1, cv2.LINE_AA)
        cv2.arrowedLine(out, wr, target, TARGET, 2, cv2.LINE_AA, tipLength=0.25)
        _text(out, ["target: arm straight, wrist over shoulder"],
              (max(4, target[0] - 70), max(14, target[1] - 14)), scale=0.4)

    elif kind == "racket_tip_depth":
        # How far below the shoulder line the racket tip reaches, in torso
        # lengths -- the measurement `metrics.racket_drop_depth` reports, drawn
        # where it happens.
        #
        # The depth to aim at is the player's own, and it has to be passed in.
        if racket_tip is None or target_depth_torso is None or not torso_px:
            return out
        sh = pt(S)
        if sh is None or not np.isfinite([torso_px, target_depth_torso]).all():
            return out
        tip = (int(racket_tip[0] - x0), int(racket_tip[1] - y0))
        # depth is (shoulder_y - tip_y) / torso, so negative is below.
        target_y = int(sh[1] - target_depth_torso * torso_px)
        if tip[1] >= target_y - 2:
            return out                      # already there; nothing to show
        target = (tip[0], target_y)
        cv2.circle(out, target, 9, TARGET, 2, cv2.LINE_AA)
        cv2.line(out, (target[0] - 13, target[1]), (target[0] + 13, target[1]),
                 TARGET, 1, cv2.LINE_AA)
        cv2.arrowedLine(out, tip, target, TARGET, 2, cv2.LINE_AA, tipLength=0.25)
        # Below the marker, not above: the arrow comes down from the tip, so
        # anything above the target sits on top of the arrow.
        _text(out, [f"target: tip {abs(target_depth_torso):.2f} torso below "
                    f"shoulder (your deepest quarter)"],
              (max(4, target[0] - 70), min(out.shape[0] - 6, target[1] + 30)),
              scale=0.4)

    elif kind == "torso_upright":
        # Side-on this is an honest measurement: lean toward or away from the
        # target is the forward/back axis, which is the one axis besides height
        # that a side camera actually sees.
        #
        # `lean_tol_deg` is the caller's, because "upright" is not the target
        # -- a forehand leans slightly INTO the ball, and drawing an arrow at
        # every degree of lean would be the zero-length-arrow noise the other
        # targets are careful to avoid. The caller passes the player's own
        # median so the arrow only appears when this shot is worse than usual.
        hip, sh = pt_mid(P.L_HIP, P.R_HIP), pt_mid(P.L_SHOULDER, P.R_SHOULDER)
        if not (hip and sh):
            return out
        reach = float(np.hypot(sh[0] - hip[0], sh[1] - hip[1]))
        if reach < 4:
            return out
        target = (hip[0], int(hip[1] - reach))
        if abs(sh[0] - hip[0]) <= max(4.0, 0.10 * reach):
            return out                      # already stacked; nothing to show
        # The plumb line first, so the arrow and marker sit on top of it.
        cv2.line(out, (hip[0], hip[1]), target, REFERENCE, 1, cv2.LINE_AA)
        cv2.circle(out, target, 9, TARGET, 2, cv2.LINE_AA)
        cv2.line(out, (target[0] - 13, target[1]), (target[0] + 13, target[1]),
                 TARGET, 1, cv2.LINE_AA)
        cv2.arrowedLine(out, sh, target, TARGET, 2, cv2.LINE_AA, tipLength=0.25)
        _text(out, ["target: shoulders over hips"],
              (max(4, target[0] - 60), max(14, target[1] - 14)), scale=0.4)

    elif kind == "hip_height":
        # Same principle as `racket_tip_depth`: the number to aim at is the
        # player's own, passed in, not a textbook one. Height above the ankle
        # is the drawable form of that, and it is in-plane.
        if target_depth_torso is None or not torso_px:
            return out
        hip = pt_mid(P.L_HIP, P.R_HIP)
        if hip is None or not np.isfinite([torso_px, target_depth_torso]).all():
            return out
        # Negative is lower on screen, matching `racket_tip_depth`, because
        # the two read the same caller-supplied parameter.
        target = (hip[0], int(hip[1] - target_depth_torso * torso_px))
        if target[1] - hip[1] <= 2:
            return out                      # already loaded; nothing to show
        cv2.circle(out, target, 9, TARGET, 2, cv2.LINE_AA)
        cv2.line(out, (target[0] - 13, target[1]), (target[0] + 13, target[1]),
                 TARGET, 1, cv2.LINE_AA)
        cv2.arrowedLine(out, hip, target, TARGET, 2, cv2.LINE_AA, tipLength=0.3)
        _text(out, [f"target: hips {abs(target_depth_torso):.2f} torso lower "
                    f"(your most-loaded quarter)"],
              (max(4, target[0] - 70), min(out.shape[0] - 6, target[1] + 26)),
              scale=0.4)

    return out
