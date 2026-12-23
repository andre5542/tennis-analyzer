"""ffmpeg-backed video probing, decoding and frame extraction.

We go through ffmpeg rather than cv2.VideoCapture for the bulk passes: the
source is VP9, where cv2's frame seeking is unreliable, and piping a
downscaled gray stream lets ffmpeg use all cores for decode.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    n_frames: int
    duration: float
    has_audio: bool
    audio_start: float = 0.0

    @property
    def audio_lag_frames(self) -> float:
        """Frames the contact sound is expected to land late by.

        See `AUDIO_START_MAX`. Zero when there is no audio.
        """
        return self.audio_start * self.fps

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def angle(self) -> str:
        """'side', 'rear', or 'unknown' from the filename prefix.

        Determines which checkpoints are worth extracting: side-on gives the
        mechanics sequence, rear gives toss placement at contact.
        """
        prefix = self.path.stem.split("_", 1)[0].lower()
        return prefix if prefix in ("side", "rear") else "unknown"


def rotation(video_stream: dict) -> int:
    """Degrees the decoder will rotate this stream by, normalised to 0-359.

    A phone held upright records 1920x1080 landscape frames and writes a
    display matrix saying "turn this a quarter turn". ffmpeg applies that on
    decode, so the frames that come out are 1080x1920 -- but `stream.width`
    and `stream.height` still report the stored, unrotated size.

    Old files carry `tags.rotate` instead of the side-data entry, so read
    both.
    """
    for side in video_stream.get("side_data_list", []):
        if "rotation" in side:
            return int(round(float(side["rotation"]))) % 360
    tag = video_stream.get("tags", {}).get("rotate")
    if tag is not None:
        return int(round(float(tag))) % 360
    return 0


def _meta(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def video_stream(path: str | Path) -> dict:
    """The first video stream's ffprobe record, for callers wanting rotation."""
    return next(s for s in _meta(path)["streams"] if s["codec_type"] == "video")


def creation_time(path: str | Path) -> datetime | None:
    """When recording *stopped*, in UTC, or None.

    Phones write the moment the file was closed, not the moment it was opened,
    so anything naming a session from this has to subtract the duration first.
    """
    tag = _meta(path).get("format", {}).get("tags", {}).get("creation_time")
    if not tag:
        return None
    try:
        return datetime.strptime(tag[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    meta = _meta(path)

    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    audio = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    has_audio = audio is not None
    audio_start = float(audio.get("start_time") or 0.0) if audio else 0.0

    num, den = video["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    duration = float(meta["format"]["duration"])

    n_frames = int(video.get("nb_frames") or 0)
    if n_frames <= 0:                      # some containers omit it
        n_frames = int(round(duration * fps))

    width, height = int(video["width"]), int(video["height"])
    if rotation(video) % 180 == 90:
        width, height = height, width

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        n_frames=n_frames,
        duration=duration,
        has_audio=has_audio,
        audio_start=audio_start,
    )


# How late the audio track may declare itself before the file is suspect.
#
# The whole serve pipeline is hung off the contact sound, so a file whose audio
# does not start when its video does mistimes every checkpoint in the session
# at once, silently and consistently -- which reads as a technique change
# rather than as a fault.
#
# An ordinary file declares up to about 0.02 s, which is AAC priming and harmless.
#
# 0.05 s sits well above that and below a broken file. Deliberately in seconds rather than frames -- it is a
# property of the mux, not of the frame rate.
#
# The relationship is close enough to warn with and NOT close enough to
# correct with: predicted-from-start_time against hand-set offset is
# (10 vs 9), (1 vs 0), (1 vs 0), (0 vs 0)x3, so it is about a frame coarse.
# CLAUDE.md's four rejected auto-estimators apply; this makes a fifth, and it
# is reported as "expect roughly N frames", never written to offset.txt.
AUDIO_START_MAX = 0.05


def iter_gray(info: VideoInfo, width: int = 320) -> Iterator[np.ndarray]:
    """Yield full-length downscaled grayscale frames, one sequential decode.

    Sequential decode avoids per-frame seeking entirely, which is what makes
    the motion pass affordable on a long video.
    """
    height = int(round(info.height * width / info.width))
    height -= height % 2

    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(info.path),
         "-vf", f"scale={width}:{height}", "-pix_fmt", "gray",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    frame_bytes = width * height
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width)
    finally:
        proc.stdout.close()
        proc.wait()


def extract_frames(info: VideoInfo, frame_indices, out_dir: Path,
                   prefix: str = "f", quality: int = 2,
                   crop: tuple[int, int, int, int] | None = None,
                   size: tuple[int, int] | None = None) -> dict[int, Path]:
    """Pull specific frames via seek-then-decode.

    `crop` is (x0, y0, x1, y1) in full-frame pixels and is applied by ffmpeg,
    so the saved frame is the cropped region at its native resolution -- no
    resampling unless `size` is also given.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[int, Path] = {}

    filters = []
    if crop is not None:
        x0, y0, x1, y1 = crop
        w, h = max(2, x1 - x0), max(2, y1 - y0)
        filters.append(f"crop={w}:{h}:{x0}:{y0}")
    if size is not None:
        filters.append(f"scale={size[0]}:{size[1]}:flags=lanczos")

    for idx in frame_indices:
        dest = out_dir / f"{prefix}{idx:06d}.jpg"
        cmd = ["ffmpeg", "-v", "error",
               "-ss", f"{idx / info.fps:.4f}", "-i", str(info.path),
               "-frames:v", "1", "-q:v", str(quality)]
        if filters:
            cmd += ["-vf", ",".join(filters)]
        cmd += ["-y", str(dest)]
        subprocess.run(cmd, check=True)
        written[idx] = dest

    return written


def extract_range(info: VideoInfo, start_frame: int, n_frames: int,
                  out_dir: Path, prefix: str = "f", quality: int = 2,
                  crop: tuple[int, int, int, int] | None = None
                  ) -> dict[int, Path]:
    """Pull a contiguous run of frames in a single decode.

    Checkpoint windows are always contiguous, so this replaces one seek per
    frame with one seek per window -- roughly 5x fewer ffmpeg invocations
    across a full batch, and each avoids re-seeking into a VP9 stream.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    start_frame = max(0, start_frame)

    cmd = ["ffmpeg", "-v", "error",
           "-ss", f"{start_frame / info.fps:.4f}", "-i", str(info.path),
           "-frames:v", str(n_frames), "-q:v", str(quality)]
    if crop is not None:
        x0, y0, x1, y1 = crop
        cmd += ["-vf", f"crop={max(2, x1-x0)}:{max(2, y1-y0)}:{x0}:{y0}"]
    cmd += ["-start_number", str(start_frame), "-y",
            str(out_dir / f"{prefix}%06d.jpg")]
    subprocess.run(cmd, check=True)

    written = {}
    for i in range(start_frame, start_frame + n_frames):
        path = out_dir / f"{prefix}{i:06d}.jpg"
        if path.exists():
            written[i] = path
    return written


def extract_audio(info: VideoInfo, dest: Path, sample_rate: int = 44100) -> Path:
    """Decode the audio track to mono WAV."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(info.path),
         "-ac", "1", "-ar", str(sample_rate), "-vn", "-y", str(dest)],
        check=True,
    )
    return dest

# Two frames count as the same picture when their 99.9th-percentile absolute
# difference is under this. JPEG ringing on a hard edge is the noise it has to
# survive, which is why it is not smaller.
DUP_MAX_DIFF = 12.0


def duplicate_factor(paths: list[Path]) -> float:
    """How many playback frames each distinct frame occupies.

    Retimed footage of this kind is made by repeating frames, not by
    interpolating new ones, so the slowdown is legible in the pixels:
    consecutive frames are either near-identical or plainly different. The
    median length of a run of identical frames is the factor.

    Compare a high percentile, not the mean. A repeated frame is identical
    *everywhere*; a distinct frame differs *somewhere*. Averaging over the
    whole frame divides that "somewhere" by however much of the shot is static
    sky, so the statistic reports framing as much as retiming. That session
    follows this repo's own framing rule (framing.py: over half the frame must
    be empty sky to hold the toss), which is exactly what starves the mean.

    The means overlap outright -- no threshold on them can separate the two --
    while the percentiles leave a gap from 3 to 42 with nothing in it. Hence
    DUP_MAX_DIFF below.
    """
    import cv2

    imgs = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        imgs.append(cv2.resize(im, (160, 160)).astype(np.float32))
    if len(imgs) < 8:
        return 1.0

    runs, cur = [], 1
    for a, b in zip(imgs, imgs[1:]):
        if float(np.percentile(np.abs(b - a), 99.9)) < DUP_MAX_DIFF:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    # Median, not mean: a freeze hold is one enormous run and would drag any
    # average with it, while leaving the median untouched.
    return float(np.median(runs)) if runs else 1.0
