#!/usr/bin/env python3
"""Does a new version install over the old one and keep the sessions?

    python3 upgrade_test.py SIGNED_DIR CLIP

SIGNED_DIR is what test_sign.sh leaves: a.apk and b.apk, two builds with one
key, and other.apk with another. In a rooted emulator (google_apis image): the
first build analyses CLIP as a player would, by touch; then other.apk has to be
refused and b.apk has to install over it, with every saved file as it was and
the session still opening. These are release builds, so nothing here can use
the instrumented tests, which only ever see the debug one.
"""
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

APP = "tennis.app"
HOME = f"/data/data/{APP}"


def adb(*args, ok=True) -> str:
    r = subprocess.run(["adb", *map(str, args)], capture_output=True, text=True)
    if ok and r.returncode:
        raise SystemExit(f"adb {' '.join(map(str, args))}: {r.stdout}{r.stderr}")
    return r.stdout + r.stderr


def screen() -> list[tuple[str, int, int]]:
    """Every text on screen and where to touch it. Empty while something moves."""
    adb("shell", "rm -f /sdcard/w.xml; uiautomator dump /sdcard/w.xml", ok=False)
    xml = adb("shell", "cat /sdcard/w.xml", ok=False)
    out = []
    try:
        for n in ET.fromstring(xml[xml.index("<?xml"):]).iter("node"):
            x0, y0, x1, y1 = map(int, re.findall(r"-?\d+", n.get("bounds")))
            if n.get("text"):
                out.append((n.get("text"), (x0 + x1) // 2, (y0 + y1) // 2))
    except (ValueError, ET.ParseError):
        pass
    return out


def find(text: str, seconds: int = 40, never: str = "") -> tuple[int, int]:
    """Where [text] is on screen, looking until it is. Gives up at once if [never] shows up."""
    end, seen, up = time.time() + seconds, [], True
    w, h = map(int, re.findall(r"(\d+)x(\d+)", adb("shell", "wm size"))[-1])
    while time.time() < end:
        now = screen()
        seen = now or seen
        for t, x, y in now:
            if t.startswith(text):
                return x, y
        if any(t == never for t, _, _ in now):
            break
        if now:      # further down, then back up, like anyone would
            a, b = (h * 3 // 4, h // 3) if up else (h // 3, h * 3 // 4)
            adb("shell", f"input swipe {w // 2} {a} {w // 2} {b} 300")
            up = not up
        time.sleep(1)
    log = adb("logcat", "-d", "-v", "brief", "-s", "AnalyseService:*", "Analysis:*", "Jobs:*", "AndroidRuntime:E", ok=False)
    raise SystemExit(f"never saw {text!r}; on screen: {[t for t, _, _ in seen]}\n{log[-6000:]}")


def tap(text: str) -> None:
    x, y = find(text)
    adb("shell", f"input tap {x} {y}")


def version() -> int:
    return int(re.search(r"versionCode=(\d+)", adb("shell", f"dumpsys package {APP}")).group(1))


def saved() -> dict[str, str]:
    rows = adb("shell", f"cd {HOME}/files/sessions && find . -type f -exec sha256sum {{}} +").split("\n")
    return dict(reversed(r.split(None, 1)) for r in rows if r.strip())


def main() -> int:
    signed, clip = Path(sys.argv[1]), sys.argv[2]
    adb("root")
    adb("wait-for-device")
    adb("shell", "settings put global hide_error_dialogs 1")
    adb("uninstall", APP, ok=False)
    adb("install", "-g", signed / "a.apk")
    first = version()
    adb("push", clip, "/data/local/tmp/clip.mp4")
    adb("shell", f"cp /data/local/tmp/clip.mp4 {HOME}/cache/clip.mp4 && "
                 f"chown $(stat -c %u:%g {HOME}) {HOME}/cache/clip.mp4")
    adb("shell", f"am start -W -n {APP}/.MainActivity -a android.intent.action.SEND -t video/mp4 "
                 f"--eu android.intent.extra.STREAM file://{HOME}/cache/clip.mp4")
    tap("From the side")
    tap("Find my serves")
    find("1 serve, from the side", 600, never="OK")      # the button under what went wrong
    before = saved()
    assert any(f.endswith("session.json") for f in before) and len(before) > 10, before
    print(f"version {first}: one session saved, {len(before)} files")

    said = adb("install", "-r", signed / "other.apk", ok=False)
    assert "INSTALL_FAILED_UPDATE_INCOMPATIBLE" in said, said
    assert version() == first and saved() == before
    print("another key: refused, nothing touched")

    said = adb("install", "-r", signed / "b.apk")
    assert "Success" in said, said
    assert version() > first, version()
    assert saved() == before, "the saved sessions changed"
    adb("shell", f"am start -W -n {APP}/.MainActivity")
    tap("1 serve, from the side")
    find("Tap one to see its four moments")
    print(f"version {version()}: installed over {first}, all {len(before)} files as they were, and the session opens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
