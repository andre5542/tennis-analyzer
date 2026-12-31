"""The release build as a player uses it. Temporary."""
import json, re, sys, time
from upgrade_test import adb, tap, find, version, screen, APP, HOME

what, d = sys.argv[1], sys.argv[2]
T0 = time.time()
def say(*a): print(f"## {time.time()-T0:6.0f}s", *a, flush=True)
def sh(c, ok=False): return adb("shell", c, ok=ok).replace("\r", "")
def log(): return adb("logcat", "-d", "-v", "brief", "-s", "AnalyseService:*", "Analysis:*", "Jobs:*", "AndroidRuntime:E", "ActivityManager:W", ok=False)
def fail(m): say("FAILED", m, [t for t, _, _ in screen()], notes(), queue()); print(log()[-9000:]); raise SystemExit(1)
def notes():
    t = sh("dumpsys notification --noredact")
    return re.findall(rf"NotificationRecord\(\S+ pkg={re.escape(APP)}.*?android\.title=String \((.*?)\).*?android\.text=String \((.*?)\)\n", t, re.S)
def queue(): return [(r["title"], r["tries"]) for r in json.loads(sh(f"cat {HOME}/files/work/queue.json 2>/dev/null") or "[]")]
def sessions():
    out = {}
    for f in sh(f"ls {HOME}/files/sessions/*/session.json 2>/dev/null").split():
        if not f.startswith("/"): continue
        s = json.loads(sh(f"cat {f}")); out.setdefault(s["title"], []).append((s["setup"]["angle"] if "setup" in s else s.get("angle"), len(s["serves"]), len(s["metrics"])))
    return out
def until(m, secs, f):
    end = time.time() + secs
    while time.time() < end:
        if f(): say("ok:", m); return
        if not alive_ok(): fail("app crashed while waiting for: " + m)
        time.sleep(2)
    fail("never: " + m)
def alive_ok(): return "FATAL EXCEPTION" not in adb("logcat", "-d", "-s", "AndroidRuntime:E", ok=False).replace("com.android", "") or f"Process: {APP}" not in adb("logcat", "-d", "-s", "AndroidRuntime:E", ok=False)
def pid(): return sh(f"pidof {APP}").strip()
def openapp(): sh(f"am start -W -n {APP}/.MainActivity")
def install(apk, *f):
    r = adb("install", *f, f"{d}/{apk}"); assert "Success" in r, r; say("installed", apk, version())
def gallery(*names):
    sh("mkdir -p /sdcard/Movies")
    for n in names: adb("push", f"{d}/{n}", f"/sdcard/Movies/{n}")
    sh("content call --uri content://media --method scan_volume --arg external_primary"); time.sleep(3)
def media_id(n): return re.search(r"_id=(\d+)", sh(f"content query --uri content://media/external/video/media --projection _id:_display_name --where \"_display_name='{n}'\"")).group(1)
def pick(n):
    openapp(); time.sleep(2)
    for _ in range(4):
        now = {t: (x, y) for t, x, y in screen()}
        if "Analyse a video" in now: break
        if "Back" in now: sh("input tap %d %d" % now["Back"])
        time.sleep(1)
    tap("Analyse a video"); time.sleep(2); tap(n); find("Where was the camera?")
def share(n):
    u = f"content://media/external/video/media/{media_id(n)}"
    say(sh(f"su 2000 am start -W -n {APP}/.MainActivity -a android.intent.action.SEND -d {u} -t video/mp4 --eu android.intent.extra.STREAM {u} --grant-read-uri-permission").strip().split("\n")[0]); find("Where was the camera?"); find(n)
def start(angle="From the side"): tap(angle); tap("Find my serves"); time.sleep(3)
def progress(): return [t for t, _, _ in screen()]

for _ in range(10):
    adb("root", ok=False); time.sleep(3); adb("wait-for-device")
    if sh("id -u").strip() == "0": break
sh("settings put global hide_error_dialogs 1"); sh("settings put system screen_off_timeout 1800000")
say("Android", sh("getprop ro.build.version.release").strip(), "api", sh("getprop ro.build.version.sdk").strip(), "page", sh("getconf PAGE_SIZE").strip())

if what == "update":
    gallery("silent.mp4", "session.mp4", "rear.mp4"); install("old.apk", "-g")
    for n, a in (("silent.mp4", "From the side"), ("session.mp4", "From the side"), ("rear.mp4", "From behind")):
        pick(n); start(a); time.sleep(4)
        say("0.1.28:", n, "screen", progress()[:4], "notes", notes(), "queue", queue())
    print(log()[-5000:])
    if sessions() or "Analysis paused" not in str(notes()) or len(queue()) != 3: fail("0.1.28 did not fail the way it did on the phone")
    say("REPRODUCED with the published 0.1.28")
    adb("logcat", "-c")
    install("new.apk", "-r")
    openapp(); time.sleep(4); say("after the update:", progress()[:6], queue())
    until("all three videos analysed after the update", 1500, lambda: len(sessions()) == 3)
    say(sessions())
elif what == "next":
    gallery("silent.mp4", "session.mp4"); install("old.apk", "-g"); old = version()
    pick("silent.mp4"); start(); until("one session made by the old version", 600, lambda: len(sessions()) == 1)
    kept = sessions(); install("new.apk", "-r"); assert version() > old
    assert sessions() == kept, sessions(); openapp(); time.sleep(4); say("kept:", sessions(), progress()[:5])
    pick("session.mp4"); start(); sh("input keyevent KEYCODE_HOME"); time.sleep(3); sh("input keyevent KEYCODE_SLEEP")
    until("a second one, screen off", 900, lambda: len(sessions()) == 2)
    time.sleep(8); say("notes", notes())
    if "Your serves are ready" not in str(notes()): fail("no notice")
    sh("input keyevent KEYCODE_WAKEUP"); sh("wm dismiss-keyguard"); time.sleep(2); openapp(); time.sleep(6)
    say("opened:", progress()[:4], "notes", notes(), sessions())
    if "Your serves are ready" in str(notes()): fail("the notice is still there")
elif what == "diag":
    install("new.apk", "-g")
    adb("push", f"{d}/silent.mp4", "/data/local/tmp/clip.mp4")
    sh(f"cp /data/local/tmp/clip.mp4 {HOME}/cache/clip.mp4 && chown $(stat -c %u:%g {HOME}) {HOME}/cache/clip.mp4")
    say(sh("ps -A -o PID,NAME | grep -iE 'media|codec|c2'"))
    adb("logcat", "-c")
    sh(f"am start -W -n {APP}/.MainActivity -a android.intent.action.SEND -t video/mp4 --eu android.intent.extra.STREAM file://{HOME}/cache/clip.mp4")
    start(); time.sleep(40)
    say(progress()[:4], sessions())
    t = adb("logcat", "-d", "-v", "brief", ok=False)
    print("\n".join([l for l in t.split("\n") if re.search(r"^./[^(]*(codec|c2|goldfish|c2-service|MediaCodec|AnalyseS|DEBUG|BufferPool|mapper|allocator|gralloc|crash)", l, re.I) or "goldfish" in l][:400]))
    raise SystemExit(0)
elif what == "notice":
    gallery("silent.mp4")
    def raw(): return [l.strip()[:200] for l in sh("dumpsys notification --noredact").split("\n") if APP in l][:14]
    def act(): return [l.strip()[:150] for l in sh("dumpsys activity activities").split("\n") if APP in l and ("state=" in l or "Hist" in l or "Resumed" in l)][:4] + re.findall(r"state=\w+", sh(f"dumpsys activity a {APP}"))[:3]
    bad = 0
    for how in ("home", "home+sleep", "refused, then granted"):
        adb("uninstall", APP, ok=False); install("new.apk", *([] if how.startswith("refused") else ["-g"]))
        pick("silent.mp4"); start()
        if how.startswith("refused"):
            tap("Don"); sh(f"pm grant {APP} android.permission.POST_NOTIFICATIONS"); say("granted:", sh(f"dumpsys package {APP} | grep POST_NOTIF").split("\n")[-2:])
        sh("input keyevent KEYCODE_HOME"); time.sleep(3)
        if "sleep" in how: sh("input keyevent KEYCODE_SLEEP")
        say(how, act())
        until("analysed", 400, lambda: sessions()); 
        for k in range(3): time.sleep(2); say(how, k, "notes", notes())
        print(raw(), act()); bad += "Your serves are ready" not in str(notes())
        print(log()[-1500:])
        sh("input keyevent KEYCODE_WAKEUP"); sh("wm dismiss-keyguard"); time.sleep(2)
    raise SystemExit(bad)
elif what == "videos":
    want = [("silent.mp4", "From the side", 1, pick), ("rear.mp4", "From behind", 1, share), ("rotated.mp4", "From the side", 1, pick),
            ("hevc60.mp4", "From the side", 3, share), ("session.mp4", "From the side", 3, pick)]
    gallery(*[w[0] for w in want]); install("new.apk", "-g")
    for n, a, least, how in want:
        t = time.time(); how(n); start(a)
        until(f"{n} analysed ({how.__name__})", 1500, lambda: n in sessions())
        time.sleep(3); say(n, sessions()[n], f"{time.time()-t:.0f}s", progress()[:5])
        if sessions()[n][0][1] < least: fail(f"{n}: fewer serves than {least}")
else:
    gallery("silent.mp4", "session.mp4", "long.mp4"); install("new.apk")
    say("a. notifications refused, two in a row")
    pick("silent.mp4"); start()
    say(progress()[:4]); tap("Don"); time.sleep(1)
    share("session.mp4"); start(); say("queue", queue(), progress()[:6])
    if "Don’t allow" in progress(): tap("Don")
    until("both analysed, no notifications allowed", 1200, lambda: len(sessions()) == 2)
    assert not notes(), notes()
    sh(f"pm grant {APP} android.permission.POST_NOTIFICATIONS")
    say("b. a long one, off screen, screen off, dozing")
    pick("long.mp4"); start(); t = time.time()
    until("first serves saved", 400, lambda: int(sh(f"ls {HOME}/files/work/*/serve-* 2>/dev/null | wc -l") or 0) >= 2)
    say(re.findall(r"isForeground=\S+ foregroundId=\S+ types=\S+", sh(f"dumpsys activity services {APP}")))
    sh("input keyevent KEYCODE_HOME"); time.sleep(5); sh("input keyevent KEYCODE_SLEEP"); sh("dumpsys battery unplug"); say("doze:", sh("dumpsys deviceidle force-idle").strip())
    n0 = int(sh(f"ls {HOME}/files/work/*/serve-* | wc -l")); p = pid()
    until("goes on with the screen off", 600, lambda: int(sh(f"ls {HOME}/files/work/*/serve-* | wc -l")) >= n0 + 4)
    assert pid() == p and "Dozing" in sh("dumpsys power | grep mWakefulness") or "Asleep" in sh("dumpsys power | grep mWakefulness")
    say("c. the app is killed: the system or the player brings it back")
    sh(f"kill -9 {p}"); t1 = time.time()
    while time.time() - t1 < 90 and pid() in ("", p): time.sleep(2)
    say("back by itself after", round(time.time() - t1), "s, pid", pid(), "notes", notes(), "queue", queue())
    sh("dumpsys deviceidle unforce"); sh("dumpsys battery reset"); sh("input keyevent KEYCODE_WAKEUP"); sh("wm dismiss-keyguard"); time.sleep(3)
    sh(f"am force-stop {APP}"); time.sleep(3); openapp(); time.sleep(6)
    say("opened again:", progress()[:6], queue())
    sh("input keyevent KEYCODE_HOME"); time.sleep(3); sh("input keyevent KEYCODE_SLEEP")
    until("the long one is analysed", 2000, lambda: "long.mp4" in sessions())
    time.sleep(3); say(sessions(), f"{time.time()-t:.0f}s", "notes", notes())
    if "Your serves are ready" not in str(notes()): fail("nothing said it was ready")
    if "pieces from before" not in log(): fail("did not go on from the saved pieces")
    sh("input keyevent KEYCODE_WAKEUP"); sh("wm dismiss-keyguard"); openapp(); time.sleep(4); say(progress()[:5])
print(log()[-5000:]); say("ALL PASSED", what)
