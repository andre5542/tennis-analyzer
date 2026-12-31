import sys, time, re
from upgrade_test import adb, tap, find, version, saved, screen, APP, HOME
clip = sys.argv[1]
adb("root"); adb("wait-for-device")
adb("shell", "settings put global hide_error_dialogs 1")
def log(): return adb("logcat","-d","-v","brief","-s","AnalyseService:*","Analysis:*","Jobs:*","AndroidRuntime:E",ok=False)
def notes(): return re.findall(r"android\.(?:title|text)=String \((.*?)\)\n", adb("shell", "dumpsys notification --noredact"))
adb("install","-g","out/old-s.apk")
adb("push",clip,"/data/local/tmp/clip.mp4")
for n in ("one","two"):
    adb("shell", f"cp /data/local/tmp/clip.mp4 {HOME}/cache/{n}.mp4 && chown $(stat -c %u:%g {HOME}) {HOME}/cache/{n}.mp4")
for n in ("one","two"):
    adb("shell", f"am start -W -n {APP}/.MainActivity -a android.intent.action.SEND -t video/mp4 --eu android.intent.extra.STREAM file://{HOME}/cache/{n}.mp4")
    tap("From the side") if n=="one" else None
    tap("Find my serves")
    time.sleep(6)
    print("OLD", version(), n, [t for t,_,_ in screen()]); print("OLD notes", notes())
print("OLD queue", adb("shell", f"cat {HOME}/files/work/queue.json", ok=False))
print("OLD sessions", adb("shell", f"ls {HOME}/files/sessions", ok=False))
print(log())
adb("logcat","-c")
print(adb("install","-r","out/new-s.apk"))
adb("shell", f"am start -W -n {APP}/.MainActivity")
end=time.time()+900
while time.time()<end:
    n=adb("shell", f"ls {HOME}/files/sessions/*/session.json 2>/dev/null | wc -l", ok=False).strip()
    if n=="2": break
    time.sleep(3)
time.sleep(3)
print("NEW", version(), "sessions", n, [t for t,_,_ in screen()]); print("NEW notes", notes())
print("NEW queue", adb("shell", f"cat {HOME}/files/work/queue.json", ok=False))
print(log())
assert n=="2"
