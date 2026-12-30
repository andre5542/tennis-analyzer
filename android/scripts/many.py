"""many.py APK CLIP TIMES: analyse CLIP again and again by touch, and print the log of each failure."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import upgrade_test as u
apk, clip, times = sys.argv[1], sys.argv[2], int(sys.argv[3])
u.adb("root"); u.adb("wait-for-device")
u.adb("shell", "settings put global hide_error_dialogs 1")
u.adb("install", "-g", apk)
u.adb("push", clip, "/data/local/tmp/clip.mp4")
bad = 0
for n in range(times):
    u.adb("logcat", "-c", ok=False)
    u.adb("shell", f"am force-stop {u.APP}; rm -rf {u.HOME}/files/*; cp /data/local/tmp/clip.mp4 {u.HOME}/cache/clip.mp4 && chown $(stat -c %u:%g {u.HOME}) {u.HOME}/cache/clip.mp4")
    u.adb("shell", f"am start -W -n {u.APP}/.MainActivity -a android.intent.action.SEND -t video/mp4 --eu android.intent.extra.STREAM file://{u.HOME}/cache/clip.mp4")
    t = time.time()
    try:
        u.tap("From the side"); u.tap("Find my serves"); u.find("1 serve, from the side", 300, never="OK")
        print(f"## {n}: fine, {time.time() - t:.0f} s", flush=True)
    except SystemExit as e:
        bad += 1
        print(f"## {n}: FAILED after {time.time() - t:.0f} s: {e}", flush=True)
        print(u.adb("logcat", "-d", ok=False)[-14000:], flush=True)
print(f"## {bad} of {times} failed")
