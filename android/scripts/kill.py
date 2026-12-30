"""kill.py APK CLIP: analyse CLIP by touch, and kill the video decoder's process under it, one way a round."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import upgrade_test as u
apk, clip = sys.argv[1:3]
u.adb("root"); u.adb("wait-for-device")
u.adb("shell", "settings put global hide_error_dialogs 1")
u.adb("install", "-g", apk)
u.adb("push", clip, "/data/local/tmp/clip.mp4")
time.sleep(60)
print("##ps", u.adb("shell", "ps -A | grep -iE 'media|codec|c2|omx'"), flush=True)
for victim in ["none", "swcodec", "media.c2|c2@|goldfish.*c2", "mediaserver", "media.extractor|mediaextractor"]:
    u.adb("logcat", "-c", ok=False)
    u.adb("shell", f"am force-stop {u.APP}; rm -rf {u.HOME}/files/*; cp /data/local/tmp/clip.mp4 {u.HOME}/cache/clip.mp4 && chown $(stat -c %u:%g {u.HOME}) {u.HOME}/cache/clip.mp4")
    u.adb("shell", f"am start -W -n {u.APP}/.MainActivity -a android.intent.action.SEND -t video/mp4 --eu android.intent.extra.STREAM file://{u.HOME}/cache/clip.mp4")
    t = time.time()
    try:
        u.tap("From the side"); u.tap("Find my serves"); time.sleep(20)
        if victim != "none":
            print("##", victim, u.adb("shell", f"for p in $(ps -A -o PID,ARGS | grep -E '{victim}' | grep -v grep | awk '{{print $1}}'); do cat /proc/$p/cmdline; echo \" $p\"; kill -9 $p; done"), flush=True)
        u.find("1 serve, from the side", 240, never="OK")
        print(f"## {victim}: fine, {time.time() - t:.0f} s", flush=True)
    except SystemExit as e:
        print(f"## {victim}: FAILED after {time.time() - t:.0f} s: {e}", flush=True)
    print(u.adb("logcat", "-d", "-s", "AnalyseService:*", "Analysis:*", "MediaCodec:*", "CCodec:*", "DEBUG:*", ok=False)[-7000:], flush=True)
