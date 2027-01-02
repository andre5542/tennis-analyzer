package tennis.app.pipeline

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import tennis.app.audio.ClipAudio
import tennis.app.ml.PosePass
import tennis.app.ml.PoseRunner
import tennis.app.store.MetricRow
import tennis.app.store.Serve
import tennis.app.store.Session
import tennis.app.store.SessionStore
import tennis.app.store.Setup
import tennis.app.ui.Words
import tennis.app.video.Clip
import tennis.app.video.FootageCheck
import tennis.engine.capture.Stance
import tennis.engine.crop.Crop
import tennis.engine.crop.CropBox
import tennis.engine.events.Events
import tennis.engine.events.Timing
import tennis.engine.metrics.Metrics
import tennis.engine.pose.Landmark
import tennis.engine.pose.Legs
import tennis.engine.pose.PoseTrack
import tennis.engine.pose.Readings
import tennis.engine.pose.Stature
import tennis.engine.segment.Candidates
import tennis.engine.segment.ServeCandidate
import tennis.engine.session.MetricsCsv
import tennis.engine.session.SavedWork
import tennis.engine.session.ServesCsv
import tennis.engine.session.TossCsv
import tennis.engine.toss.Toss
import tennis.engine.video.Footage
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * `analyse.py` on the phone: one clip in, one session folder out.
 *
 * Sound finds where serves may be, pose decides which are, the checkpoint rules find the four
 * moments of each, and the pictures are cut out around the player. A clip with no sound finds its
 * serves from pose alone, as the desktop does.
 *
 * With a [keep] folder, what is slow to read is saved there as it goes, and an analysis of the same
 * video that was stopped goes on from it, to the same result. [saved] is called after each piece.
 */
class Analysis(private val context: Context, private val store: SessionStore, private val keep: File? = null,
               private val saved: () -> Unit = {}) {
    enum class Stage(val label: String) {
        OPEN("Opening the video"),
        LISTEN("Listening for serves"),
        WATCH("Watching each serve"),
        TOSS("Following the ball"),
        PICTURES("Saving the pictures"),
    }

    class Cancelled : Exception()

    /** The clip was read, but holds nothing to show. The message is for the player. */
    class NothingFound(message: String, val rejected: List<Pair<Double, String>>) : Exception(message)

    private var work: SavedWork? = null

    /** Whether anything a stopped analysis had read was used again. */
    val resumed get() = (work?.used ?: 0) > 0

    /** Throws away what was saved of this one: it is finished, or not wanted any more. */
    fun forget() { work?.forget() }

    /**
     * What was read belongs to this very video, angle and hand, and to this build of the app: another
     * one may read differently.
     */
    private fun workOf(clip: Clip, setup: Setup): SavedWork? {
        if (keep == null) return null
        SavedWork.prune(keep, KEEP_DAYS)
        val what = "${clip.fingerprint} ${setup.angle} ${if (setup.rightHanded) "right" else "left"}"
        val build = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val name = MessageDigest.getInstance("SHA-256").digest(what.toByteArray()).take(8).joinToString("") { "%02x".format(Locale.ROOT, it) }
        return SavedWork(File(keep, name), "$what $ALGO_VERSION $build", saved)
    }

    fun run(
        uri: Uri,
        id: String,
        title: String,
        recordedAt: Long,
        setup: Setup,
        cancelled: () -> Boolean = { false },
        progress: (Stage, Float) -> Unit = { _, _ -> },
    ): Session {
        val check = { if (cancelled()) throw Cancelled() }
        progress(Stage.OPEN, 0f)
        val clip = Clip(context, uri)
        val work = workOf(clip, setup).also { this.work = it }
        val rh = setup.rightHanded
        val fps = clip.fps
        val footage = FootageCheck.check(context, uri, clip, check)
        Log.i("Analysis", "$title: %.2f fps, slowed %.1f, unsteady %s, moved at %s".format(footage.fps, footage.slowed, footage.unsteady, footage.movedAt))
        val about = Words.footage(footage)
        // Slow motion looks like nobody swinging, so the reason belongs with the empty result.
        fun nothing(message: String, rejected: List<Pair<Double, String>>) =
            NothingFound((listOf(message) + if (footage.slowed > 1 || footage.unsteady) about else emptyList()).joinToString("\n\n"), rejected)

        PosePass(clip, work) { PoseRunner(context, PoseRunner.modelFor(setup.angle)) }.use { pose ->
            val candidates: List<ServeCandidate>
            if (clip.hasAudio) {
                progress(Stage.LISTEN, 0f)
                val heard = try { ClipAudio.listen(clip, cancelled) } catch (e: InterruptedException) { throw Cancelled() }
                candidates = Candidates.fromAudio(heard.transients, fps).filter { it.frame in 0 until clip.frameCount }
            } else {
                var done = 0
                val track = pose.wholeClip {
                    check()
                    progress(Stage.LISTEN, ++done / (2f * clip.frameCount))
                }
                candidates = Candidates.fromPose(track, clip.height, rh)
            }
            check()
            if (candidates.isEmpty()) throw nothing(
                if (clip.hasAudio) "No ball strikes were heard in this video."
                else "This video has no sound, and nobody swings overhead in it.", emptyList())

            val before = (BEFORE_S * fps).toInt()
            val total = ((BEFORE_S + AFTER_S) * fps).toInt()
            val kept = ArrayList<Triple<ServeCandidate, PoseTrack, Events.ServeEvents>>()
            val rejected = ArrayList<Pair<Double, String>>()
            val readings = ArrayList<List<Map<String, Double>>>()
            var third = 0
            val first = candidates.mapIndexed { i, c -> pose.piece("serve-%03d".format(Locale.ROOT, c.index)) {
                var tick = 0
                pose.window(c.index, max(0, c.frame - before), total) {
                    check()
                    progress(Stage.WATCH, FIRST * (i + min(1f, ++tick / (2f * total))) / candidates.size)
                }?.let(Legs::mend)      // after PosePass has kept the raw reading
            } }
            // Which picture is contact. A silent clip's candidates are contact itself: no sound had to travel.
            val delay = if (clip.hasAudio) delay(clip, candidates.zip(first), footage, rh, check) else null
            val contact = candidates.associateWith { c ->
                if (delay == null) c.frame else Math.rint(clip.index.placeAt(c.time - delay.seconds)).toInt()
            }
            if (delay != null) Log.i("Analysis", "$title: the sound comes %.0f ms after the strike, by the ball on ${delay.serves} of ${delay.of} tosses".format(delay.seconds * 1000))
            candidates.forEachIndexed { i, c -> pose.piece("again-%03d".format(Locale.ROOT, c.index)) {
                check()
                progress(Stage.WATCH, FIRST + (1 - FIRST) * i / candidates.size)
                val track = first[i]
                val at = contact.getValue(c)
                val ev = track?.let { Events.detect(it, at, rightHanded = rh, audioOffset = 0) }
                if (track == null || ev == null) rejected.add(c.time to "no-frames")
                else if (ev.rejected.isNotEmpty()) rejected.add(c.time to ev.rejected)
                else {
                    // Read again, and a third time if the two disagree: see `Readings`.
                    val whole = arrayListOf(track to ev)
                    val values = arrayListOf(Metrics.serve(track, ev, rh))
                    for (k in Readings.OPENS_S.indices) {
                        if (k > 0 && !Readings.disagree(values.first(), values.last())) break
                        third += k
                        val (from, count) = Readings.window(ev.contact, fps, k)
                        val part = pose.window(c.index, from, count, again = track, tick = check) ?: break
                        val other = Readings.splice(track, Legs.mend(part))
                        val e = Events.detect(other, at, rightHanded = rh, audioOffset = 0)
                        val v = Metrics.serve(other, e, rh)
                        if (v.isNotEmpty()) { whole.add(other to e); values.add(v) }
                    }
                    val (best, moments) = whole[Readings.central(values)]
                    kept.add(Triple(c, best, moments))
                    readings.add(values)
                }
            } }
            val margins = Readings.margins(readings)
            Log.i("Analysis", "$title: ${kept.size} serves read again, $third a third time; margins " +
                margins.entries.joinToString { "${it.key} %.3f".format(it.value) })
            if (kept.isEmpty()) throw nothing(
                "${candidates.size} possible serves were checked, and none held up as a serve.", rejected)

            val began = System.nanoTime()
            val seen = kept.mapIndexedNotNull { i, (c, track, ev) ->
                progress(Stage.TOSS, i.toFloat() / kept.size)
                val name = "toss-%03d".format(Locale.ROOT, c.index)
                check()
                work?.toss(name) ?: TossPass.look(clip, c.index, track, ev, rh, check)?.also { work?.save(name, it) }
            }
            if (work != null) Log.i("Analysis", "$title: ${work.used} pieces from before, ${work.refused} of no use")
            val bodyScale = Stature.scale(kept.map { (_, track, ev) -> Stature.bodyPx(track, ev.contact) }, setup.heightM)
            val tosses = Toss.resolve(seen, fps, footage.slowed, bodyScale)
            // Gravity is the ruler, and slow motion bends it.
            val metres = footage.slowed < 1.2 && Toss.believable(tosses, seen)
            val netward = Toss.netward(kept.map { (_, track, ev) -> track to ev.contact }, rh)
            val byServe = tosses.results.associate { it.serve to Toss.values(it, metres, setup.angle, netward) }
            Log.i("Analysis", "$title: toss in ${(System.nanoTime() - began) / 1_000_000} ms, scale ${tosses.scale}, by height $bodyScale, torso ${Toss.torsoM(tosses, seen)} m, net $netward, " +
                tosses.results.joinToString { "${it.serve} ${it.rejected.ifEmpty { "%.2f m, %.2f".format(it.apexHeightM, it.xAtContact) }} ${tosses.detectors[it.serve]}" })

            val dir = store.dir(id).apply { mkdirs() }
            val stills = ArrayList<ServesCsv.Still>()
            val serves = kept.mapIndexed { i, (c, track, ev) ->
                check()
                progress(Stage.PICTURES, i.toFloat() / kept.size)
                cut(clip, dir, id, c, track, ev, Metrics.serve(track, ev, rh) + byServe[c.index].orEmpty(), stills)
            }
            val rows = Metrics.summarise(serves.map { it.values }, setup.angle, margins)
            File(dir, "serves.csv").writeText(ServesCsv.serves(candidates))
            File(dir, "checkpoints.csv").writeText(ServesCsv.checkpoints(stills))
            File(dir, "metrics.csv").writeText(MetricsCsv.write(rows))
            File(dir, "toss.csv").writeText(TossCsv.write(tosses, TossCsv.flag(tosses, Toss.torsoM(tosses, seen), metres)))

            val session = Session(
                id, title, recordedAt, setup, fps, clip.width, clip.height, clip.frameCount, ALGO_VERSION,
                if (clip.hasAudio) "sound" else "pose", serves, rejected,
                rows.map { MetricRow(it.id, it.name, it.unit, it.median, it.iqr, it.min, it.max, it.n, it.reading) },
                about + listOfNotNull(delay?.takeIf { footage.slowed < 1.2 }?.let(Words::timing)) + Words.toss(kept.size, tosses, metres),
                Stance.typical(kept.mapNotNull { (_, track, _) -> Stance.of(track, clip.width, clip.height) }),
                margins = margins,
                roughMetres = tosses.byHeight,
            )
            store.save(session)
            work?.forget()
            Log.i("Analysis", "$title: ${pose.timing()}")
            progress(Stage.PICTURES, 1f)
            return session
        }
    }

    /** How long after the strike its sound is in this video, by the ball: see [Timing]. */
    private fun delay(clip: Clip, read: List<Pair<ServeCandidate, PoseTrack?>>, footage: Footage, rh: Boolean, check: () -> Unit): Timing.Delay {
        // Slow motion bends the ball's fall, and it is not the sound's own speed either.
        if (footage.slowed >= 1.2) return Timing.Delay(Timing.DEFAULT_S)
        work?.ends("timing")?.let { return Timing.agree(it, clip.fps) }
        // Whatever looks like a serve a little before its sound. A bounced ball does not.
        val serves = read.filter { (c, track) ->
            track != null && Events.detect(track, c.frame, rightHanded = rh).rejected.let { it.isEmpty() || it.startsWith("contact-not-visible") }
        }
        val ends = Timing.spread(serves.size).mapNotNull { i ->
            check()
            val (c, track) = serves[i]
            val heard = clip.index.placeAt(c.time)
            TossPass.struck(clip, track!!, heard, rh, check)?.let { heard to it.frame }
        }
        work?.saveEnds("timing", ends)
        return Timing.agree(ends, clip.fps)
    }

    /** One serve's pictures: a strip from the wind-up to the follow-through, cropped to the player. */
    private fun cut(clip: Clip, dir: File, id: String, c: ServeCandidate, track: PoseTrack,
                    ev: Events.ServeEvents, values: Map<String, Double>, stills: MutableList<ServesCsv.Still>): Serve {
        val ordered = ev.ordered()
        val box = Crop.compute(track, clip.width, clip.height, frames = ordered.map { it.second })
        val from = max(track.startFrame, ordered.minOf { it.second } - (STRIP_PAD_S * clip.fps).roundToInt())
        val to = min(track.startFrame + track.nFrames - 1, ordered.maxOf { it.second } + (STRIP_PAD_S * clip.fps).roundToInt())
        // At most 30 pictures a second, but always the checkpoints themselves.
        val step = max(1, (clip.fps / 30).roundToInt())
        val named = ordered.associate { (name, f) -> f to name }
        val wanted = (from..to).filter { (it - ev.contact) % step == 0 || it in named }.toSet()

        val out = File(dir, "strip/serve%03d".format(c.index)).apply { mkdirs() }
        val pixels = IntArray(box.width * box.height)
        val scale = min(1f, STRIP_H.toFloat() / box.height)
        val w = (box.width * scale).roundToInt()
        val h = (box.height * scale).roundToInt()
        val saved = ArrayList<Int>()
        clip.decode(from, to - from + 1) { frame, f ->
            if (frame !in wanted) return@decode
            f.argb(box.x0, box.y0, box.width, box.height, pixels)
            val full = Bitmap.createBitmap(pixels, box.width, box.height, Bitmap.Config.ARGB_8888)
            val small = if (scale < 1f) Bitmap.createScaledBitmap(full, w, h, true) else full
            FileOutputStream(File(out, "%06d.jpg".format(frame))).use { small.compress(Bitmap.CompressFormat.JPEG, 85, it) }
            if (small !== full) small.recycle()
            full.recycle()
            saved.add(frame)
        }
        for ((name, f) in ordered) if (f in saved) stills.add(
            ServesCsv.Still(c.index, name, f, true, "$id/strip/serve%03d/%06d.jpg".format(c.index, f),
                listOf(box.x0, box.y0, box.x1, box.y1), ev.peakSpeed))
        return Serve(c.index, c.time, ev.frames.toMap(), values, ev.peakSpeed, w, h, saved,
            saved.associateWith { points(track, it - track.startFrame, box, scale) })
    }

    private fun points(track: PoseTrack, t: Int, box: CropBox, scale: Float) = FloatArray(Landmark.COUNT * 2) { k ->
        val v = track.xy[t][k / 2][k % 2]
        if (v.isFinite()) ((v - if (k % 2 == 0) box.x0 else box.y0) * scale).toFloat() else Float.NaN
    }

    companion object {
        /** Bump when a change moves numbers, so history never compares across it (invariant 8). */
        // 2: the pose crop holds the hand at contact (MotionRoi.PAD). 3: the moving ball is no longer
        // seen half a picture late (BallPixels.moved). 4: a larger pose model from behind. 5: contact
        // is timed by the ball, not by a fixed delay (Timing), and the racket drop hangs on it.
        // 6: the legs no longer change places when the player turns with both feet down (Legs).
        const val ALGO_VERSION = 6

        const val BEFORE_S = 2.5
        // The desktop keeps 5 s after contact, for hand signals this app does not read. Everything
        // measured here closes by 0.5 s after (Metrics' knee bend), and pose is the slow part.
        const val AFTER_S = 1.0
        /** Of the watching, the share that goes into the first reading of each serve. */
        private const val FIRST = 0.7f
        const val STRIP_PAD_S = 0.3
        const val STRIP_H = 720

        /** How long the work of a stopped analysis waits for someone to come back to it. */
        private const val KEEP_DAYS = 7
    }
}
