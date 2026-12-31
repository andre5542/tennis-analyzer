package tennis.app.pipeline

import tennis.app.video.Clip
import tennis.engine.events.Events
import tennis.engine.events.Timing
import tennis.engine.pose.PoseTrack
import tennis.engine.toss.BallPixels
import tennis.engine.toss.Toss
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.max

/** The frames before one contact, read again for the ball: one decode for every detector. */
object TossPass {
    /** Pictures held at once. Colour takes longer than everything else here, so it runs beside it. */
    private const val IN_HAND = 3

    /** Every coloured blob, everything that moved, and how many pictures they came from. */
    private class Seen(val coloured: List<BallPixels.Blob>, val movers: List<BallPixels.Blob>, val read: Int)

    private fun read(clip: Clip, start: Int, n: Int, rows: Int, stop: () -> Unit): Seen {
        val w = clip.width
        val free = ArrayBlockingQueue<IntArray>(IN_HAND).apply { repeat(IN_HAND) { add(IntArray(w * rows)) } }
        val pool = Executors.newFixedThreadPool(IN_HAND - 1)
        val coloured = ArrayList<Future<List<BallPixels.Blob>>>()
        // Grey copies of the last three pictures, oldest first.
        val grey = ArrayDeque(List(3) { IntArray(w * rows) })
        var read = 0
        val movers = ArrayList<BallPixels.Blob>()
        try {
            clip.decode(start, n) { frame, f ->
                stop()
                val px = free.take()
                f.argb(0, 0, w, rows, px)
                grey.addLast(BallPixels.gray(px, grey.removeFirst()))
                coloured += pool.submit(Callable { try { BallPixels.coloured(frame, px, w, rows) } finally { free.add(px) } })
                if (++read > 2) movers += BallPixels.movers(frame - 1, grey[0], grey[1], grey[2], w, rows)
            }
            return Seen(coloured.flatMap { it.get() }, movers, read)
        } finally {
            pool.shutdown()
        }
    }

    /** One picture's best by [BallPixels.Blob.score], the first of them on a tie. */
    private fun best(blobs: List<BallPixels.Blob>, n: Int) =
        blobs.groupBy { it.frame }.mapValues { (_, b) -> b.sortedByDescending { it.score }.take(n) }

    /** `toss.py`'s loop. */
    fun look(clip: Clip, serve: Int, track: PoseTrack, ev: Events.ServeEvents, rightHanded: Boolean, stop: () -> Unit): Toss.Seen? {
        val body = Toss.body(track, ev.contact, rightHanded) ?: return null
        // Under the shoulders are the court, the basket and every loose ball.
        val rows = body.shoulderY.toInt().coerceIn(0, clip.height)
        if (rows < 8) return null
        val start = max(0, ev.contact - (Toss.BEFORE_S * clip.fps).toInt())
        val seen = read(clip, start, ev.contact - start + 3, rows, stop)
        val (plain, moving) = Toss.coloured(seen.coloured, seen.read)
        return Toss.Seen(serve, ev.contact, body.torso, body.midline, linkedMapOf(
            "motion" to Toss.cleaned(Toss.track(best(seen.movers, 1).values.flatten()), clip.fps),
            "colour" to Toss.cleaned(plain, clip.fps),
            "colour-still" to Toss.cleaned(moving, clip.fps),
        ))
    }

    /** The last picture before this serve's strike, by the ball; [heard] is where its sound came. */
    fun struck(clip: Clip, track: PoseTrack, heard: Double, rightHanded: Boolean, stop: () -> Unit): Timing.End? {
        val w = Timing.window(track, heard, rightHanded) ?: return null
        val seen = read(clip, w.first, w.last - w.first, w.rows.coerceAtMost(clip.height), stop)
        val ways = listOf(seen.coloured, seen.movers).map { best(it, Timing.MAX_SIGHTINGS) }
        val sightings = (w.first until w.last).map { f -> ways.flatMap { it[f].orEmpty() }.map { doubleArrayOf(it.x, it.y) } }
        return Timing.tossEnd(sightings, w.first, clip.fps, w.hand, w.torso, clip.height)
    }
}
