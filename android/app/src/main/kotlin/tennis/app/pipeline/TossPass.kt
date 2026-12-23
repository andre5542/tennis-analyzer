package tennis.app.pipeline

import tennis.app.video.Clip
import tennis.engine.events.Events
import tennis.engine.pose.PoseTrack
import tennis.engine.toss.BallPixels
import tennis.engine.toss.Toss
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.max

/** The frames before one contact, read again for the ball: `toss.py`'s loop, one decode for every detector. */
object TossPass {
    /** Pictures held at once. Colour takes longer than everything else here, so it runs beside it. */
    private const val IN_HAND = 3

    fun look(clip: Clip, serve: Int, track: PoseTrack, ev: Events.ServeEvents, rightHanded: Boolean, stop: () -> Unit): Toss.Seen? {
        val body = Toss.body(track, ev.contact, rightHanded) ?: return null
        // Under the shoulders are the court, the basket and every loose ball.
        val rows = body.shoulderY.toInt().coerceIn(0, clip.height)
        if (rows < 8) return null
        val start = max(0, ev.contact - (Toss.BEFORE_S * clip.fps).toInt())
        val n = ev.contact - start + 3
        val w = clip.width
        val free = ArrayBlockingQueue<IntArray>(IN_HAND).apply { repeat(IN_HAND) { add(IntArray(w * rows)) } }
        val pool = Executors.newFixedThreadPool(IN_HAND - 1)
        val coloured = ArrayList<Future<List<BallPixels.Blob>>>()
        // Grey copies of the last three pictures, oldest first.
        val grey = ArrayDeque(List(3) { IntArray(w * rows) })
        var read = 0
        val moved = ArrayList<BallPixels.Blob>()
        val (plain, moving) = try {
            clip.decode(start, n) { frame, f ->
                stop()
                val px = free.take()
                f.argb(0, 0, w, rows, px)
                grey.addLast(BallPixels.gray(px, grey.removeFirst()))
                coloured += pool.submit(Callable { try { BallPixels.coloured(frame, px, w, rows) } finally { free.add(px) } })
                if (++read > 2) BallPixels.moved(frame - 1, grey[0], grey[1], grey[2], w, rows)?.let(moved::add)
            }
            Toss.coloured(coloured.flatMap { it.get() }, read)
        } finally {
            pool.shutdown()
        }
        return Toss.Seen(serve, ev.contact, body.torso, body.midline, linkedMapOf(
            "motion" to Toss.cleaned(Toss.track(moved), clip.fps),
            "colour" to Toss.cleaned(plain, clip.fps),
            "colour-still" to Toss.cleaned(moving, clip.fps),
        ))
    }
}
