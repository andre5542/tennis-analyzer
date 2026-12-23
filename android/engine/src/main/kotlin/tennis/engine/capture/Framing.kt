package tennis.engine.capture

import tennis.engine.pose.Landmark
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max

/**
 * Is the phone pointed where a serve happens? `framing.py`'s rule, asked before the filming
 * instead of after it: a session framed too low loses its toss and nothing else complains.
 *
 * Everything is measured in the player's own nose-to-ankle height, standing. framing.py works in
 * the desktop's torso, which is not a torso (CLAUDE.md); taken as a ratio of its two constants the
 * unit falls out.
 */
object Framing {
    /** Feet to toss apex over nose to ankle: framing.py's SPAN_TORSO / BODY_PER_TORSO, 8.8 / 4.61. */
    const val SPAN = 8.8 / 4.61

    /** Where the feet belong, as a share of the picture's height (framing.py FEET_TARGET). */
    const val FEET_TARGET = 0.85

    /** Feet lower than this are about to be cut off by a step forward. */
    const val FEET_LOWEST = 0.96

    /** Smaller than this and the joints are too coarse. */
    const val MIN_BODY_PX = 267.0

    /** Halfway, as a share of the 1920 px the phone films upright. It assumes the main camera at 1x. */
    const val REAR_MAX_BODY = 110 * 4.61 / 1920

    const val REAR_OFF_CENTRE = 0.10

    /** From the side the toss and the step go forward, so the player only has to be clear of the edges. */
    const val SIDE_OFF_CENTRE = 0.30

    /** Below this MediaPipe is guessing where an ankle is, usually because it is out of the picture. */
    const val MIN_VISIBILITY = 0.5

    enum class Advice {
        NOBODY, FEET_HIDDEN, TOO_FAR, TOO_CLOSE, AIM_UP, AIM_DOWN, AIM_LEFT, AIM_RIGHT, LEANING, UNSTEADY, GOOD
    }

    /** [feet], [head] and [tossTop] are shares of the picture's height, for drawing; [tossTop] is negative when the toss would leave it. */
    class View(val advice: Advice, val feet: Double = Double.NaN, val head: Double = Double.NaN,
               val tossTop: Double = Double.NaN, val centre: Double = Double.NaN)

    /**
     * One look at the player, standing where they serve. [points] is x, y, visibility for each of
     * the 33 landmarks as shares of the picture; null when nobody was found. [filmedHeight] is the
     * height in pixels of the video that will be recorded, not of the preview.
     */
    fun look(points: FloatArray?, angle: String, filmedHeight: Int): View {
        if (points == null) return View(Advice.NOBODY)
        fun x(j: Int) = points[3 * j].toDouble()
        fun y(j: Int) = points[3 * j + 1].toDouble()
        fun seen(j: Int) = points[3 * j + 2] >= MIN_VISIBILITY && y(j) in 0.0..1.0

        val head = y(Landmark.NOSE)
        val centre = listOf(Landmark.L_SHOULDER, Landmark.R_SHOULDER, Landmark.L_HIP, Landmark.R_HIP).map { x(it) }.average()
        val ankles = listOf(Landmark.L_ANKLE, Landmark.R_ANKLE).filter(::seen)
        if (!head.isFinite() || !centre.isFinite()) return View(Advice.NOBODY)
        if (ankles.isEmpty()) return View(Advice.FEET_HIDDEN, head = head, centre = centre)

        val feet = ankles.maxOf { y(it) }
        val body = feet - head
        // Lying down, bending for a ball, or not a person at all.
        if (body <= 0.05) return View(Advice.NOBODY)
        val top = feet - SPAN * body
        val off = centre - 0.5
        val limit = if (angle == "rear") REAR_OFF_CENTRE else SIDE_OFF_CENTRE
        val advice = when {
            // Distance first: tilting cannot fix it, and every tilt would have to be done again.
            SPAN * body > FEET_LOWEST || (angle == "rear" && body > REAR_MAX_BODY) -> Advice.TOO_CLOSE
            body * filmedHeight < MIN_BODY_PX -> Advice.TOO_FAR
            top < 0 -> Advice.AIM_UP
            feet > FEET_LOWEST -> Advice.AIM_DOWN
            off < -limit -> Advice.AIM_LEFT
            off > limit -> Advice.AIM_RIGHT
            else -> Advice.GOOD
        }
        return View(advice, feet, head, top, centre)
    }
}

/**
 * Turns looks, several a second, into one piece of advice that does not flicker, and into the
 * moment the player is in place. Time comes in with each look.
 */
class FramingWatch {
    var advice = Framing.Advice.NOBODY; private set
    private var candidate = Framing.Advice.NOBODY
    private var since = Long.MIN_VALUE

    /** True once the framing has been good and the phone still for [HOLD_MS]: the player has arrived, not walked past. */
    var ready = false; private set

    fun add(seen: Framing.Advice, level: Level, atMs: Long) {
        val now = when {
            // First, and whoever is in the picture: it is put right standing at the phone.
            abs(level.roll) > Level.MAX_ROLL -> Framing.Advice.LEANING
            seen == Framing.Advice.GOOD && !level.still -> Framing.Advice.UNSTEADY
            else -> seen
        }
        if (now != candidate || since == Long.MIN_VALUE) { candidate = now; since = atMs }
        val held = atMs - since
        if (held >= SETTLE_MS) advice = candidate
        ready = candidate == Framing.Advice.GOOD && held >= HOLD_MS
    }

    companion object {
        /** Long enough to be standing there rather than walking through. */
        const val HOLD_MS = 2000L
        /** A single misread frame should not change what the screen says. */
        const val SETTLE_MS = 500L
    }
}

/** What gravity says about the phone. [ax], [ay] are the accelerometer's screen axes, x right and y up, upright phone reading y = +9.8. */
class Level {
    private var last: DoubleArray? = null
    private var jolt = 0.0

    /** Degrees the picture leans, positive when the phone is turned clockwise; NaN when it lies flat. */
    var roll = Double.NaN; private set
    /** False while someone is touching the tripod. */
    val still get() = last != null && jolt < STILL

    fun add(ax: Double, ay: Double, az: Double) {
        roll = if (max(abs(ax), abs(ay)) < 2.0) Double.NaN else -Math.toDegrees(atan2(ax, ay))
        last?.let { p ->
            val d = max(abs(ax - p[0]), max(abs(ay - p[1]), abs(az - p[2])))
            jolt = max(d, jolt * DECAY)
        }
        last = doubleArrayOf(ax, ay, az)
    }

    companion object {
        /** A lean of 3 degrees moves "above the shoulder" by 0.05 of the distance sideways, the size of a real change. */
        const val MAX_ROLL = 3.0
        /** m/s2 between readings. A phone on a tripod reads sensor noise, a few hundredths. */
        const val STILL = 0.35
        /** At 15 readings a second a knock is forgotten in about a second. */
        const val DECAY = 0.85
    }
}
