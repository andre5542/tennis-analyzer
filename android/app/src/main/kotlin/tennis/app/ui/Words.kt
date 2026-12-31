package tennis.app.ui

import tennis.engine.capture.Framing
import tennis.engine.events.Timing
import tennis.engine.metrics.History
import tennis.engine.metrics.Metrics
import tennis.engine.metrics.Practice
import tennis.engine.metrics.Trend
import tennis.engine.toss.Toss
import tennis.engine.video.Footage
import java.text.DateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToInt

/** The engine's identifiers in the player's language. */
object Words {
    val CHECKPOINT = linkedMapOf(
        "trophy" to "Trophy", "racket_drop" to "Racket drop",
        "contact" to "Contact", "follow_through" to "Follow-through",
    )

    /** Which numbers belong beside which picture. */
    val VALUES = mapOf(
        "trophy" to listOf("trophy_elbow_h", "trophy_knee_ang", "trophy_shoulder_tilt", "trophy_trunk_tilt", "trophy_toss_arm", "toss_height"),
        "racket_drop" to listOf("drop_elbow_ang", "min_knee_ang"),
        "contact" to listOf("contact_elbow_ang", "contact_wrist_h", "contact_x_lean", "toss_forward", "toss_side"),
        "follow_through" to emptyList(),
    )

    /** Moments worth showing at an angle: the drop projects edge-on from behind (CLAUDE.md). */
    fun checkpoints(angle: String): List<String> =
        CHECKPOINT.keys.filter { angle != "rear" || it != "racket_drop" }

    private val NAME = mapOf(
        "trophy_elbow_h" to "Elbow height at trophy",
        "trophy_knee_ang" to "Knee angle at trophy",
        "trophy_shoulder_tilt" to "Shoulder tilt at trophy",
        "trophy_toss_arm" to "Racket elbow when the toss arm peaks",
        "drop_elbow_ang" to "Deepest elbow fold",
        "contact_wrist_h" to "Wrist height at contact",
        "contact_elbow_ang" to "Arm extension at contact",
        "min_knee_ang" to "Deepest knee bend",
        "contact_x_lean" to "Hips over ankles at contact",
        "trophy_trunk_tilt" to "Trunk lean at trophy",
        "toss_height" to "Toss height above contact",
        "toss_forward" to "Ball in front of you at contact",
        "toss_side" to "Ball to the side of you at contact",
    )

    private val HINT = mapOf(
        "trophy_elbow_h" to "0 is level with the shoulder, minus is below it",
        "trophy_knee_ang" to "180° is a straight leg",
        "trophy_shoulder_tilt" to "plus is the hitting shoulder lower",
        "trophy_toss_arm" to "about 90° is textbook, 180° is straight",
        "drop_elbow_ang" to "smaller is a deeper drop",
        "contact_wrist_h" to "above the shoulder",
        "contact_elbow_ang" to "180° is fully straight",
        "min_knee_ang" to "smaller is more bend",
        "contact_x_lean" to "sideways distance, either way",
        "trophy_trunk_tilt" to "0° is upright",
        "toss_height" to "how far the ball falls before you hit it",
        "toss_forward" to "plus is towards the net",
        "toss_side" to "plus is to your right",
    )

    fun name(id: String) = NAME[id] ?: id
    fun hint(id: String) = HINT[id] ?: ""

    fun value(id: String, v: Double): String = when (Metrics.LABELS.first { it.id == id }.unit) {
        "deg" -> "${v.roundToInt()}°"
        "m" -> String.format(Locale.getDefault(), "%.2f m", v)
        // A torso length is the only ruler in the picture. Two decimals is about a centimetre.
        else -> String.format(Locale.getDefault(), "%+.2f torso", v)
    }

    fun spread(id: String, v: Double): String = when (Metrics.LABELS.first { it.id == id }.unit) {
        "deg" -> "± ${(v / 2).roundToInt()}°"
        else -> String.format(Locale.getDefault(), "± %.2f", abs(v) / 2)
    }

    /** How far one serve's number can be off, rounded up: a margin of nothing would be a lie. */
    fun margin(id: String, v: Double): String = when (Metrics.LABELS.first { it.id == id }.unit) {
        "deg" -> "± ${ceil(v).toInt()}°"
        else -> String.format(Locale.getDefault(), "± %.2f", ceil(v * 100) / 100)
    }

    /** Why something that sounded like a serve is not in the list. */
    fun rejection(reason: String): String = when (reason.substringBefore('(')) {
        "slow-swing" -> "no fast swing here, probably a ball bounce"
        "not-overhead" -> "the racket hand never went overhead"
        "contact-not-visible" -> "the racket hand was hidden at contact"
        "sparse-pose" -> "the player was lost for too long"
        "contact-outside-window" -> "too close to the start or end of the video"
        "no-torso", "no-wrist", "no-frames" -> "the player could not be seen"
        else -> reason
    }

    /** What a video's own faults do to the readings, and what to change next time. Worst first; empty when it is fine. */
    fun footage(f: Footage): List<String> = buildList {
        if (f.slowed >= 1.5) add("This video plays about ${f.slowed.roundToInt()} times slower than life. Serves can be missed, because the swing " +
            "looks slow, and contact can be marked too late. Film at normal speed.")
        if (f.unsteady) add("The camera moves while you serve, so the player is harder to follow and the four moments can be a little off. " +
            "Put the phone on a tripod.")
        if (f.movedAt.isNotEmpty()) add("The camera was moved before ${f.movedAt.joinToString(" and ") { minutes(it) }}. " +
            "Serves from before and after were seen from different places, so your usual numbers mix the two.")
        if (f.unevenRate) add("This video's frame rate is uneven, as phones do in poor light. Times are approximate.")
        if (f.fps < 24) add("Only ${f.fps.roundToInt()} frames a second. Contact falls between two pictures, so don't trust the numbers at contact.")
        else if (f.fps < 50) add("${f.fps.roundToInt()} frames a second. Contact can fall between two pictures, so its numbers jump more " +
            "from serve to serve than you do. Film at 60 if your phone can.")
    }

    /** What to work on, how anyone can see it is so, and a way to train it. */
    class Drill(val title: String, val why: String, val how: String)

    fun drill(f: Practice.Finding): Drill = when (f.id) {
        "trophy_elbow_h" -> Drill("Get your racket elbow up to your shoulder",
            "At the trophy it usually sits below the shoulder (${usual(f)}).",
            "Stop at the trophy on five slow serves and look: elbow level with the shoulders. Then serve ten at normal speed.")
        "drop_elbow_ang" -> Drill("Let the racket fall further behind your back",
            "At the lowest point your elbow is usually still at ${usual(f)}. A full drop folds it past 90°.",
            "Start ten serves from the drop, racket already hanging down your back, and swing up from there.")
        "contact_elbow_ang" -> Drill("Reach up until your arm is straight",
            "You usually hit with the arm at ${usual(f)}. Seen from the side, a straight one is about 170°.",
            "Hit ten at half speed, meeting the ball as high as you can touch.")
        "toss_forward" -> Drill("Toss the ball further in front of you",
            "It is usually behind the middle of your body when you hit it (${usual(f)}).",
            "Toss ten without swinging and let them drop: they should land inside the baseline.")
        "toss_height" -> Drill("Toss to the same height every time",
            "The middle half of your tosses spans ${value(f.id, f.iqr)}, so you hit a different ball each time.",
            "Toss ten without swinging, each up to the same mark on the fence behind.")
        else -> Drill(name(f.id), usual(f), hint(f.id))
    }

    private fun usual(f: Practice.Finding) = "${value(f.id, f.median)}, ${spread(f.id, f.iqr)}"

    fun since(s: Practice.Since?): String? = when (s) {
        Practice.Since.BETTER -> "Better than last time already."
        Practice.Since.WORSE -> "It slipped since last time."
        Practice.Since.SAME -> "The same as last time."
        null -> null
    }

    /** Why there is nothing to practise in a session, said so that it is not taken for praise. */
    fun nothingToPractise(serves: Int, r: Practice.Report): String =
        if (!r.enough) "It takes ${History.MIN_SERVES} serves to tell a habit from a one-off, and this video has $serves."
        else "Nothing stands out: what is off its target is off by less than your serves vary."

    fun topic(t: Trend.Topic): String = when (t) {
        Trend.Topic.CONTACT -> "Contact point"
        Trend.Topic.LEGS -> "Leg drive"
    }

    fun about(t: Trend.Topic): String = when (t) {
        Trend.Topic.CONTACT -> "Where the ball is when you hit it. From the side, how far in front of you. From behind, how far to one side."
        Trend.Topic.LEGS -> "How far your knees bend, filmed from the side. It says more or less, never right or wrong."
    }

    /** What the top and the bottom of a chart of [id] mean. */
    fun ends(id: String): Pair<String, String> = when (id) {
        "min_knee_ang" -> "Straighter legs" to "More bend"
        "toss_side" -> "Further right" to "Further left"
        else -> "Further in front" to "Further back"
    }

    /** Whether the number moved since the first session like this one. Which way, and never whether that is good. */
    fun trend(id: String, r: Trend.Result): String {
        val n = r.points.size
        val up = r.move == Trend.Move.UP
        val way = when (id) {
            "min_knee_ang" -> if (up) "Your knees bend less" else "Your knees bend more"
            "toss_side" -> if (up) "You meet the ball further to the right" else "You meet the ball further to the left"
            else -> if (up) "You meet the ball further in front" else "You meet the ball further back"
        }
        return when (r.move) {
            Trend.Move.TOO_FEW -> if (n < 2) "This is the first session to show it. Film the next ones the same way to see whether it moves."
                else "Only two sessions so far. That is too few to tell a change from a good or a bad day."
            Trend.Move.NONE -> "No clear change since ${day(r.points.first().key.recordedAt)}, over $n sessions. A small one takes more sessions to show."
            else -> "$way than when you started: by about ${size(id, r.delta)} since ${day(r.points.first().key.recordedAt)}, over $n sessions."
        }
    }

    fun lastTime(c: History.Change): String = value(c.id, c.before).let { if (c.clear) "Last time it was $it" else "About the same as last time ($it)" }

    const val NOT_FROM_BEHIND = "From behind, a knee bend hardly shows. Film from the side to follow this one."

    /** Why this session has no number for what is being worked on. */
    fun noNumber(t: Trend.Topic): String = "This video does not give it: that takes ${History.MIN_SERVES} serves where " +
        (if (t == Trend.Topic.CONTACT) "the ball can be followed on the toss." else "your legs can be seen.")

    /** The chart for someone who cannot see it. */
    fun chart(id: String, r: Trend.Result): String = "Chart of ${name(id).replaceFirstChar(Char::lowercase)}, one dot for each of ${r.points.size} sessions, " +
        "from ${day(r.points.first().key.recordedAt)} to ${day(r.points.last().key.recordedAt)}, oldest first: " +
        r.points.joinToString(", ") { value(id, it.row.median) } + "."

    private fun size(id: String, v: Double) = value(id, abs(v)).removePrefix("+")

    /** Said only when the ball gave no answer: contact then rests on the sound alone. */
    fun timing(d: Timing.Delay): String? = if (d.serves > 0) null else
        "The ball could not be followed up to your strike, so contact goes by the sound alone. It can be a picture or two off."

    /** What could not be read of the tosses, and what would let it be. Nothing when all were. */
    fun toss(serves: Int, r: Toss.Resolved, metres: Boolean): List<String> {
        val read = r.results.count { it.rejected.isEmpty() }
        val gone = r.results.count { it.rejected == "left-frame-top" }
        return listOfNotNull(
            if (gone > 0) "The toss went out of the top of the picture on ${if (gone == serves) "every serve" else "$gone of $serves serves"}, " +
                "so nothing is said about it there. Tilt the phone up, or move it back."
            else if (read == 0) "The ball could not be followed on the toss. It shows best against a plain background, in daylight."
            else if (read < serves) "The toss could be followed on $read of $serves serves."
            else null,
            if (read > 0 && !metres) "How high you toss is left out: by the ball's fall, you would not be ${if (r.bodyScale == null) "a person's size" else "your own height"} in this video."
            else if (read > 0 && r.byHeight) "How high you toss is approximate: the ball's fall gave no size to trust, so it is worked out from your height, to within about a tenth. " +
                "It is not compared with other sessions."
            else null,
        )
    }

    private fun minutes(s: Double) = "%d:%02d".format(Locale.ROOT, (s / 60).toInt(), (s % 60).toInt())

    /** What to do about the framing, one thing at a time. */
    fun advice(a: Framing.Advice): String = when (a) {
        Framing.Advice.NOBODY -> "Stand where you serve, so the camera can see you."
        Framing.Advice.FEET_HIDDEN -> "Your feet are out of the picture. Tilt the phone down."
        Framing.Advice.TOO_FAR -> "You're too small. Move the phone closer."
        Framing.Advice.TOO_CLOSE -> "Too close: move the phone back."
        Framing.Advice.AIM_UP -> "Tilt the phone up, to leave room for the toss."
        Framing.Advice.AIM_DOWN -> "Tilt the phone down a little."
        Framing.Advice.AIM_LEFT -> "Turn the phone left, towards you."
        Framing.Advice.AIM_RIGHT -> "Turn the phone right, towards you."
        Framing.Advice.LEANING -> "The phone leans. Straighten it."
        Framing.Advice.UNSTEADY -> "Wait for the phone to stop moving."
        Framing.Advice.GOOD -> "That's right."
    }

    fun fromContact(seconds: Double, fps: Double): String = if (abs(seconds) < 0.5 / fps) "At contact"
        else "%.2f s %s contact".format(Locale.getDefault(), abs(seconds), if (seconds < 0) "before" else "after")

    fun clock(seconds: Double): String = "%d:%04.1f".format(Locale.getDefault(), (seconds / 60).toInt(), seconds % 60)
    fun date(ms: Long): String = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(ms))
    fun day(ms: Long): String = DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date(ms))
    fun angle(a: String) = if (a == "rear") "From behind" else "From the side"
    fun serves(n: Int) = if (n == 1) "1 serve" else "$n serves"
}
