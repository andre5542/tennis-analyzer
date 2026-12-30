package tennis.app.store

import org.json.JSONArray
import org.json.JSONObject
import tennis.engine.metrics.History
import tennis.engine.metrics.Metrics
import tennis.engine.session.MetricsCsv
import java.io.File
import kotlin.math.abs

/** What the player said about a clip before it was analysed. [heightM] is theirs, null when they left it out. */
data class Setup(val angle: String, val rightHanded: Boolean, val heightM: Double? = null) {
    fun sameView(o: Setup) = angle == o.angle && rightHanded == o.rightHanded

    /** Everything in here, for a session and for the queue of videos to analyse (`Jobs`), which has to survive the app. */
    fun into(o: JSONObject): JSONObject = o.put("angle", angle).put("right_handed", rightHanded).putOpt("height_m", heightM)

    companion object {
        fun from(o: JSONObject) = Setup(o.getString("angle"), o.getBoolean("right_handed"), o.optDouble("height_m").takeIf { it.isFinite() })
    }
}

/** One accepted serve. Points are in the crop's own pixels: `points[frame]` is 33 x (x, y), NaN unseen. */
class Serve(
    val number: Int,
    val timeS: Double,
    val frames: Map<String, Int>,
    val values: Map<String, Double>,
    val peakSpeed: Double,
    val cropW: Int,
    val cropH: Int,
    val strip: List<Int>,
    val points: Map<Int, FloatArray>,
)

class MetricRow(val id: String, val name: String, val unit: String, val median: Double,
                val iqr: Double, val min: Double, val max: Double, val n: Int, val reading: Double = 0.0) {
    fun toRow() = Metrics.Row(id, name, unit, median, iqr, min, max, n, reading)
}

/** An analysed session, as `session.json` holds it. The CSVs beside it are the desktop's. */
class Session(
    val id: String,
    val title: String,
    val recordedAt: Long,
    val setup: Setup,
    val fps: Double,
    val width: Int,
    val height: Int,
    val frameCount: Int,
    val algoVersion: Int,
    val foundBy: String,
    val serves: List<Serve>,
    val rejected: List<Pair<Double, String>>,
    val metrics: List<MetricRow>,
    val warnings: List<String>,
    /** Null in sessions from before it was kept. */
    val stance: FloatArray? = null,
    /** Numbers of the serves the player took out: a let, a practice swing. They stay, to be put back. */
    val out: Set<Int> = emptySet(),
    /** By metric, how far one serve's number may sit from another reading of it. Empty before version 2. */
    val margins: Map<String, Double> = emptyMap(),
    /** The metres come from the player's height, for want of a toss to take them from: good to about 8%. */
    val roughMetres: Boolean = false,
) {
    /** What can be set against another session: not metres, once either session's are rough. */
    fun comparable(other: Session?): List<Metrics.Row> =
        metrics.filter { it.unit != "m" || !(roughMetres || other?.roughMetres == true) }.map { it.toRow() }

    val counted get() = serves.filter { it.number !in out }

    val key get() = History.Key(id, recordedAt, setup.angle, setup.rightHanded, algoVersion)

    /** The same session with other serves taken out, its usual numbers worked out again from the rest. */
    fun without(out: Set<Int>): Session {
        val rows = Metrics.summarise(serves.filter { it.number !in out }.map { it.values }, setup.angle, margins)
        return Session(id, title, recordedAt, setup, fps, width, height, frameCount, algoVersion, foundBy, serves, rejected,
            rows.map { MetricRow(it.id, it.name, it.unit, it.median, it.iqr, it.min, it.max, it.n, it.reading) }, warnings, stance, out, margins, roughMetres)
    }

    fun toJson(): JSONObject = setup.into(JSONObject().put("id", id).put("title", title).put("recorded_at", recordedAt))
        .put("rough_metres", roughMetres)
        .put("fps", fps).put("width", width).put("height", height).put("frames", frameCount)
        .put("algo_version", algoVersion).put("found_by", foundBy)
        .put("warnings", JSONArray(warnings))
        .put("out", JSONArray(out.sorted()))
        .put("margins", JSONObject(margins))
        .put("stance", stance?.let { JSONArray(it.map { v -> if (v.isFinite()) Math.round(v * 10_000) / 10_000.0 else JSONObject.NULL }) })
        .put("rejected", JSONArray(rejected.map { JSONObject().put("time", it.first).put("reason", it.second) }))
        .put("metrics", JSONArray(metrics.map {
            JSONObject().put("id", it.id).put("name", it.name).put("unit", it.unit).put("median", it.median)
                .put("iqr", it.iqr).put("min", it.min).put("max", it.max).put("n", it.n)
        }))
        .put("serves", JSONArray(serves.map { s ->
            JSONObject().put("number", s.number).put("time", s.timeS).put("peak_speed", s.peakSpeed)
                .put("crop_w", s.cropW).put("crop_h", s.cropH)
                .put("frames", JSONObject(s.frames)).put("values", JSONObject(s.values))
                .put("strip", JSONArray(s.strip))
                .put("points", JSONObject().also { o ->
                    // Whole pixels, null where unseen: the drawing needs no more, and it keeps the file small.
                    for ((f, p) in s.points) o.put(f.toString(), JSONArray(p.map { v ->
                        if (v.isFinite()) Math.round(v) else JSONObject.NULL
                    }))
                })
        }))

    companion object {
        fun fromJson(o: JSONObject): Session {
            val margins = o.optJSONObject("margins")?.let { m -> m.keys().asSequence().associateWith(m::getDouble) }.orEmpty()
            return session(o, margins)
        }

        private fun session(o: JSONObject, margins: Map<String, Double>) = Session(
            id = o.getString("id"), title = o.getString("title"), recordedAt = o.getLong("recorded_at"),
            setup = Setup.from(o),
            fps = o.getDouble("fps"), width = o.getInt("width"), height = o.getInt("height"),
            frameCount = o.getInt("frames"), algoVersion = o.getInt("algo_version"), foundBy = o.getString("found_by"),
            serves = o.getJSONArray("serves").objects().map { s ->
                val pts = s.getJSONObject("points")
                Serve(
                    s.getInt("number"), s.getDouble("time"),
                    s.getJSONObject("frames").let { f -> f.keys().asSequence().associateWith(f::getInt) },
                    s.getJSONObject("values").let { v -> v.keys().asSequence().associateWith(v::getDouble) },
                    s.getDouble("peak_speed"), s.getInt("crop_w"), s.getInt("crop_h"),
                    s.getJSONArray("strip").let { a -> List(a.length(), a::getInt) },
                    pts.keys().asSequence().associate { k ->
                        val a = pts.getJSONArray(k)
                        k.toInt() to FloatArray(a.length()) { if (a.isNull(it)) Float.NaN else a.getDouble(it).toFloat() }
                    },
                )
            },
            rejected = o.getJSONArray("rejected").objects().map { it.getDouble("time") to it.getString("reason") },
            metrics = o.getJSONArray("metrics").objects().map {
                MetricRow(it.getString("id"), it.getString("name"), it.getString("unit"), it.getDouble("median"),
                    it.getDouble("iqr"), it.getDouble("min"), it.getDouble("max"), it.getInt("n"), margins[it.getString("id")] ?: 0.0)
            },
            warnings = o.getJSONArray("warnings").let { a -> List(a.length(), a::getString) },
            out = o.optJSONArray("out")?.let { a -> (0 until a.length()).map(a::getInt).toSet() }.orEmpty(),
            stance = o.optJSONArray("stance")?.let { a -> FloatArray(a.length()) { if (a.isNull(it)) Float.NaN else a.getDouble(it).toFloat() } },
            margins = margins,
            roughMetres = o.optBoolean("rough_metres"),
        )

        private fun JSONArray.objects() = List(length(), ::getJSONObject)
    }
}

/** Sessions on disk, one folder each: `session.json`, the desktop's CSVs, and the pictures. */
class SessionStore(private val root: File) {
    fun dir(id: String) = File(root, id)

    /** A new folder name, `<angle>_<date>_<time>` in local time like the desktop's; never one in use. */
    fun newId(angle: String, stamp: String): String {
        val base = "${angle}_$stamp"
        return generateSequence(1) { it + 1 }.map { if (it == 1) base else "${base}_$it" }.first { !dir(it).exists() }
    }

    fun save(s: Session) {
        val d = dir(s.id).apply { mkdirs() }
        // Written aside and renamed, so a phone that dies here leaves no half session in the list.
        val tmp = File(d, "session.json.part")
        tmp.writeText(s.toJson().toString())
        check(tmp.renameTo(File(d, "session.json"))) { "could not save ${s.id}" }
    }

    /** Takes serves out or puts them back, in the CSVs too; `reject.txt` is where the desktop keeps the same decision. */
    fun setOut(s: Session, out: Set<Int>) {
        val changed = s.without(out)
        save(changed)
        File(dir(s.id), "metrics.csv").writeText(MetricsCsv.write(changed.metrics.map { it.toRow() }))
        File(dir(s.id), "reject.txt").writeText(out.sorted().joinToString("") { "$it\n" })
    }

    fun load(id: String): Session? = File(dir(id), "session.json").takeIf { it.exists() }
        ?.let { f -> runCatching { Session.fromJson(JSONObject(f.readText())) }.getOrNull() }

    /** Newest first. */
    fun list(): List<Session> = root.listFiles().orEmpty().mapNotNull { load(it.name) }.sortedByDescending { it.recordedAt }

    /** The earlier sessions this one can fairly be compared with, oldest first. */
    fun earlier(s: Session): List<Session> {
        // One with too few serves has no usual serve to compare with.
        val all = list().filter { it.metrics.isNotEmpty() }.associateBy { it.id }
        return History.earlier(all.values.map { it.key }, s.key).map { all.getValue(it.id) }
    }

    /** Where the player stood the last time the phone stood [setup]'s way, held upright as it is for filming. */
    fun lastStance(setup: Setup): FloatArray? =
        list().firstOrNull { it.setup.sameView(setup) && it.stance != null && abs(it.width * 16.0 / it.height - 9) < 0.5 }?.stance

    fun delete(id: String) {
        val d = dir(id)
        if (d.parentFile == root) d.deleteRecursively()
    }

    fun still(id: String, serve: Int, frame: Int) = File(dir(id), "strip/serve%03d/%06d.jpg".format(serve, frame))
}
