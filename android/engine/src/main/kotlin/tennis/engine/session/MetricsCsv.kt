package tennis.engine.session

import tennis.engine.metrics.Metrics
import java.math.BigDecimal
import java.math.RoundingMode

/**
 * Writes `metrics.csv` exactly as `metrics.write_csv` does, so a session the
 * phone analysed can be read by the desktop's `index.py` and diffed against
 * a desktop run as a file (ANDROID.md, Layout).
 *
 * The format details are Python's and are the whole job here: each number is
 * `round(x, 3)` printed with Python's float repr (`12.0`, `0.5`, `-0.0`), and
 * `csv.writer` ends lines with CRLF. `session/metrics_csv.json` holds the
 * desktop's own bytes for the awkward cases.
 */
object MetricsCsv {
    private const val EOL = "\r\n"

    fun write(rows: List<Metrics.Row>): String = buildString {
        val read = rows.any { it.reading > 0 }
        append("metric,median,iqr,min,max,n" + if (read) ",reading" else "").append(EOL)
        // The desktop keeps the toss in a file of its own, `toss.csv`.
        for (r in rows) if (!r.id.startsWith("toss_")) {
            append(listOf(field(r.name), py3(r.median), py3(r.iqr), py3(r.min), py3(r.max),
                          r.n.toString()).joinToString(","))
            if (read) append(if (r.reading > 0) "," + py3(r.reading) else ",")
            append(EOL)
        }
    }

    /** `str(round(x, 3))` in Python, for the magnitudes a metric takes. */
    fun py3(x: Double): String = py(x, 3)

    internal fun py(x: Double, places: Int): String {
        if (x.isNaN()) return "nan"
        if (x.isInfinite()) return if (x > 0) "inf" else "-inf"
        // round() is correctly rounded on the exact binary value, ties to even.
        val rounded = BigDecimal(x).setScale(places, RoundingMode.HALF_EVEN)
        val d = rounded.toDouble()
        if (d == 0.0) return if (x < 0 || 1.0 / x < 0) "-0.0" else "0.0"
        // The shortest repr of the double nearest a 3-decimal number is that
        // number with its trailing zeros gone; Python adds ".0" to integers.
        val plain = rounded.stripTrailingZeros().toPlainString()
        return if ('.' in plain) plain else "$plain.0"
    }

    /** csv.writer's minimal quoting: only fields holding a comma, quote or newline. */
    internal fun field(s: String): String =
        if (s.any { it == ',' || it == '"' || it == '\n' || it == '\r' })
            "\"" + s.replace("\"", "\"\"") + "\""
        else s
}
