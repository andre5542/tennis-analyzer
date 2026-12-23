package tennis.engine.session

import tennis.engine.segment.ServeCandidate

/**
 * `serves.csv` and `checkpoints.csv` with the desktop's columns and csv.writer's CRLF, so a
 * session folder from the phone opens in the desktop tools.
 */
object ServesCsv {
    private const val EOL = "\r\n"

    /** `pass1._write`'s file: every candidate pose was run on, in time order. */
    fun serves(rows: List<ServeCandidate>): String = buildString {
        append("index,time,frame,score,strength,hf_ratio,reach,motion_pre,bottom_y,n_transients,rejected").append(EOL)
        for (r in rows) {
            append(listOf(r.index, num(r.time), r.frame, num(r.score), num(r.strength), num(r.hfRatio),
                num(r.reach), num(r.motionPre), num(r.bottomY), r.nTransients, MetricsCsv.field(r.rejected))
                .joinToString(",")).append(EOL)
        }
    }

    class Still(val serve: Int, val checkpoint: String, val frame: Int, val isPrimary: Boolean,
                val path: String, val crop: List<Int>, val peakSpeed: Double)

    /** `pass2.main`'s manifest. `is_primary` marks the checkpoint itself; readers filter on it. */
    fun checkpoints(rows: List<Still>): String = buildString {
        append("serve,checkpoint,frame,is_primary,path,crop,peak_speed").append(EOL)
        for (r in rows) {
            append(listOf(r.serve, r.checkpoint, r.frame, if (r.isPrimary) 1 else 0, MetricsCsv.field(r.path),
                MetricsCsv.field(r.crop.joinToString(",")), num(r.peakSpeed, 2)).joinToString(",")).append(EOL)
        }
    }

    private fun num(x: Double, places: Int = 6): String = when {
        x.isNaN() -> "nan"
        else -> java.math.BigDecimal(x).setScale(places, java.math.RoundingMode.HALF_EVEN)
            .stripTrailingZeros().toPlainString().let { if ('.' in it) it else "$it.0" }
    }
}
