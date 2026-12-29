package tennis.engine.session

import tennis.engine.session.MetricsCsv.py
import tennis.engine.toss.Toss

/**
 * `toss.csv` as `toss.py` writes it. The flag goes on every measured row, whose metres all share one
 * scale; the last two columns are there only when the player gave a height.
 */
object TossCsv {
    fun write(r: Toss.Resolved, flag: String = ""): String = buildString {
        append("serve,apex_frame,apex_height_torso,apex_height_m,apex_x_torso,x_at_contact_torso,rise_time_s,px_per_m,n_points,residual_px,detector,rejected,warning${if (r.bodyScale == null) "" else ",height_px_per_m,scale_from"}\r\n")
        for (m in r.results) {
            append(listOf(m.serve.toString(), py(m.apexFrame, 2), py(m.apexHeight, 3), py(m.apexHeightM, 3), py(m.apexX, 3), py(m.xAtContact, 3),
                py(m.riseTime, 3), py(m.pxPerM, 1), m.nPoints.toString(), py(m.residual, 2), r.detectors[m.serve].orEmpty(), m.rejected,
                if (m.rejected.isEmpty()) flag else "").joinToString(","))
            r.bodyScale?.let { append(",${py(it, 1)},${if (r.byHeight) "height" else "toss"}") }
            append("\r\n")
        }
    }

    /** `ball.scale_verdict`, for metres [believable] or not. */
    fun flag(r: Toss.Resolved, torsoM: Double?, believable: Boolean): String {
        val at = Toss.measuredAt(r)
        return when {
            r.byHeight -> "approximate-scale(from your height)"
            believable || torsoM == null || at == null -> ""
            r.bodyScale != null -> "implausible-scale(by the toss you are %.2f times your height)".format(java.util.Locale.ROOT, r.bodyScale / at)
            else -> "implausible-scale(torso %.2f m)".format(java.util.Locale.ROOT, torsoM)
        }
    }
}
