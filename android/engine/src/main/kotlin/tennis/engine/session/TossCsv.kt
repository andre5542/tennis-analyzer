package tennis.engine.session

import tennis.engine.session.MetricsCsv.py
import tennis.engine.toss.Toss

/** `toss.csv` as `toss.py` writes it. [flag] goes on every measured row, whose metres all share one scale. */
object TossCsv {
    fun write(r: Toss.Resolved, flag: String = ""): String = buildString {
        append("serve,apex_frame,apex_height_torso,apex_height_m,apex_x_torso,x_at_contact_torso,rise_time_s,px_per_m,n_points,residual_px,detector,rejected,warning\r\n")
        for (m in r.results) {
            append(listOf(m.serve.toString(), py(m.apexFrame, 2), py(m.apexHeight, 3), py(m.apexHeightM, 3), py(m.apexX, 3), py(m.xAtContact, 3),
                py(m.riseTime, 3), py(m.pxPerM, 1), m.nPoints.toString(), py(m.residual, 2), r.detectors[m.serve].orEmpty(), m.rejected,
                if (m.rejected.isEmpty()) flag else "").joinToString(",")).append("\r\n")
        }
    }

    /** `ball.scale_flag`. */
    fun flag(torsoM: Double) = "implausible-scale(torso %.2f m)".format(java.util.Locale.ROOT, torsoM)
}
