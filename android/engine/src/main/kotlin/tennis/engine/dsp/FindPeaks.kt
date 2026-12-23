package tennis.engine.dsp

/**
 * Port of the exact `scipy.signal.find_peaks(x, height=..., distance=...)`
 * shape `tennis/audio.py::find_transients` uses -- no other find_peaks
 * options are exercised anywhere in this codebase.
 *
 * Two sub-algorithms, both ported from
 * .venv/lib/python3.12/site-packages/scipy/signal/_peak_finding.py and
 * _peak_finding_utils.pyx (`_local_maxima_1d`, `_select_by_peak_distance`):
 * plateau-aware local-maxima detection (a flat run counts as one peak at its
 * midpoint), then greedy suppression by priority (height) within `distance`
 * samples, assigning each suppressed neighbour to the peak that suppressed
 * it -- not the nearest one, per CLAUDE.md's segment.py precedent for the
 * same class of bug.
 */
object FindPeaks {
    data class Result(val indices: IntArray, val heights: DoubleArray)

    fun findPeaks(x: DoubleArray, height: Double, distance: Int): Result {
        val maxima = localMaxima(x)
        val kept = maxima.filter { x[it] >= height }
        if (kept.isEmpty()) return Result(IntArray(0), DoubleArray(0))
        val selected = selectByDistance(kept.toIntArray(), DoubleArray(kept.size) { x[kept[it]] }, distance)
        return Result(selected, DoubleArray(selected.size) { x[selected[it]] })
    }

    private fun localMaxima(x: DoubleArray): List<Int> {
        val midpoints = mutableListOf<Int>()
        var i = 1
        val iMax = x.size - 1
        while (i < iMax) {
            if (x[i - 1] < x[i]) {
                var iAhead = i + 1
                while (iAhead < iMax && x[iAhead] == x[i]) iAhead++
                if (x[iAhead] < x[i]) {
                    val leftEdge = i
                    val rightEdge = iAhead - 1
                    midpoints.add((leftEdge + rightEdge) / 2)
                    i = iAhead
                } else {
                    i = iAhead
                }
            } else {
                i++
            }
        }
        return midpoints
    }

    /** peaks must be sorted ascending (localMaxima produces them that way). */
    private fun selectByDistance(peaks: IntArray, priorityData: DoubleArray, distance: Int): IntArray {
        val n = peaks.size
        val keep = BooleanArray(n) { true }
        // argsort priorityData ascending -> process from the end (highest priority first)
        val priorityOrder = (0 until n).sortedBy { priorityData[it] }
        for (i in n - 1 downTo 0) {
            val j = priorityOrder[i]
            if (!keep[j]) continue
            var k = j - 1
            while (k >= 0 && peaks[j] - peaks[k] < distance) {
                keep[k] = false
                k--
            }
            k = j + 1
            while (k < n && peaks[k] - peaks[j] < distance) {
                keep[k] = false
                k++
            }
        }
        return (0 until n).filter { keep[it] }.map { peaks[it] }.toIntArray()
    }
}
