package tennis.engine.session

import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import tennis.engine.toss.Toss
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.IOException
import java.util.zip.CRC32

/**
 * What an unfinished analysis has read so far, one file a piece, so that a phone that stops it
 * costs the piece in hand and nothing before it.
 *
 * Only what is slow to read is kept, bit for bit as it was read. Everything worked out from it is
 * worked out again by the same code, so a resumed session cannot part from an uninterrupted one.
 *
 * A file counts only when it arrived whole and says it was made for this [key] under this name.
 * Any other is as good as missing: that piece is read again. [wrote] is called after each one kept.
 */
class SavedWork(val dir: File, private val key: String, private val wrote: () -> Unit = {}) {
    /** Pieces given back, and files that were there and could not be used. */
    var used = 0; private set
    var refused = 0; private set

    fun tracks(name: String): List<PoseTrack>? = read(name) { d -> List(d.count(MAX_TRACKS)) { track(d) } }

    fun save(name: String, tracks: List<PoseTrack>) = write(name) { d ->
        d.writeInt(tracks.size)
        for (t in tracks) {
            d.writeInt(t.serveIndex); d.writeInt(t.startFrame); d.writeDouble(t.fps); d.writeInt(t.nFrames)
            for (f in 0 until t.nFrames) for (j in 0 until Landmark.COUNT) {
                d.writeDouble(t.xy[f][j][0]); d.writeDouble(t.xy[f][j][1]); d.writeDouble(t.visibility[f][j])
            }
        }
    }

    fun toss(name: String): Toss.Seen? = read(name) { d ->
        Toss.Seen(d.readInt(), d.readInt(), d.readDouble(), d.readDouble(), buildMap {
            repeat(d.count(MAX_TRACKS)) {
                val detector = d.readUTF()
                val n = d.count(MAX_FRAMES)
                put(detector, Toss.Track(IntArray(n) { d.readInt() }, DoubleArray(n) { d.readDouble() }, DoubleArray(n) { d.readDouble() }))
            }
        })
    }

    fun save(name: String, seen: Toss.Seen) = write(name) { d ->
        d.writeInt(seen.serve); d.writeInt(seen.contact); d.writeDouble(seen.torso); d.writeDouble(seen.midline)
        d.writeInt(seen.tracks.size)
        for ((detector, t) in seen.tracks) {
            d.writeUTF(detector)
            d.writeInt(t.n)
            t.frames.forEach(d::writeInt); t.x.forEach(d::writeDouble); t.y.forEach(d::writeDouble)
        }
    }

    /** What `Timing.agree` votes on: when each strike was heard, and the last picture with the ball. */
    fun ends(name: String): List<Pair<Double, Int>>? = read(name) { d -> List(d.count(MAX_TRACKS)) { d.readDouble() to d.readInt() } }

    fun saveEnds(name: String, ends: List<Pair<Double, Int>>) = write(name) { d ->
        d.writeInt(ends.size)
        for ((heard, last) in ends) { d.writeDouble(heard); d.writeInt(last) }
    }

    fun forget() { dir.deleteRecursively() }

    private fun track(d: DataInputStream): PoseTrack {
        val serve = d.readInt(); val start = d.readInt(); val fps = d.readDouble(); val n = d.count(MAX_FRAMES)
        val vis = Array(n) { DoubleArray(Landmark.COUNT) }
        val xy = Array(n) { f -> Array(Landmark.COUNT) { j -> doubleArrayOf(d.readDouble(), d.readDouble()).also { vis[f][j] = d.readDouble() } } }
        return PoseTrack(serve, start, fps, xy, vis)
    }

    private fun DataInputStream.count(most: Int) = readInt().also { if (it !in 0..most) throw IOException("count $it") }

    private fun file(name: String) = File(dir, "$name.bin")

    private fun <T> read(name: String, body: (DataInputStream) -> T): T? {
        val f = file(name)
        if (!f.exists()) return null
        val out = runCatching {
            val all = f.readBytes()
            val size = all.size - Long.SIZE_BYTES
            if (size < 0 || DataInputStream(ByteArrayInputStream(all, size, Long.SIZE_BYTES)).readLong() != sum(all, size)) throw IOException("not whole")
            DataInputStream(ByteArrayInputStream(all, 0, size)).let { d ->
                if (d.readInt() != FORMAT || d.readUTF() != key || d.readUTF() != name) throw IOException("made for something else")
                body(d).also { if (d.available() > 0) throw IOException("${d.available()} bytes over") }
            }
        }.getOrNull()
        if (out == null) refused++ else used++
        return out
    }

    /** False when it could not be written: a full disk costs the resuming, never the analysis. */
    private fun write(name: String, body: (DataOutputStream) -> Unit): Boolean {
        val part = File(dir, "$name.part")
        return try {
            dir.mkdirs()
            val bytes = ByteArrayOutputStream()
            DataOutputStream(bytes).run { writeInt(FORMAT); writeUTF(key); writeUTF(name); body(this) }
            DataOutputStream(bytes).writeLong(bytes.toByteArray().let { sum(it, it.size) })
            part.writeBytes(bytes.toByteArray())
            // Renamed once complete, so a stop in here leaves no half piece under the name.
            part.renameTo(file(name)).also { if (it) wrote() }
        } catch (e: IOException) {
            part.delete()
            false
        }
    }

    private fun sum(b: ByteArray, size: Int) = CRC32().apply { update(b, 0, size) }.value

    companion object {
        /** Bump when the layout of these files changes. */
        private const val FORMAT = 0x54570001
        // Far above anything real: what a damaged count may cost in memory before it is refused.
        private const val MAX_TRACKS = 1000
        private const val MAX_FRAMES = 100_000

        /** Clears out work nobody came back for within [days]. */
        fun prune(root: File, days: Int, now: Long = System.currentTimeMillis()) {
            for (d in root.listFiles().orEmpty())
                if (d.isDirectory && now - d.lastModified() > days * 24L * 3600 * 1000) d.deleteRecursively()
        }
    }
}
