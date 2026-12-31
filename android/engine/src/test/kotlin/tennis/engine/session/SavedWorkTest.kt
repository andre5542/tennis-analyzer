package tennis.engine.session

import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import tennis.engine.toss.Toss
import java.io.File
import java.nio.file.Files
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class SavedWorkTest {
    private val root = Files.createTempDirectory("work").toFile()
    private val work = SavedWork(File(root, "a"), "video A, from the side")

    @AfterTest fun clean() { root.deleteRecursively() }

    private fun track(seed: Int, n: Int = 7) = Random(seed).let { r ->
        PoseTrack(seed, 100 + seed, 59.94, Array(n) { Array(Landmark.COUNT) { doubleArrayOf(r.nextDouble() * 1920, if (r.nextInt(5) == 0) Double.NaN else r.nextDouble()) } },
            Array(n) { DoubleArray(Landmark.COUNT) { r.nextDouble() } })
    }

    private fun same(a: PoseTrack, b: PoseTrack) {
        assertEquals(listOf<Any>(a.serveIndex, a.startFrame, a.fps, a.nFrames), listOf<Any>(b.serveIndex, b.startFrame, b.fps, b.nFrames))
        for (t in 0 until a.nFrames) {
            assertContentEquals(a.visibility[t], b.visibility[t])
            for (j in 0 until Landmark.COUNT) assertContentEquals(a.xy[t][j], b.xy[t][j])
        }
    }

    private fun file(name: String) = File(work.dir, "$name.bin")

    @Test
    fun `pose comes back bit for bit, gaps included`() {
        val had = listOf(track(1), track(2, 3), track(3, 0))
        assertTrue(work.save("serve-001", had))
        val back = assertNotNull(SavedWork(work.dir, "video A, from the side").tracks("serve-001"))
        assertEquals(3, back.size)
        had.zip(back).forEach { (a, b) -> same(a, b) }
        assertNull(work.tracks("serve-002"))
        assertEquals(0, work.refused, "a piece not read yet is not a bad one")
    }

    @Test
    fun `where the tosses ended comes back as it was`() {
        val had = listOf(812.375 to 811, 1650.1 to 1649)
        assertTrue(work.saveEnds("timing", had))
        assertEquals(had, work.ends("timing"))
        assertNull(work.ends("serve-001"))
    }

    @Test
    fun `a toss comes back with every detector in its place`() {
        val seen = Toss.Seen(4, 812, 151.25, 933.5, linkedMapOf(
            "motion" to Toss.Track(intArrayOf(1, 2), doubleArrayOf(3.5, Double.NaN), doubleArrayOf(5.0, 6.0)),
            "colour" to Toss.Track(IntArray(0), DoubleArray(0), DoubleArray(0))))
        work.save("toss-004", seen)
        val back = assertNotNull(work.toss("toss-004"))
        assertEquals(listOf<Any>(4, 812, 151.25, 933.5), listOf<Any>(back.serve, back.contact, back.torso, back.midline))
        assertEquals(listOf("motion", "colour"), back.tracks.keys.toList())
        assertContentEquals(intArrayOf(1, 2), back.tracks.getValue("motion").frames)
        assertContentEquals(doubleArrayOf(3.5, Double.NaN), back.tracks.getValue("motion").x)
    }

    @Test
    fun `a damaged piece is read again, wherever the damage is`() {
        work.save("serve-001", listOf(track(1, 2)))
        val good = file("serve-001").readBytes()
        val spots = (0 until good.size step 97) + listOf(1, 5, good.size - 9, good.size - 1)
        for (i in spots) {
            file("serve-001").writeBytes(good.copyOf().also { it[i] = (it[i].toInt() xor 0x10).toByte() })
            assertNull(work.tracks("serve-001"), "byte $i")
        }
        for (n in listOf(0, 3, 8, 20, good.size / 2, good.size - 1)) {
            file("serve-001").writeBytes(good.copyOf(n))
            assertNull(work.tracks("serve-001"), "cut to $n bytes")
        }
        file("serve-001").writeBytes(good + 0)
        assertNull(work.tracks("serve-001"), "a byte over")
        assertEquals(0, work.used)
        assertEquals(spots.size + 7, work.refused)
        // Reading it again puts it right.
        work.save("serve-001", listOf(track(1, 2)))
        assertNotNull(work.tracks("serve-001"))
    }

    @Test
    fun `a piece of another video, or of another serve, is not taken`() {
        val other = SavedWork(File(root, "b"), "video B, from the side")
        other.save("serve-001", listOf(track(1)))
        work.save("serve-002", listOf(track(2)))
        File(other.dir, "serve-001.bin").copyTo(file("serve-001"))
        assertNull(work.tracks("serve-001"))
        file("serve-002").copyTo(file("serve-003"))
        assertNull(work.tracks("serve-003"))
        work.save("toss-001", listOf(track(1)))
        assertNull(work.toss("toss-001"))
        assertNotNull(work.tracks("serve-002"))
    }

    @Test
    fun `nowhere to write is no reason to stop`() {
        val taken = File(root, "taken").apply { writeText("a file where the folder should go") }
        val w = SavedWork(taken, "x")
        assertFalse(w.save("serve-001", listOf(track(1))))
        assertNull(w.tracks("serve-001"))
    }

    @Test
    fun `old work is cleared out and new work left`() {
        work.save("serve-001", listOf(track(1)))
        val old = SavedWork(File(root, "old"), "x").also { it.save("serve-001", listOf(track(1))) }
        val day = 24L * 3600 * 1000
        old.dir.setLastModified(System.currentTimeMillis() - 8 * day)
        SavedWork.prune(root, 7)
        assertFalse(old.dir.exists())
        assertNotNull(work.tracks("serve-001"))
        work.forget()
        assertFalse(work.dir.exists())
    }
}
