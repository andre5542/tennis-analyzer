package tennis.app.audio

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaFormat
import tennis.app.video.Clip
import tennis.app.video.Clip.Companion.intOr
import tennis.app.video.Clip.Companion.mime
import tennis.engine.audio.Transient
import tennis.engine.audio.Transients
import java.nio.ByteOrder

/** Decodes a clip's sound straight into the impact detector; the samples are never all held. */
object ClipAudio {
    class Heard(val transients: List<Transient>, val sampleRate: Int, val samples: Long)

    /**
     * Impacts in seconds from the first VIDEO frame. Phones start the two tracks up to a sixth of
     * a second apart (`videoio.AUDIO_START_MAX`), which on the desktop mistimes a whole session
     * until someone sets its offset by hand; here both start times are known, so it is taken out.
     */
    fun listen(clip: Clip, cancelled: () -> Boolean = { false }): Heard {
        val ex = clip.open()
        try {
            val track = (0 until ex.trackCount).first { ex.getTrackFormat(it).mime.startsWith("audio/") }
            val format = ex.getTrackFormat(track)
            ex.selectTrack(track)
            val codec = MediaCodec.createDecoderByType(format.mime)
            try {
                codec.configure(format, null, null, 0)
                codec.start()
                val info = MediaCodec.BufferInfo()
                var rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                var float = false
                var stream: Transients.Stream? = null
                var startUs = 0L
                var fed = false
                while (true) {
                    if (cancelled()) throw InterruptedException()
                    if (!fed) {
                        val i = codec.dequeueInputBuffer(TIMEOUT_US)
                        if (i >= 0) {
                            val n = ex.readSampleData(codec.getInputBuffer(i)!!, 0)
                            if (n < 0) {
                                codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                fed = true
                            } else {
                                codec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                                ex.advance()
                            }
                        }
                    }
                    val o = codec.dequeueOutputBuffer(info, TIMEOUT_US)
                    if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        // What comes out can differ from what the container says (HE-AAC doubles the rate).
                        val f = codec.outputFormat
                        rate = f.intOr(MediaFormat.KEY_SAMPLE_RATE, rate)
                        channels = f.intOr(MediaFormat.KEY_CHANNEL_COUNT, channels)
                        float = f.intOr(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT) ==
                            AudioFormat.ENCODING_PCM_FLOAT
                    }
                    if (o < 0) continue
                    if (info.size > 0) {
                        val s = stream ?: Transients.Stream(rate.toDouble()).also {
                            stream = it
                            startUs = info.presentationTimeUs
                        }
                        val buf = codec.getOutputBuffer(o)!!.order(ByteOrder.nativeOrder())
                        buf.position(info.offset).limit(info.offset + info.size)
                        if (float) {
                            val b = buf.asFloatBuffer()
                            while (b.remaining() >= channels) {
                                var sum = 0.0
                                repeat(channels) { sum += b.get() }
                                s.push(sum / channels)
                            }
                        } else {
                            val b = buf.asShortBuffer()
                            while (b.remaining() >= channels) {
                                var sum = 0
                                repeat(channels) { sum += b.get() }
                                s.push(sum / (32768.0 * channels))
                            }
                        }
                    }
                    codec.releaseOutputBuffer(o, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
                codec.stop()
                val shift = (startUs - clip.index.firstUs) / 1e6
                val found = stream?.finish().orEmpty().map { it.copy(time = it.time + shift) }
                return Heard(found, rate, stream?.samples ?: 0)
            } finally {
                codec.release()
            }
        } finally {
            ex.release()
        }
    }

    private const val TIMEOUT_US = 10_000L
}
