package tennis.engine.session

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.metrics.Metrics
import kotlin.test.Test
import kotlin.test.assertEquals

class MetricsCsvTest {
    @Test
    fun `writes metrics csv byte for byte as the desktop does`() {
        val cases = Fixtures.load("/session/metrics_csv.json")["cases"].asArray()
        check(cases.size >= 4) { "metrics_csv fixture shrank to ${cases.size} cases" }
        for (case in cases) {
            val values = (case["values"] as Json.Obj).map.mapValues { it.value.asDoubleArray() }
            val n = values.values.maxOfOrNull { it.size } ?: 0
            // Per-serve maps, as Metrics.serve returns them; a metric a serve
            // did not measure is simply absent from that serve's map.
            val perServe = (0 until n).map { i ->
                values.filterValues { i < it.size }.mapValues { it.value[i] }
            }
            val reading = (case["reading"] as Json.Obj).map.mapValues { it.value.asDouble() }
            assertEquals(case["expected"].asString(), MetricsCsv.write(Metrics.summarise(perServe, "side", reading)),
                         case["name"].asString())
        }
    }

    @Test
    fun `numbers print like python's round to three places`() {
        assertEquals("12.0", MetricsCsv.py3(12.0))
        assertEquals("0.5", MetricsCsv.py3(0.5))
        assertEquals("-0.0", MetricsCsv.py3(-0.0004))
        assertEquals("2.675", MetricsCsv.py3(2.6749999))
        assertEquals("0.001", MetricsCsv.py3(0.0005))   // binary 0.0005 is just above half
        assertEquals("171.5", MetricsCsv.py3(171.5))
    }
}
