package tennis.engine.segment

import tennis.engine.audio.Transient
import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import kotlin.test.Test
import kotlin.test.assertEquals

class ClusterTest {
    @Test
    fun `matches segment py's real group, split and pick output on every documented case`() {
        val fixture = Fixtures.load("/segment/cases.json")
        val gap = fixture["gap"].asDouble()
        val minStrength = fixture["min_strength"].asDouble()

        for (case in fixture["cases"].asArray()) {
            val name = case["name"].asString()
            val input = case["input"].asArray().map {
                Transient(
                    time = it["time"].asDouble(),
                    strength = it["strength"].asDouble(),
                    hfRatio = it["hf_ratio"].asDouble(),
                )
            }

            val groups = Cluster.group(input, gap, minStrength)
            val expectedGroups = case["expected_groups"].asArray().map { g -> g.asArray().map { it.asDouble() } }
            assertEquals(expectedGroups, groups.map { g -> g.map { it.time } }, "$name: groups")

            val subgroups = groups.flatMap { Cluster.split(it, gap) }
            val expectedSubgroups = case["expected_subgroups"].asArray().map { g -> g.asArray().map { it.asDouble() } }
            assertEquals(expectedSubgroups, subgroups.map { g -> g.map { it.time } }, "$name: subgroups")

            val picks = subgroups.map { sub -> sub.maxBy { it.strength }.time }
            val expectedPicks = case["expected_picks"].asArray().map { it.asDouble() }
            assertEquals(expectedPicks, picks, "$name: picks")
        }
    }
}
