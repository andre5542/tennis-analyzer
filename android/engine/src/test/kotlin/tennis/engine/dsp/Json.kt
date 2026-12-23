package tennis.engine.dsp

/**
 * Hand-rolled JSON reader for the fixtures under src/test/resources -- test
 * code only, so this avoids pulling in a JSON dependency (CLAUDE.md: "no new
 * dependencies without a strong reason") for something ~80 lines covers.
 * Only the subset fixtures.py actually emits: objects, arrays, numbers,
 * strings, booleans, null. No escapes beyond \" and \\ (fixtures.py never
 * writes anything that needs more).
 */
sealed class Json {
    data class Obj(val map: Map<String, Json>) : Json()
    data class Arr(val list: List<Json>) : Json()
    data class Num(val value: Double) : Json()
    data class Str(val value: String) : Json()
    data class Bool(val value: Boolean) : Json()
    object Null : Json()

    operator fun get(key: String): Json = (this as Obj).map.getValue(key)
    fun asDouble(): Double = if (this is Null) Double.NaN else (this as Num).value
    fun asInt(): Int = asDouble().toInt()
    fun asString(): String = (this as Str).value
    fun asArray(): List<Json> = (this as Arr).list
    fun asDoubleArray(): DoubleArray = asArray().map { it.asDouble() }.toDoubleArray()
    fun asDoubleMatrix(): Array<DoubleArray> = asArray().map { it.asDoubleArray() }.toTypedArray()

    companion object {
        fun parse(text: String): Json = Parser(text).parseValue().also { }

        private class Parser(val s: String) {
            var i = 0

            fun parseValue(): Json {
                skipWs()
                return when (s[i]) {
                    '{' -> parseObject()
                    '[' -> parseArray()
                    '"' -> Str(parseString())
                    't' -> { expect("true"); Bool(true) }
                    'f' -> { expect("false"); Bool(false) }
                    'n' -> { expect("null"); Null }
                    else -> parseNumber()
                }
            }

            fun parseObject(): Obj {
                i++ // {
                val map = LinkedHashMap<String, Json>()
                skipWs()
                if (s[i] == '}') { i++; return Obj(map) }
                while (true) {
                    skipWs()
                    val key = parseString()
                    skipWs()
                    require(s[i] == ':'); i++
                    val value = parseValue()
                    map[key] = value
                    skipWs()
                    when (s[i]) {
                        ',' -> { i++; continue }
                        '}' -> { i++; break }
                        else -> error("bad object at $i")
                    }
                }
                return Obj(map)
            }

            fun parseArray(): Arr {
                i++ // [
                val list = mutableListOf<Json>()
                skipWs()
                if (s[i] == ']') { i++; return Arr(list) }
                while (true) {
                    list.add(parseValue())
                    skipWs()
                    when (s[i]) {
                        ',' -> { i++; continue }
                        ']' -> { i++; break }
                        else -> error("bad array at $i")
                    }
                }
                return Arr(list)
            }

            fun parseString(): String {
                require(s[i] == '"'); i++
                val sb = StringBuilder()
                while (s[i] != '"') {
                    if (s[i] == '\\') {
                        i++
                        when (s[i]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            'n' -> sb.append('\n')
                            't' -> sb.append('\t')
                            // Missing until the metrics.csv fixture, whose
                            // expected text ends every line in \r\n: an
                            // unknown escape fell through as its own letter.
                            'r' -> sb.append('\r')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            '/' -> sb.append('/')
                            'u' -> { sb.append(s.substring(i + 1, i + 5).toInt(16).toChar()); i += 4 }
                            else -> error("bad escape \\${s[i]} at $i")
                        }
                    } else {
                        sb.append(s[i])
                    }
                    i++
                }
                i++ // closing quote
                return sb.toString()
            }

            fun parseNumber(): Num {
                val start = i
                if (s[i] == '-') i++
                while (i < s.length && (s[i].isDigit() || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) i++
                return Num(s.substring(start, i).toDouble())
            }

            fun skipWs() {
                while (i < s.length && s[i].isWhitespace()) i++
            }

            fun expect(lit: String) {
                require(s.regionMatches(i, lit, 0, lit.length)) { "expected $lit at $i" }
                i += lit.length
            }
        }
    }
}
