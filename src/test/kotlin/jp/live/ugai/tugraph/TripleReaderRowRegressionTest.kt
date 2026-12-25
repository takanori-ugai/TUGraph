package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.nio.file.Files

class TripleReaderRowRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val csv = Files.createTempFile("triples", ".csv")
            val tsv = Files.createTempFile("triples", ".tsv")
            try {
                Files.writeString(csv, "0,1\n2,3,4,5\n")
                Files.writeString(tsv, "2\n0 1\n2 3 4 5\n")
                val csvError = assertThrows<IllegalArgumentException> { CsvToNdarray(manager).read(csv.toString()) }
                val tsvError = assertThrows<IllegalArgumentException> { TsvToNdarray(manager).read(tsv.toString()) }
                assertTrue(csvError.message.orEmpty().contains("CSV record 1 "))
                assertTrue(tsvError.message.orEmpty().contains("TSV line 2 "))

                for ((prefix, location) in listOf("" to 1, "0,1,2\n" to 2)) {
                    Files.writeString(csv, "${prefix}0,1,2,3,4,5\n")
                    val error = assertThrows<IllegalArgumentException> { CsvToNdarray(manager).read(csv.toString()) }
                    assertTrue(error.message.orEmpty().contains("CSV record $location "))
                }
                for ((prefix, location) in listOf("" to 1, "0 1 2\n" to 2)) {
                    Files.writeString(tsv, "${prefix}0 1 2 3 4 5\n")
                    val error = assertThrows<IllegalArgumentException> { TsvToNdarray(manager).read(tsv.toString()) }
                    assertTrue(error.message.orEmpty().contains("TSV line $location "))
                }
                for (header in listOf("bad", "-1")) {
                    Files.writeString(tsv, "$header\n0 1 2\n")
                    assertThrows<IllegalArgumentException> { TsvToNdarray(manager).read(tsv.toString()) }
                }
                Files.writeString(tsv, "0 1 2\n")
                TsvToNdarray(manager).read(tsv.toString()).use { assertEquals(Shape(1, 3), it.shape) }
                Files.writeString(tsv, "2\n0 1 2\n2 3 4\n")
                TsvToNdarray(manager).read(tsv.toString()).use { assertEquals(Shape(2, 3), it.shape) }
            } finally {
                Files.deleteIfExists(csv)
                Files.deleteIfExists(tsv)
            }
        }
    }
}
