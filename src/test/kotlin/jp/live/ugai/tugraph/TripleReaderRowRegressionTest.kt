package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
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
                assertThrows<IllegalArgumentException> { CsvToNdarray(manager).read(csv.toString()) }
                assertThrows<IllegalArgumentException> { TsvToNdarray(manager).read(tsv.toString()) }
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
