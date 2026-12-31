package jp.live.ugai.tugraph

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.parallel.ResourceLock
import org.junit.jupiter.api.parallel.Resources
import java.io.ByteArrayOutputStream
import java.io.PrintStream

class TransHDemoTest {
    @Test
    @ResourceLock(Resources.SYSTEM_OUT)
    fun sampleDemoReportsHeadAndTailRanks() {
        val original = System.out
        val buffer = ByteArrayOutputStream()
        PrintStream(buffer, true, Charsets.UTF_8).use { captured ->
            try {
                System.setOut(captured)
                RunEmbedding.main(arrayOf("--model", "transh", "--epochs", "1", "--device", "cpu"))
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        for (direction in listOf("head", "tail")) {
            val ranking = output.lineSequence().single { it.startsWith("train filtered $direction ") }
            assertTrue(ranking.contains("HIT@10") && ranking.contains("MRR"), ranking)
        }
    }
}
