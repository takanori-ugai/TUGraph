package jp.live.ugai.tugraph

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.parallel.ResourceLock
import org.junit.jupiter.api.parallel.Resources
import java.io.ByteArrayOutputStream
import java.io.PrintStream

class ConvEDemoTest {
    @Test
    @ResourceLock(Resources.SYSTEM_OUT)
    fun sampleDemoReportsHeadAndTailRanks() {
        val original = System.out
        val buffer = ByteArrayOutputStream()
        PrintStream(buffer, true, Charsets.UTF_8).use { captured ->
            try {
                System.setOut(captured)
                runConvEDemo()
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        assertTrue(output.lineSequence().any { it.startsWith("Training-data head ranking ") && it.contains("MRR") }, output)
        assertTrue(output.lineSequence().any { it.startsWith("Training-data tail ranking ") && it.contains("MRR") }, output)
    }
}
