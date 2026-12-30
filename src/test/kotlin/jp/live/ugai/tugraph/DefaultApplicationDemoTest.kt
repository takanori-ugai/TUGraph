package jp.live.ugai.tugraph

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.parallel.ResourceLock
import org.junit.jupiter.api.parallel.Resources
import java.io.ByteArrayOutputStream
import java.io.PrintStream

class DefaultApplicationDemoTest {
    @Test
    @ResourceLock(Resources.SYSTEM_OUT)
    fun defaultApplicationReportsHeadAndTailRanks() {
        val original = System.out
        val buffer = ByteArrayOutputStream()
        PrintStream(buffer, true, Charsets.UTF_8).use { captured ->
            try {
                System.setOut(captured)
                Class
                    .forName("jp.live.ugai.tugraph.RunEmbedding")
                    .getMethod("main", Array<String>::class.java)
                    .invoke(null, arrayOf("--model", "fast-transe", "--epochs", "1", "--device", "cpu"))
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        assertTrue(output.lineSequence().count { it.startsWith("train filtered ") && "HIT@10" in it } == 2, output)
        assertTrue(output.lineSequence().count { it.startsWith("train filtered ") && "MRR" in it } == 2, output)
    }
}
