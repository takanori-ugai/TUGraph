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
                    .forName("jp.live.ugai.tugraph.Test6Kt")
                    .getMethod("main", Array<String>::class.java)
                    .invoke(null, emptyArray<String>())
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        assertTrue(output.lineSequence().count { it.startsWith("HIT@10 : ") } == 2, output)
        assertTrue(output.lineSequence().count { it.startsWith("MRR : ") } == 2, output)
    }
}
