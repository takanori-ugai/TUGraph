package jp.live.ugai.tugraph

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import org.junit.jupiter.api.parallel.ResourceLock
import org.junit.jupiter.api.parallel.Resources
import java.io.ByteArrayOutputStream
import java.io.PrintStream
import java.nio.file.Files
import java.nio.file.Path

class TransRDemoTest {
    @Test
    @ResourceLock(Resources.SYSTEM_OUT)
    fun paperProtocolReportsRawAndFilteredMetrics(
        @TempDir splits: Path,
    ) {
        val train = Files.writeString(splits.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n")
        val valid = Files.writeString(splits.resolve("valid.tsv"), "0\t0\t2\n")
        val test = Files.writeString(splits.resolve("test.tsv"), "2\t0\t1\n")
        val original = System.out
        val buffer = ByteArrayOutputStream()
        PrintStream(buffer, true, Charsets.UTF_8).use { captured ->
            try {
                System.setOut(captured)
                RunEmbedding.main(
                    arrayOf(
                        "--model",
                        "transr",
                        "--train",
                        train.toString(),
                        "--valid",
                        valid.toString(),
                        "--test",
                        test.toString(),
                        "--transr-paper",
                        "true",
                        "--epochs",
                        "2",
                        "--device",
                        "cpu",
                    ),
                )
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        assertTrue(output.contains("TransR pretraining checkpoint: "), output)
        assertTrue(output.lineSequence().any { it.startsWith("test raw ") && it.contains("MR") }, output)
        assertTrue(output.lineSequence().any { it.startsWith("test filtered ") && it.contains("MR") }, output)
    }
}
