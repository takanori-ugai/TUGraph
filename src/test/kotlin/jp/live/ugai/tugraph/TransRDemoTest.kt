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
    fun fastTransRTrainsAndReloadsWithUnequalDimensions(
        @TempDir splits: Path,
    ) {
        val train = Files.writeString(splits.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n")
        val valid = Files.writeString(splits.resolve("valid.tsv"), "0\t0\t2\n")
        val test = Files.writeString(splits.resolve("test.tsv"), "2\t0\t1\n")
        val outputPath = splits.resolve("transr.params")
        val args =
            arrayOf(
                "--model",
                "transr",
                "--train",
                train.toString(),
                "--valid",
                valid.toString(),
                "--test",
                test.toString(),
                "--embedding-dim",
                "3",
                "--relation-dim",
                "2",
                "--threads",
                "2",
                "--batches-per-epoch",
                "2",
                "--epochs",
                "2",
                "--seed",
                "42",
                "--device",
                "cpu",
            )
        val original = System.out
        val buffer = ByteArrayOutputStream()
        PrintStream(buffer, true, Charsets.UTF_8).use { captured ->
            try {
                System.setOut(captured)
                RunEmbedding.main(args + arrayOf("--model-output", outputPath.toString()))
                RunEmbedding.main(args + arrayOf("--model-input", outputPath.toString(), "--rank", "raw"))
            } finally {
                System.setOut(original)
            }
        }
        val output = buffer.toString(Charsets.UTF_8)
        assertTrue(output.contains("Fast TransR epoch 2:") && output.contains("updates=4"), output)
        assertTrue(output.contains("Loaded model from"), output)
        assertTrue(output.lineSequence().any { it.startsWith("test raw ") && it.contains("MR") }, output)
        assertTrue(output.lineSequence().any { it.startsWith("test filtered ") && it.contains("MR") }, output)
    }
}
