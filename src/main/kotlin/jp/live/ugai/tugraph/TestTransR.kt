package jp.live.ugai.tugraph

/** Runs Fast TransR on the bundled sample or on three ID-mapped TSV splits. */
fun main(args: Array<String>) = runTransRDemo(args)

internal fun runTransRDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 3) { "Usage: TestTransR [train.tsv valid.tsv test.tsv]" }
    val splits =
        if (args.isEmpty()) {
            arrayOf("--epochs", NEPOCH.toString())
        } else {
            arrayOf("--train", args[0], "--valid", args[1], "--test", args[2], "--format", "tsv")
        }
    RunEmbedding.main(arrayOf("--model", "transr", *splits))
}
