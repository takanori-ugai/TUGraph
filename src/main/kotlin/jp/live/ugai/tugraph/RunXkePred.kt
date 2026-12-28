package jp.live.ugai.tugraph

/** Evaluate XKE using an explanation graph generated from the teacher's predicted triples. */
object RunXkePred {
    @JvmStatic
    fun main(args: Array<String>) = RunXkeTrue.run(args, predicted = true)
}
