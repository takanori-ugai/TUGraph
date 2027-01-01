# Link prediction benchmark data

Each dataset directory contains the exact files used for the linked benchmarks.
`train.tsv`, `valid.tsv`, and `test.tsv` contain tab-separated head entity ID,
relation ID, and tail entity ID, with no header. `entities.tsv` and
`relations.tsv` map zero-based IDs to IRIs. `splits.json` records the row counts
and SHA-256 hashes of the split files. Both datasets use split seed 42.

## KGRC4SI-RDF 5.0.0

The event-link split in [kgrc4si-500](kgrc4si-500) was derived from all 706
scene files of the [KGRC4SI-RDF 5.0.0 release](https://github.com/KnowledgeGraphJapan/KGRC-RDF/releases/tag/5.0.0).
It retains distinct asserted IRI triples incident to an event, maps IRIs to
integer IDs, and partitions the triples into train, validation, and test sets.
See the [benchmark protocol](../../doc/BENCHMARKS.md#kgrc4si-rdf-500-event-link-benchmark).

The source dataset credits Shusaku Egami and others and is based on
[VirtualHome2KG](https://github.com/aistairc/VirtualHome2KG).
The derived data is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [upstream attribution](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/5.0.0/README.md#license).

## SpeckledBand

The split in [speckledband](speckledband) was derived from
[SpeckledBand.ttl](https://github.com/UgaiSoftwares2/TransE/blob/854ae226d6edb725d9c12c39b238c42012e07ce0/SpeckledBand.ttl)
from the TransE Paper branch. It retains distinct asserted IRI triples,
excludes literals, maps IRIs to integer IDs, and partitions the triples into
train, validation, and test sets. See the
[benchmark protocol](../../doc/BENCHMARKS.md#speckledband-benchmark).

The source metadata credits SIG-SWO, JSAI. The derived data is distributed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
