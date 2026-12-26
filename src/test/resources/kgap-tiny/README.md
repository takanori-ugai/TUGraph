# Synthetic KGaP fixture

These randomly initialized fixtures contain a one-layer BERT encoder, a two-layer Llama decoder, and a twelve-token WordLevel tokenizer. Both models use hidden size 16 and two attention heads. No pretrained weights or external data are included. The runner tests use the fixtures to exercise training, ranking, and model export without downloading checkpoints.
