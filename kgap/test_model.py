import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from .model import GraphLearner, LayerwisePrompt, graph_loss


class KGaPTest(unittest.TestCase):
    def test_graph_learning_scores_and_gradients(self):
        torch.manual_seed(0)
        edges = torch.tensor([[0, 0, 1], [1, 1, 0], [0, 2, 0], [1, 2, 1], [2, 2, 2]])
        triples = edges[:2]
        for scorer in ("conve", "transe"):
            with self.subTest(scorer=scorer):
                graph = GraphLearner(torch.randn(3, 5), torch.randn(2, 5), edges, 4, 2, 2, scorer)
                entities, relations = graph()
                scores = graph.scores(entities, relations, triples)
                self.assertEqual(scores.shape, (2, 2, 3))
                graph_loss(scores, triples[:, 2]).backward()
                gradient = graph.layers[0].projection.grad
                self.assertTrue(gradient.isfinite().all())
                self.assertGreater(gradient.abs().sum().item(), 0)

    def test_each_decoder_layer_gets_a_gradient_without_unfreezing_llama(self):
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=32,
        )
        llama = LlamaForCausalLM(config)
        model = LayerwisePrompt(llama, torch.randn(3, 2, 4), torch.randn(2, 4), 1, 8)
        model.train()
        ids = torch.tensor([[1, 3, 4]])
        logits = model(torch.tensor([0]), torch.tensor([1]), ids, torch.ones_like(ids))
        self.assertEqual(logits.shape, (1, 3, 16))
        logits.square().mean().backward()
        gradients = model.project[-1].weight.grad.reshape(2, 16, 8)
        self.assertTrue((gradients.abs().sum(dim=(1, 2)) > 0).all())
        self.assertTrue(all(parameter.grad is None for parameter in llama.parameters()))
        self.assertFalse(llama.training)


if __name__ == "__main__":
    unittest.main()
