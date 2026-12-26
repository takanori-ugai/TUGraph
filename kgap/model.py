"""Disentangled graph learning and layerwise prompting from Tang et al."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class GraphLayer(nn.Module):
    def __init__(self, clusters, num_relations, width):
        super().__init__()
        self.projection = nn.Parameter(
            torch.empty(num_relations, clusters, width).uniform_(-1, 1)
        )
        self.update_relation = nn.Linear(width, width, bias=False)

    def forward(self, entities, relations, edges):
        source, relation, neighbor = edges.unbind(1)
        projection = self.projection[relation]
        left = entities[source] * projection
        right = entities[neighbor] * projection
        logits = (left * right).sum(-1)
        rows = source[:, None].expand_as(logits)
        maxima = logits.new_full(entities.shape[:2], -torch.inf)
        maxima.scatter_reduce_(0, rows, logits.detach(), reduce="amax")
        weights = (logits - maxima[source]).exp()
        normalizer = logits.new_zeros(entities.shape[:2]).scatter_add_(0, rows, weights)
        message = right - relations[relation, None, :]
        message = message * (weights / normalizer[source]).unsqueeze(-1)
        aggregated = torch.zeros_like(entities).index_add_(0, source, message)
        return aggregated.tanh(), self.update_relation(relations)


class GraphLearner(nn.Module):
    def __init__(self, entity_text, relation_text, edges, width, clusters, layers, scorer):
        super().__init__()
        self.register_buffer("entity_text", entity_text)
        self.register_buffer("relation_text", relation_text)
        self.register_buffer("edges", edges)
        self.clusters = clusters
        self.input_projection = nn.Linear(entity_text.shape[-1], width)
        self.self_relation = nn.Parameter(torch.zeros(1, width))
        self.layers = nn.ModuleList(
            GraphLayer(clusters, len(relation_text) + 1, width) for _ in range(layers)
        )
        self.scorer = scorer
        self.side = math.ceil(math.sqrt(width))
        if scorer == "conve":
            self.convolution = nn.Conv2d(1, 32, (3, 3), padding=1)
            self.output = nn.Linear(64 * self.side**2, width)

    def forward(self):
        entities = self.input_projection(self.entity_text)[:, None, :]
        entities = entities.expand(-1, self.clusters, -1)
        relations = torch.cat((self.input_projection(self.relation_text), self.self_relation))
        for layer in self.layers:
            entities, relations = layer(entities, relations, self.edges)
        return entities, relations[:-1]

    def scores(self, entities, relations, triples):
        head, relation, _ = triples.unbind(1)
        heads = entities[head]
        rel = relations[relation, None, :]
        if self.scorer == "transe":
            query = heads + rel
            return 12 - (
                query.square().sum(-1, keepdim=True)
                + entities.square().sum(-1).T.unsqueeze(0)
                - 2 * torch.einsum("bkd,ekd->bke", query, entities)
            ).clamp_min(0)

        def grid(values):
            return F.pad(values, (0, self.side**2 - values.shape[-1])).reshape(
                -1, 1, self.side, self.side
            )

        inputs = torch.cat((grid(heads), grid(rel.expand_as(heads))), dim=2)
        query = self.output(self.convolution(inputs).relu().flatten(1)).relu()
        return torch.einsum("bkd,ekd->bke", query.reshape_as(heads), entities)


def graph_loss(scores, targets, confidence_weight=0.5):
    """Combine observed-link supervision with the detached SCS soft targets."""
    labels = targets[:, None].expand(scores.shape[:2])
    observed = F.cross_entropy(scores.transpose(1, 2), labels)
    count = max(1, math.ceil(scores.shape[-1] * 0.01))
    top, indices = scores.detach().topk(count, dim=-1)
    confidence = (top / 1.5).softmax(dim=-1)
    selected_log_probs = scores.log_softmax(dim=-1).gather(-1, indices)
    soft_loss = -(confidence * selected_log_probs).sum(dim=-1).mean()
    return (1 - confidence_weight) * observed + confidence_weight * soft_loss


class LayerwisePrompt(nn.Module):
    """Replace the prefix positions at the input of every frozen Llama layer."""

    def __init__(self, llama, entities, relations, prompt_length, hidden_width):
        super().__init__()
        self.llama = llama.requires_grad_(False).eval()
        self.register_buffer("entities", entities.detach(), persistent=False)
        self.register_buffer("relations", relations.detach(), persistent=False)
        self.prompt_length = prompt_length
        self.prefix_size = (entities.shape[1] + 1) * prompt_length
        config = llama.config
        self.project = nn.Sequential(
            nn.Linear(entities.shape[-1], hidden_width),
            nn.Tanh(),
            nn.Linear(hidden_width, config.num_hidden_layers * prompt_length * config.hidden_size),
        )

    def train(self, mode=True):
        super().train(mode)
        self.llama.eval()
        return self

    def forward(self, heads, relations, ids, attention_mask):
        structure = torch.cat((self.entities[heads], self.relations[relations, None]), dim=1)
        batch, groups, _ = structure.shape
        prefix = self.project(structure).reshape(
            batch, groups, self.llama.config.num_hidden_layers, self.prompt_length, -1
        ).transpose(1, 2).flatten(2, 3)
        backbone = self.llama.model
        text = backbone.embed_tokens(ids)
        initial = torch.cat((prefix[:, 0].to(text.dtype), text), dim=1)
        mask = torch.cat((attention_mask.new_ones(batch, self.prefix_size), attention_mask), dim=1)
        hooks = []
        for index, layer in enumerate(backbone.layers):
            def inject(_, args, kwargs, layer_index=index):
                states = args[0] if args else kwargs["hidden_states"]
                states = torch.cat(
                    (prefix[:, layer_index].to(states.dtype), states[:, self.prefix_size:]), dim=1
                )
                if args:
                    return (states, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": states}

            hooks.append(layer.register_forward_pre_hook(inject, with_kwargs=True))
        try:
            hidden = backbone(
                inputs_embeds=initial, attention_mask=mask, use_cache=False, return_dict=True
            ).last_hidden_state[:, self.prefix_size:]
            return self.llama.lm_head(hidden)
        finally:
            for hook in hooks:
                hook.remove()
