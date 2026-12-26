"""Train and evaluate KGaP on TUGraph-format knowledge graph splits."""
import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, LlamaForCausalLM

from .model import GraphLearner, LayerwisePrompt, graph_loss


def descriptions(path):
    by_id = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, value = line.split("\t", 1)
        index = int(key)
        if index in by_id or not value.strip():
            raise ValueError(f"{path}: duplicate ID or empty description: {index}")
        by_id[index] = value.strip()
    if not by_id or set(by_id) != set(range(len(by_id))):
        raise ValueError(f"{path}: IDs must be consecutive from 0")
    return [by_id[i] for i in range(len(by_id))]


def triples(path, entities, relations):
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if rows and len(rows[0]) == 1:
        if int(rows.pop(0)[0]) != len(rows):
            raise ValueError(f"{path}: triple count does not match header")
    result = []
    for row in rows:
        head, relation, tail = map(int, row)
        if not (0 <= head < entities and 0 <= tail < entities and 0 <= relation < relations):
            raise ValueError(f"{path}: out-of-range triple: {row}")
        result.append((head, relation, tail))
    if not result:
        raise ValueError(f"{path}: empty split")
    return result


def with_inverse(rows, relation_count):
    return rows + [(tail, relation + relation_count, head) for head, relation, tail in rows]


@torch.no_grad()
def encode_text(model_name, texts, batch_size, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    vectors = []
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[i:i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        vectors.append((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
    return torch.cat(vectors)


class InstructionData:
    def __init__(self, tokenizer, entity_text, relation_text, max_input_tokens):
        self.tokenizer = tokenizer
        self.max_input_tokens = max_input_tokens
        self.entity_text = entity_text
        self.relation_text = relation_text
        if tokenizer.eos_token_id is None:
            raise ValueError("The decoder tokenizer must define an EOS token")
        self.targets = [
            tokenizer.encode(" " + text, add_special_tokens=False) + [tokenizer.eos_token_id]
            for text in entity_text
        ]
        if len(set(map(tuple, self.targets))) != len(self.targets):
            raise ValueError("Entity descriptions must tokenize to distinct answer strings")

    def instruction(self, head, relation):
        prompt = (
            "Predict the missing tail entity in this knowledge graph triple.\n"
            f"Head: {self.entity_text[head]}\n"
            f"Relation: {self.relation_text[relation]}\nTail:"
        )
        # Preserve the response cue, even if a long description fills the token budget.
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)[-self.max_input_tokens:]
        if self.tokenizer.bos_token_id is not None:
            ids = [self.tokenizer.bos_token_id] + ids
        return ids

    def batch(self, rows, device):
        heads, relations, tails = zip(*rows)
        prompts = [self.instruction(h, r) for h, r in zip(heads, relations)]
        sequences = [prompt + self.targets[t] for prompt, t in zip(prompts, tails)]
        width = max(map(len, sequences))
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for i, (prompt, tokens) in enumerate(zip(prompts, sequences)):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            mask[i, :len(tokens)] = 1
            labels[i, len(prompt):len(tokens)] = ids[i, len(prompt):len(tokens)]
        return (
            torch.tensor(heads, device=device),
            torch.tensor(relations, device=device),
            ids.to(device), mask.to(device), labels.to(device),
        )


def answer_losses(model, data, rows, device):
    heads, relations, ids, mask, labels = data.batch(rows, device)
    logits = model(heads, relations, ids, mask)[:, :-1]
    labels = labels[:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2).float(), labels, reduction="none")
    return losses.sum(1), labels.ne(-100).sum(1)


@torch.no_grad()
def evaluate(model, data, test, known, batch_size, device):
    """Rank complete dictionary answers by decoder log likelihood."""
    model.eval()
    ranks = []
    for head, relation, target in test:
        blocked = known[head, relation] - {target}
        candidates = [target] + [
            tail for tail in range(len(data.targets)) if tail != target and tail not in blocked
        ]
        scores = []
        for i in range(0, len(candidates), batch_size):
            batch = [(head, relation, tail) for tail in candidates[i:i + batch_size]]
            loss, _ = answer_losses(model, data, batch, device)
            scores.append(-loss)
        scores = torch.cat(scores)
        if not scores.isfinite().all().item():
            raise ValueError("The decoder produced non-finite entity scores")
        ranks.append(int((scores > scores[0]).sum().item()) + 1)
    return {
        "MRR": sum(1.0 / rank for rank in ranks) / len(ranks),
        **{f"Hits@{k}": sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 10)},
    }


def train_graph(graph, train, epochs, batch_size, learning_rate):
    optimizer = torch.optim.Adam(graph.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        total = 0.0
        for indices in torch.randperm(len(train)).split(batch_size):
            batch = train[indices.to(train.device)]
            optimizer.zero_grad()
            entities, relations = graph()
            loss = graph_loss(graph.scores(entities, relations, batch), batch[:, 2])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"DKGL epoch {epoch + 1}: loss={total / len(train):.6f}", flush=True)
    with torch.no_grad():
        return graph()


def train_prompt(model, data, train, epochs, batch_size, learning_rate, device):
    optimizer = torch.optim.Adam(model.project.parameters(), lr=learning_rate)
    model.train()
    for epoch in range(epochs):
        total = count = 0
        for indices in torch.randperm(len(train)).split(batch_size):
            optimizer.zero_grad()
            loss, lengths = answer_losses(model, data, [train[i] for i in indices.tolist()], device)
            (loss.sum() / lengths.sum()).backward()
            optimizer.step()
            total += loss.detach().sum().item()
            count += lengths.sum().item()
        print(f"Prompt epoch {epoch + 1}: loss={total / count:.6f}", flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "valid", "test", "entities", "relations"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--encoder", default="bert-base-uncased")
    parser.add_argument("--llama", required=True, help="Llama checkpoint ID or local directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", choices=("conve", "transe"), default="conve")
    parser.add_argument("--width", type=positive, default=200)
    parser.add_argument("--clusters", type=positive, default=2)
    parser.add_argument("--graph-layers", type=positive, default=2)
    parser.add_argument("--prompt-length", type=positive, default=10)
    parser.add_argument("--projector-width", type=positive, default=200)
    parser.add_argument("--max-input-tokens", type=positive, default=72)
    parser.add_argument("--graph-epochs", type=positive, default=15)
    parser.add_argument("--prompt-epochs", type=positive, default=15)
    parser.add_argument("--batch-size", type=positive, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    entity_text = descriptions(args.entities)
    relation_text = descriptions(args.relations)
    splits = [triples(path, len(entity_text), len(relation_text)) for path in (args.train, args.valid, args.test)]
    train_set, valid_set, test_set = map(set, splits)
    if train_set & valid_set or train_set & test_set or valid_set & test_set:
        parser.error("training, validation and test triples must be disjoint")
    train, valid, test = [with_inverse(rows, len(relation_text)) for rows in splits]
    relation_text += ["reverse " + name for name in relation_text]
    known = defaultdict(set)
    for head, relation, tail in train + valid + test:
        known[head, relation].add(tail)
    vectors = encode_text(args.encoder, entity_text + relation_text, args.batch_size, device)
    edges = sorted(set(train)) + [(i, len(relation_text), i) for i in range(len(entity_text))]
    graph = GraphLearner(
        vectors[:len(entity_text)], vectors[len(entity_text):],
        torch.tensor(edges, device=device), args.width, args.clusters, args.graph_layers, args.scorer,
    ).to(device)
    entities, relations = train_graph(
        graph, torch.tensor(train, device=device), args.graph_epochs, args.batch_size, args.learning_rate
    )
    del graph, vectors
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    llama = LlamaForCausalLM.from_pretrained(args.llama, dtype=dtype).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.llama)
    data = InstructionData(tokenizer, entity_text, relation_text, args.max_input_tokens)
    model = LayerwisePrompt(llama, entities, relations, args.prompt_length, args.projector_width).to(device)
    train_prompt(model, data, train, args.prompt_epochs, args.batch_size, args.learning_rate, device)
    metrics = evaluate(model, data, test, known, args.batch_size, device)
    print(json.dumps(metrics, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "projector": model.project.cpu().state_dict(),
        "entities": entities.cpu(),
        "relations": relations.cpu(),
        "llama": args.llama,
        "entity_text": entity_text,
        "relation_text": relation_text,
        "prompt_length": args.prompt_length,
        "projector_width": args.projector_width,
        "metrics": metrics,
    }
    stream = tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(checkpoint, stream)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
