"""Prepare frozen TorchScript backbones and a decoder tokenizer for DJL."""

import argparse
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, LlamaForCausalLM


class TextEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids, mask):
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.unsqueeze(-1)
        return (states * weights).sum(1) / weights.sum(1).clamp_min(1)


class LayerwiseDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, ids, mask, prefix):
        text = self.decoder.model.embed_tokens(ids)
        initial = torch.cat((prefix[:, 0].to(text.dtype), text), dim=1)
        length = prefix.shape[2]
        full_mask = torch.cat((mask.new_ones((ids.shape[0], length)), mask), dim=1)
        positions = torch.arange(initial.shape[1], device=ids.device)
        allowed = (positions[:, None] >= positions[None, :]) & full_mask[:, None, None, :].bool()
        causal = initial.new_zeros(allowed.shape).masked_fill(~allowed, torch.finfo(initial.dtype).min)
        hooks = []
        for index, layer in enumerate(self.decoder.model.layers):
            def inject(_, args, kwargs, layer_index=index):
                states = args[0] if args else kwargs["hidden_states"]
                states = torch.cat((prefix[:, layer_index].to(states.dtype), states[:, length:]), dim=1)
                if args:
                    return (states, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": states}

            hooks.append(layer.register_forward_pre_hook(inject, with_kwargs=True))
        try:
            result = self.decoder.model(
                inputs_embeds=initial, attention_mask=causal, use_cache=False, return_dict=True
            )
            return self.decoder.lm_head(result.last_hidden_state[:, length:])
        finally:
            for hook in hooks:
                hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="bert-base-uncased")
    parser.add_argument("--llama", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    ids = torch.zeros(2, 4, dtype=torch.long)
    mask = torch.ones_like(ids)
    encoder = AutoModel.from_pretrained(args.encoder, attn_implementation="eager").requires_grad_(False).eval()
    AutoTokenizer.from_pretrained(args.encoder).save_pretrained(output / "encoder-tokenizer")
    with torch.no_grad():
        torch.jit.trace(TextEncoder(encoder).eval(), (ids, mask)).save(str(output / "encoder.pt"))
    del encoder

    decoder = LlamaForCausalLM.from_pretrained(args.llama, attn_implementation="eager").requires_grad_(False).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.llama)
    tokenizer.save_pretrained(output / "decoder-tokenizer")
    prefix = torch.zeros(2, decoder.config.num_hidden_layers, 3, decoder.config.hidden_size)
    with torch.no_grad():
        torch.jit.trace(LayerwiseDecoder(decoder).eval(), (ids, mask, prefix)).save(str(output / "decoder.pt"))
    if tokenizer.eos_token_id is None:
        raise ValueError("The decoder tokenizer must define an EOS token")
    metadata = {
        "layers": decoder.config.num_hidden_layers,
        "hidden": decoder.config.hidden_size,
        "bos": tokenizer.bos_token_id if tokenizer.bos_token_id is not None else -1,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    (output / "decoder.properties").write_text(
        "".join(f"{key}={value}\n" for key, value in metadata.items()), encoding="ascii"
    )


if __name__ == "__main__":
    main()
