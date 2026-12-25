"""Exact prefix cache for Qwen3 with CPU storage when the 18 GiB KV exceeds free VRAM."""

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer


class PrefixLayer(DynamicLayer):
    def __init__(self):
        super().__init__()
        self.extra = None

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
            self.keys = key_states.detach().contiguous().cpu()
            self.values = value_states.detach().contiguous().cpu()
            return key_states, value_states
        step = (key_states, value_states)
        if self.extra is None:
            self.extra = step
        else:
            self.extra = tuple(torch.cat((p, q), dim=-2) for p, q in zip(self.extra, step))
        return tuple(
            torch.cat((x.to(key_states.device), y), dim=-2)
            for x, y in zip((self.keys, self.values), self.extra)
        )

    def get_seq_length(self):
        return super().get_seq_length() + (0 if self.extra is None else self.extra[0].shape[-2])

    def crop(self, max_length):
        assert max_length == super().get_seq_length()
        self.extra = None


class PrefixCache(DynamicCache):
    def __init__(self, config):
        super().__init__(config=config)
        assert not any(self.is_sliding)
        self.layers = [PrefixLayer() for _ in self.layers]

    def move_prefix(self, device, resident):
        for layer in self.layers[:resident]:
            layer.keys = layer.keys.to(device)
            layer.values = layer.values.to(device)


@torch.no_grad()
def check_cache(model, device):
    """Compare prefill and two different cache branches to single-pass logits."""
    x = torch.arange(140, device=device).reshape(1, -1)
    cache = PrefixCache(model.config)
    model(input_ids=x[:, :101], use_cache=True, past_key_values=cache, logits_to_keep=1)
    cache.move_prefix(device, 1)
    for y in (x[:, 101:120], x[:, 118:]):
        expected = model(
            input_ids=torch.cat((x[:, :101], y), 1), use_cache=False, logits_to_keep=1
        ).logits
        for part in (y[:, :-1], y[:, -1:]):
            actual = model(
                input_ids=part, past_key_values=cache, use_cache=True, logits_to_keep=1
            ).logits
        assert all(layer.get_seq_length() == 101 + y.shape[1] for layer in cache.layers)
        if model.dtype == torch.float32:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
        else:
            sim = torch.nn.functional.cosine_similarity(
                actual.float(), expected.float(), dim=-1
            ).item()
            assert sim > 0.99, sim
        cache.crop(101)
        assert all(layer.get_seq_length() == 101 for layer in cache.layers)
    return True
