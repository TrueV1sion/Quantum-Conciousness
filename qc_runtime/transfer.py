"""Same-checkpoint continuation with explicit ownership and evidence versions.

Caller-supplied scopes and checkpoint IDs must be trustworthy. Treat the snapshot
as sensitive. Its checksum detects accidental changes, it does not grant access.
The in-memory API is limited to one unpadded sequence and full attention.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json

import torch
from transformers import DynamicCache


class StaleState(ValueError):
    """The supplied snapshot cannot answer the requested continuation."""


@dataclass(frozen=True)
class Binding:
    scope: str
    key: str
    version: int

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.scope, self.key)):
            raise ValueError("scope and key are required")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("positive version required")


@dataclass(frozen=True)
class Snapshot:
    binding: Binding
    checkpoint: str
    tokens: int
    dtype: str
    shape: tuple[int, ...]
    prefix_id: str
    payload: bytes = field(repr=False)
    digest: str


def _digest(binding, checkpoint, tokens, dtype, shape, prefix_id, payload):
    meta = [1, binding.scope, binding.key, binding.version, checkpoint, tokens,
            dtype, shape, prefix_id]
    h = sha256(json.dumps(meta, separators=(",", ":")).encode())
    h.update(payload)
    return h.hexdigest()


def readout(model, state, transform=None):
    """The input to the output head is exactly the final, optionally modified state."""
    hidden = state if transform is None else transform(state)
    if hidden.shape != state.shape or hidden.dtype != state.dtype:
        raise ValueError("readout transform must preserve dimensions and dtype")
    if not torch.isfinite(hidden).all():
        raise ValueError("nonfinite hidden state")
    return model.get_output_embeddings()(hidden)


class Receiver:
    """Pin a model revision including its tokenizer and any active adapters."""

    def __init__(self, model, checkpoint: str):
        cfg = model.config
        if cfg.model_type not in {"llama", "qwen3"} or getattr(cfg, "use_sliding_window", False):
            raise ValueError("only full-attention Llama and Qwen3 backbones are supported")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("checkpoint identifier required")
        if model.training:
            raise ValueError("call model.eval() first")
        self.model = model
        self.checkpoint = checkpoint
        self.device = model.get_input_embeddings().weight.device
        self.dtype = model.get_input_embeddings().weight.dtype
        self.layers = cfg.num_hidden_layers
        self.heads = cfg.num_key_value_heads
        self.width = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.maximum = cfg.max_position_embeddings

    def _tokens(self, ids, prefix=0):
        if self.model.training:
            raise ValueError("inference requires eval mode")
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or not ids.numel():
            raise ValueError("one nonempty unpadded long tensor [1,T] required")
        if ids.shape[1] + prefix > self.maximum:
            raise ValueError("context limit exceeded")
        return ids.to(self.device)

    @torch.inference_mode()
    def seal(self, ids, binding: Binding) -> Snapshot:
        ids = self._tokens(ids)
        prefix_id = sha256(ids.cpu().contiguous().numpy().tobytes()).hexdigest()
        past = self.model.model(input_ids=ids, use_cache=True).past_key_values
        parts = [w for i in range(len(past)) for w in past[i]]
        shape = (1, self.heads, ids.size(1), self.width)
        if len(parts) != 2 * self.layers or any(
                tuple(t.shape) != shape or t.dtype != self.dtype for t in parts):
            raise ValueError("unexpected cache layout")
        packed = torch.stack(parts).contiguous()
        if not torch.isfinite(packed).all():
            raise ValueError("nonfinite cache")
        payload = packed.view(torch.uint8).cpu().numpy().tobytes()
        fields = (binding, self.checkpoint, ids.size(1), str(self.dtype),
                  tuple(packed.shape), prefix_id, payload)
        return Snapshot(*fields, _digest(*fields))

    def _restore(self, packet, expected, prefix_id):
        if (packet.binding != expected or packet.checkpoint != self.checkpoint
                or packet.prefix_id != prefix_id):
            raise StaleState("wrong scope, revision, checkpoint or prefix")
        shape = (2 * self.layers, 1, self.heads, packet.tokens, self.width)
        size = 2 * self.layers * self.heads * packet.tokens * self.width * self.dtype.itemsize
        if (not 0 < packet.tokens <= self.maximum or packet.shape != shape
                or packet.dtype != str(self.dtype) or type(packet.payload) is not bytes
                or len(packet.payload) != size):
            raise StaleState("invalid cache metadata or length")
        actual = _digest(expected, self.checkpoint, packet.tokens, packet.dtype,
                         shape, prefix_id, packet.payload)
        if actual != packet.digest:
            raise StaleState("damaged cache")
        values = torch.frombuffer(bytearray(packet.payload), dtype=self.dtype).reshape(shape)
        values = values.to(self.device)
        cache = DynamicCache()
        for i in range(self.layers):
            cache.update(values[2*i], values[2*i+1], i)
        return cache

    @torch.inference_mode()
    def predict(self, suffix, packet: Snapshot, *, expected: Binding, prefix_id: str,
                transform=None):
        """Return last-position logits. Obtain expected values from the current authority."""
        suffix = self._tokens(suffix, packet.tokens)
        cache = self._restore(packet, expected, prefix_id)
        result = self.model.model(input_ids=suffix, past_key_values=cache, use_cache=True)
        return readout(self.model, result.last_hidden_state[:, -1, :], transform).float()
