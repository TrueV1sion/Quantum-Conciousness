"""Isolated controls for orientation, scale and a direct transformer intervention."""
from dataclasses import replace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from config import BridgeConfig
from llm_adapter import LLMConsciousnessAdapter, QuantumStateMapper


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_preserve_orientation_and_scale(dtype):
    mapper = QuantumStateMapper(BridgeConfig(), device="cpu")
    x = torch.tensor([[[3., -4., 0.], [0., 0., 0.], [-3., 4., 0.]]], dtype=dtype)
    packet = mapper.pack(x)
    assert packet.direction.is_complex() and packet.direction.shape == x.shape
    assert torch.equal(packet.direction[:, 0], -packet.direction[:, 2])
    torch.testing.assert_close(packet.direction.abs().square().sum(-1), torch.ones_like(x[..., 0]).to(packet.norm))
    torch.testing.assert_close(mapper.unpack(packet), x)
    for invalid in (replace(packet, direction=packet.direction * 1j),
                    replace(packet, direction=2 * packet.direction),
                    replace(packet, norm=-packet.norm),
                    replace(packet, norm=packet.norm.squeeze(-1))):
        with pytest.raises(ValueError):
            mapper.unpack(invalid)
    with pytest.raises(ValueError):
        mapper.pack(torch.full_like(x, torch.nan))


def test_intervention_actually_reaches_next_token_scores():
    torch.manual_seed(29)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
        num_hidden_layers=1, intermediate_size=32, num_attention_heads=2))
    ids = torch.tensor([[2, 4, 6]])
    adapter = LLMConsciousnessAdapter("local", BridgeConfig(), model=model,
        tokenizer=lambda text, **kwargs: {"input_ids": ids})
    base = adapter.predict("sample")
    torch.testing.assert_close(base.logits, model(ids).logits[:, -1])
    flip = adapter.predict("sample", -2 * base.data)
    torch.testing.assert_close(flip.logits, -base.logits)
    assert flip.token_id != base.token_id
    torch.testing.assert_close(adapter.predict("sample").logits, base.logits)
    for bad in (torch.ones(2, 16), torch.ones(15), torch.full((16,), torch.nan)):
        with pytest.raises(ValueError):
            adapter.predict("sample", bad)
