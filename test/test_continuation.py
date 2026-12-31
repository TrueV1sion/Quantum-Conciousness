"""Offline controls using a real causal transformer initialized locally."""
from dataclasses import replace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from qc_runtime import Binding, Receiver, StaleState
from processors import ConsciousnessAttentionLayer, QuantumGateLayer
from utils import calculate_coherence


@pytest.fixture
def pair():
    torch.manual_seed(293)
    cfg = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32)
    receiver = Receiver(LlamaForCausalLM(cfg).eval(), "unit-v1")
    ids = torch.tensor([[2, 6, 4, 7, 3]])
    return receiver, ids, receiver.seal(ids[:, :3], Binding("lab", "key", 1))


def test_replay_intervention_and_fresh_branch(pair):
    r, ids, p = pair
    kw = dict(expected=p.binding, prefix_id=p.prefix_id)
    actual = r.predict(ids[:, 3:], p, **kw)
    expected = r.model(ids).logits[:, -1]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    flipped = r.predict(ids[:, 3:], p, transform=torch.neg, **kw)
    torch.testing.assert_close(flipped, -actual)
    assert not torch.equal(actual, flipped)
    torch.testing.assert_close(r.predict(ids[:, 3:], p, **kw), actual, rtol=0, atol=0)


def test_scope_checkpoint_corruption_and_size(pair):
    r, ids, p = pair
    changed = bytes([p.payload[0] ^ 1]) + p.payload[1:]
    for bad in (replace(p, payload=changed), replace(p, payload=p.payload[1:]),
                replace(p, prefix_id='other'), replace(p, checkpoint='other'),
                replace(p, binding=Binding('other', 'key', 1)), replace(p, dtype='other')):
        with pytest.raises(StaleState):
            r.predict(ids, bad, expected=p.binding, prefix_id=p.prefix_id)
    with pytest.raises(StaleState):
        r.predict(ids, p, expected=replace(p.binding, version=2), prefix_id=p.prefix_id)
    with pytest.raises(ValueError):
        r.predict(torch.ones((1, 30), dtype=torch.long), p,
                  expected=p.binding, prefix_id=p.prefix_id)


def test_batches_and_gradients():
    torch.manual_seed(17)
    x = torch.randn(2, 8)
    y = x.clone()
    y[1].zero_()
    layer = ConsciousnessAttentionLayer(8).eval()
    torch.testing.assert_close(layer(x)[0], layer(y)[0])
    gate = QuantumGateLayer(8)
    gate(x).square().mean().backward()
    assert torch.isfinite(gate.unitary.grad).all() and gate.unitary.grad.abs().sum() > 0
    v = torch.tensor([1., 1j])
    assert calculate_coherence(v, v) == pytest.approx(1.)
