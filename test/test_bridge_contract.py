"""CPU checks of the public modules without simulator or model dependencies."""

import asyncio

import pytest
import torch

from bridge import BridgeConfig, BridgeState, QuantumConsciousnessResonanceBridge, TransferDirection
from config import BridgeConfig as ModelConfig
from consciousness_attention import AttentionMapper, ConsciousnessGuidedAttention


def test_unequal_sequence_transfer_is_local_and_differentiable():
    torch.manual_seed(17)
    bridge = QuantumConsciousnessResonanceBridge(BridgeConfig(4, 7, num_bridge_layers=2))
    q = torch.randn(2, 3, 4, requires_grad=True)
    c = torch.randn(2, 7, requires_grad=True)
    state = bridge.transfer(q, c)
    assert isinstance(state, BridgeState)
    assert state.quantum_state.shape == state.resonance_field.shape == q.shape
    assert bridge.project_to_classical(state).shape == (2, 3, 7)
    assert state.projected_cosine.shape == state.normalized_energy_entropy.shape == (2, 3)
    assert (state.projected_cosine.abs() <= 1).all()
    assert (state.normalized_energy_entropy >= 0).all()
    assert (state.normalized_energy_entropy <= 1).all()
    altered = q.detach().clone()
    altered[1] = -altered[1]
    alt = bridge.transfer(altered, c).classical_state
    torch.testing.assert_close(alt[0], state.classical_state[0])
    assert not torch.allclose(alt[1], state.classical_state[1])
    state.classical_state.square().mean().backward()
    for p in (q, c, bridge.quantum_projection[0].weight, bridge.classical_projection[0].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_direction_and_entropy_with_zero_and_uniform_rows():
    config = BridgeConfig(3, 5, transfer_direction=TransferDirection.QUANTUM_TO_CLASSICAL)
    bridge = QuantumConsciousnessResonanceBridge(config)
    q = torch.tensor([[0., 0., 0.], [1., 0., 0.], [-2., 2., -2.]])
    state = bridge.transfer(q, torch.zeros(3, 5))
    torch.testing.assert_close(state.quantum_state, q)
    torch.testing.assert_close(state.normalized_energy_entropy, torch.tensor([0., 0., 1.]))
    assert torch.isfinite(state.projected_cosine).all()


def test_model_config_and_invalid_streams():
    bridge = QuantumConsciousnessResonanceBridge(ModelConfig(quantum_dim=3, consciousness_dim=5))
    q, c = torch.zeros(2, 3), torch.zeros(2, 5)
    assert bridge.transfer(q, c).classical_state.shape == c.shape
    for invalid in [c[:1], c[:, :4], c[:, None], c * float("nan"), c.double(), c.to(torch.complex64)]:
        with pytest.raises(ValueError):
            bridge.transfer(q, invalid)
    with pytest.raises(ValueError):
        bridge.transfer(q, c, {"mode": "unsupported"})


def test_guided_attention_normalized_local_and_differentiable():
    torch.manual_seed(41)
    config = ModelConfig(hidden_dim=8, consciousness_dim=5)
    module = ConsciousnessGuidedAttention(config)
    x, c = torch.randn(2, 3, 8), torch.randn(2, 5, requires_grad=True)
    weights, patterns = asyncio.run(module(x, c))
    assert weights.shape == x.shape
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3))
    modified = c.detach().clone()
    modified[1] *= -1
    other, _ = asyncio.run(module(x, modified))
    torch.testing.assert_close(weights[0], other[0])
    assert not torch.allclose(weights[1], other[1])
    mapped = AttentionMapper(config).apply_consciousness_patterns(x, patterns)
    torch.testing.assert_close(mapped.sum(-1), torch.ones(2, 3))
    weights[..., 0].sum().backward()
    assert torch.isfinite(c.grad).all() and c.grad.norm() > 0
    with pytest.raises(ValueError):
        asyncio.run(module(x, c[:1]))
