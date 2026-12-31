"""Cheap GPT-2 interface checks with no downloads or putative quality scores."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from quantum_llm import QuantumLLM, QuantumLLMConfig


@pytest.fixture
def pair():
    torch.manual_seed(337)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=43, n_embd=12, n_head=2, n_layer=1,
                                     n_positions=16, eos_token_id=None, bos_token_id=1)).eval()
    config = QuantumLLMConfig("fixture", quantum_dim=4, num_quantum_layers=2,
                              max_sequence_length=16)
    return QuantumLLM(config, model=base).eval(), torch.tensor([[1, 2, 4]])


def test_greedy_generation_matches_full_base_replay_at_zero_mix(pair):
    lm, ids = pair
    got, state = lm.generate_with_consciousness(ids, 7)
    expected = ids
    for _ in range(4):
        token = lm.base_model(expected).logits[:, -1].argmax(-1, keepdim=True)
        expected = torch.cat([expected, token], dim=1)
    assert torch.equal(got, expected)
    assert state.quantum_state.shape == (1, 7, 4)
    torch.testing.assert_close(state.quantum_state, lm(got)["quantum_state"])
    assert torch.isfinite(state.projected_cosine).all()
    assert state.normalized_energy_entropy.min() >= 0
    assert state.normalized_energy_entropy.max() <= 1


def test_explicit_reuse_affects_scores_without_leaking_into_next_call(pair):
    lm, ids = pair
    vector = torch.ones((1, 4))
    prior = lm.bridge.transfer(vector, torch.ones(1, 12))
    torch.testing.assert_close(lm(ids, consciousness_state=prior, strength=1.0)["logits"],
                               lm(ids, consciousness_state=prior.quantum_state, strength=1.0)["logits"])
    initial = lm(ids, strength=1.0)
    with_prior = lm(ids, consciousness_state=initial["unified_state"], strength=1.0)
    assert not torch.allclose(initial["logits"], with_prior["logits"])
    torch.testing.assert_close(initial["logits"], lm(ids, strength=1.0)["logits"])


def test_invalid_prior_and_unsupported_lengths_fail(pair):
    lm, ids = pair
    with pytest.raises(ValueError):
        lm(ids, consciousness_state=torch.randn(2, 4))
    with pytest.raises(ValueError):
        lm(ids, consciousness_state=torch.full((1, 4), 1j))
    with pytest.raises(ValueError):
        lm.generate_with_consciousness(ids, 17)
    with pytest.raises(ValueError):
        lm(ids, strength=float("nan"))
