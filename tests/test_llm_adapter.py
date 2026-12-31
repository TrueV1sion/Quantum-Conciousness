import asyncio
import pytest
import torch
from llm_adapter import QuantumStateMapper, LLMConsciousnessAdapter


def test_quantum_state_mapper(test_config, sample_llm_states):
    """Test quantum state mapping functionality."""
    mapper = QuantumStateMapper(test_config.bridge)
    
    # Test mapping to quantum states
    quantum_states = mapper.map_to_quantum(sample_llm_states)
    
    # Verify shape preservation
    assert quantum_states.shape == sample_llm_states.shape
    
    # Verify quantum properties
    probabilities = torch.abs(quantum_states) ** 2
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones_like(probabilities.sum(dim=-1)))
    
    # Test mapping back to LLM states
    reconstructed_states = mapper.map_to_llm(quantum_states)
    assert reconstructed_states.shape == sample_llm_states.shape


@pytest.fixture
def adapter(test_config, device):
    from transformers import LlamaConfig, LlamaForCausalLM

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[ord(c) % 32 for c in text]])}

        def decode(self, ids, **kwargs):
            return str(ids[0])

    torch.manual_seed(283)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2))
    return LLMConsciousnessAdapter("local", test_config.bridge,
        model=model, tokenizer=Tokenizer(), device=device)


def test_llm_consciousness_adapter(adapter):
    output, result = asyncio.run(adapter.process_with_consciousness("Test input", torch.zeros(16)))
    assert output == str(result.token_id)
    assert result.data.shape == (1, 16)
    assert result.logits.shape == (1, 32)
    assert result.token_id == result.logits.argmax().item()


def test_adapter_error_handling(adapter):
    for value in (None, "", "  ", "a" * (adapter.config.max_sequence_length + 1)):
        with pytest.raises(ValueError):
            asyncio.run(adapter.process_with_consciousness(value))


def test_state_mapper_device_handling(test_config, device):
    """Test device handling in state mapper."""
    mapper = QuantumStateMapper(test_config.bridge)
    
    # Create test tensor on CPU
    test_states = torch.randn(1, 16, test_config.bridge.hidden_dim)
    
    # Map to quantum states
    quantum_states = mapper.map_to_quantum(test_states)
    
    # Verify device placement
    assert quantum_states.device == torch.empty(0, device=device).device


def test_adapter_request_isolation(adapter):
    _, a = asyncio.run(adapter.process_with_consciousness("First input"))
    _, b = asyncio.run(adapter.process_with_consciousness("Second input"))
    _, again = asyncio.run(adapter.process_with_consciousness("First input"))
    assert not torch.equal(a.logits, b.logits)
    torch.testing.assert_close(again.logits, a.logits)
    assert not hasattr(adapter, "state_cache")