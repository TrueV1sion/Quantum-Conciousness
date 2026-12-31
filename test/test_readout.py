import torch
from transformers import LlamaConfig, LlamaForCausalLM

from quantum_llm import QuantumLLM, QuantumLLMConfig


def test_identity_causal_effect_and_alignment():
    torch.manual_seed(1701)
    config = LlamaConfig(vocab_size=41, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    base = LlamaForCausalLM(config).eval()
    lm = QuantumLLM(QuantumLLMConfig("fixture", quantum_dim=4), model=base).eval()
    ids = torch.tensor([[1, 4, 6], [1, 2, 3]])
    reference = base(ids).logits
    torch.testing.assert_close(lm(ids)["logits"], reference)
    result = lm(ids, strength=0.5)
    h = result["hidden_states"]
    torch.testing.assert_close(result["logits"], base.get_output_embeddings()(h))
    assert (result["logits"]-reference).abs().max().item() > 1e-5
    changed = ids.clone()
    changed[1, 2] = 11
    alt = lm(changed, strength=0.5)["logits"]
    torch.testing.assert_close(alt[0], result["logits"][0])
    torch.testing.assert_close(alt[1, :2], result["logits"][1, :2])
    result["logits"].square().mean().backward()
    assert lm.gates[0].unitary.grad.norm() > 0
    assert lm.embedding.weight.grad.norm() > 0
