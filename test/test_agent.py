import asyncio

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from enhanced_quantum_agent import EnhancedQuantumAgent
from quantum_llm import QuantumLLMConfig, QuantumLLM


class Tokenizer:
    def __call__(self, text, return_tensors):
        return {"input_ids": torch.tensor([[1, len(text) % 11, 4]])}

    def decode(self, ids, skip_special_tokens):
        return str(ids[0])


def test_agent_reports_actual_next_token_probability_and_respects_prior():
    torch.manual_seed(333)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=21, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2))
    lm = QuantumLLM(QuantumLLMConfig("local", quantum_dim=4), model=base)
    agent = EnhancedQuantumAgent(lm, Tokenizer())
    prompt = "test input"
    ids = agent.tokenizer(prompt, "pt")["input_ids"]
    before = asyncio.run(agent(prompt))
    raw = base(ids).logits[0, -1]
    assert before.metadata["token_id"] == raw.argmax().item()
    assert before.text == str(raw.argmax().item())
    assert before.confidence == pytest.approx(raw.softmax(-1).max().item())
    prior = torch.ones(1, 4)
    after = agent.predict(prompt, prior=prior, strength=1.0)
    target = lm(ids, consciousness_state=prior, strength=1.0)["logits"][0, -1]
    assert after.confidence == pytest.approx(target.softmax(-1).max().item())
    assert after.confidence != pytest.approx(before.confidence)
    assert agent.predict(prompt).confidence == before.confidence
    with pytest.raises(ValueError):
        agent.predict("  ")
    with pytest.raises(RuntimeError):
        agent.train().predict(prompt)
