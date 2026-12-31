"""CPU training controls. No downloads, tokenizer, account or remote logger."""

import math

import pytest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from quantum_llm import QuantumLLM, QuantumLLMConfig
from quantum_llm_trainer import QuantumLLMTrainer, TrainingConfig


def model():
    torch.manual_seed(31)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, tie_word_embeddings=True,
    ))
    return QuantumLLM(QuantumLLMConfig("local", quantum_dim=4), model=base)


def data():
    return [
        {"input_ids": torch.tensor([[1, 3, 7, 9]]), "labels": torch.tensor([[1, 3, -100, 9]])},
        {"input_ids": torch.tensor([[0, 5, 4, 0]]), "attention_mask": torch.tensor([[0, 1, 1, 0]])},
        {"input_ids": torch.tensor([[2, 4, 1, 6]])},
    ]


def test_token_weighted_eval_and_shift():
    m, batches = model(), data()
    trainer = QuantumLLMTrainer(m, batches, batches)
    with torch.no_grad():
        # Independent scoring reference, ignoring padded positions and label -100.
        terms = []
        for batch, positions in zip(batches, ([0, 2], [1], [0, 1, 2])):
            scores = m(**{k: v for k, v in batch.items() if k != "labels"})["logits"][0]
            for i in positions:
                terms.append(-F.log_softmax(scores[i], dim=-1)[batch["input_ids"][0, i + 1]])
    expected = torch.stack(terms).mean().item()
    result = trainer.evaluate()
    assert result["tokens"] == 6
    assert result["eval_loss"] == pytest.approx(expected)
    assert result["eval_perplexity"] == pytest.approx(math.exp(expected))
    assert m.training and not m.base_model.training


def test_frozen_base_and_real_updates_after_remainder():
    m, batches = model(), data()
    trainer = QuantumLLMTrainer(m, batches, config=TrainingConfig(
        gradient_accumulation_steps=2, quantum_lr=0.01, consciousness_lr=0.01,
    ))
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    result = trainer.train()[0]
    assert result["steps"] == 2 and result["tokens"] == 6 and math.isfinite(result["train_loss"])
    changed = {k for k, v in m.named_parameters() if not torch.equal(before[k], v)}
    assert "mix" in changed and "gates.0.unitary" in changed
    assert any(k.startswith("bridge.") for k in changed)
    assert not any(k.startswith("base_model.") for k in changed)
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_group_ownership_and_equivalence_to_token_weighted_joint_batch():
    a, b = model(), model()
    a.mix.data.fill_(0.25)
    b.mix.data.fill_(0.25)
    first, second = data()[::2]
    both = {"input_ids": torch.cat((first["input_ids"], second["input_ids"])),
            "labels": torch.cat((first["labels"], second["input_ids"]))}
    config = TrainingConfig(freeze_base=False, gradient_accumulation_steps=2)
    trainer = QuantumLLMTrainer(a, [first, second], config=config)
    groups = trainer.optimizer.param_groups
    params = [id(p) for g in groups for p in g["params"]]
    assert len(groups) == 3 and len(params) == len(set(params)) == len(list(a.parameters()))
    trainer.train()
    QuantumLLMTrainer(b, [both], config=config).train()
    for left, right in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(left, right, atol=2e-6, rtol=1e-5)


def test_invalid_training_fails_before_step():
    m = model()
    empty = {"input_ids": torch.tensor([[2, 3]]), "labels": torch.tensor([[-100, -100]])}
    trainer = QuantumLLMTrainer(m, [empty], [empty])
    with pytest.raises(ValueError, match="target tokens"):
        trainer.train()
    with pytest.raises(ValueError, match="target tokens"):
        trainer.evaluate()
    m.mix.register_hook(lambda g: torch.full_like(g, torch.inf))
    trainer.train_dataloader = data()
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()
    assert trainer.steps == 0 and all(p.grad is None for p in m.parameters())
