"""Explicit one-token inference over a caller-selected causal model."""
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch
from torch import nn

from quantum_llm import QuantumLLM


@dataclass(frozen=True)
class AgentResponse:
    text: str
    confidence: float
    processing_time: float
    metadata: dict[str, Any]


class EnhancedQuantumAgent(nn.Module):
    """Wrap an existing QuantumLLM and tokenizer. No implicit fitting or memory.

    Confidence is the maximum next-token softmax probability. It is uncalibrated
    and does not assess factual accuracy. The coroutine runs inference inline.
    """

    def __init__(self, model: QuantumLLM, tokenizer):
        super().__init__()
        if not isinstance(model, QuantumLLM) or not callable(tokenizer):
            raise TypeError("supply a QuantumLLM and its callable tokenizer")
        self.model = model
        self.tokenizer = tokenizer
        self.eval()

    @torch.inference_mode()
    def predict(self, user_input: str, *, prior=None, strength=None) -> AgentResponse:
        if self.training or self.model.training or self.model.base_model.training:
            raise RuntimeError("agent inference requires eval mode")
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("nonempty prompt required")
        start = perf_counter()
        device = self.model.base_model.get_input_embeddings().weight.device
        ids = self.tokenizer(user_input, return_tensors="pt")["input_ids"].to(device)
        if ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long:
            raise ValueError("supply one unpadded prompt")
        out = self.model(ids, consciousness_state=prior, strength=strength)
        scores = out["logits"][0, -1].float()
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite model scores")
        token = scores.argmax().item()
        p = torch.softmax(scores, -1)[token].item()
        text = self.tokenizer.decode([token], skip_special_tokens=False)
        return AgentResponse(text, p, perf_counter() - start,
                             {"token_id": token, "input_tokens": ids.size(1),
                              "confidence_kind": "uncalibrated_next_token_probability"})

    async def forward(self, user_input: str, *, prior=None, strength=None) -> AgentResponse:
        return self.predict(user_input, prior=prior, strength=strength)
