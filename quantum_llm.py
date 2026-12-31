"""Experimental classical adapter over a causal language model.

The legacy class name is retained for callers. The matrix exponential is
differentiable, not constrained to be unitary. No trained adapter is supplied.
Use qc_runtime.Receiver for same-checkpoint KV continuation.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from bridge import BridgeConfig, BridgeState, QuantumConsciousnessResonanceBridge
from pathways import PathwayMode
from processors import QuantumGateLayer
from qc_runtime import readout


@dataclass
class QuantumLLMConfig:
    base_model_name: str
    consciousness_hidden_dim: int = 1024
    num_quantum_layers: int = 1
    num_consciousness_layers: int = 2
    quantum_learning_rate: float = 1e-4
    consciousness_learning_rate: float = 1e-4
    pathway_mode: PathwayMode = PathwayMode.BALANCED_INTEGRATION
    max_sequence_length: int = 2048
    quantum_dim: int = 16
    num_qubits: int = 4
    revision: Optional[str] = None


class QuantumLLM(nn.Module):
    """Blend learned pointwise features before the causal prediction head.

    The scalar mix starts at zero to preserve the base model. A nonzero mix
    activates untrained features unless a trained checkpoint was loaded.
    """

    def __init__(self, config: QuantumLLMConfig, *, model=None):
        super().__init__()
        if config.pathway_mode != PathwayMode.BALANCED_INTEGRATION:
            raise ValueError("only balanced feature fusion is implemented")
        if min(config.num_quantum_layers, config.quantum_dim, config.max_sequence_length) < 1:
            raise ValueError("invalid dimensions")
        self.config = config
        self.base_model = model if model is not None else AutoModelForCausalLM.from_pretrained(
            config.base_model_name, revision=config.revision, trust_remote_code=False
        )
        cfg = self.base_model.config
        if cfg.model_type not in {"gpt2", "llama", "qwen3"}:
            raise ValueError("requires a tested direct output head")
        self.embedding = nn.Linear(cfg.hidden_size, config.quantum_dim)
        self.gates = nn.ModuleList(QuantumGateLayer(config.quantum_dim)
                                   for _ in range(config.num_quantum_layers))
        for gate in self.gates:
            nn.init.zeros_(gate.unitary)
        self.bridge = QuantumConsciousnessResonanceBridge(
            BridgeConfig(config.quantum_dim, cfg.hidden_size, config.num_consciousness_layers)
        )
        self.mix = nn.Parameter(torch.zeros(()))
        self.to(self.base_model.get_input_embeddings().weight.device)

    def forward(self, input_ids, attention_mask=None, consciousness_state=None, *, strength=None):
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.size(1) > self.config.max_sequence_length:
            raise ValueError("expected a nonempty sequence within the configured limit")
        hidden = self.base_model.base_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        features = hidden.to(self.embedding.weight.dtype)
        q = self.embedding(features)
        if consciousness_state is not None:
            prior = consciousness_state
            if isinstance(prior, BridgeState):
                prior = prior.quantum_state
                if prior.ndim == 3 and prior.shape[1]:
                    prior = prior[:, -1, :]
            if (not isinstance(prior, torch.Tensor) or not prior.is_floating_point()
                    or prior.shape != q[:, -1].shape or not torch.isfinite(prior).all()):
                raise ValueError("expected one finite feature vector per example")
            q = q + prior.to(q).unsqueeze(1)
        for gate in self.gates:
            q = gate(q.flatten(0, 1)).reshape_as(q)
        state = self.bridge.transfer(q, features)
        mix = self.mix.tanh() if strength is None else float(strength)
        if strength is not None and not 0 <= mix <= 1:
            raise ValueError("explicit strength must lie in [0, 1]")
        output = (features + mix * (state.classical_state - features)).to(hidden.dtype)
        return {"logits": readout(self.base_model, output), "hidden_states": output,
                "gate_features": q, "quantum_state": state.quantum_state, "unified_state": state}

    @torch.no_grad()
    def generate_with_consciousness(self, input_ids, max_length, consciousness_state=None, *,
                                    strength=None, attention_mask=None):
        """Greedy full replay, fixed external prior. No implicit cross-request history."""
        if input_ids.size(0) != 1 or not input_ids.size(1) < max_length <= self.config.max_sequence_length:
            raise ValueError("one example and a valid total length required")
        eos = self.base_model.config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        ids = input_ids
        while ids.size(1) < max_length:
            result = self(ids, attention_mask, consciousness_state, strength=strength)
            token = result["logits"][:, -1].argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, token), dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat((attention_mask, torch.ones_like(attention_mask[:, -1:])), 1)
            if token.item() in stop:
                break
        final = self(ids, attention_mask, consciousness_state, strength=strength)
        return ids, final["unified_state"]
