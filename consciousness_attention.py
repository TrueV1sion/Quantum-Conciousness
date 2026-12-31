"""Gradient-preserving feature weighting conditioned on a real-valued field."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BridgeConfig


class AttentionMapper:
    """Convert per-row correlation and a feature spectrum to normalized weights."""

    def __init__(self, config: BridgeConfig):
        self.config = config

    def apply_consciousness_patterns(
        self, attention: torch.Tensor, patterns: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """The spectrum describes the last axis of each attention row."""
        magnitude = patterns["frequency_patterns"].to(attention)
        phase = patterns["phase_patterns"].to(attention)
        correlation = patterns["correlation"].to(attention)
        if magnitude.shape != attention.shape or phase.shape != attention.shape:
            raise ValueError("Both spectral tensors must match the input shape")
        if torch.broadcast_shapes(correlation.shape, attention.shape) != attention.shape:
            raise ValueError("Correlation must broadcast within the existing attention shape")
        if not attention.is_floating_point() or (magnitude < 0).any():
            raise ValueError("Expected real features and nonnegative magnitudes")
        dtype = torch.float64 if attention.dtype == torch.float64 else torch.float32
        spectrum = torch.polar(magnitude.to(dtype), phase.to(dtype))
        bias = torch.fft.ifft(spectrum, dim=-1, norm="ortho").real.to(attention)
        weights = torch.softmax(attention + correlation * bias, dim=-1)
        if not torch.isfinite(weights).all():
            raise ValueError("Nonfinite attention weights")
        return weights


class ConsciousnessGuidedAttention(nn.Module):
    """Weight hidden features per token, without attending across examples.

    The frequency and phase diagnostics describe the projected field along
    the feature axis. They do not describe physical oscillations.
    """

    def __init__(self, config: BridgeConfig):
        super().__init__()
        self.config = config
        self.consciousness_gate = nn.Parameter(torch.empty(config.hidden_dim))
        self.attention_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.field_proj = nn.Linear(config.consciousness_dim, config.hidden_dim, bias=False)
        self._init_parameters()

    async def forward(
        self,
        llm_attention: torch.Tensor,
        consciousness_field: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, field = llm_attention, consciousness_field
        if x.ndim != 3 or x.size(-1) != self.config.hidden_dim or not x.numel():
            raise ValueError("Expected nonempty [batch, tokens, hidden_dim] input")
        if field.shape != (x.size(0), self.config.consciousness_dim):
            raise ValueError("Expected [batch, consciousness_dim] field")
        if not x.is_floating_point() or x.dtype != field.dtype or x.device != field.device:
            raise ValueError("Inputs must share a real floating dtype and device")
        if x.device != self.attention_proj.weight.device:
            raise ValueError("Move attention to the input device before calling it")

        projected = self.attention_proj(x)
        bias = self.field_proj(field).unsqueeze(1)
        correlation = F.cosine_similarity(projected, bias, dim=-1, eps=1e-6).unsqueeze(-1)
        gate = torch.sigmoid(self.consciousness_gate)
        # Mix logits before normalizing. Retain field sign even for opposite inputs.
        weights = torch.softmax(projected + gate * bias, dim=-1)
        if not torch.isfinite(weights).all():
            raise ValueError("Nonfinite attention weights")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        spectrum = torch.fft.fft(bias.to(dtype), dim=-1, norm="ortho")
        return weights, {
            "correlation": correlation,
            "frequency_patterns": spectrum.abs().expand_as(x),
            "phase_patterns": spectrum.angle().expand_as(x),
        }

    def _init_parameters(self):
        nn.init.constant_(self.consciousness_gate, 0.5)
        nn.init.xavier_uniform_(self.attention_proj.weight)
        nn.init.zeros_(self.attention_proj.bias)
        nn.init.xavier_uniform_(self.field_proj.weight)
