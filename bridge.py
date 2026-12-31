"""Synchronous fusion of two real-valued feature streams."""

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BridgeConfig as ModelBridgeConfig


class TransferDirection(Enum):
    QUANTUM_TO_CLASSICAL = auto()
    CLASSICAL_TO_QUANTUM = auto()
    BIDIRECTIONAL = auto()


@dataclass
class BridgeConfig:
    """Local width convention. The model-level config is also accepted."""

    quantum_dim: int
    classical_dim: int
    num_bridge_layers: int = 3
    transfer_direction: TransferDirection = TransferDirection.BIDIRECTIONAL


@dataclass(frozen=True)
class BridgeState:
    """Per-example or per-token features and descriptive diagnostics.

    projected_cosine compares the final projected Q with C in [-1, 1].
    normalized_energy_entropy is Shannon entropy of Q's squared feature
    magnitudes divided by log(width), defined as zero for a zero vector.
    Neither diagnostic measures quantum entanglement or prediction accuracy.
    """

    quantum_state: torch.Tensor
    classical_state: torch.Tensor
    resonance_field: torch.Tensor
    projected_cosine: torch.Tensor
    normalized_energy_entropy: torch.Tensor


def _normalized_energy_entropy(x: torch.Tensor) -> torch.Tensor:
    if x.size(-1) == 1:
        return x[..., 0] * 0
    x = x.double() if x.dtype == torch.float64 else x.float()
    tiny = torch.finfo(x.dtype).tiny
    energy = (x / x.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)).square()
    p = energy / energy.sum(dim=-1, keepdim=True).clamp_min(tiny)
    h = -(p * p.clamp_min(tiny).log()).sum(dim=-1)
    return (h / math.log(x.size(-1))).clamp(0, 1)


def _transform(input_width, width, activation):
    # Layer normalization on a scalar erases its entire signal.
    return nn.Sequential(
        nn.Linear(input_width, width),
        nn.LayerNorm(width) if width > 1 else nn.Identity(),
        activation,
    )


class QuantumConsciousnessResonanceBridge(nn.Module):
    """Learned, pointwise cross-projections. No implicit sequence mixing."""

    def __init__(self, config: Union[BridgeConfig, ModelBridgeConfig]):
        super().__init__()
        if isinstance(config, ModelBridgeConfig):
            config = BridgeConfig(config.quantum_dim, config.classical_dim, config.num_bridge_layers)
        q, c = config.quantum_dim, config.classical_dim
        if any(type(n) is not int or n < 1 for n in (q, c, config.num_bridge_layers)):
            raise ValueError("Widths and number of layers must be positive integers")
        if not isinstance(config.transfer_direction, TransferDirection):
            raise ValueError("Unsupported transfer direction")
        self.config = config
        self.quantum_projection = _transform(q, c, nn.GELU())
        self.classical_projection = _transform(c, q, nn.Tanh())
        self.resonance_gate = nn.Sequential(nn.Linear(q + c, q), nn.Sigmoid())
        self.bridge_layers = nn.ModuleList(
            BridgeLayer(config) for _ in range(config.num_bridge_layers)
        )

    def transfer(
        self,
        quantum_state: torch.Tensor,
        classical_state: torch.Tensor,
        pathway_config: Optional[Dict] = None,
    ) -> BridgeState:
        """Fuse [B,Q] or [B,T,Q] with [B,C] or corresponding [B,T,C]."""
        if pathway_config is not None and pathway_config != {}:
            raise ValueError("Pathway options are not implemented for the synchronous bridge")
        q, c = quantum_state, classical_state
        for x, width in ((q, self.config.quantum_dim), (c, self.config.classical_dim)):
            if x.ndim not in (2, 3) or x.shape[-1] != width or not x.numel():
                raise ValueError("Expected nonempty batch or sequence with configured feature width")
            if not x.is_floating_point() or not torch.isfinite(x).all():
                raise ValueError("Expected finite real floating point features")
        if q.dtype != c.dtype or q.device != c.device or q.size(0) != c.size(0):
            raise ValueError("Both streams must agree in dtype, device and batch size")
        if q.ndim == 3 and c.ndim == 2:
            c = c.unsqueeze(1).expand(-1, q.size(1), -1)
        if q.shape[:-1] != c.shape[:-1]:
            raise ValueError("Sequence dimensions must agree")

        for layer in self.bridge_layers:
            gate = self.resonance_gate(torch.cat((q, c), dim=-1))
            q, c = layer(q, c, gate * self.classical_projection(c), self.quantum_projection(gate * q))

        projected = self.quantum_projection(q)
        cosine = F.cosine_similarity(projected, c, dim=-1, eps=1e-6).clamp(-1, 1)
        entropy = _normalized_energy_entropy(q)
        if not all(torch.isfinite(x).all() for x in (q, c, gate, cosine, entropy)):
            raise FloatingPointError("Nonfinite bridge output")
        return BridgeState(q, c, gate, cosine, entropy)

    def project_to_classical(self, state: BridgeState) -> torch.Tensor:
        """The projection is already included in the classical update."""
        return state.classical_state


class BridgeLayer(nn.Module):
    """Apply both updates to the same input snapshot."""

    def __init__(self, config: BridgeConfig):
        super().__init__()
        self.direction = config.transfer_direction
        q, c = config.quantum_dim, config.classical_dim
        self.quantum_transform = _transform(2 * q, q, nn.GELU())
        self.classical_transform = _transform(2 * c, c, nn.GELU())

    def forward(self, q, c, c_to_q, q_to_c) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.direction != TransferDirection.QUANTUM_TO_CLASSICAL:
            q = q + self.quantum_transform(torch.cat((q, c_to_q), dim=-1))
        if self.direction != TransferDirection.CLASSICAL_TO_QUANTUM:
            c = c + self.classical_transform(torch.cat((c, q_to_c), dim=-1))
        return q, c
