"""Single-prompt readout and a sign-preserving representation of real states."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from config import BridgeConfig
from qc_runtime import readout


@dataclass(frozen=True)
class PackedState:
    """Per-token direction and scale. This representation does not compress bytes."""

    direction: torch.Tensor
    norm: torch.Tensor
    dtype: torch.dtype


class QuantumStateMapper:
    """Encode real features on the real axis of a complex unit vector."""

    def __init__(self, config: BridgeConfig, *, device=None):
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def pack(self, llm_states: torch.Tensor) -> PackedState:
        """The zero vector has canonical direction e0 and zero scale."""
        if not llm_states.is_floating_point() or not llm_states.ndim or not llm_states.numel():
            raise ValueError("expected nonempty real floating point features")
        precision = torch.float64 if llm_states.dtype == torch.float64 else torch.float32
        x = llm_states.to(device=self.device, dtype=precision)
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        zero = norm == 0
        if not torch.isfinite(norm).all() or (zero & (x != 0).any(-1, keepdim=True)).any():
            raise ValueError("nonfinite or unrepresentable norm")
        direction = x / norm.masked_fill(zero, 1)
        first = torch.zeros(x.size(-1), dtype=precision, device=x.device)
        first[0] = 1
        direction = torch.where(zero, first, direction)
        return PackedState(torch.complex(direction, torch.zeros_like(direction)), norm, llm_states.dtype)

    def map_to_quantum(self, llm_states: torch.Tensor) -> torch.Tensor:
        """Return only the unit direction. Keep pack() for a full round trip."""
        return self.pack(llm_states).direction

    def map_to_llm(self, quantum_states: torch.Tensor) -> torch.Tensor:
        """Decode direction only. Reject phase outside this real-valued encoding."""
        if (not quantum_states.is_complex() or not quantum_states.ndim
                or not quantum_states.numel() or not torch.isfinite(quantum_states).all()
                or torch.any(quantum_states.imag != 0)):
            raise ValueError("expected finite complex directions on the real axis")
        lengths = torch.linalg.vector_norm(quantum_states.real, dim=-1)
        if not torch.allclose(lengths, torch.ones_like(lengths), atol=1e-6):
            raise ValueError("direction must have unit norm")
        return quantum_states.real

    def unpack(self, state: PackedState) -> torch.Tensor:
        direction = self.map_to_llm(state.direction)
        if (state.norm.shape != direction.shape[:-1] + (1,)
                or state.norm.device != direction.device or state.norm.dtype != direction.dtype
                or state.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                or not torch.isfinite(state.norm).all() or (state.norm < 0).any()):
            raise ValueError("invalid scale or dtype")
        hidden = (direction * state.norm).to(state.dtype)
        if not torch.isfinite(hidden).all():
            raise ValueError("decoded values overflow the requested dtype")
        return hidden


@dataclass(frozen=True)
class Prediction:
    """Final hidden row, raw output-head logits and greedy next-token ID."""

    data: torch.Tensor
    logits: torch.Tensor
    token_id: int


class LLMConsciousnessAdapter:
    """One-token causal probe. No prompt state is retained between calls.

    Inject both objects for offline use. Otherwise construction loads the
    specified Transformers checkpoint. Pin revision for repeatable experiments.
    """

    def __init__(self, model_name: str, config: BridgeConfig, *, model=None,
                 tokenizer=None, revision: str | None = None, device=None):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name is required")
        if (model is None) != (tokenizer is None):
            raise ValueError("inject model and tokenizer together")
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            options = dict(revision=revision, trust_remote_code=False)
            tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
            model = AutoModelForCausalLM.from_pretrained(model_name, use_safetensors=True, **options)
        self.config = config
        self.model = model.eval()
        if device is not None:
            self.model.to(device)
        self.device = self.model.get_input_embeddings().weight.device
        self.tokenizer = tokenizer
        self.state_mapper = QuantumStateMapper(config, device=self.device)

    @torch.inference_mode()
    def predict(self, input_text: str, field: torch.Tensor | None = None) -> Prediction:
        """Add an optional [H] or [1,H] intervention immediately before readout."""
        if not isinstance(input_text, str) or not input_text.strip():
            raise ValueError("expected nonempty text")
        ids = self.tokenizer(input_text, return_tensors="pt")["input_ids"]
        limit = min(self.config.max_sequence_length, self.model.config.max_position_embeddings)
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long
                or not 0 < ids.shape[1] <= limit):
            raise ValueError("expected one nonempty, unpadded prompt within the context limit")
        output = self.model.base_model(input_ids=ids.to(self.device), use_cache=False, return_dict=True)
        hidden = self.state_mapper.unpack(self.state_mapper.pack(output.last_hidden_state[:, -1, :]))
        if field is not None:
            if (not isinstance(field, torch.Tensor) or not field.is_floating_point()
                    or field.shape not in (hidden.shape, hidden.shape[1:])):
                raise ValueError("expected a real additive control with the model's hidden width")
            hidden = hidden + field.to(hidden)
        logits = readout(self.model, hidden).float()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite output scores")
        return Prediction(hidden, logits, int(logits.argmax(dim=-1).item()))

    async def process_with_consciousness(
        self, input_text: str, consciousness_field: torch.Tensor | None = None
    ) -> tuple[str, Prediction]:
        """Compatibility coroutine for one decoded token. Model execution is synchronous."""
        result = self.predict(input_text, consciousness_field)
        return self.tokenizer.decode([result.token_id], skip_special_tokens=False), result