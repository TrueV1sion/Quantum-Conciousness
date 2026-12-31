import logging
import math
from contextvars import ContextVar
from threading import Lock
from typing import Any, Dict, Optional

import torch

from src.plugin_interface import QuantumConsciousnessPlugin


class QuantumCodeGeneratorPlugin(QuantumConsciousnessPlugin):
    """Causal LM sampling with an optional mean-magnitude heuristic."""

    def __init__(self):
        # The pipeline API reads get_results after process_state. Keep that
        # compatibility view local to the calling thread or asynchronous task.
        self._results = ContextVar("generation_result", default=None)
        self._model_lock = Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def name(self) -> str:
        return "QuantumCodeGeneratorPlugin"

    def initialize(self, config: Dict[str, Any]) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = config.get("model_name", "microsoft/CodeGPT-small-py")
        self.quantum_coherence_weight = config.get("quantum_coherence_weight", 0.2)
        self.max_length = config.get("max_length", 128)
        self.temperature = config.get("temperature", 0.8)
        self.top_p = config.get("top_p", 0.95)
        self.fallback_device = config.get("fallback_device", "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        if self.device.type == "cuda":
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            model_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
            if model_size > gpu_memory * 0.9:
                self.device = torch.device(self.fallback_device)
        self.model = self.model.to(self.device)
        self.model.eval()
        logging.info("Initialized QuantumCodeGeneratorPlugin on %s", self.device)

    def validate_quantum_field(self, quantum_field: Optional[torch.Tensor]) -> float:
        if quantum_field is None:
            return 0.0
        if not isinstance(quantum_field, torch.Tensor) or not quantum_field.numel():
            raise ValueError("Expected a nonempty tensor")
        magnitude = quantum_field.abs().double().mean().item()
        if not math.isfinite(magnitude):
            raise ValueError("Nonfinite field magnitude")
        return magnitude

    def process_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self._results.set(None)
        prompt = state.get("code_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            result = {"error": "A nonblank code prompt is required"}
        else:
            try:
                # Serialize access to the shared model, including device changes.
                # Return this call's result directly, never a global snapshot.
                with self._model_lock, torch.inference_mode():
                    result = self._generate(prompt, state.get("quantum_field"))
            except Exception as exc:
                logging.error("Code generation failed (%s)", type(exc).__name__)
                result = {"error": "Code generation failed"}

        self._results.set(result.copy())
        state["quantum_code_generation"] = result
        return state

    def _generate(self, prompt: str, field: Optional[torch.Tensor]) -> Dict[str, Any]:
        coherence = self.validate_quantum_field(field)
        temperature, top_p = self.temperature, self.top_p
        if field is not None:
            temperature = max(0.1, temperature - coherence * self.quantum_coherence_weight)
            top_p = min(1.0, max(0.01, top_p + self.quantum_coherence_weight * (1.0 - coherence)))

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        options = dict(
            max_new_tokens=self.max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        try:
            output = self.model.generate(input_ids, **options)
        except torch.cuda.OutOfMemoryError:
            if self.device.type != "cuda":
                raise
            # Stay on CPU for subsequent calls, including when the retry fails.
            self.model = self.model.to("cpu")
            self.device = torch.device("cpu")
            output = self.model.generate(input_ids.cpu(), **options)

        continuation = output[0, input_ids.shape[-1]:]
        if not self.tokenizer.decode(continuation, skip_special_tokens=True).strip():
            raise ValueError("No continuation")
        return {
            "quantum_coherence": coherence,
            "final_code": self.tokenizer.decode(output[0], skip_special_tokens=True),
            "adjusted_temperature": temperature,
            "adjusted_top_p": top_p,
            "device": str(self.device),
        }

    def get_results(self) -> Dict[str, Any]:
        return (self._results.get() or {}).copy()
