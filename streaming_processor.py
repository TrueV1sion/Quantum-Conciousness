"""Per-stream next-token predictions over a bounded rolling text window."""
from __future__ import annotations

import asyncio
from threading import Lock
from typing import AsyncIterator, Optional

import torch

from config import BridgeConfig
from llm_adapter import LLMConsciousnessAdapter


class StreamingConsciousnessProcessor:
    """One greedy prediction per chunk from an explicitly supplied adapter.

    Chunks concatenate verbatim. Only the last buffer_size characters of input
    are kept. The adapter enforces its own token limit after tokenization.
    Predictions are never appended to the context. This performs a fresh model
    pass per chunk and does not cache hidden states or prefetch future input.
    """

    def __init__(self, config: BridgeConfig, adapter: LLMConsciousnessAdapter):
        if type(config.buffer_size) is not int or config.buffer_size < 1:
            raise ValueError("buffer_size must be a positive character count")
        if not isinstance(adapter, LLMConsciousnessAdapter):
            raise TypeError("inject an LLMConsciousnessAdapter")
        self._limit = config.buffer_size
        self._adapter = adapter
        self._lock = Lock()

    def _predict(self, prompt: str, field: Optional[torch.Tensor]) -> str:
        # Keep the shared tokenizer/model serialized even if a stream is cancelled.
        with self._lock:
            result = self._adapter.predict(prompt, field)
            return self._adapter.tokenizer.decode([result.token_id], skip_special_tokens=False)

    async def process_stream(
        self,
        token_stream: AsyncIterator[str],
        consciousness_field: Optional[torch.Tensor] = None,
    ) -> AsyncIterator[str]:
        field = None
        if consciousness_field is not None:
            width = self._adapter.model.config.hidden_size
            if (not isinstance(consciousness_field, torch.Tensor)
                    or not consciousness_field.is_floating_point()
                    or consciousness_field.shape not in ((width,), (1, width))
                    or not torch.isfinite(consciousness_field).all()):
                raise ValueError("expected finite real field of model hidden width")
            field = consciousness_field.detach().clone()

        window = ""
        loop = asyncio.get_running_loop()
        async for chunk in token_stream:
            if not isinstance(chunk, str) or not chunk:
                raise ValueError("expected nonempty text chunks")
            window = (window + chunk[-self._limit:])[-self._limit:]
            yield await loop.run_in_executor(None, self._predict, window, field)
