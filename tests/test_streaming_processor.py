"""Real local Llama readout without downloads, fixture plugins or remote services."""
import asyncio

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from config import BridgeConfig
from llm_adapter import LLMConsciousnessAdapter
from streaming_processor import StreamingConsciousnessProcessor


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[ord(c) % 32 for c in text]])}

    def decode(self, ids, **kwargs):
        return str(ids[0])


@pytest.fixture
def runtime():
    torch.manual_seed(781)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=12,
    ))
    config = BridgeConfig(buffer_size=5)
    adapter = LLMConsciousnessAdapter(
        "local", config, model=model, tokenizer=CharacterTokenizer(), device="cpu",
    )
    return StreamingConsciousnessProcessor(config, adapter), adapter


async def chunks(items):
    for text in items:
        await asyncio.sleep(0)
        yield text


async def collect(processor, parts, field=None):
    return [token async for token in processor.process_stream(chunks(parts), field)]


def test_rolling_prefix_matches_direct_model(runtime):
    processor, adapter = runtime
    prompts = []
    original = adapter.predict

    def record(prompt, field):
        prompts.append(prompt)
        return original(prompt, field)

    adapter.predict = record
    actual = asyncio.run(collect(processor, ["a", " b", "cd", "ef", "0123456"]))
    assert prompts == ["a", "a b", "a bcd", "bcdef", "23456"]
    with torch.no_grad():
        expected = [str(adapter.model(**adapter.tokenizer(p)).logits[0, -1].argmax().item())
                    for p in prompts]
    assert actual == expected


def test_concurrent_streams_and_field_reach_readout(runtime):
    processor, adapter = runtime
    original = adapter.predict("a")
    field = -2 * original.data

    async def run():
        return await asyncio.gather(
            collect(processor, ["a", "b"]),
            collect(processor, ["x", "y"]),
            collect(processor, ["a"], field),
        )

    first, second, flipped = asyncio.run(run())
    assert first == [str(adapter.predict(s).token_id) for s in ("a", "ab")]
    assert second == [str(adapter.predict(s).token_id) for s in ("x", "xy")]
    assert flipped == [str(original.logits.argmin().item())]
    assert flipped[0] != first[0]
    assert asyncio.run(collect(processor, ["a"])) == first[:1]
    assert asyncio.run(collect(processor, [])) == []


def test_reject_invalid_input_and_restart(runtime):
    processor, adapter = runtime
    for size in (0, -1, True):
        with pytest.raises(ValueError):
            StreamingConsciousnessProcessor(BridgeConfig(buffer_size=size), adapter)
    for bad in ("", 7, None):
        with pytest.raises(ValueError):
            asyncio.run(collect(processor, ["old", bad]))
    for bad in (torch.zeros(15), torch.ones(16, dtype=torch.long), torch.full((16,), torch.nan)):
        with pytest.raises(ValueError):
            asyncio.run(collect(processor, ["a"], bad))
    assert asyncio.run(collect(processor, ["z"])) == [str(adapter.predict("z").token_id)]
    wide = StreamingConsciousnessProcessor(BridgeConfig(buffer_size=32), adapter)
    with pytest.raises(ValueError, match="context limit"):
        asyncio.run(collect(wide, ["z" * 13]))
