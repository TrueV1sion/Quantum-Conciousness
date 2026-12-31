"""Offline tests of the service, actual plugin and concurrent request handling."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest
import torch

from server import DEFAULT_CONFIG, app
from plugins.quantum_code_generator import QuantumCodeGeneratorPlugin


class Tokenizer:
    eos_token_id = 0

    def encode(self, prompt, return_tensors):
        if prompt == "tokenizer failure":
            raise ValueError("private tokenizer detail")
        return torch.tensor([[ord(c) for c in prompt]])

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i) for i in ids.tolist() if i)


class Model:
    def __init__(self):
        self.busy = False
        self.calls = []

    def generate(self, ids, **options):
        assert not self.busy
        self.busy = True
        try:
            self.calls.append(options)
            time.sleep(0.002)  # release the GIL to allow competing requests
            prompt = Tokenizer().decode(ids[0], True)
            if prompt == "fail":
                raise RuntimeError("private model detail")
            if prompt == "no tokens":
                return ids
            suffix = 0 if prompt == "eos only" else ord("!")
            return torch.cat([ids, torch.tensor([[suffix]])], dim=1)
        finally:
            self.busy = False


@pytest.fixture
def generator(monkeypatch):
    model = Model()

    def load(plugin, config):
        plugin.model = model
        plugin.tokenizer = Tokenizer()
        plugin.device = torch.device("cpu")
        for name in ("temperature", "top_p", "max_length", "quantum_coherence_weight"):
            setattr(plugin, name, config[name])

    monkeypatch.setattr(QuantumCodeGeneratorPlugin, "initialize", load)
    return model


def run_client(check):
    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                await check(client)

    asyncio.run(run())
    assert app.state.generator is None


async def post(client, prompt, **settings):
    return await client.post("/generate_code", json={"code_prompt": prompt, **settings})


def test_failures_and_blank_input_do_not_reuse_code(generator):
    async def check(client):
        assert (await client.get("/ready")).status_code == 200
        assert (await post(client, "first")).json()["final_code"] == "first!"
        for prompt, expected in [
            ("", 422), ("   ", 422), ("fail", 500), ("no tokens", 500),
            ("tokenizer failure", 500), ("eos only", 500),
        ]:
            response = await post(client, prompt)
            assert response.status_code == expected
            assert "first!" not in response.text
            assert "private" not in response.text
        assert (await post(client, "next")).json()["final_code"] == "next!"

    run_client(check)


def test_baseline_and_field_sampling(generator):
    async def check(client):
        for settings in [{}, {"use_quantum": False, "quantum_field": [2.0]}]:
            response = await post(client, "test", **settings)
            assert response.status_code == 200
            assert not response.json()["field_applied"]
            for key in ("temperature", "top_p"):
                assert generator.calls[-1][key] == DEFAULT_CONFIG[key]
                assert response.json()["adjusted_" + key] == DEFAULT_CONFIG[key]
        trial = await post(client, "test", quantum_field=[1.0, -1.0])
        assert trial.json()["field_applied"]
        assert trial.json()["adjusted_temperature"] == pytest.approx(0.6)
        assert (await post(client, "test", quantum_field=[])).status_code == 422
        assert (await post(client, "test", quantum_field=[0.0] * 4097)).status_code == 422

    run_client(check)


def test_unavailable_model(monkeypatch):
    def fail(plugin, config):
        raise RuntimeError("private model detail")

    monkeypatch.setattr(QuantumCodeGeneratorPlugin, "initialize", fail)

    async def check(client):
        for response in [await client.get("/ready"), await post(client, "first")]:
            assert response.status_code == 503
            assert "private" not in response.text

    run_client(check)


def test_missing_result_is_an_error(generator, monkeypatch):
    monkeypatch.setattr(QuantumCodeGeneratorPlugin, "process_state", lambda self, state: {})

    async def check(client):
        assert (await post(client, "test")).status_code == 500

    run_client(check)


def test_concurrent_requests(generator):
    async def check(client):
        prompts = [f"request {n}" for n in range(12)]
        outputs = await asyncio.gather(*(post(client, prompt) for prompt in prompts))
        assert [r.json()["final_code"] for r in outputs] == [s + "!" for s in prompts]

    run_client(check)


def test_legacy_pipeline_view_is_per_context_and_clears(generator):
    plugin = QuantumCodeGeneratorPlugin()
    plugin.initialize(DEFAULT_CONFIG)
    barrier = Barrier(4)

    def run(prompt):
        result = plugin.process_state({"code_prompt": prompt})["quantum_code_generation"]
        barrier.wait(timeout=5)
        assert plugin.get_results() == result
        assert result["final_code"] == prompt + "!"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, ["a", "b", "c", "d"]))
    assert plugin.get_results() == {}
    for prompt in ["   ", "fail", "no tokens"]:
        plugin.process_state({"code_prompt": "previous"})
        plugin.process_state({"code_prompt": prompt})
        assert set(plugin.get_results()) == {"error"}
