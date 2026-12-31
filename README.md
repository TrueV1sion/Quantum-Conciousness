# Quantum Consciousness Framework

Experimental Python tools for comparing how a causal transformer reads state, how learned feature transformations affect predictions, and how a separate circuit simulator preserves amplitudes. The name is historical. These experiments establish neither subjective experience nor quantum advantage.

## Run the focused checks

Use Python 3.11 in a clean environment. From this branch of [the repository](https://github.com/TrueV1sion/Quantum-Conciousness), run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[service,checks,simulator]'
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -B -m pytest -c pytest-core.ini
```

The core selection explicitly lists the tests across both test directories. It uses local seeded Llama and GPT-2 models, Qiskit 0.45.3 with Aer 0.13.3, and an offline service fixture. The separate legacy pytest configuration also covers other applications with different dependencies. A successful core run gives no assurance about those applications. Use an isolated environment because several modules retain generic top-level names such as config and utils.

## Check a continuation without a download

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from qc_runtime import Binding, Receiver

torch.manual_seed(293)
cfg = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=32)
model = LlamaForCausalLM(cfg).eval()
reader = Receiver(model, "seeded-example-v1")
ids = torch.tensor([[2, 6, 4, 7, 3]])
current = Binding("example", "record-7", 1)
packet = reader.seal(ids[:, :3], current)
trusted_prefix = packet.prefix_id  # retain independently when sealing
scores = reader.predict(ids[:, 3:], packet, expected=current, prefix_id=trusted_prefix)
torch.testing.assert_close(scores, model(ids).logits[:, -1], atol=1e-6, rtol=1e-5)
```

This copies a full native key/value cache into CPU bytes. It can use substantial memory. Each prediction restores a fresh cache. Use a single unpadded sequence, fixed model and tokenizer revision, one device, full attention and evaluation mode. Only Llama and Qwen3 backbones are accepted for this operation. Different numerical kernels or sequence splits can change scores.

Keep the current binding and trusted prefix identity outside the packet. Obtain them from a reliable authority each time. Refresh on correction and refuse missing, disputed or withdrawn records. A checksum detects accidental damage. It cannot authorize access, enforce deletion, or authenticate a sender. Treat cache contents like the source text. No remote transport is included.

## Other interfaces in 0.2.0a1

| Component | Behavior and limits |
| --- | --- |
| QuantumLLM | Pass QuantumLLMConfig and optionally an existing causal model. The learned mix begins at zero. A nonzero strength activates untrained weights unless trained weights have been loaded. The output head consumes the returned hidden states. The gate uses a differentiable matrix exponential with no unitarity constraint. |
| QuantumLLMTrainer | Takes batched input_ids, optional attention_mask and labels. Uses shifted token loss with -100 ignored. Freezes the base by default. The final partial accumulation window is included. |
| EnhancedQuantumAgent(model, tokenizer) | Requires an explicit QuantumLLM and matching tokenizer. predict returns one greedy token and its uncalibrated model probability. No fitting inside requests. |
| LLMConsciousnessAdapter | One-token readout. The real signed direction and norm must travel together. This representation is larger than the source vector. |
| StreamingConsciousnessProcessor(config, adapter) | One fresh next-token prediction per incoming text chunk. Retains up to buffer_size trailing input characters independently for each stream. No batch_size argument or implicit generated history. |
| QuantumSimulator | state_to_tensor returns real and imaginary columns of shape [2**n, 2]. Pair diagnostics use concurrence on the reduced two-qubit state. Phase entropy describes a weighted 16-bin histogram. Circular mean and deviation can be undefined. |
| server.app | A single code generator with /ready and /generate_code. Startup may fetch a checkpoint. The field option is a sampling heuristic. Tests use a fixture. Do not deploy without reviewing checkpoint provenance, authorization and resource limits. |

### Migration and evaluation

The agent, trainer, streaming and state APIs changed. Use the focused tests for executable examples. BridgeState carries per-token features. The final generated state includes the last token. The legacy state and agent APIs are incompatible. Names that mention consciousness or quantum effects are retained for project continuity. Most runtime operations are classical tensor operations. Simulator state reconstruction is a separate experiment.

The [benchmark requirements](docs/quantum_advantage.md) distinguish code correctness from comparative performance. The [original gate repair notes](docs/quantum_gate_autograd.md) document the parent and the isolated gradient checks. Other prototypes under src, historical plugins, finance experiments, demos and deployment recipes remain outside the qualified scope.

## Attribution

Jared Peck, *Quantum Consciousness Framework*, 2023. Cite [the repository](https://github.com/TrueV1sion/Quantum-Conciousness) and the commit tested. See [LICENSE](LICENSE).
