"""Local causal training for QuantumLLM. Callers supply already batched examples."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from quantum_llm import QuantumLLM


@dataclass(frozen=True)
class TrainingConfig:
    num_epochs: int = 1
    classical_lr: float = 1e-5
    quantum_lr: float = 1e-4
    consciousness_lr: float = 1e-4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    freeze_base: bool = True

    def __post_init__(self):
        for n in (self.num_epochs, self.gradient_accumulation_steps):
            if type(n) is not int or n < 1:
                raise ValueError("epochs and accumulation steps must be positive integers")
        for x in (self.classical_lr, self.quantum_lr, self.consciousness_lr, self.max_grad_norm):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("learning rates and clipping norm must be finite and positive")


class QuantumLLMTrainer:
    """Fit next-token predictions on independent examples with unshifted labels.

    Labels default to input_ids. A target contributes only if it is not -100
    and both it and its predecessor are unpadded. Each accumulation window
    uses the mean over its valid tokens, including any shorter last window.
    """

    def __init__(self, model: QuantumLLM, train_dataloader, eval_dataloader=None, config=None):
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.config = c = config or TrainingConfig()
        self.device = model.mix.device
        if c.freeze_base:
            model.base_model.requires_grad_(False)
            model.base_model.eval()

        # named_parameters visits tied weights once. Respect any existing freezes.
        rates = {"base": c.classical_lr, "features": c.quantum_lr, "fusion": c.consciousness_lr}
        groups = {name: [] for name in rates}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("base_model."):
                group = "base"
            elif name.startswith(("embedding.", "gates.")):
                group = "features"
            elif name.startswith("bridge.") or name == "mix":
                group = "fusion"
            else:
                raise ValueError(f"unassigned parameter {name}")
            groups[group].append(param)
        self.optimizer = torch.optim.AdamW([
            {"name": name, "params": params, "lr": rates[name]}
            for name, params in groups.items() if params
        ], weight_decay=0.0)
        self.steps = 0

    def _loss(self, batch):
        ids = batch["input_ids"].to(self.device)
        labels = batch.get("labels", ids).to(self.device)
        mask = batch.get("attention_mask")
        if ids.ndim != 2 or labels.shape != ids.shape:
            raise ValueError("input_ids and labels must be aligned rank-two tensors")
        targets = labels[:, 1:]
        if mask is not None:
            mask = mask.to(self.device)
            if mask.shape != ids.shape or not ((mask == 0) | (mask == 1)).all():
                raise ValueError("expected a binary mask aligned with input_ids")
            valid = mask[:, 1:].bool() & mask[:, :-1].bool()
            targets = targets.masked_fill(~valid, -100)
        count = int((targets != -100).sum())
        if not count:
            return None, 0
        logits = self.model(ids, attention_mask=mask)["logits"]
        loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets,
                               ignore_index=-100, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite language loss")
        return loss, count

    def _step(self, count):
        params = [p for g in self.optimizer.param_groups for p in g["params"] if p.grad is not None]
        if not params:
            raise RuntimeError("no gradients reached trainable parameters")
        for p in params:
            p.grad.div_(count)
        torch.nn.utils.clip_grad_norm_(params, self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.steps += 1

    def train(self):
        history = []
        self.model.train()
        if self.config.freeze_base:
            self.model.base_model.eval()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for _ in range(self.config.num_epochs):
                total, tokens, pending, batches = 0.0, 0, 0, 0
                for batch in self.train_dataloader:
                    loss, count = self._loss(batch)
                    if not count:
                        continue
                    loss.backward()
                    total += loss.item()
                    tokens += count
                    pending += count
                    batches += 1
                    if batches == self.config.gradient_accumulation_steps:
                        self._step(pending)
                        pending = batches = 0
                if not tokens:
                    raise ValueError("no trainable target tokens")
                if pending:
                    self._step(pending)
                history.append({"train_loss": total / tokens, "tokens": tokens, "steps": self.steps})
        finally:
            self.optimizer.zero_grad(set_to_none=True)
        return history

    @torch.no_grad()
    def evaluate(self):
        if self.eval_dataloader is None:
            raise ValueError("evaluation requires an evaluation loader")
        modes = self.model.training, self.model.base_model.training
        self.model.eval()
        try:
            total, tokens = 0.0, 0
            for batch in self.eval_dataloader:
                loss, count = self._loss(batch)
                if count:
                    total += loss.item()
                    tokens += count
            if not tokens:
                raise ValueError("no evaluation target tokens")
            mean = total / tokens
            return {"eval_loss": mean, "eval_perplexity": math.exp(mean), "tokens": tokens}
        finally:
            self.model.train(modes[0])
            self.model.base_model.train(modes[1])
