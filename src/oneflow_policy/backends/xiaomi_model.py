# Copyright (C) 2026 Xiaomi Corporation.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the retained upstream license.
# Native conditioning/noise preparation is adapted from the pinned Apache-2.0
# HF modeling_mibot.py. See xiaomi_checkpoints.json and THIRD_PARTY_NOTICES.md.
"""Verified HF model boundary with fresh VLM conditioning for each chunk."""

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from oneflow_policy.backends.xiaomi import StreamingSampler
from oneflow_policy.core.state import require_finite


def verify_checkpoint(path, suite):
    """Check executable HF source and robot-specific normalization before loading."""
    root = Path(path).resolve()
    bank_path = Path(__file__).with_name("xiaomi_checkpoints.json")
    record = json.loads(bank_path.read_text())[suite]
    for name, digest in record["files"].items():
        file = root / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Xiaomi checkpoint source/config mismatch: {name}")
    config = json.loads((root / "config.json").read_text())
    if (config["action_dim"], config["state_dim"]) != (32, 32):
        raise ValueError("Xiaomi checkpoint padding must be D32")
    return record


def verify_loaded_sources(model, processor, record):
    """Reject stale or shadowed executable HF modules after Auto* loading."""
    result = {}
    for instance, name in (
        (model, "modeling_mibot.py"),
        (processor, "processing_mibot.py"),
        (model.config, "configuration_mibot.py"),
    ):
        file = Path(inspect.getfile(type(instance))).resolve()
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != record["files"][name]:
            raise ValueError(f"Loaded Xiaomi HF source is stale or shadowed: {file}")
        result[name] = dict(path=str(file), sha256=digest)
    return result


@dataclass(frozen=True)
class Context:
    action_mask: torch.Tensor
    state_embed: torch.Tensor
    position_embeds: tuple
    past_key_values: tuple
    attn_mask: torch.Tensor

    def expanded(self, batch):
        def expand(value):
            if value.shape[0] != 1:
                raise ValueError("Xiaomi context requires one environment per server")
            return value.expand(batch, *value.shape[1:])

        return dict(
            action_mask=expand(self.action_mask),
            state_embed=expand(self.state_embed),
            position_embeds=tuple(expand(x) for x in self.position_embeds),
            past_key_values=[tuple(expand(x) for x in pair) for pair in self.past_key_values],
            attn_mask=expand(self.attn_mask),
        )


def native_noise(action_mask, seed):
    """Draw deterministic source noise without mutating process-global RNG state."""
    generator = torch.Generator(device=action_mask.device).manual_seed(int(seed))
    return torch.randn(
        action_mask.shape,
        generator=generator,
        device=action_mask.device,
        dtype=action_mask.dtype,
    )


def configure_processor_horizon(processor, robot_type, horizon):
    """Explicit H8 protocol: broadcast only proven identical per-step statistics.

    Changes this in-memory processor, never checkpoint files or HF source. H4
    is the released protocol; H8 is a user-selected execution protocol. Native
    HF forward derives its generated horizon from get_action_mask, not config.
    """
    if horizon not in (4, 8):
        raise ValueError("Xiaomi supports released H4 or explicit GR00T-aligned H8")
    stats = processor.action_config[robot_type]
    changed = {}
    for name in ("mean", "std"):
        value = stats[name]
        if value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != 32:
            raise ValueError("Unexpected Xiaomi processor normalization shape")
        if value.shape[1] == horizon:
            changed[name] = value
            continue
        first = value[:, :1]
        if not torch.equal(value, first.expand_as(value)):
            raise ValueError("Cannot broadcast horizon-dependent Xiaomi normalization")
        changed[name] = first.expand(1, horizon, 32).clone()
    processor.action_config[robot_type] = changed


class ModelAdapter:
    def __init__(self, model, config, *, sampler=None):
        self.model = model
        self.config = config
        if sampler is not None:
            if sampler.config != config:
                raise ValueError("Sampler configuration differs from the adapter")
            self.sampler = sampler
        else:
            self.sampler = StreamingSampler(config)
        if model.training:
            raise ValueError("Xiaomi integration requires model.eval()")
        if model.dtype != getattr(torch, config.expected_model_dtype):
            raise ValueError("Loaded Xiaomi model precision conflicts with configured model dtype")

    def reset(self):
        self.sampler.reset()

    def prefill(self, **kwargs):
        return self.model.vlm(**kwargs, use_cache=True)

    @torch.no_grad()
    def prepare(self, state, action_mask, **kwargs):
        if state.shape != (1, 1, 32) or action_mask.shape != (1, self.config.active_horizon, 32):
            raise ValueError("Xiaomi requires state [1,1,32], mask [1,configured_horizon,32]")
        require_finite(state, action_mask)
        if "seed" not in kwargs:
            raise ValueError("Xiaomi inference requires the official observation hash seed")
        model = self.model
        vlm_outputs = self.prefill(**kwargs)
        action_bs, action_length, _ = action_mask.shape
        _, state_length, _ = state.shape
        dit_query_length = action_length + state_length + 1
        position_ids = (
            torch.arange(dit_query_length, device=action_mask.device)
            .view(1, 1, -1)
            .repeat(3, action_bs, 1)
            + vlm_outputs.position_ids.max(dim=-1)[0][..., None]
            + 1
        )
        position_embeds = model.rotary_emb(action_mask, position_ids)
        dit_mask = torch.tril(
            torch.ones((action_bs, dit_query_length, dit_query_length), device=action_mask.device),
            diagonal=0,
        )
        cache_mask = vlm_outputs.attention_mask[:, None, :].expand(-1, dit_query_length, -1)
        attn_mask = torch.cat([cache_mask, dit_mask], dim=-1)[:, None].bool()
        state_embed = model.state_projector(state)
        context = Context(
            action_mask,
            state_embed,
            position_embeds,
            tuple(vlm_outputs.past_key_values),
            attn_mask,
        )
        return native_noise(action_mask, kwargs["seed"]), context

    def velocity(self, context, actions, time):
        return self.model.dit_forward(
            noisy_action=actions, t=time, **context.expanded(len(actions))
        )

    @torch.no_grad()
    def __call__(self, state, action_mask, **kwargs):
        noise, context = self.prepare(state, action_mask, **kwargs)
        actions = self.sampler.sample(noise, lambda a, t: self.velocity(context, a, t))
        return SimpleNamespace(actions=actions)
