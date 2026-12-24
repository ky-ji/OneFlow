# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache only invariant N1.7 text formatting and normalization metadata.

Adapted from pinned Isaac-GR00T processor/utilities. Image processing and state
arithmetic execute on every call. Reinstall after replacing processor settings.
"""

import copy
from types import FunctionType, MethodType

import numpy as np
import torch


class CachedTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.key = self.output = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, text, **kwargs):
        # The native collator calls this only with expanded text strings and
        # scalar tokenizer options. repr includes all options and padding side.
        key = (repr(text), repr(kwargs), self.tokenizer.padding_side)
        if key != self.key:
            self.output = self.tokenizer(text, **kwargs)
            self.key = key
        return copy.deepcopy(self.output)


class PreparedActionDenormalizer:
    """Run native min/max decoding once for compatible absolute action groups."""

    def __init__(self, owner, fallback, unnormalize):
        self.owner, self.fallback, self.unnormalize = owner, fallback, unnormalize
        self.key = self.params = self.sections = None

    def __call__(self, action, embodiment_tag, state=None):
        from gr00t.configs.data.embodiment_configs import ActionRepresentation

        owner = self.owner
        config = owner.modality_configs[embodiment_tag]["action"]
        keys = tuple(config.modality_keys)
        if (
            getattr(config, "mean_std_embedding_keys", None)
            or not keys
            or any(key not in action for key in keys)
            or (
                owner.use_relative_action
                and any(
                    c.rep == ActionRepresentation.RELATIVE for c in (config.action_configs or ())
                )
            )
        ):
            return self.fallback(action, embodiment_tag, state=state)
        values = [action[key] for key in keys]
        params = [owner.norm_params[embodiment_tag]["action"][key] for key in keys]
        bounds = [p[name] for p in params for name in ("min", "max")]
        if (
            any(v.dtype != values[0].dtype or v.shape[:-1] != values[0].shape[:-1] for v in values)
            or any(b.ndim != 1 or b.dtype != bounds[0].dtype for b in bounds)
            or any(
                len(p["min"]) != v.shape[-1] or len(p["max"]) != v.shape[-1]
                for v, p in zip(values, params)
            )
        ):
            return self.fallback(action, embodiment_tag, state=state)
        key = (
            embodiment_tag,
            keys,
            tuple(v.shape[-1] for v in values),
            tuple((b.dtype.str, b.tobytes()) for b in bounds),
        )
        if key != self.key:
            self.params = {
                name: np.concatenate([p[name] for p in params]) for name in ("min", "max")
            }
            start, self.sections = 0, []
            for value in values:
                stop = start + value.shape[-1]
                self.sections.append(slice(start, stop))
                start = stop
            self.key = key
        decoded = self.unnormalize(np.concatenate(values, axis=-1), self.params)
        return {key: decoded[..., section].copy() for key, section in zip(keys, self.sections)}


class PreparedStateNormalizer:
    """Batch compatible min/max groups, keeping the native assignment casts."""

    def __init__(self, owner, fallback, normalize):
        self.owner, self.fallback, self.normalize = owner, fallback, normalize
        self.key = self.params = self.sections = None

    def __call__(self, state, embodiment_tag):
        owner = self.owner
        config = owner.modality_configs[embodiment_tag]["state"]
        keys = tuple(config.modality_keys)
        if (
            owner.apply_sincos_state_encoding
            or getattr(config, "mean_std_embedding_keys", None)
            or any(key not in state for key in keys)
            or not keys
        ):
            return self.fallback(state, embodiment_tag)
        values = [state[key] for key in keys]
        params = [owner.norm_params[embodiment_tag]["state"][key] for key in keys]
        bounds = [p[name] for p in params for name in ("min", "max")]
        if (
            any(v.dtype != values[0].dtype or v.shape[:-1] != values[0].shape[:-1] for v in values)
            or any(b.ndim != 1 or b.dtype != bounds[0].dtype for b in bounds)
            or any(
                len(p["min"]) != v.shape[-1] or len(p["max"]) != v.shape[-1]
                for v, p in zip(values, params)
            )
        ):
            return self.fallback(state, embodiment_tag)
        key = (
            embodiment_tag,
            keys,
            tuple(v.shape[-1] for v in values),
            tuple((b.dtype.str, b.tobytes()) for b in bounds),
        )
        if key != self.key:
            self.params = {
                name: np.concatenate([p[name] for p in params]) for name in ("min", "max")
            }
            start, self.sections = 0, []
            for value in values:
                stop = start + value.shape[-1]
                self.sections.append(slice(start, stop))
                start = stop
            self.key = key
        normalized = self.normalize(np.concatenate(values, axis=-1), self.params)
        if owner.clip_outliers:
            normalized = np.clip(normalized, -1.0, 1.0)
        return {key: normalized[..., section].copy() for key, section in zip(keys, self.sections)}


def install_processor_metadata(policy):
    processor = policy.processor
    original_vlm = processor._apply_vlm_processing
    original_state = processor.state_action_processor.apply_state
    original_action = processor.state_action_processor.unapply_action
    original_tokenizer = policy.collate_fn.processor.tokenizer
    if processor.training:
        raise ValueError("Processor metadata caching requires eval mode")
    template_key = template_text = None

    def apply_vlm(self, images, language):
        nonlocal template_key, template_text
        frames = [torch.as_tensor(frame) for frame in images]
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": image} for image in frames],
                    {"type": "text", "text": language},
                ],
            }
        ]
        key = (language, len(frames), self.processor.chat_template)
        if key != template_key:
            template_text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            template_key = key
        return {
            "vlm_content": {"text": template_text, "images": frames, "conversation": conversation}
        }

    bounds = {}

    def normalize(values, params):
        lo, hi = params["min"], params["max"]
        key = (lo.shape, lo.dtype.str, lo.tobytes(), hi.shape, hi.dtype.str, hi.tobytes())
        if key not in bounds:
            if len(bounds) >= 128:
                bounds.clear()
            mask = ~np.isclose(hi, lo)
            bounds[key] = mask, lo[mask].copy(), (hi[mask] - lo[mask])
        mask, low, width = bounds[key]
        result = np.zeros_like(values)
        # Keep the native intermediate assignment/cast before the second step.
        result[..., mask] = (values[..., mask] - low) / width
        result[..., mask] = 2 * result[..., mask] - 1
        return result

    function = original_state.__func__
    globals_ = dict(function.__globals__, normalize_values_minmax=normalize)
    state_forward = FunctionType(
        function.__code__, globals_, function.__name__, function.__defaults__, function.__closure__
    )
    # Construct every replacement before mutating the policy: an unsupported
    # processor must not leave half-installed preprocessing hooks behind.
    prepared_state = PreparedStateNormalizer(
        processor.state_action_processor,
        MethodType(state_forward, processor.state_action_processor),
        normalize,
    )
    prepared_action = PreparedActionDenormalizer(
        processor.state_action_processor,
        original_action,
        original_action.__func__.__globals__["unnormalize_values_minmax"],
    )
    tokenizer = CachedTokenizer(original_tokenizer)
    processor._apply_vlm_processing = MethodType(apply_vlm, processor)
    processor.state_action_processor.apply_state = prepared_state
    processor.state_action_processor.unapply_action = prepared_action
    policy.collate_fn.processor.tokenizer = tokenizer

    def restore():
        processor._apply_vlm_processing = original_vlm
        processor.state_action_processor.apply_state = original_state
        processor.state_action_processor.unapply_action = original_action
        policy.collate_fn.processor.tokenizer = original_tokenizer

    return restore
