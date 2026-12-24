# SPDX-License-Identifier: Apache-2.0
# Copyright (c) OpenWAM Authors.
# Modified by OneFlow Authors for self-contained OneFlow integration.
"""Self-contained OpenWAM stage helpers for unmodified upstream OpenWAM models."""

from dataclasses import dataclass

import torch


def repeat_inputs(inputs, count):
    return {
        k: v.expand(count, *v.shape[1:]).contiguous()
        if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == 1
        else v
        for k, v in inputs.items()
    }


@dataclass
class History:
    video: torch.Tensor
    action: torch.Tensor


class JointStages:
    """Thin view over upstream OpenWAM DualSystemSelfAttnArchitecture blocks."""

    def __init__(self, architecture, inputs, schedule, inactive=None):
        if type(architecture).__name__ != "DualSystemSelfAttnArchitecture":
            raise ValueError("OpenWAM stage execution requires DualSystemSelfAttnArchitecture")
        self.arch = architecture
        self.vb, self.ab = architecture.video_backbone, architecture.action_backbone
        if not getattr(self.vb.dit, "fuse_vae_embedding_in_latents", False):
            raise ValueError("OpenWAM stage execution requires Wan TI2V")
        self.driver = architecture.mot_driver or architecture.build_mot_driver()
        self.depth = self.vb.num_layers
        self.inputs = inputs
        self.schedule = torch.as_tensor(
            schedule, dtype=torch.float64, device=inputs["latents"].device
        )
        self.sigmas_v = self.schedule[:, 0] / self.arch.video_scheduler.num_train_timesteps
        self.sigmas_a = self.schedule[:, 1] / self.arch.action_scheduler.num_train_timesteps
        self.inactive = inactive
        self.ref = inputs.get("first_frame_latents")
        self.block_calls = []
        self._masks = {}

    def constrain(self, video, action, noise):
        if self.ref is not None:
            video = torch.cat(
                (
                    self.ref[None].expand(len(video), -1, -1, -1, -1, -1),
                    video[:, :, :, self.ref.shape[2] :],
                ),
                dim=3,
            )
        if self.inactive is not None:
            action = action.clone()
            action[..., self.inactive] = (
                self.sigmas_a[:, None, None, None] / self.sigmas_a[0]
            ).float() * noise[None, ..., self.inactive].float()
        return video, action

    def prepare(self, videos, actions, indices=None):
        count = len(actions)
        indices = torch.arange(count, device=actions.device) if indices is None else indices
        inputs = repeat_inputs(self.inputs, count)
        inputs["latents"] = videos.to(self.arch.dtype)
        inputs["timestep"] = self.schedule[indices, 0].to(self.arch.dtype)
        proprio = inputs.pop("proprio", None)
        inputs = self.arch._append_proprio_context_token(inputs, proprio)
        context = inputs.get("context")
        mask = inputs.get("context_mask")
        if context is not None and mask is None and inputs.get("seq_lens") is not None:
            mask = (
                torch.arange(context.shape[1], device=context.device)[None]
                < inputs["seq_lens"][:, None]
            )
        inputs.setdefault("force_per_token_t_mod", True)
        inputs.setdefault("zero_clean_prefix_t_mod", True)
        vs = self.vb.prepare(**inputs)
        ast = self.ab.prepare_state(
            actions.to(self.arch.dtype),
            self.schedule[indices, 1].to(self.arch.dtype),
            context=context,
            context_mask=mask,
        )
        return vs, ast

    def block(self, depth, vs, ast):
        self.block_calls.append((depth, vs.hidden_states.shape[0]))
        key = (vs.hidden_states.shape[1], ast.payload.x_action.shape[1])
        if key not in self._masks:
            self._masks[key] = self.driver._build_attention_mask(
                *key, self.driver._video_tokens_per_frame(vs), device=vs.hidden_states.device
            )
        return self.driver.step(depth, vs, ast, attn_mask=self._masks[key])

    def decode(self, vs, ast):
        return self.vb.finalize(vs), self.ab.extract_prediction(ast)

    def full(self, videos, actions, indices=None):
        vs, ast = self.prepare(videos, actions, indices)
        for depth in range(self.depth):
            vs, ast = self.block(depth, vs, ast)
        return (*self.decode(vs, ast), {})
