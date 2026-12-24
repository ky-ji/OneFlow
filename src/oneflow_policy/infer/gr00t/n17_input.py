# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt N1.7 input preparation to transfer each shared tensor only once.

Derived from Isaac-GR00T Gr00tN1d7.prepare_input under Apache-2.0. The native
collator and input builders remain unchanged. Transfers use the current stream;
no CPU observation, visual feature, or action is cached between requests.
"""

from types import MethodType

import torch
import tree


def install_input_transfer(model):
    original = model.prepare_input

    def prepare(self, inputs):
        if "vlm_content" in inputs:
            content = inputs["vlm_content"]
            content = content if isinstance(content, list) else [content]
            prepared = self.collator([{"vlm_content": item} for item in content])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prepared)
        backbone = self.backbone.prepare_input(inputs)
        action = self.action_head.prepare_input(inputs)
        # Snapshot actual CPU metadata before enqueueing transfers. The pipeline
        # can validate its graph key without round-tripping those same tensors.
        names = ("input_ids", "attention_mask", "image_grid_thw")
        metadata = None
        if all(name in backbone for name in names) and "embodiment_id" in action:
            values = [backbone[name] for name in names] + [action["embodiment_id"]]
            if all(isinstance(x, torch.Tensor) and x.device.type == "cpu" for x in values):
                metadata = tuple((tuple(x.shape), x.detach().numpy().tobytes()) for x in values)
        device, dtype = self.device, self.dtype
        transferred = {}

        def move(value):
            key = id(value)
            if key not in transferred:
                transferred[key] = value.to(
                    device=device,
                    dtype=dtype if torch.is_floating_point(value) else value.dtype,
                    non_blocking=True,
                )
            return transferred[key]

        backbone = tree.map_structure(move, backbone)
        action = tree.map_structure(move, action)
        # BatchFeature attributes are outside its tensor mapping and therefore
        # cannot leak into the native model's input fields.
        backbone._oneflow_cpu_metadata = metadata
        return backbone, action

    model.prepare_input = MethodType(prepare, model)
    return original
