# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact uint8 normalization lookup and Qwen image patch arrangement on CUDA.

Resize still uses the native CPU implementation. The 256-value table is built
by the native normalization method, preserving its FP32 arithmetic exactly.
Adapted patch indexing from Transformers Qwen2VLImageProcessorFast (4.57.3).
"""

from types import MethodType

import torch
import triton

from oneflow_policy.infer.common.pixels import normalize_qwen_patches as _patches


def install_gpu_pixels(policy, *, output_bf16=False):
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.image_utils import SizeDict
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

    processor = policy.collate_fn.processor.image_processor
    original = processor._preprocess
    device = policy.model.device
    tables = {}

    def preprocess(
        self,
        images,
        do_resize,
        size,
        interpolation,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
        patch_size,
        temporal_patch_size,
        merge_size,
        disable_grouping,
        return_tensors,
        **kwargs,
    ):
        if (
            not images
            or not do_rescale
            or not do_normalize
            or any(
                x.ndim != 3
                or x.shape[0] != 3
                or x.dtype != torch.uint8
                or x.device.type != "cpu"
                or x.shape != images[0].shape
                for x in images
            )
        ):
            return original(
                images,
                do_resize,
                size,
                interpolation,
                do_rescale,
                rescale_factor,
                do_normalize,
                image_mean,
                image_std,
                patch_size,
                temporal_patch_size,
                merge_size,
                disable_grouping,
                return_tensors,
                **kwargs,
            )
        # Native grouping for equal-shaped images is exactly this stack.
        stacked = torch.stack(images)
        height, width = stacked.shape[-2:]
        if do_resize:
            height, width = smart_resize(
                height,
                width,
                factor=patch_size * merge_size,
                min_pixels=size["shortest_edge"],
                max_pixels=size["longest_edge"],
            )
            stacked = self.resize(
                stacked, size=SizeDict(height=height, width=width), interpolation=interpolation
            )
        key = (rescale_factor, tuple(image_mean), tuple(image_std))
        if key not in tables:
            if len(tables) >= 8:
                tables.clear()
            ramp = torch.arange(256, dtype=torch.uint8).view(1, 1, 1, 256).repeat(1, 3, 1, 1)
            table = self.rescale_and_normalize(
                ramp, True, rescale_factor, True, image_mean, image_std
            )
            tables[key] = table.contiguous().to(
                device=device, dtype=torch.bfloat16 if output_bf16 else torch.float32
            )
        pixels = stacked.contiguous().to(device, non_blocking=True)
        grid_h, grid_w = height // patch_size, width // patch_size
        output = torch.empty(
            (len(images) * grid_h * grid_w, 3 * temporal_patch_size * patch_size**2),
            device=device,
            dtype=torch.bfloat16 if output_bf16 else torch.float32,
        )
        _patches[(triton.cdiv(output.numel(), 256),)](
            pixels,
            tables[key],
            output,
            height,
            width,
            patch_size,
            temporal_patch_size,
            merge_size,
            output.numel(),
            256,
        )
        return BatchFeature(
            data={
                "pixel_values": output,
                "image_grid_thw": torch.tensor([[1, grid_h, grid_w]] * len(images)),
            },
            tensor_type=return_tensors,
        )

    processor._preprocess = MethodType(preprocess, processor)

    def restore():
        processor._preprocess = original

    return restore
