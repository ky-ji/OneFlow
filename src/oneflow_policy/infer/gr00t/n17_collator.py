# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse native token/geometry preparation while processing every new image.

Adapted from the N1.7 data collator. Serial eval with fixed processor settings;
changed text, batch layout or image geometry rebuilds through the native path.
"""

import numpy as np
import torch


class PreparedCollator:
    def __init__(self, original):
        self.original = original
        self.key = self.metadata = self.arguments = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, features):
        from transformers.feature_extraction_utils import BatchFeature

        if not features or any("vlm_content" not in item for item in features):
            return self.original(features)
        images = [image for item in features for image in item["vlm_content"]["images"]]
        if not images or any(
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.dtype != torch.uint8
            or x.ndim != 3
            for x in images
        ):
            return self.original(features)
        key = (
            tuple(item["vlm_content"]["text"] for item in features),
            tuple(len(item["vlm_content"]["images"]) for item in features),
            tuple(tuple(image.shape) for image in images),
            tuple(tuple(sorted(item)) for item in features),
        )
        image_processor = self.original.processor.image_processor
        if key != self.key:
            current, recorded = image_processor._preprocess, []

            def capture(images, *args, **kwargs):
                recorded.append((images, args, kwargs.copy()))
                return current(images, *args, **kwargs)

            image_processor._preprocess = capture
            try:
                result = self.original(features)
            finally:
                image_processor._preprocess = current
            dynamic_names = set().union(*(item.keys() for item in features)) - {"vlm_content"}
            supported = {
                "input_ids",
                "attention_mask",
                "pixel_values",
                "image_grid_thw",
            } | dynamic_names
            if set(result["inputs"]) != supported:
                self.key = None
                return result
            if (
                len(recorded) != 1
                or len(recorded[0][0]) != len(images)
                or any(not torch.equal(x, y) for x, y in zip(recorded[0][0], images))
            ):
                self.key = None
                return result
            self.arguments = recorded[0][1:]
            self.metadata = {
                k: result["inputs"][k].clone() for k in ("input_ids", "attention_mask")
            }
            self.key = key
            return result
        args, kwargs = self.arguments
        pixels = image_processor._preprocess(images, *args, **kwargs)
        batch = {k: value.clone() for k, value in self.metadata.items()}
        batch.update(pixels)
        for key in set().union(*(item.keys() for item in features)) - {"vlm_content"}:
            batch[key] = torch.from_numpy(np.stack([item[key] for item in features if key in item]))
        return BatchFeature(data={"inputs": batch})


def install_prepared_collator(policy):
    original = policy.collate_fn
    policy.collate_fn = PreparedCollator(original)

    def restore():
        policy.collate_fn = original

    return restore
