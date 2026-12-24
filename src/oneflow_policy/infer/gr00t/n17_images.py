# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare deterministic native image-transform geometry; refresh every pixel.

Adapted from the pinned N1.7 evaluation processor. Native resize/crop functions
and their parameters are retained. Serial eval and fixed transform settings only.
"""

import copy

import numpy as np


class PreparedEvalImages:
    def __init__(self, original):
        import albumentations as A
        from gr00t.model.gr00t_n1d7.image_augmentations import FractionalCenterCrop, LetterBoxPad

        if type(original) is not A.Compose or original.p != 1:
            raise ValueError("Prepared images require the deterministic native eval Compose")
        allowed = (A.SmallestMaxSize, FractionalCenterCrop, LetterBoxPad)
        if any(type(t) not in allowed or t.p != 1 for t in original.transforms):
            raise ValueError("Unsupported or stochastic image transform")
        for transform in original.transforms:
            if isinstance(transform, A.SmallestMaxSize):
                choices = transform.max_size
                if not isinstance(choices, int) and len(set(choices)) != 1:
                    raise ValueError("Random resize choices cannot be cached")
        self.original = original
        self.cache = {}

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args, **kwargs):
        value = kwargs.get("image")
        if (
            args
            or set(kwargs) != {"image"}
            or not isinstance(value, np.ndarray)
            or value.ndim != 3
            or value.dtype != np.uint8
        ):
            return self.original(*args, **kwargs)
        key = value.shape
        if key not in self.cache:
            records, restore = [], []
            for transform in self.original.transforms:
                original = transform.apply_with_params
                restore.append((transform, original))

                def capture(params, *, _original=original, _transform=transform, **data):
                    result = _original(params, **data)
                    records.append((_transform, copy.deepcopy(params)))
                    return result

                transform.apply_with_params = capture
            try:
                result = self.original(**kwargs)
            finally:
                for transform, original in restore:
                    transform.apply_with_params = original
            if len(records) != len(restore):
                raise ValueError("Expected each deterministic eval transform to execute once")
            if len(self.cache) >= 8:
                self.cache.clear()
            self.cache[key] = records
            return result
        for transform, params in self.cache[key]:
            value = transform.apply(np.ascontiguousarray(value), **params)
            value = np.ascontiguousarray(value)
        return {"image": value}


def install_prepared_images(policy):
    processor = policy.processor
    if processor.training or not processor.use_albumentations:
        raise ValueError("Prepared images require the native albumentations eval processor")
    original = processor.eval_image_transform
    processor.eval_image_transform = PreparedEvalImages(original)

    def restore():
        processor.eval_image_transform = original

    return restore
