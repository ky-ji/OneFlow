"""Reuse text metadata; normalize fresh native-resized uint8 patches on CUDA."""

import copy

import torch


class PreparedProcessor:
    """Serial, fixed-config processor; all images are processed on every call."""

    def __init__(self, native, *, gpu_pixels=False, device=None):
        self.native = copy.copy(native)
        self.native.image_processor = copy.copy(native.image_processor)
        self.key = self.metadata = self.grid = None
        self.masks, self.normalization = {}, {}
        if gpu_pixels:
            from oneflow_policy.infer.xiaomi.pixels import install_gpu_normalization

            install_gpu_normalization(self.native.image_processor, device)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def __call__(self, *, text, images, videos=None, **kwargs):
        from PIL import Image
        from transformers.feature_extraction_utils import BatchFeature

        if (
            videos is not None
            or kwargs != dict(padding=True, return_tensors="pt")
            or not isinstance(text, list)
            or not images
            or not all(isinstance(x, Image.Image) for x in images)
        ):
            return self.native(text=text, images=images, videos=videos, **kwargs)
        key = (tuple(text), tuple((x.size, x.mode) for x in images))
        if key != self.key:
            result = self.native(text=text, images=images, videos=None, **kwargs)
            self.metadata = {
                k: v.clone()
                for k, v in result.items()
                if k not in ("pixel_values", "image_grid_thw")
            }
            self.grid = result["image_grid_thw"].clone()
            self.key = key
        else:
            pixels = self.native.image_processor(images=images, return_tensors="pt")
            if not torch.equal(pixels["image_grid_thw"], self.grid):
                self.key = None
                return self(text=text, images=images, videos=videos, **kwargs)
            result = BatchFeature({k: v.clone() for k, v in self.metadata.items()})
            result.update(pixels)
        result._oneflow_metadata = tuple(
            (tuple(result[name].shape), result[name].numpy().tobytes())
            for name in ("input_ids", "attention_mask", "image_grid_thw")
        )
        return result

    def get_action_mask(self, robot_type, batch_size=1):
        key = (robot_type, batch_size)
        if key not in self.masks:
            self.masks[key] = self.native.get_action_mask(robot_type, batch_size)
        return self.masks[key].clone()

    def decode_action(self, actions, robot_type):
        key = (robot_type, actions.device)
        if key not in self.normalization:
            cfg = self.native.action_config[robot_type]
            self.normalization[key] = cfg["std"].to(actions.device), cfg["mean"].to(actions.device)
        std, mean = self.normalization[key]
        return actions.float() * std + mean
