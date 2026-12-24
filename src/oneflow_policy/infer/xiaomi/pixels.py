"""Native CPU resize followed by exact CUDA normalization and patch layout."""

from types import MethodType

import numpy as np
import torch
import triton

from oneflow_policy.infer.common.pixels import normalize_qwen_patches


def install_gpu_normalization(processor, device, *, bf16=True):
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.image_transforms import resize
    from transformers.image_utils import ChannelDimension
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    native = processor.preprocess
    tables = {}

    def preprocess(self, images, **kwargs):
        values = images if isinstance(images, (tuple, list)) else [images]
        if (
            not values
            or not all(
                isinstance(x, Image.Image) and x.mode == "RGB" and x.size == values[0].size
                for x in values
            )
            or kwargs.get("return_tensors") != "pt"
            or not kwargs.get("do_rescale", self.do_rescale)
            or not kwargs.get("do_normalize", self.do_normalize)
            or kwargs.get("input_data_format") is not None
        ):
            return native(images, **kwargs)
        ps = kwargs.get("patch_size", self.patch_size)
        tp = kwargs.get("temporal_patch_size", self.temporal_patch_size)
        merge = kwargs.get("merge_size", self.merge_size)
        width, height = values[0].size
        if kwargs.get("do_resize", self.do_resize):
            size = kwargs.get("size", self.size)
            height, width = smart_resize(
                height,
                width,
                factor=ps * merge,
                min_pixels=size["shortest_edge"],
                max_pixels=size["longest_edge"],
            )
        if height % (ps * merge) or width % (ps * merge):
            return native(images, **kwargs)
        resized = []
        for image in values:
            array = np.array(image)
            if array.shape[:2] != (height, width):
                array = resize(
                    array,
                    size=(height, width),
                    resample=kwargs.get("resample", self.resample),
                    input_data_format=ChannelDimension.LAST,
                )
            resized.append(torch.from_numpy(array).permute(2, 0, 1))
        factor = kwargs.get("rescale_factor", self.rescale_factor)
        mean, std = (
            kwargs.get("image_mean", self.image_mean),
            kwargs.get("image_std", self.image_std),
        )
        key = (factor, tuple(np.atleast_1d(mean)), tuple(np.atleast_1d(std)))
        if key not in tables:
            ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, None], (3, 1, 256)).copy()
            table = self.rescale(ramp, scale=factor, input_data_format=ChannelDimension.FIRST)
            table = self.normalize(
                table, mean=mean, std=std, input_data_format=ChannelDimension.FIRST
            )
            if len(tables) >= 8:
                tables.clear()
            tables[key] = torch.from_numpy(table.copy()).to(device).flatten()
        source = torch.stack(resized).contiguous().to(device, non_blocking=True)
        grid_h, grid_w = height // ps, width // ps
        output = torch.empty(
            (len(values) * grid_h * grid_w, 3 * tp * ps * ps),
            device=device,
            dtype=torch.bfloat16 if bf16 else torch.float32,
        )
        normalize_qwen_patches[(triton.cdiv(output.numel(), 256),)](
            source, tables[key], output, height, width, ps, tp, merge, output.numel(), 256
        )
        return BatchFeature(
            dict(
                pixel_values=output,
                image_grid_thw=torch.tensor([[1, grid_h, grid_w]] * len(values)),
            )
        )

    processor.preprocess = MethodType(preprocess, processor)
