"""Fresh GPU camera/VAE data scoped to one native processor and backbone.

Native validation and conditioning execute their original function bodies with
private dependency bindings. No module, class or process-global patch is used.
"""

import builtins
from dataclasses import dataclass
from types import FunctionType, MethodType, SimpleNamespace
import numpy as np
import torch


def rebound(function, **dependencies):
    namespace = dict(function.__globals__, **dependencies)
    result = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__
    return result


@dataclass
class DeviceFrame:
    pixels: torch.Tensor
    owner: object
    latent: object = None
    version: int = 0
    consumed: bool = False


class PixelPipeline:
    def __init__(self, engine):
        from openwam.dataloader.transforms import multiview
        from openwam.model.video_backbone.wan import encode
        from oneflow_policy.infer.fastwam.image import GPUImageComposer

        self.engine = engine
        self.native_layout, self.encode = multiview.assemble_multiview_layout, encode
        backbone = engine.architecture.video_backbone
        if (
            not backbone._is_ti2v
            or backbone._has_vace
            or backbone.video_encoder is not None
            or engine.dtype != torch.bfloat16
        ):
            raise ValueError("OpenWAM GPU pixels require BF16 TI2V without VACE/video encoder")

        def unsupported(observation):
            raise ValueError("Invalid camera tensor reached the guarded GPU composer")

        self.composer = GPUImageComposer(
            unsupported,
            next(engine.architecture.parameters()).device,
            engine.dtype,
            prepared_buffers=engine.features.get("prepared_camera_buffers", False),
        )
        self.checked, self.closed = False, False
        self.submitted = self.consumed = 0

    def assemble(
        self,
        frames_by_camera,
        camera_layout,
        out_h,
        out_w,
        top_height_ratio=2 / 3,
        return_missing_mask=False,
    ):
        supported = (
            (out_h, out_w, top_height_ratio, return_missing_mask) == (384, 320, 2 / 3, False)
            and len(camera_layout) == len(set(camera_layout)) == 3
            and all(
                frames_by_camera.get(name) is not None
                and frames_by_camera[name].mode == "RGB"
                and min(frames_by_camera[name].size) > 0
                for name in camera_layout
            )
        )
        if not supported:
            return self.native_layout(
                frames_by_camera, camera_layout, out_h, out_w, top_height_ratio, return_missing_mask
            )
        if self.closed:
            raise RuntimeError("OpenWAM pixel pipeline is closed")
        observation = {
            "observation": {
                key: {
                    "rgb": (np.asarray if self.composer.prepared_buffers else np.array)(
                        frames_by_camera[name], dtype=np.uint8
                    )
                }
                for key, name in zip(("head_camera", "left_camera", "right_camera"), camera_layout)
            }
        }
        # Versioned caller-owned tensors let the consumer reject stale in-place changes.
        with self.engine.lock, torch.inference_mode(False), torch.no_grad():
            pixels = self.composer(observation).unsqueeze(2)
            if not self.checked:
                reference = self.encode.preprocess_video(
                    [self.native_layout(frames_by_camera, camera_layout, out_h, out_w)],
                    encoder=None,
                    dtype=pixels.dtype,
                    device=pixels.device,
                )
                torch.testing.assert_close(pixels, reference, atol=0, rtol=0)
                self.checked = True
            frame = DeviceFrame(pixels, self, version=pixels._version)
            if self.engine.options.early_vae:
                frame.latent = self.engine.image_vae.vae.batch_encode(pixels, device=pixels.device)
                self.submitted += 1
            return frame

    def prepare(self, frames, *, encoder=None, dtype, device):
        if len(frames) == 1 and isinstance(frames[0], DeviceFrame):
            frame = frames[0]
            if (
                self.closed
                or frame.owner is not self
                or encoder is not None
                or dtype != frame.pixels.dtype
                or torch.device(device) != frame.pixels.device
            ):
                raise ValueError("DeviceFrame left its owning inference scope")
            frame.pixels._oneflow_frame = frame
            return frame.pixels
        return self.encode.preprocess_video(frames, encoder=encoder, dtype=dtype, device=device)

    def consume(self, video_tensor, *, vae, encoder=None):
        frame = getattr(video_tensor, "_oneflow_frame", None)
        if frame is not None:
            del video_tensor._oneflow_frame
        if (
            frame is not None
            and frame.owner is self
            and not self.closed
            and not frame.consumed
            and encoder is None
            and vae is self.engine.image_vae.vae
            and video_tensor is frame.pixels
            and video_tensor._version == frame.version
            and frame.latent is not None
        ):
            frame.consumed = True
            self.consumed += 1
            return frame.latent
        return self.encode.encode_video(video_tensor, vae=vae, encoder=encoder)

    def install(self, processor):
        from openwam.dataloader.transforms import multiview
        from openwam.model.video_backbone.wan import conditioning

        backbone = self.engine.architecture.video_backbone
        layout = SimpleNamespace(**vars(multiview))
        layout.assemble_multiview_layout = self.assemble

        def scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == multiview.__name__ and level == 0 and fromlist:
                return layout
            return builtins.__import__(name, globals, locals, fromlist, level)

        preprocess = rebound(
            processor.preprocess.__func__,
            __builtins__={**vars(builtins), "__import__": scoped_import},
        )
        self.engine.hook(processor, "preprocess", MethodType(preprocess, processor))
        encode = SimpleNamespace(**vars(self.encode))
        encode.preprocess_video, encode.encode_video = self.prepare, self.consume
        private_conditioning = SimpleNamespace(**vars(conditioning))
        private_conditioning.finalize_ti2v_first_frame_latents = rebound(
            conditioning.finalize_ti2v_first_frame_latents, wan_encode=encode
        )
        if self.engine.features.get("pinned_noise", False):
            native_noise = conditioning.build_deploy_noise.__globals__["generate_noise"]

            def generate_noise(
                shape,
                *,
                dtype,
                device,
                seed=None,
                rand_device="cpu",
                rand_torch_dtype=torch.float32,
            ):
                if torch.device(rand_device).type != "cpu" or torch.device(device).type != "cuda":
                    return native_noise(
                        shape,
                        dtype=dtype,
                        device=device,
                        seed=seed,
                        rand_device=rand_device,
                        rand_torch_dtype=rand_torch_dtype,
                    )
                generator = None if seed is None else torch.Generator(rand_device).manual_seed(seed)
                noise = torch.randn(
                    shape,
                    generator=generator,
                    device=rand_device,
                    dtype=rand_torch_dtype,
                    pin_memory=True,
                )
                return noise.to(dtype=dtype, device=device, non_blocking=True)

            private_conditioning.build_deploy_noise = rebound(
                conditioning.build_deploy_noise, generate_noise=generate_noise
            )
        prepare = rebound(
            backbone.preprocess_input_for_inference.__func__, wan_conditioning=private_conditioning
        )
        self.engine.hook(backbone, "preprocess_input_for_inference", MethodType(prepare, backbone))

    def close(self):
        self.composer.close()
        self.closed = True
