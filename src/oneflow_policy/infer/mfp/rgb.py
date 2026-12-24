"""Independent camera execution with the native ResNet/GN arithmetic."""

import torch


class ParallelRGB(torch.nn.Module):
    def __init__(self, native, *, compile_models=False, autotune=False, layout_optimization=False):
        super().__init__()
        if type(native).__name__ != "MultiImageObsEncoder" or native.share_rgb_model:
            raise ValueError("Parallel RGB requires independent native image encoders")
        self.native = native
        self.device = next(native.parameters()).device
        self.streams = [torch.cuda.Stream(device=self.device) for _ in native.rgb_keys]
        self.models = list(native.key_model_map[key] for key in native.rgb_keys)
        if compile_models:
            self.models = [
                torch.compile(
                    m,
                    fullgraph=True,
                    options={
                        "max_autotune": autotune,
                        "triton.cudagraphs": False,
                        "layout_optimization": layout_optimization,
                    },
                )
                for m in self.models
            ]
        self.projection = native.mlp
        if compile_models:
            self.projection = torch.compile(
                native.mlp,
                fullgraph=True,
                options={"max_autotune": autotune, "triton.cudagraphs": False},
            )
        self.eval()

    def forward(self, obs, mask=None):
        e = self.native
        current = torch.cuda.current_stream(self.device)
        b = obs[e.rgb_keys[0]].shape[0]
        t = obs[e.rgb_keys[0]].shape[1] if e.use_seq else 1
        features = []
        for key, stream, model in zip(e.rgb_keys, self.streams, self.models):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                image = obs[key]
                if e.use_seq:
                    image = image.view(b * t, *image.shape[2:])
                value = model(e.key_transform_map[key](image))
                features.append(value)
        for stream, value in zip(self.streams, features):
            current.wait_stream(stream)
            value.record_stream(current)
        for key in e.low_dim_keys:
            data = obs[key]
            features.append(data.view(b * t, *data.shape[2:]) if e.use_seq else data)
        value = self.projection(torch.cat(features, dim=-1))
        if e.use_seq:
            value = value.view(b, t, -1) if e.keep_horizon_dims else value.view(b, -1)
        return value
