"""FM/MFP RGB replay from an explicitly trusted, hash-pinned native replay bundle."""


def create_case(steps, options):
    from pathlib import Path
    import hashlib
    from types import SimpleNamespace
    import numpy as np
    import torch
    from mip.dataset_utils import RotationTransformer
    from oneflow_policy.backends.mfp import StreamingSampler
    from oneflow_policy.infer import Infer
    from oneflow_policy.infer.benchmark import BenchmarkCase
    from oneflow_policy.infer.replay import validate_requests

    fixture = Path(options["fixture"]).expanduser().resolve()
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    if digest != options["fixture_sha256"]:
        raise ValueError("FM/MFP native replay bundle hash changed")
    # Native modules/normalizers are Python objects. This format is for trusted
    # locally generated bundles only; never load an untrusted pickle checkpoint.
    pack = torch.load(fixture, map_location="cpu", weights_only=False)
    import mip

    native_root = Path(mip.__file__).resolve().parent.parent
    for relative, expected in pack["provenance"]["native_source"].items():
        if relative.startswith("mip/"):
            if hashlib.sha256((native_root / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"FM/MFP native source differs from the replay bundle: {relative}")
    model, encoder = [
        pack[name].cuda().eval().requires_grad_(False) for name in ("flow_map", "encoder")
    ]
    norm, observations = pack["normalizer"], pack["observations"]
    rotation = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")

    def normalize(obs):
        if set(obs) != set(pack["native_config"].task.shape_meta.obs):
            raise ValueError("DP observation keys disagree with checkpoint shape metadata")
        return {
            key: torch.as_tensor(
                norm["obs"][key].normalize(value[None].astype(np.float32)),
                device="cuda",
                dtype=torch.float32,
            )
            for key, value in obs.items()
        }

    def decode(normalized):
        value = norm["action"].unnormalize(normalized.detach().cpu().numpy())
        shape = value.shape
        if shape[-1] == 20:
            value = value.reshape(-1, 2, 10)
        result = np.concatenate(
            (value[..., :3], rotation.inverse(value[..., 3:-1]), value[..., -1:]), axis=-1
        )
        return result.reshape(*shape[:-1], 14) if shape[-1] == 20 else result

    for observed, expected in zip(observations, pack["normalized"], strict=True):
        for key, value in normalize(observed).items():
            torch.testing.assert_close(value.cpu(), expected[key], atol=0, rtol=0)
    context = SimpleNamespace(
        dataset=SimpleNamespace(normalizer=norm),
        profile=pack["profile"],
        native_config=pack["native_config"],
        decode=decode,
        normalize_observation=normalize,
    )
    sampler = StreamingSampler(
        model, encoder, steps, 16, 4, method="oneflow", tail_noise="gaussian"
    )
    owner = Infer(model, "mfp", sampler=sampler, accelerate=True, mode=options.get("mode", "auto"))
    noise = torch.zeros(1, 16, model.net.act_dim, device="cuda")
    generator = torch.Generator(device="cuda")
    index = 0

    def reset():
        nonlocal index
        index = 0
        owner.reset()
        generator.manual_seed(42)

    @torch.inference_mode()
    def request():
        nonlocal index
        result = owner.predict_raw(
            noise, observations[index % len(observations)], context, generator=generator
        )
        index += 1
        return result

    # FP16 is the accepted mixed-precision default, not a bitwise FP32 claim.
    # Keep a separate, explicit error gate for each execution precision.
    atol, rtol = {
        "model_deep_fp16": (0.01, 0.01),
        "model_deep_bf16": (0.05, 0.02),
    }.get(owner.mode, (1e-5, 1e-5))
    return BenchmarkCase(
        owner,
        request,
        reset,
        dict(
            boundary="CPU RGB observation to CPU decoded actions",
            fixture_sha256=digest,
            checkpoint=pack["provenance"],
            protocol="OneFlow H16/E4 Gaussian-tail",
            operator_design=getattr(owner.engine, "operator_design", None),
        ),
        validate=lambda: validate_requests(
            owner, request, reset, atol=atol, rtol=rtol, samples=256
        ),
    )
