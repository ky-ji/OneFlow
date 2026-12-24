"""N1.7 replay with an explicitly prepared local checkpoint and CPU observation."""


def create_case(steps, options):
    from pathlib import Path
    import hashlib
    import copy
    import numpy as np
    import torch
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
    from oneflow_policy.backends.gr00t_n17 import N17Config, attach_policy
    from oneflow_policy.infer import Infer, N17Options
    from oneflow_policy.infer.benchmark import BenchmarkCase
    from oneflow_policy.infer.replay import validate_requests

    profile = options.get("profile", "accepted")
    if profile not in ("accepted", "portable"):
        raise ValueError("N1.7 replay profile must be accepted or portable")
    operator_options = (
        N17Options.accepted(**options.get("operators", {}))
        if profile == "accepted"
        else N17Options(**options.get("operators", {}))
    )

    checkpoint, observation = (
        Path(options[key]).expanduser().resolve() for key in ("checkpoint", "observation")
    )
    policy = Gr00tPolicy(
        options.get("embodiment", "SIMPLER_ENV_GOOGLE"), str(checkpoint), device="cuda:0"
    )
    wrapper = Gr00tSimPolicyWrapper(policy)
    sampler = attach_policy(policy, method="oneflow", config=N17Config(steps=steps))
    with np.load(observation, allow_pickle=False) as data:
        packed = {
            key: (str(value.item()),)
            if key.startswith("annotation")
            else value[None, None].astype(np.uint8 if key.startswith("video") else np.float32)
            for key, value in data.items()
        }
    observations = []
    for index in range(8):
        current = copy.deepcopy(packed)
        for key in current:
            if key.startswith("video"):
                current[key] = np.roll(current[key], index * 3, axis=-2)
            elif key.startswith("state"):
                current[key] = current[key] + np.float32(index * 0.0001)
        observations.append(current)
    index = 0

    def reset():
        nonlocal index
        index = 0
        policy.reset()

    @torch.inference_mode()
    def request():
        nonlocal index
        value, _ = wrapper.get_action(observations[index % 8])
        index += 1
        return value

    owner = Infer(
        policy.model,
        "gr00t_n17",
        sampler=sampler,
        accelerate=True,
        policy=policy,
        mode=options.get("mode", "model_deep_tuned"),
        options=operator_options,
    )

    return BenchmarkCase(
        owner,
        request,
        reset,
        dict(
            boundary="CPU observation through native policy to decoded CPU actions",
            checkpoint=str(checkpoint),
            config_sha256=hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
            observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
            changing_inputs=8,
            profile=profile,
        ),
        validate=lambda: validate_requests(owner, request, reset, atol=0.05, rtol=0.02, samples=64),
    )
