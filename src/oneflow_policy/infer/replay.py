"""Shared correctness gate for explicit-asset inference replays."""


def validate_requests(owner, request, reset, *, atol, rtol, samples=8):
    import numpy as np
    import torch

    def arrays(value):
        if isinstance(value, dict):
            return {key: arrays(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [arrays(item) for item in value]
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        return np.asarray(value).copy()

    def compare(left, right):
        if type(left) is not type(right):
            raise ValueError("Replay action structure changed")
        if isinstance(left, dict):
            if left.keys() != right.keys():
                raise ValueError("Replay action keys changed")
            return max((compare(left[k], right[k]) for k in left), default=0.0)
        if isinstance(left, list):
            if len(left) != len(right):
                raise ValueError("Replay action sequence length changed")
            return max((compare(a, b) for a, b in zip(left, right)), default=0.0)
        if left.shape != right.shape or not np.isfinite(right).all():
            raise ValueError("Replay returned invalid actions")
        np.testing.assert_allclose(right, left, atol=atol, rtol=rtol)
        return float(np.max(np.abs(right - left))) if right.size else 0.0

    outputs = []
    for enabled in (False, True):
        owner.set_acceleration(enabled)
        reset()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
            torch.manual_seed(42)
            outputs.append([arrays(request()) for _ in range(samples)])
    maximum = max((compare(expected, actual) for expected, actual in zip(*outputs)), default=0.0)
    return dict(
        status="passed",
        requests=samples,
        action_max_abs=maximum,
        atol=atol,
        rtol=rtol,
        reference="same sampler with acceleration disabled",
    )
