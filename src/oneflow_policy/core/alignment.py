"""Streaming alignment for overlapping receding-horizon action chunks.

Implements Eqs. (3)-(5) of "Parallelizing Flows for One-Pass Action Generation":
retained chunks and their paired source noise shift forward by the number of
executed actions E, and the newly exposed tail extends each stage using its
final-step residual plus shared fresh noise scaled by r_i / r_0.

Temporal padding beyond ``horizon`` is left stationary; inactive padded action
channels (when present) are masked by the corresponding backend adapter.
"""

import torch


def _is_compiling():
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None)
    if callable(fn):
        return bool(fn())
    dynamo = getattr(torch, "_dynamo", None)
    fn = getattr(dynamo, "is_compiling", None)
    if callable(fn):
        return bool(fn())
    return False


def accumulation_dtype(tensor, dtype=None):
    if dtype is not None:
        if dtype not in (torch.float32, torch.float64, torch.bfloat16):
            raise ValueError("Unsupported trajectory accumulation dtype")
        return dtype
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def couple_noise(previous, fresh, advance, horizon, *, dtype=None):
    """Shift overlapping source noise by ``advance`` and append fresh tail noise.

    Temporal positions beyond ``horizon`` remain untouched.
    """
    if previous.shape != fresh.shape or not 0 <= advance <= horizon <= fresh.shape[-2]:
        raise ValueError("Noise shape or action advance/horizon is invalid")
    noise = fresh.to(accumulation_dtype(previous, dtype)).clone()
    noise[..., : horizon - advance, :] = previous[..., advance:horizon, :]
    noise[..., horizon:, :] = previous[..., horizon:, :]
    return noise


def align_trajectory(
    trajectory,
    fresh,
    remaining,
    advance,
    horizon,
    *,
    tail_state_init="stage_residual",
    dtype=None,
    check_remaining=True,
):
    """Align retained denoising chunks to the advancing action horizon.

    Args:
        trajectory: Retained chunks ``[N + 1, ..., H_pad, d]`` ordered from source
            (index 0) to clean action chunk (index N).
        fresh: Fresh source sample ``[..., H_pad, d]`` whose tail
            ``[horizon - advance : horizon]`` supplies shared noise for new timesteps.
        remaining: Remaining denoising scale ``r_i`` (e.g., ``1 - t_i`` for ascending
            time or ``sigma_i`` for descending noise schedules), length ``N + 1`` with
            ``remaining[0] > 0``.
        advance: Number of executed actions ``E`` since the previous replanning step.
        horizon: Active prediction horizon ``H`` (temporal entries beyond ``H`` stay fixed).
        tail_state_init: ``"stage_residual"`` (default, Eqs. 4-5) extends the final-step
            residual of each stage; ``"endpoint_bridge"`` interpolates from the previous
            clean endpoint ``(1 - s_i) * X_N[H - 1] + s_i * eps``.
        dtype: Optional accumulation dtype override (``float32``, ``float64``, or ``bfloat16``).
        check_remaining: Validate finiteness and positivity of ``remaining``. Automatically
            skipped during CUDA graph capture and ``torch.compile`` tracing, and callers
            passing pre-validated ``AffineScan`` grids may set ``False``.
    """
    if tail_state_init not in ("stage_residual", "endpoint_bridge"):
        raise ValueError("Unknown tail_state_init")
    if len(trajectory) != len(remaining):
        raise ValueError("Trajectory and noise-scale grid disagree")
    remaining_t = torch.as_tensor(remaining)
    if remaining_t.ndim != 1 or len(remaining_t) < 2:
        raise ValueError("Remaining noise-scale grid must be a 1D sequence of length >= 2")
    capturing = remaining_t.is_cuda and torch.cuda.is_current_stream_capturing()
    compiling = _is_compiling()
    if check_remaining and not capturing and not compiling:
        if not bool(torch.isfinite(remaining_t).all()):
            raise ValueError("Remaining noise-scale grid must be finite")
        if float(remaining_t[0]) <= 0.0:
            raise ValueError("Initial remaining noise scale remaining[0] must be strictly positive")
    noise = couple_noise(trajectory[0], fresh, advance, horizon, dtype=dtype)
    aligned = trajectory.to(noise.dtype).clone()
    aligned[..., : horizon - advance, :] = trajectory[..., advance:horizon, :]
    if advance:
        scale = (remaining_t / remaining_t[0]).to(device=noise.device, dtype=noise.dtype)
        scale = scale.reshape(-1, *([1] * noise.ndim))
        if tail_state_init == "stage_residual":
            residual = (
                trajectory[..., horizon - 1 : horizon, :]
                - scale * trajectory[0, ..., horizon - 1 : horizon, :]
            )
        else:
            residual = (1 - scale) * trajectory[-1, ..., horizon - 1 : horizon, :]
        aligned[..., horizon - advance : horizon, :] = (
            residual + scale * noise[..., horizon - advance : horizon, :]
        )
    aligned[0] = noise
    return aligned
