# OneFlow+ Execution Engine

OneFlow+ pairs the rolling OneFlow pipeline with a system-level execution engine under `oneflow_policy.infer`. Because the rolling pipeline preserves fixed tensor shapes after initialization and evaluates all $N$ parallel chunks under a single shared observation, inference becomes regular and amenable to static runtime compilation.

## Three Optimization Levels

The execution engine organizes cumulative optimizations into three levels matching Section 3.5 and Table 4 of the paper:

1. **Runtime (`cuda_graph` and I/O optimization)**
   Captures observation encoding and batched parallel denoising into CUDA graphs via bounded shape buckets in `oneflow_policy.infer.common.shapes.ShapeGraphForward` and replays them with reused device buffers. Host-to-device transfers, image preprocessing, and CPU action readback are streamlined into contiguous packets, and video VAE work is overlapped where applicable in WAMs.

2. **Shared computation (invariant precomputation and shared conditioning)**
   Precomputes quantities determined solely by the denoising grid and embodiment metadata, including timestep embeddings, positional encodings, AdaLN modulation terms, and the reconstruction matrix $\mathcal{M}$. Vision, language, and proprioceptive conditioning projections run once per replanning step and feed all $N$ parallel action chunks without duplicating prefix compute.

3. **Kernels (operator fusion and kernel autotuning)**
   Fuses adjacent operations across attention, normalization, activation, packed QKV and FFN projections, and parallel reconstruction using Triton kernels under `oneflow_policy.infer.common.kernels`, `gr00t/n17_kernels.py`, and `fastwam/kernels.py`, plus optional CUTLASS and cuBLASLt BF16 kernels under `fastwam/cutlass_bf16_*.cu`.

### Portable versus Accepted Plans

For Fast-WAM and OpenWAM, `plan="portable"` is the default and runs on general CUDA GPUs using portable Triton and PyTorch operators.

The bundled A100 SM80 plans are strict reproducible profiles rather than automatic fallbacks:

- **Fast-WAM `plan="accepted"`**: Verifies PyTorch `2.7.1+cu128`, Triton `3.3.1`, SM 8.0 with 108 SMs, cuBLASLt `120803`, and requires `cutlass_include` pointing to CUTLASS `3.9.2` headers. Any mismatch raises `ValueError` instead of silently falling back. Switch to `plan="portable"` on other GPUs or runtimes.
- **OpenWAM `plan="accepted"`**: Verifies PyTorch `2.7.1+cu128`, Triton `3.3.1`, SM 8.0 with 108 SMs, and cuBLASLt `120803` for fixed cuBLASLt linear selections.
- **OpenWAM `plan="accepted_v2"`**: Extends `accepted` with fused CUTLASS FFN kernels and a CPython 3.12 metadata watcher, requiring `cutlass_include` pointing to CUTLASS `3.9.2` headers, a BF16 model, and CPython 3.12.

## Public `Infer` Interface

`oneflow_policy.infer.Infer` is the single lifecycle owner for attaching, toggling, and cleaning up hardware acceleration on an already loaded model and OneFlow sampler. When using GR00T N1.7 with `N17Options.accepted()`, pass `policy=policy` and invoke the standard `policy.get_action(observation)` entrypoint for raw CPU observations:

```python
from oneflow_policy.backends.gr00t_n17 import N17Config, attach_policy
from oneflow_policy.infer import Infer, N17Options

sampler = attach_policy(
    policy,
    method="oneflow",
    config=N17Config(steps=4, active_horizon=8, execute_steps=1),
)

with Infer(
    policy.model,
    backend="gr00t_n17",
    sampler=sampler,
    accelerate=True,
    mode="auto",
    options=N17Options.accepted(),
    policy=policy,
) as engine:
    action, info = policy.get_action(observation)
    # Toggle back to eager OneFlow without losing rolling pipeline history
    engine.set_acceleration(False)
    action_eager, _ = policy.get_action(observation)
```

For lower-level integrations that pass already collated model tensors, `engine(model_inputs)` forwards directly to `policy.model.get_action(model_inputs)`. Exiting the context manager or calling `engine.close()` restores all native module methods and attributes transactionally. If switching acceleration modes fails mid-transition, `set_acceleration` restores the previously active mode whenever possible.

## Supported Modes and Options

Inspect live contracts from Python or the CLI without loading a GPU model:

```bash
oneflow-policy capabilities
```

| Backend | Aliases | Supported Modes | Options Class |
| :--- | :--- | :--- | :--- |
| `mfp` | `fm`, `dp` | `auto`, `eager`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned`, `model_deep_fp16`, `model_deep_bf16` | None, controlled via `mode` |
| `xiaomi` | | `auto`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned` | `XiaomiOptions` |
| `gr00t_n17` | | `auto`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned` | `N17Options` |
| `fastwam` | | `auto`, `eager`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned` | `FastWAMOptions` |
| `openwam` | | `auto`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned` | `OpenWAMOptions` |

## Latency Benchmarking Harness

`oneflow_policy.infer.benchmark` provides a reproducible warm-latency and numerical-validation harness matching the paper A100 protocol from CPU observations to decoded CPU actions after GPU synchronization, excluding warmup and optionally guarding GPU exclusivity:

```bash
oneflow-policy benchmark \
  --factory oneflow_policy.infer.gr00t.replay_n17:create_case \
  --options /path/to/replay-options.json \
  --steps 4 \
  --warmup 48 \
  --samples 120 \
  --require-validation \
  --require-exclusive \
  --output /path/to/latency-report.json
```

When running inside a container with an isolated PID namespace, `--require-exclusive` checks `nvidia-smi` compute process PIDs against the local process ID and may flag host-mapped PIDs. Omit `--require-exclusive` or share the host PID namespace when running inside containers.

### Replay Factories and Input Schemas

All replay factories expect a JSON options file passed via `--options` and verify eager OneFlow against OneFlow+ when `--require-validation` is enabled.

1. **`oneflow_policy.infer.gr00t.replay_n17:create_case`**
   - Options JSON: `{"checkpoint": "/path/to/gr00t_ckpt", "observation": "/path/to/obs.npz", "embodiment": "SIMPLER_ENV_GOOGLE", "profile": "accepted"}`
   - NPZ keys: raw policy observation arrays with prefixes `video.*` as uint8 frames, `state.*` as float32 vectors, and `annotation.*` as scalar instruction strings.

2. **`oneflow_policy.infer.xiaomi.replay:create_case`**
   - Options JSON: `{"checkpoint": "/path/to/xiaomi_ckpt", "observation": "/path/to/obs.npz", "suite": "fractal", "horizon": 8, "execute_steps": 1, "mode": "model_deep_tuned"}`
   - NPZ keys: `image` as HWC uint8 RGB, `state` as shape `(32,)` finite float32 array, and `instruction` as a scalar string.

3. **`oneflow_policy.infer.fastwam.replay:create_case`**
   - Options JSON: `{"checkpoint": "/path/to/ckpt.pt", "dataset_stats": "/path/to/stats.json", "native_root": "/path/to/FastWAM", "wan_assets": "/path/to/wan_models", "observation": "/path/to/obs.npz", "protocol": "robotwin50", "plan": "portable"}`
   - Add `"plan": "accepted"` and `"cutlass_include": "/path/to/cutlass/include"` on the pinned A100 SM80 stack.
   - NPZ keys: `head_camera`, `left_camera`, and `right_camera` as HWC uint8 RGB images, `state` as the 14-DoF joint vector, and `instruction` as a scalar string.

4. **`oneflow_policy.infer.openwam.replay:create_case`**
   - Options JSON: `{"checkpoint": "/path/to/openwam_ckpt_dir", "checkpoint_name": "checkpoint_step_9890.safetensors", "observation": "/path/to/obs.npz", "mode": "auto", "operators": {"plan": "portable"}}`
   - NPZ keys: `head_camera`, `left_camera`, and `right_camera` as HWC uint8 RGB images, `state` as shape `(20,)` finite float32 EEF coordinates, and `instruction` as a scalar string.

5. **`oneflow_policy.infer.mfp.replay:create_case`**
   - Options JSON: `{"fixture": "/path/to/trusted-mfp-bundle.pt", "fixture_sha256": "<sha256-hex>", "mode": "auto"}`
   - Security note: MFP replay bundles contain serialized PyTorch modules and normalizers loaded with `torch.load(..., weights_only=False)` after SHA-256 verification. Only use locally generated, trusted bundles.

## Environment Switches

When running inside external evaluation harnesses that load a policy directly, acceleration and build caching can also be configured via environment variables:

- `ONEFLOW_INFER_ENABLED`: `"1"` to enable or `"0"` to explicitly disable `attach_from_environment`.
- `ONEFLOW_INFER_MODE`: one of `auto`, `eager`, `cuda_graph`, `model_fused`, `model_deep`, `model_deep_tuned`, `model_deep_fp16`, `model_deep_bf16`.
- `ONEFLOW_CPP_CACHE_DIR`: directory for JIT-compiled native C++ helper extensions, defaulting to `~/.cache/oneflow-policy/cpp`.
