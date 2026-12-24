# Model Integrations

OneFlow operates directly on pretrained flow-based robot policies without retraining or modifying checkpoints and without editing upstream source files. Each upstream policy stays installed in its own isolated Python environment, and `oneflow-policy` installs cleanly alongside it via `pip install --no-deps -e .`.

## Paper Model Matrix

| Model Family | Benchmark | Paper Setting $(H, E, N)$ | Model Action Tensor | Schedule | Adapter Module |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FM policies** | RoboMimic State & RGB | $(16, 4, 8)$ | $16 \times d$ | Ascending $t \in [0, 1]$ | `oneflow_policy.backends.mfp` |
| **Xiaomi Robotics 0** | SimplerEnv Google Robot & WidowX | $(8, 1, 5)$ | $8 \times 32$, 7 active channels | Ascending $t \in [0, 1]$ | `oneflow_policy.backends.xiaomi` |
| **GR00T N1.7** | SimplerEnv & Real-World Franka | $(8, 1, 4)$ and $(16, 1, 4)$ | $40 \times 132$, masked active dims | Ascending $t \in [0, 1]$ | `oneflow_policy.backends.gr00t_n17` |
| **Fast-WAM** | RoboTwin 2.0, 50 tasks | $(32, 8, 10)$ | $32 \times 14$, all 14 active | Descending $\sigma \to 0$ | `oneflow_policy.backends.fastwam` |
| **OpenWAM** | RoboTwin 2.0, 50 tasks, isolated | $(32, 8, 10)$ | $32 \times 20$, all 20 active | Descending $\sigma \to 0$ | `oneflow_policy.backends.openwam` |

## Paper Reference Environment Matrix

All A100 latency measurements in Table 4 of the paper were captured on an exclusive NVIDIA A100-SXM4-80GB GPU with 108 SMs under CUDA 12.8. Following the upstream environments of each model family, the Table 4 measurements used two pinned PyTorch stacks:

| Component | FM, Xiaomi Robotics 0, GR00T N1.7 | Fast-WAM and OpenWAM |
| :--- | :--- | :--- |
| GPU | NVIDIA A100-SXM4-80GB, SM 8.0, 108 SMs | NVIDIA A100-SXM4-80GB, SM 8.0, 108 SMs |
| Python | CPython 3.12 | CPython 3.12 |
| PyTorch | `2.9.0+cu128` | `2.7.1+cu128` |
| CUDA / cuBLASLt | CUDA 12.8 | CUDA 12.8, cuBLASLt `120803` |
| Triton | Bundled with PyTorch 2.9 | `3.3.1` |
| CUTLASS headers | Not required | `3.9.2`, passed via `cutlass_include` for Fast-WAM `accepted` and OpenWAM `accepted_v2` |

Core CPU installation supports Python 3.10+ and PyTorch 2.1+. Other GPUs and PyTorch versions should use `plan="portable"` for Fast-WAM and OpenWAM.

## Upstream Reference Revisions and Integration

The adapters and execution engines are developed and tested against the following pinned upstream commits, with zero upstream source patches required:

1. **FM policies (`mfp`)**
   - Upstream: `https://github.com/simchowitzlabpublic/much-ado-about-noising` at `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`
   - Paper protocol: RoboMimic main results use a zero cold source paired with Gaussian warm tail noise via `tail_noise="gaussian"`, $H = 16$, $E = 4$, and $N = 8$. The smoothness comparison in Section 4.2 uses State tasks in FP32 with matched Gaussian sources at $N = 8$.
   - Usage: Wrap the flow map and observation encoder in `oneflow_policy.backends.mfp.StreamingSampler(flow_map, encoder, steps=8, horizon=16, advance=4, method="oneflow", tail_noise="gaussian")`. Pair with `Infer(flow_map, "mfp", sampler=sampler, accelerate=True)` for OneFlow+ FP16 execution with FP32 solver accumulation.

2. **Xiaomi Robotics 0 (`xiaomi`)**
   - Upstream: `https://github.com/XiaomiRobotics/Xiaomi-Robotics-0` at `7c316604d43357d10b06d11fae4c39290c447da5`
   - Checkpoints: `XiaomiRobotics/Xiaomi-Robotics-0-SimplerEnv-Google-Robot` at `3b6b1bf65cf9ffbf0865a9abc0b66ee338e0bee6` and `XiaomiRobotics/Xiaomi-Robotics-0-SimplerEnv-WidowX` at `3f25b13ea6007d44466e6ea9d2ffe460876142c5`
   - Usage: Import `ModelAdapter` and `configure_processor_horizon` from `oneflow_policy.backends.xiaomi_model` and `BackendConfig` from `oneflow_policy.backends.xiaomi`. Call `configure_processor_horizon(processor, robot_type, 8)` to broadcast constant single-step normalization statistics to $H = 8$, construct `adapter = ModelAdapter(model, BackendConfig(steps=5, active_horizon=8, advance=1))`, and optionally wrap with `Infer(model, "xiaomi", sampler=adapter.sampler, accelerate=True, options=XiaomiOptions())`.

3. **GR00T N1.7 (`gr00t_n17`)**
   - Upstream: `https://github.com/NVIDIA/Isaac-GR00T` at `d2b7e75b937e3ec9aa5dbc798f08b89692c49734`
   - Checkpoints: `nvidia/GR00T-N1.7-SimplerEnv-Fractal`, `nvidia/GR00T-N1.7-SimplerEnv-Bridge`, and `nvidia/GR00T-N1.7-3B` with `nvidia/Cosmos-Reason2-2B`
   - Usage: Attach directly to an unmodified loaded policy via `sampler = attach_policy(policy, method="oneflow", config=N17Config(steps=4, active_horizon=8, execute_steps=1))`, and enable OneFlow+ via `Infer(policy.model, "gr00t_n17", sampler=sampler, accelerate=True, options=N17Options.accepted(), policy=policy)`. Call `policy.get_action(observation)` inside the context manager, and call `detach_policy(policy)` to remove the hooks cleanly.

4. **Fast-WAM (`fastwam`)**
   - Upstream: `https://github.com/yuantianyuan01/FastWAM` at `7faa71108368fbb3b6885649f112af607427a2d4`
   - Protocols: `protocol="robotwin50"` reproduces the paper Table 3 protocol using the original rounded scheduler timestep grid, BF16 cold source, and FP32 warm affine scan. `protocol="native_delta"` rebuilds the sigma schedule directly from rounded scheduler deltas.
   - Usage: Attach directly to an unmodified `FastWAM` model via `sampler = attach_policy(model, BackendConfig(steps=10, advance=8, active_horizon=32, active_dim=14, method="oneflow", update="affine", noise_coupling="shift", expected_model_dtype="bfloat16", protocol="robotwin50"))` from `oneflow_policy.backends.fastwam`. Standard calls to `model.infer_action(...)` automatically execute eager OneFlow and advance an episode-scoped noise generator so repeated calls with a fixed seed still draw fresh tail noise. Call `sampler.reset()` at episode boundaries. Wrap with `Infer(model, "fastwam", accelerate=True, policy=policy, options=FastWAMOptions(plan="portable"))` for general GPUs or `plan="accepted"` with `cutlass_include` on the pinned A100 SM80 stack. Call `detach_policy(model)` to restore the original `model.infer_action`.

5. **OpenWAM (`openwam`)**
   - Upstream: `https://github.com/OpenWAM-Official/OpenWAM` at `1204dde1b9e9c232131fc99a3f2c6b78330e7f64`
   - Usage: Attach directly to an unmodified `DualSystemSelfAttnArchitecture` via `sampler = attach_policy(model, BackendConfig(steps=10, advance=8, active_horizon=32, active_dim=20, method="oneflow", update="affine", noise_coupling="shift", expected_model_dtype="bfloat16", visual_conditioning="first_frame"))` from `oneflow_policy.backends.openwam`. Standard calls to `model.generate(..., decode_video=False)` automatically execute isolated first-frame OneFlow without editing upstream OpenWAM files. Call `sampler.reset()` at episode boundaries. Wrap with `Infer(model, "openwam", sampler=sampler, accelerate=True, options=OpenWAMOptions(plan="portable"))` for general GPUs or `plan="accepted"` / `plan="accepted_v2"` on A100 SM80. Call `detach_policy(model)` to restore the original `model.generate`.
