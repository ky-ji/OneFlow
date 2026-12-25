<div align="center">

<img src="assets/logo.svg" alt="OneFlow logo" width="84" />

# OneFlow: Parallelizing Flows for One-Pass Action Generation

<p>
  <strong>Multi-step policy quality in a single forward pass with zero retraining and up to 30.3&times; end-to-end speedups.</strong>
</p>

<p>
  <a href="https://arxiv.org/pdf/2612.37079"><img src="https://img.shields.io/badge/arXiv-2612.37079-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 2612.37079" /></a>
  <a href="https://huggingface.co/papers/2612.37079"><img src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Paper" /></a>
  <a href="https://ky-ji.github.io/oneflow/"><img src="https://img.shields.io/badge/Project_Page-OneFlow-164A85?style=flat-square" alt="Project Page" /></a>
  <a href="https://ky-ji.github.io/oneflow/#film"><img src="https://img.shields.io/badge/Video-Overview-0F5E9C?style=flat-square" alt="Overview Video" /></a>
  <a href="https://github.com/ky-ji/OneFlow"><img src="https://img.shields.io/badge/Code-GitHub-24292F?style=flat-square&logo=github" alt="GitHub" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm_NC_1.0.0-2E7D32?style=flat-square" alt="License: PolyForm Noncommercial 1.0.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.1+" />
</p>

<p>
  <a href="https://paperswithcode.co/api/v1/papers/2612.37079/leaderboard-badge-link?eval=54935"><img src="https://paperswithcode.co/api/v1/papers/2612.37079/leaderboard-badge.svg?eval=54935&amp;live=1" alt="Papers with Code: #2 on SimplerEnv Google Robot" /></a>
  <a href="https://daily.leanrobo.com/?ref=badge"><img src="https://daily.leanrobo.com/badge.svg" alt="Featured in RoboDaily" /></a>
</p>

<p>
  <a href="#performance">Performance</a> &nbsp;&bull;&nbsp;
  <a href="#overview-video">Video</a> &nbsp;&bull;&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#method-overview">Method</a> &nbsp;&bull;&nbsp;
  <a href="#installation">Installation</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<img src="assets/teaser.png" alt="OneFlow teaser: dynamic real-world hockey manipulation, diagonal denoising schedule, and 10.3x to 30.3x speedups" width="100%" />

</div>

**OneFlow** is a universal, training-free framework that makes flow denoising parallel within each forward pass and sequential across replanning steps. Paired with the **OneFlow+** execution engine, it delivers **10.3&times; to 30.3&times;** end-to-end speedups across five pretrained policy families on an A100, reaching **0.99 ms** on FM Policy, **9.77 ms** on GR00T N1.7, and **16.62 ms** on Fast-WAM while matching or exceeding multi-step task performance at `NFE = 1` and lifting real-world Franka air hockey return rate from **6% to 66%** at **11.97 ms** on an RTX 4090.

---

## Performance

### Action-Generation Latency

OneFlow+ cuts warm end-to-end latency by **10.3&times; to 30.3&times;** across flow-matching policies, VLAs, and WAMs on an A100, reaching **0.99 ms** on FM Policy, **9.77 ms** on GR00T N1.7, and **16.62 ms** on Fast-WAM. Appendix C.2 of the paper also reports **1.4&times; to 3.5&times;** speedups relative to engine-accelerated multi-step Native baselines.

<div align="center">
  <img src="assets/perf_latency.png" alt="End-to-End Action-Generation Latency on A100-SXM4-80GB across cumulative OneFlow and OneFlow+ optimization stages" width="100%" />
</div>

### Simulation Benchmarks

With a single forward pass per replanning step and frozen pretrained weights, OneFlow and OneFlow+ match or exceed multi-step Native success across all five model families and three benchmark suites while vastly outperforming single-step Native inference.

<div align="center">
  <img src="assets/perf_simulation.png" alt="Simulation Task Performance at NFE = 1 across RoboMimic, SimplerEnv, and RoboTwin 2.0" width="100%" />
</div>

### Real-World Dynamic Manipulation

Evaluated with GR00T N1.7 on a 7-DoF Franka robot, OneFlow+ cuts median RTX 4090 model inference latency from **46.99 ms to 11.97 ms**, well inside a 60 Hz control cycle, and lifts success across all four moving-target tasks.

<div align="center">
  <img src="assets/perf_realworld.png" alt="Real-World Dynamic Manipulation with GR00T N1.7 on Franka and RTX 4090 inference latency" width="100%" />
</div>

---

## Overview Video

<div align="center">
  <a href="https://ky-ji.github.io/oneflow/#film">
    <img src="assets/video-cover.png" alt="Watch the OneFlow overview film (1:28) on the project page" width="90%" />
  </a>
  <p><sub>Click to watch the 1:28 overview film and side-by-side real-world robot comparisons on the <a href="https://ky-ji.github.io/oneflow/#film">OneFlow project page</a>.</sub></p>
</div>

---

## Highlights

- **Universal and training-free**: Works directly with pretrained flow-matching policies, VLAs (Xiaomi Robotics 0, GR00T N1.7), and WAMs (Fast-WAM, OpenWAM) exposing a velocity network, an Euler schedule, and receding-horizon execution without modifying weights.
- **Nearly flat latency as compute scales**: Adding denoising stages $N$ widens the batch dimension of one forward pass instead of adding sequential network calls. On Fast-WAM, warm OneFlow latency stays nearly flat from **119.3 ms to 126.2 ms** across $N = 1$ to $10$.
- **Smoother closed-loop trajectories**: Cuts within-chunk translational action variation by **15.3%** and chunk-boundary jumps by **32.3%** on RoboMimic State relative to multi-step Native under matched FP32 $N = 8$ Gaussian seeds across 750 episodes.
- **OneFlow+ execution engine**: Combines CUDA graphs, streamlined host-device I/O, shared observation conditioning, schedule invariant precomputation, and fused autotuned Triton/CUTLASS kernels for **10.3&times; to 30.3&times;** end-to-end speedups over unaccelerated multi-step Native inference and **1.4&times; to 3.5&times;** over engine-accelerated Native baselines.

---

## Method Overview

<div align="center">
  <img src="assets/overview.png" alt="OneFlow method overview: Rolling Pipeline, Streaming Alignment, and Parallel Reconstruction" width="100%" />
</div>

Rather than reducing computation and trading off accuracy or generality, OneFlow **scales test-time computation within a single forward pass** by making flow denoising parallel within each forward pass and sequential across replanning steps. It maintains a rolling pipeline of $`N + 1`$ complete action chunks $`\mathcal{X}_k = \{X_i^k\}_{i=0}^N`$ at staggered noise levels:

1. **Rolling Pipeline**: After sequential native initialization at episode reset, each replanning step advances all $`N`$ active chunks in one batched forward pass and emits the fully denoised chunk $`A_k = X_N^k`$ for execution.
2. **Streaming Alignment**: As the robot executes $`E`$ actions with $`1 \le E < H`$, retained chunks and their source noise shift forward by $`E`$ timesteps, and the newly exposed $`E`$-step tail is extended from the final-step residual of each noise stage plus shared fresh noise.
3. **Parallel Reconstruction**: A single batched velocity evaluation under the latest observation $`o_k`$ predicts denoised endpoints $`D_i = C_i^k + r_i V_i`$, which are combined in parallel through a precomputed lower-triangular matrix $`\mathcal{M}`$ and source weights $`b_i`$ so observation updates propagate across all retained intermediate chunks.
4. **OneFlow+ Execution Engine**: Exploits the static graph structure of the rolling pipeline across three levels covering runtime CUDA graphs and I/O optimization, shared observation conditioning and invariant precomputation, and fused autotuned kernels.

See [docs/architecture.md](docs/architecture.md) and [docs/execution-engine.md](docs/execution-engine.md) for mathematical and engineering details.

---

## Installation

To avoid naming collisions with the separate `oneflow` deep learning framework on PyPI, this repository distributes the package as **`oneflow-policy`**, installs the Python module **`oneflow_policy`**, and provides the CLI command **`oneflow-policy`**.

`oneflow-policy` requires Python 3.10+ and PyTorch 2.1+. Install from source in editable mode:

```bash
git clone https://github.com/ky-ji/OneFlow.git
cd OneFlow
pip install -e .
```

Optional extras:

```bash
# YAML configuration support and CLI tools
pip install -e '.[cli]'

# Triton, NumPy, and Ninja for OneFlow+ GPU execution
pip install -e '.[acceleration]'

# Development and testing (pytest, ruff, build)
pip install -e '.[dev]'
```

When installing inside an existing upstream policy environment for GR00T N1.7, Xiaomi Robotics 0, Fast-WAM, OpenWAM, or RoboMimic, install with `--no-deps` so the upstream PyTorch and CUDA stack stays untouched:

```bash
pip install --no-deps -e /path/to/OneFlow
```

---

## Quick Start

### 1. Run the self-contained examples

No checkpoints or GPU are needed to run the core algorithm demonstrations:

```bash
python examples/minimal.py
python examples/custom_policy.py
```

### 2. Wrap any PyTorch flow policy in 10 lines

`OneFlowSampler` implements Algorithm 1 of the paper for any velocity network $`v_\theta(X, t, o)`$:

```python
import torch
from oneflow_policy.samplers import OneFlowSampler

# Pretrained velocity network with signature (actions [B, H, d], times [B], obs) -> [B, H, d]
sampler = OneFlowSampler(
    velocity_fn=policy.predict_velocity,
    steps=8,          # N denoising intervals
    horizon=16,       # H prediction horizon
    execute_steps=4,  # E executed actions per replanning step
)

# Replanning loop
sampler.reset()
for obs in env_stream:
    noise = torch.randn(1, 16, action_dim, device=device)
    action_chunk = sampler.step(obs, noise=noise)
    # Step 0 runs N-step native initialization; subsequent steps run in 1 batched pass (NFE = 1)
    env.execute(action_chunk[:, :4])
```

For policies using a descending noise schedule $`\sigma_0 > \sigma_1 > \cdots > \sigma_N = 0`$ such as Fast-WAM and OpenWAM, pass `schedule=sigmas` directly to `OneFlowSampler`.

### 3. Enable the OneFlow+ execution engine

Attach a model adapter to an unmodified upstream policy and wrap it with `oneflow_policy.infer.Infer` to activate CUDA graphs, invariant precomputation, shared conditioning, and fused autotuned kernels:

```python
from oneflow_policy.backends.gr00t_n17 import N17Config, attach_policy, detach_policy
from oneflow_policy.infer import Infer, N17Options

# Attach OneFlow transactionally to an unmodified pretrained GR00T N1.7 policy
sampler = attach_policy(
    policy,
    method="oneflow",
    config=N17Config(steps=4, active_horizon=8, execute_steps=1),
)

# Wrap with OneFlow+ execution engine; exiting restores Infer hooks while keeping the sampler
with Infer(
    policy.model,
    backend="gr00t_n17",
    sampler=sampler,
    accelerate=True,
    mode="auto",
    options=N17Options.accepted(),
    policy=policy,
) as engine:
    # Call the standard upstream policy entrypoint for raw CPU observations
    action_dict, info = policy.get_action(observation)

# Detach the OneFlow sampler to restore the original upstream action head and policy reset
detach_policy(policy)
```

For already collated model input dictionaries, calling `engine(model_inputs)` invokes the lower-level `policy.model.get_action(model_inputs)` boundary directly.

Inspect supported backends, execution modes, and paper defaults via the CLI:

```bash
oneflow-policy info
oneflow-policy capabilities
```

See [docs/models.md](docs/models.md) for zero-upstream-edit integration instructions across all five paper model families.

---

## Repository Structure

```text
OneFlow/
├── src/oneflow_policy/
│   ├── core/                # Rolling state, streaming alignment (Eqs. 3-5), AffineScan (Eqs. 6-8)
│   ├── samplers/            # Generic OneFlowSampler (Algorithm 1) and parallel update operators
│   ├── backends/            # Self-contained adapters for FM/MFP, Xiaomi, GR00T N1.7, Fast-WAM, OpenWAM
│   ├── infer/               # OneFlow+ execution engine (CUDA graphs, shared compute, fused/tuned kernels)
│   │   ├── common/          # Shared CUDA graph buckets, projections, Wan/attention/Triton helpers
│   │   ├── mfp/             # FM policy deep engine and C++ host packet
│   │   ├── xiaomi/          # Xiaomi Robotics 0 backbone, operators, and pipeline engine
│   │   ├── gr00t/           # GR00T N1.7 static backbone, cross-KV, kernels, and pipeline engine
│   │   ├── fastwam/         # Fast-WAM deep engine, Triton/CUTLASS BF16 kernels, and SM80 plans
│   │   └── openwam/         # OpenWAM isolated first-frame engine and SM80 plans
│   ├── config.py            # Declarative configuration schema validation
│   └── cli.py               # `oneflow-policy` command-line entrypoint
├── examples/                # Self-contained CPU-runnable demonstrations
├── docs/                    # Architecture, execution engine, and model integration guides
├── tests/                   # CPU unit tests covering core math, samplers, 5 backends, and engine contracts
├── assets/                  # Project logo and paper figures
├── LICENSES/                # Retained third-party Apache-2.0, MIT, and BSD-3-Clause license texts
├── THIRD_PARTY_NOTICES.md   # Upstream attribution and license inventory
└── CITATION.cff             # Citation metadata
```

---

## Testing

Run the full CPU unit test suite and style checks locally:

```bash
pip install -e '.[dev]'
ruff check src tests examples
ruff format --check src tests examples
CUDA_VISIBLE_DEVICES='' pytest -q
```

---

## Citation

If you find OneFlow useful in your research, please cite:

```bibtex
@article{ji2026oneflow,
  title         = {Parallelizing Flows for One-Pass Action Generation},
  author        = {Ji, Kangye and Zou, Yanze and Cui, Hanyun and Fang, Zhijian and Huang, Yuzhi and Jiang, Jingyan and Wu, Chenglei and Meng, Yuan and Wang, Zhi},
  journal       = {arXiv preprint arXiv:2612.37079},
  year          = {2026},
  eprint        = {2612.37079},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/pdf/2612.37079}
}
```

---

## License and Acknowledgments

Original OneFlow code and the `oneflow-policy` package as a whole are released under the [PolyForm Noncommercial License 1.0.0](LICENSE), which permits free use, modification, and distribution for academic research, personal study, and other noncommercial purposes. For commercial licensing inquiries, please contact the authors. Third-party model integrations and kernel utilities retain their respective upstream licenses in [LICENSES/](LICENSES) as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

We thank the authors of [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), [Xiaomi-Robotics-0](https://github.com/XiaomiRobotics/Xiaomi-Robotics-0), [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM), [Much Ado About Noising](https://github.com/simchowitzlabpublic/much-ado-about-noising), [Hugging Face Transformers](https://github.com/huggingface/transformers), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), and [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) for open-sourcing their models and libraries.
