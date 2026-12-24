# Third-Party Notices and Attribution

Original code authored for **OneFlow** and the `oneflow-policy` package as a whole are licensed under the PolyForm Noncommercial License 1.0.0 in [LICENSE](LICENSE). The `oneflow-policy` package also includes files adapted from or interfacing with the open-source projects listed below. Each upstream project retains its original copyright notice, license text under [LICENSES/](LICENSES/), and model weight terms.

Required Notice: Copyright 2026 OneFlow Authors (https://github.com/ky-ji/OneFlow)

---

## Adapted Upstream Code Bundled in This Package

### NVIDIA Isaac-GR00T N1.7
- **Repository**: `https://github.com/NVIDIA/Isaac-GR00T`
- **Pinned commit**: `d2b7e75b937e3ec9aa5dbc798f08b89692c49734`
- **Copyright**: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- **License**: Apache-2.0 in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- **Scope**: GR00T N1.7 action-head integration and static execution helpers adapted in `src/oneflow_policy/backends/gr00t_n17.py` and `src/oneflow_policy/infer/gr00t/`. Pretrained checkpoints (`nvidia/GR00T-N1.7-*` and `nvidia/Cosmos-Reason2-2B`) retain their NVIDIA model licenses.

### Hugging Face Transformers and Qwen3-VL
- **Repository**: `https://github.com/huggingface/transformers`
- **License**: Apache-2.0 in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- **Scope**: Image preprocessing and vision-language backbone prefill helpers adapted from Apache-2.0 Qwen3-VL and Transformers implementations in `src/oneflow_policy/infer/common/pixels.py`, `src/oneflow_policy/infer/gr00t/n17_pixels.py`, `src/oneflow_policy/infer/gr00t/n17_backbone.py`, and `src/oneflow_policy/infer/xiaomi/backbone.py`.

### Xiaomi Robotics 0
- **Repository**: `https://github.com/XiaomiRobotics/Xiaomi-Robotics-0`
- **Pinned commit**: `7c316604d43357d10b06d11fae4c39290c447da5`
- **License**: Apache-2.0 in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- **Scope**: Conditioning, backbone prefill, and DiT operator views adapted from `modeling_mibot.py` in `src/oneflow_policy/backends/xiaomi_model.py`, `src/oneflow_policy/infer/xiaomi/backbone.py`, and `src/oneflow_policy/infer/xiaomi/operators.py`. Released model weights, tokenizers, and processors retain their upstream Hugging Face terms.

### Fast-WAM
- **Repository**: `https://github.com/yuantianyuan01/FastWAM`
- **Pinned commit**: `7faa71108368fbb3b6885649f112af607427a2d4`
- **Copyright**: Copyright (c) 2026 The FastWAM Authors.
- **License**: MIT in [LICENSES/FastWAM-MIT.txt](LICENSES/FastWAM-MIT.txt)
- **Scope**: The runtime `attach_policy` wrapper in `src/oneflow_policy/backends/fastwam.py` adapts the upstream `FastWAM.infer_action` validation and conditioning setup to dispatch into the OneFlow rolling sampler without modifying upstream files. GPU execution helpers live under `src/oneflow_policy/infer/fastwam/`.

### OpenWAM
- **Repository**: `https://github.com/OpenWAM-Official/OpenWAM`
- **Pinned commit**: `1204dde1b9e9c232131fc99a3f2c6b78330e7f64`
- **License**: Apache-2.0 in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- **Scope**: The self-contained isolated first-frame stage helpers and runtime `attach_policy` wrapper in `src/oneflow_policy/backends/openwam.py`, `src/oneflow_policy/backends/openwam_stages.py`, and `src/oneflow_policy/backends/openwam_first_frame.py` adapt upstream `BaseWAMArchitecture.generate` preprocessing and block traversal without modifying upstream files. GPU execution helpers live under `src/oneflow_policy/infer/openwam/`.

### PyTorch3D (Rotation Decoding Math)
- **Repository**: `https://github.com/facebookresearch/pytorch3d`
- **Copyright**: Copyright (c) Meta Platforms, Inc. and affiliates.
- **License**: BSD-3-Clause in [LICENSES/PyTorch3D-BSD-3-Clause.txt](LICENSES/PyTorch3D-BSD-3-Clause.txt)
- **Scope**: The FP32 6D-rotation-to-axis-angle decoding routine in `src/oneflow_policy/infer/mfp/host.cpp` adapts the BSD-3-Clause PyTorch3D rotation conversion implementation.

---

## External Libraries and Upstream Repositories Interfaced at Runtime

The components below do not bundle upstream source files and interface with separately installed upstream libraries or models at runtime:

- **NVIDIA CUTLASS** (`https://github.com/NVIDIA/cutlass`, v3.9.2, commit `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e`, BSD-3-Clause in [LICENSES/CUTLASS-BSD-3-Clause.txt](LICENSES/CUTLASS-BSD-3-Clause.txt)): Optional PolyForm-Noncommercial-1.0.0-licensed CUDA wrapper files under `src/oneflow_policy/infer/fastwam/cutlass_bf16_*.cu` include user-supplied CUTLASS 3.9.2 headers via `cutlass_include` when compiling SM80 kernels. Upstream CUTLASS headers are not redistributed here.
- **Much Ado About Noising / FM Policies on RoboMimic** (`https://github.com/simchowitzlabpublic/much-ado-about-noising`, pinned commit `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`, MIT License): Interfaced at runtime via `src/oneflow_policy/backends/mfp.py` and `src/oneflow_policy/infer/mfp/`.
- **Pillow Bicubic Resampling Specification** (`https://github.com/python-pillow/Pillow`, MIT-CMU License): The Triton image resizer in `src/oneflow_policy/infer/fastwam/image.py` is an independent GPU implementation matching the cubic filter math and rounding semantics of Pillow for numeric parity with CPU preprocessing.

---

This repository does not redistribute third-party checkpoints, datasets, or simulator assets. Users are responsible for complying with the license terms of any upstream model weights and benchmarks downloaded separately.
