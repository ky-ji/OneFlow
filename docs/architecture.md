# OneFlow Architecture

OneFlow separates the mathematical streaming algorithm from model-specific adapters and from system-level hardware acceleration. Importing `oneflow_policy` or `oneflow_policy.core` never imports external policy libraries, model weights, or CUDA extensions.

## Core Mathematical Pipeline (`oneflow_policy.core` and `oneflow_policy.samplers`)

A pretrained flow-based robot policy predicts a velocity $`v_\theta(X, t, o)`$ for an action chunk $`X \in \mathbb{R}^{H \times d}`$ at denoising time $`t`$ conditioned on observation $`o`$. Given a denoising grid $`0 = t_0 < t_1 < \cdots < t_N = 1`$ with step sizes $`h_i = t_{i+1} - t_i`$ and remaining denoising time $`r_i = 1 - t_i`$, standard Euler sampling requires $`N`$ sequential forward passes per replanning step.

OneFlow amortizes sequential denoising across receding-horizon replanning steps with $`1 \le E < H`$ through three components. The generic sampler also supports $`E = 0`$ for fixed-point verification and $`E = H`$ for non-overlapping ablation runs.

1. **Rolling Pipeline (`oneflow_policy.core.state`)**
   At replanning step $`k`$, OneFlow retains $`N + 1`$ complete action chunks $`\mathcal{X}_k = \{X_i^k\}_{i=0}^{N}`$ at staggered noise levels. Episode reset initializes $`\mathcal{X}_0`$ with the native sequential sampler. Every subsequent replanning step advances all $`N`$ active stages in one batched forward pass with $`\mathrm{NFE} = 1`$. Each chunk carries a single scalar noise level, matching the pretrained network interface without changing weights or architecture.

2. **Streaming Alignment (`oneflow_policy.core.alignment`)**
   When the robot executes $`E`$ actions, the action horizon shifts forward by $`E`$ control steps. `couple_noise` shifts the source sample $`Z_{k-1} = X_0^{k-1}`$ by $`E`$ and appends shared fresh noise $`\epsilon_k \in \mathbb{R}^{E \times d}`$:

   ```math
   Z_k = Z_{k-1}[E:H] \,\Vert\, \epsilon_k.
   ```

   `align_trajectory` shifts every retained intermediate chunk by $`E`$ and extends the $`E`$ newly uncovered tail positions using the final-step residual of each stage:

   ```math
   R_{k-1,i} = X_i^{k-1}[H-1] - \frac{r_i}{r_0} Z_{k-1}[H-1], \qquad C_i^k = X_i^{k-1}[E:H] \,\Vert\, \left(\mathbf{1}_E R_{k-1,i}^\top + \frac{r_i}{r_0}\epsilon_k\right).
   ```

   When a model embeds an active horizon $`H`$ inside a longer padded temporal dimension $`H_{\text{pad}} > H`$, such as the 40-step action tensor of GR00T N1.7 with active horizon 8 or 16, `couple_noise` and `align_trajectory` shift only positions $`0`$ through $`H - 1`$ and leave temporal padding beyond $`H`$ untouched. Alignment operates across all action channels, while inactive action dimensions are masked by the model backend where applicable, such as the 7 active channels inside the $`8 \times 32`$ tensor of Xiaomi Robotics 0 during DiT conditioning. In GR00T N1.7, alignment and sampling operate over the full 132-channel action tensor and downstream action decoding slices the active dimensions of each embodiment. OpenWAM isolated inference uses all 20 channels of its $`32 \times 20`$ action tensor.

3. **Parallel Reconstruction (`oneflow_policy.core.scan` and `oneflow_policy.samplers.oneflow`)**
   One batched forward pass predicts velocities $`V_i = v_\theta(C_i^k, t_i, o_k)`$ for $`i = 0, \ldots, N - 1`$ and extrapolates denoised endpoint estimates $`D_i = C_i^k + r_i V_i`$ matching Eq. (6). Under the local fixed-endpoint approximation, `AffineScan` unrolls the recurrence in Eqs. (7) and (8):

   ```math
   X_{i+1}' = \alpha_i X_i' + (1 - \alpha_i) D_i, \qquad \alpha_i = \frac{r_{i+1}}{r_i},
   ```

   into a single precomputed matrix product $`X_i' = b_i C_0 + \sum_{j=0}^{i-1} \mathcal{M}_{ij} D_j`$ with source weight $`b_i = r_i / r_0`$ and lower-triangular weights $`\mathcal{M} \in \mathbb{R}^{N \times N}`$ satisfying $`b_i + \sum_{j=0}^{i-1} \mathcal{M}_{ij} = 1`$. Because $`r_N = 0`$, the final row has $`\alpha_{N-1} = 0`$ and outputs $`A_k = X_N' = D_{N-1}`$.

   For policies that integrate along a descending noise schedule $`\sigma_0 > \sigma_1 > \cdots > \sigma_N = 0`$ such as Fast-WAM and OpenWAM, passing `velocity_sign=-1` and remaining grid $`r_i = \sigma_i`$ applies the exact descending counterpart $`D_i = C_i - \sigma_i V_i`$ with $`\alpha_i = \sigma_{i+1} / \sigma_i`$.

   `update_trajectory` also exposes `"jacobi"` from Eq. (9) and `"euler_prefix"` for controlled comparisons matching Appendix C.6 of the paper.

## Design Invariants

- **Clean numerical boundaries**: `OneFlowSampler` retains rolling trajectory states and executes affine reconstruction in FP32 or FP64 with autocast disabled, casting tensors back to model precision only at velocity-network input and return boundaries. Model adapters document any benchmark-specific cold-start precision behavior: Xiaomi Robotics 0 preserves the native BF16 cold-start trajectory before running FP32 warm reconstruction, and Fast-WAM `protocol="robotwin50"` preserves the native BF16 cold source alongside FP32 warm scanning.
- **Transactional safety**: `require_finite` validates inputs and outputs before committing updated pipeline states, ensuring that any nonfinite model output never corrupts retained history. During CUDA graph capture, `collect_finite_checks` defers host reads so capture remains stream-clean and verification executes right before state commit.
- **Per-slot resets**: Batch-capable samplers including `OneFlowSampler`, `mfp.StreamingSampler`, and `gr00t_n17.N17Sampler` track a boolean validity mask so individual parallel environments can reset independently without invalidating warm slots.
- **Lazy loading**: Backend adapters and hardware engines live behind isolated submodules under `oneflow_policy.backends` and `oneflow_policy.infer`, keeping core installation lightweight and testable on CPU.
