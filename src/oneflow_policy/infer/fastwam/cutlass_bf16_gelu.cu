// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
// Optional CUTLASS headers remain BSD-3-Clause; see LICENSES/CUTLASS-BSD-3-Clause.txt.
// Reuse the measured CUTLASS v3.9.2 plans, adding a BF16-rounded GELU epilogue.
// The GEMM/bias result is converted to BF16 before the same tanh approximation.
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"
#include "cutlass/epilogue/thread/activation.h"

namespace cutlass { namespace epilogue { namespace thread {
template <typename T> struct RoundedGelu;
template <> struct RoundedGelu<float> {
  static constexpr bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE float operator()(float value) const {
    float rounded = float(cutlass::bfloat16_t(value));
    return GELU_taylor<float>()(rounded);
  }
};
template <int N> struct RoundedGelu<cutlass::Array<float, N>> {
  static constexpr bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(cutlass::Array<float, N> const& value) const {
    cutlass::Array<float, N> result;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) result[i] = RoundedGelu<float>()(value[i]);
    return result;
  }
};
template <typename Out, int Count, typename Acc, typename Compute>
using RoundedGeluCombination = LinearCombinationGeneric<RoundedGelu, Out, Count, Acc, Compute,
  ScaleType::Default, FloatRoundStyle::round_to_nearest, true>;
}}}

// All CUTLASS headers above are already guarded; only the diagnostic Plan's
// epilogue alias is substituted, retaining the original tiling and C API.
#define LinearCombination RoundedGeluCombination
#include "cutlass_bf16_streamk.cu"
#undef LinearCombination
