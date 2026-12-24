// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
// Optional CUTLASS headers remain BSD-3-Clause; see LICENSES/CUTLASS-BSD-3-Clause.txt.
// Diagnostic C API for CUTLASS v3.9.2 public GemmUniversal/Stream-K templates.
// CUTLASS is BSD-3-Clause; its unchanged headers and license live in the owned
// dependency directory. BF16 input/output, FP32 tensor-core accumulation/bias.
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal.h"

static thread_local std::string last_error;
static void check(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(s));
}

struct PlanBase {
  virtual size_t workspace_size() = 0;
  virtual void run(void*, void*, void*, void*, void*, cudaStream_t) = 0;
  virtual ~PlanBase() = default;
};

template <int BM, int BN, int BK, int WM, int WN, int Stages, bool Packed>
struct Plan : PlanBase {
  using E = cutlass::bfloat16_t;
#ifdef ONEFLOW_STATIC_DP
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
#else
  using Swizzle = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;
#endif
  using BLayout = typename std::conditional<Packed, cutlass::layout::RowMajor,
                                           cutlass::layout::ColumnMajor>::type;
#ifndef ONEFLOW_EPILOGUE_COUNT
#define ONEFLOW_EPILOGUE_COUNT 8
#endif
  using Epilogue = cutlass::epilogue::thread::LinearCombination<E, ONEFLOW_EPILOGUE_COUNT, float, float>;
  using Gemm = cutlass::gemm::device::GemmUniversal<
      E, cutlass::layout::RowMajor, E, BLayout, E, cutlass::layout::RowMajor,
      float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<BM, BN, BK>, cutlass::gemm::GemmShape<WM, WN, BK>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epilogue,
      Swizzle, Stages, 8, 8>;
  int m, n, k, sms, splits;
  Gemm gemm;
  bool initialized = false;
  Plan(int m_, int n_, int k_, int sms_, int splits_)
      : m(m_), n(n_), k(k_), sms(sms_), splits(splits_) {}
  typename Gemm::Arguments args(void* x, void* w, void* bias, void* out) {
    // A row stride of zero broadcasts the C bias vector along M.
    return typename Gemm::Arguments(cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, splits, {1.0f, bias ? 1.0f : 0.0f},
      x, w, bias, out, int64_t(m)*k, int64_t(n)*k, 0, int64_t(m)*n,
      k, Packed ? n : k, 0, n
#ifndef ONEFLOW_STATIC_DP
      , sms
#endif
      );
  }
  size_t workspace_size() override { return Gemm::get_workspace_size(args(nullptr, nullptr, nullptr, nullptr)); }
  void run(void* x, void* w, void* bias, void* out, void* workspace, cudaStream_t stream) override {
    auto arguments = args(x, w, bias, out);
    if (!initialized) {
      check(Gemm::can_implement(arguments));
      check(gemm.initialize(arguments, workspace, stream));
      initialized = true;
    } else {
      check(gemm.update(arguments));
    }
    check(gemm(stream));
  }
};

template <bool P> PlanBase* create(int config, int m, int n, int k, int sms, int splits) {
  switch(config) {
    case 0: return new Plan<128,128,32,64,64,4,P>(m,n,k,sms,splits);
    case 1: return new Plan<64,128,32,32,64,4,P>(m,n,k,sms,splits);
    case 2: return new Plan<64,256,32,32,64,4,P>(m,n,k,sms,splits);
    case 3: return new Plan<128,128,64,64,64,3,P>(m,n,k,sms,splits);
    case 4: return new Plan<128,64,32,64,32,5,P>(m,n,k,sms,splits);
    case 5: return new Plan<64,64,64,32,32,4,P>(m,n,k,sms,splits);
#ifdef ONEFLOW_WAVE_CANDIDATES
    case 6: return new Plan<128,256,64,64,64,3,P>(m,n,k,sms,splits);
    case 7: return new Plan<128,256,32,64,64,4,P>(m,n,k,sms,splits);
    case 8: return new Plan<128,256,64,64,64,2,P>(m,n,k,sms,splits);
#endif
#ifdef ONEFLOW_RESIDENT_CANDIDATES
    case 9: return new Plan<128,128,64,64,64,2,P>(m,n,k,sms,splits);
    case 10: return new Plan<64,128,64,32,64,3,P>(m,n,k,sms,splits);
    case 11: return new Plan<128,64,64,64,32,3,P>(m,n,k,sms,splits);
#endif
    default: throw std::runtime_error("Unknown CUTLASS configuration");
  }
}

extern "C" {
const char* sk_error() { return last_error.c_str(); }
void* sk_create(int config, int m, int n, int k, int packed, int sms, int splits) {
  try { return packed ? create<true>(config,m,n,k,sms,splits) : create<false>(config,m,n,k,sms,splits); }
  catch(const std::exception& e) { last_error=e.what(); return nullptr; }
}
size_t sk_workspace(PlanBase* p) { return p->workspace_size(); }
int sk_run(PlanBase* p, void* x, void* w, void* bias, void* out, void* workspace, void* stream) {
  try { p->run(x,w,bias,out,workspace,static_cast<cudaStream_t>(stream)); return 0; }
  catch(const std::exception& e) { last_error=e.what(); return -1; }
}
void sk_destroy(PlanBase* p) { delete p; }
}
