// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
// Fixed-shape cuBLASLt BF16 GEMM plan search with FP32 accumulation.
// Uses the public NVIDIA cuBLASLt API with BF16 outputs and a separate GELU
// to preserve numerical rounding.
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <vector>

static thread_local std::string error;
static void check(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string(s));
}
struct PrefGuard {
  cublasLtMatmulPreference_t pref{};
  PrefGuard() { check(cublasLtMatmulPreferenceCreate(&pref)); }
  ~PrefGuard() { if (pref) cublasLtMatmulPreferenceDestroy(pref); }
  PrefGuard(const PrefGuard&) = delete;
  PrefGuard& operator=(const PrefGuard&) = delete;
};
struct Plan {
  cublasLtHandle_t handle{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, d{};
  std::vector<cublasLtMatmulHeuristicResult_t> choices;
  size_t bytes = 32 * 1024 * 1024;
  bool bias;
  void release() noexcept {
    if (op) { cublasLtMatmulDescDestroy(op); op = nullptr; }
    if (a) { cublasLtMatrixLayoutDestroy(a); a = nullptr; }
    if (b) { cublasLtMatrixLayoutDestroy(b); b = nullptr; }
    if (d) { cublasLtMatrixLayoutDestroy(d); d = nullptr; }
    if (handle) { cublasLtDestroy(handle); handle = nullptr; }
  }
  Plan(int m, int n, int k, bool packed, bool has_bias) : bias(has_bias) {
    try {
      check(cublasLtCreate(&handle));
      check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      auto trans = packed ? CUBLAS_OP_N : CUBLAS_OP_T;
      check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
      check(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, packed ? n : k, packed ? k : n, packed ? n : k));
      check(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
      check(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, n, m, n));
      if (bias) {
        auto epilogue = CUBLASLT_EPILOGUE_BIAS;
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
      }
      PrefGuard pref;
      check(cublasLtMatmulPreferenceSetAttribute(pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
      uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
      check(cublasLtMatmulPreferenceSetAttribute(pref.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction, sizeof(reduction)));
      choices.resize(32);
      int count = 0;
      check(cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, d, d, pref.pref, choices.size(), choices.data(), &count));
      choices.resize(count);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Plan() { release(); }
};
extern "C" {
const char* lt_error() { return error.c_str(); }
void* lt_create(int m, int n, int k, int packed, int bias) {
  try { return new Plan(m, n, k, packed, bias); }
  catch (const std::exception& e) { error = e.what(); return nullptr; }
}
int lt_count(Plan* plan) { return plan->choices.size(); }
int lt_run(Plan* p, int index, void* x, void* w, void* bias, void* out, void* workspace, void* stream) {
  try {
    if (p->bias) check(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float alpha = 1.0f, beta = 0.0f;
    check(cublasLtMatmul(p->handle, p->op, &alpha, w, p->a, x, p->b, &beta, out, p->d,
                        out, p->d, &p->choices.at(index).algo, workspace, p->bytes,
                        static_cast<cudaStream_t>(stream)));
    return 0;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
void lt_destroy(Plan* plan) { delete plan; }
}
