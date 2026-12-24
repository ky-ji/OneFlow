// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
// Optional CUTLASS headers remain BSD-3-Clause; see LICENSES/CUTLASS-BSD-3-Clause.txt.
// Keep the accepted rounded GELU arithmetic; expose schedules whose shared
// memory permits a video CTA and an action CTA to reside on the same SM.
#define ONEFLOW_RESIDENT_CANDIDATES 1
#include "cutlass_bf16_gelu.cu"
