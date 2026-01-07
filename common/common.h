// =============================================================================
// Copyright (C) 2024 Xiaomi EV Company Limited. All rights reserved.
//
// XIAOMI CONFIDENTIAL
//
// Xiaomi EV Company Limited retains all intellectual property and proprietary
// rights in and to this software and related documentation and any
// modifications thereto ("Software"). Any reproduction, disclosure or
// distribution of this Software is strictly prohibited.
//
// Permitted Users may only access, use or edit the Software based on their work
// duties. Permitted Users shall refer to the current employees in Xiaomi EV
// Autonomous Driving Group who have entered into Non-disclosure Agreement with
// Xiaomi, and have been duly authorized to access the Software.
// =============================================================================

#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_COMMON_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_COMMON_H_

_Pragma("GCC diagnostic push");
_Pragma("GCC diagnostic ignored \"-Wall\"");
_Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"");
_Pragma("GCC diagnostic ignored \"-Wunused-parameter\"");
_Pragma("GCC diagnostic ignored \"-Wmaybe-uninitialized\"");
_Pragma("nv_diag_suppress=virtual_function_decl_hidden");

#include <NvInfer.h>

_Pragma("GCC diagnostic pop");

#include <algorithm>

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/serialize.h"

#ifdef OFFLINE_BUILD
#define CUDA_CHECK(err)                                                        \
  do {                                                                         \
    if (cudaSuccess != err) {                                                  \
      fprintf(stderr, "cuda kernel failed at %s:%d: %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(err));                                        \
      exit(-1);                                                                \
    }                                                                          \
  } while (0)
#else
#include "mipilot/ados/common/logging/logging.h"
#define CUDA_CHECK(err)                                            \
  do {                                                             \
    if (cudaSuccess != err) {                                      \
      ADS_FATAL << "cuda failed with " << cudaGetErrorString(err); \
    }                                                              \
  } while (0)
#endif

#define CUDA_1D_KERNEL_LOOP(i, n)                              \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); \
       i += blockDim.x * gridDim.x)

#define DIVUP(m, n) ((m) / (n) + (((m) == 0) || ((m) % (n) > 0)))

constexpr int TPB = 256;
#define THREADS_PER_BLOCK 512

inline int GET_BLOCKS(const int N) {
  int optimal_block_num = DIVUP(N, THREADS_PER_BLOCK);
  int max_block_num = 4096;
  return std::min(optimal_block_num, max_block_num);
}

#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_COMMON_H_
