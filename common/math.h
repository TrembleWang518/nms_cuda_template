// =============================================================================
// Copyright (C) 2025 Xiaomi EV Company Limited. All rights reserved.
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

#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_MATH_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_MATH_H_

#include <cuda_fp16.h>
#include <math.h>

template <typename T>
__device__ inline T absT(T v);

template <>
__device__ inline float absT(float v) {
  return fabsf(v);
}

template <>
__device__ inline __half absT(__half v) {
  return __habs(v);
}

template <typename T>
__device__ inline T sqrtT(T v);

template <>
__device__ inline float sqrtT(float v) {
  return sqrtf(v);
}

template <>
__device__ inline __half sqrtT(__half v) {
  return hsqrt(v);
}

#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_MATH_H_
