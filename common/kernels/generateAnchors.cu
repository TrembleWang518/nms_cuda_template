// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin
#include <cmath>
#include <cstdio>

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"
// NOLINTBEGIN
//  生成anchors，generateAnchors在CPU上完成，通过调用cudaMemcpyAsync函数传送到GPU
//   device上
frcnnStatus_t generateAnchorsCpu(int numRatios, float* ratios, int numScales,
                                 float* scales, int baseSize, float* anchors) {
  if ((numScales <= 0) || (numRatios <= 0) || (baseSize <= 0)) {
    return STATUS_BAD_PARAM;
  }

  float h = static_cast<float>(baseSize);
  float w = static_cast<float>(baseSize);
  for (int r = 0; r < numRatios; ++r) {
    for (int s = 0; s < numScales; ++s) {
      int id = r * numScales + s;
      float scale = scales[s];
      float ratio = ratios[r];
      float x_center = 0;
      float y_center = 0;
      float h_ratio = sqrt(ratio);
      float w_ratio = 1.0 / h_ratio;
      float ws = w * w_ratio * scale;
      float hs = h * h_ratio * scale;
      anchors[id * 4] = x_center;
      anchors[id * 4 + 1] = y_center;
      anchors[id * 4 + 2] = ws;
      anchors[id * 4 + 3] = hs;
    }
  }
  return STATUS_SUCCESS;
}

frcnnStatus_t generateAnchorsLaunch(cudaStream_t stream, int numRatios,
                                    float* ratios, int numScales, float* scales,
                                    int baseSize, float* anchors) {
  int ac = numRatios * numScales * 4;
  float* anchors_cpu;
  CUASSERT(cudaMallocHost(reinterpret_cast<void**>(&anchors_cpu),
                          sizeof(float) * ac));
  frcnnStatus_t status = generateAnchorsCpu(numRatios, ratios, numScales,
                                            scales, baseSize, anchors_cpu);
  CUASSERT(cudaMemcpyAsync(anchors, anchors_cpu, sizeof(float) * ac,
                           cudaMemcpyHostToDevice, stream));
  CUASSERT(cudaFreeHost(anchors_cpu));

  return status;
}

// NOLINTEND
