// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin
#include <algorithm>
#include <cstddef>

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"

#include "cub/cub.cuh"

// NOLINTBEGIN
#define CUDA_MEM_ALIGN 256
size_t x;
// return cuda arch
size_t get_cuda_arch(int devID) {
  int computeMode = -1, major = 0, minor = 0;
  CHECK(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, devID));
  CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID));
  CHECK(
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID));
  return major * 100 + minor * 10;
}

// ALIGNPTR
int8_t* alignPtr(int8_t* ptr, uintptr_t to) {
  uintptr_t addr = (uintptr_t)ptr;
  if (addr % to) {
    addr += to - addr % to;
  }
  return reinterpret_cast<int8_t*>(addr);
}

// NEXTWORKSPACEPTR
int8_t* nextWorkspacePtr(int8_t* ptr, uintptr_t previousWorkspaceSize) {
  uintptr_t addr = (uintptr_t)ptr;
  addr += previousWorkspaceSize;
  return alignPtr(reinterpret_cast<int8_t*>(addr), CUDA_MEM_ALIGN);
}

// CALCULATE TOTAL WORKSPACE SIZE
size_t calculateTotalWorkspaceSize(size_t* workspaces, int count) {
  size_t total = 0;
  for (int i = 0; i < count; i++) {
    total += workspaces[i];
    if (workspaces[i] % CUDA_MEM_ALIGN) {
      total += CUDA_MEM_ALIGN - (workspaces[i] % CUDA_MEM_ALIGN);
    }
  }
  return total;
}

using nvinfer1::DataType;

template <unsigned nthds_per_cta>
__launch_bounds__(nthds_per_cta) __global__
    void setUniformOffsets_kernel(const int num_segments, const int offset,
                                  int* d_offsets) {
  const int idx = blockIdx.x * nthds_per_cta + threadIdx.x;
  if (idx <= num_segments) d_offsets[idx] = idx * offset;
}

void setUniformOffsets(cudaStream_t stream, const int num_segments,
                       const int offset, int* d_offsets) {
  const int BS = 32;
  const int GS = (num_segments + 1 + BS - 1) / BS;
  setUniformOffsets_kernel<BS>
      <<<GS, BS, 0, stream>>>(num_segments, offset, d_offsets);
}

size_t detectionForwardBBoxDataSize(int N, int C1, DataType DT_BBOX) {
  if (DT_BBOX == DataType::kFLOAT) {
    return N * C1 * sizeof(float);
  }

  printf("Only FP32 type bounding boxes are supported.\n");
  return static_cast<size_t>(-1);
}

size_t detectionForwardBBoxPermuteSize(bool shareLocation, int N, int C1,
                                       DataType DT_BBOX) {
  if (DT_BBOX == DataType::kFLOAT) {
    return shareLocation ? 0 : N * C1 * sizeof(float);
  }
  printf("Only FP32 type bounding boxes are supported.\n");
  return static_cast<size_t>(-1);
}

size_t detectionForwardPreNMSSize(int N, int C2) {
  ASSERT(sizeof(float) == sizeof(int));
  return N * C2 * sizeof(float);
}

size_t detectionForwardPostNMSSize(int N, int numClasses, int topK) {
  ASSERT(sizeof(float) == sizeof(int));
  return N * numClasses * topK * sizeof(float);
}

size_t detectionInferenceWorkspaceSize(bool shareLocation, int N, int C1,
                                       int C2, int numClasses,
                                       int numPredsPerClass, int topK,
                                       DataType DT_BBOX, DataType DT_SCORE) {
  size_t wss[7];
  wss[0] = detectionForwardBBoxDataSize(N, C1, DT_BBOX);
  wss[1] = detectionForwardBBoxPermuteSize(shareLocation, N, C1, DT_BBOX);
  wss[2] = detectionForwardPreNMSSize(N, C2);
  wss[3] = detectionForwardPreNMSSize(N, C2);
  wss[4] = detectionForwardPostNMSSize(N, numClasses, topK);
  wss[5] = detectionForwardPostNMSSize(N, numClasses, topK);
  wss[6] =
      std::max(sortScoresPerClassWorkspaceSize(N, numClasses, numPredsPerClass,
                                               DT_SCORE),
               sortScoresPerImageWorkspaceSize(N, numClasses * topK, DT_SCORE));
  return calculateTotalWorkspaceSize(wss, 7);
}

pluginStatus_t nmsInference(
    cudaStream_t stream, const int N, const int perBatchBoxesSize,
    const int perBatchScoresSize, const bool shareLocation,
    const int backgroundLabelId, const int numPredsPerClass,
    const int numClasses, const int topK, const int keepTopK,
    const float scoreThreshold, const float iouThreshold, const DataType,
    const void* locData, const DataType, const void* confData, void* nmsedDets,
    void* nmsedLabels, void* nmsedIndex, void* workspace, bool isNormalized,
    bool confSigmoid, bool clipBoxes, bool rotated) {
  const int topKVal = topK < 0 ? numPredsPerClass : topK;
  const int keepTopKVal = keepTopK < 0 ? numPredsPerClass : keepTopK;
  // locCount = batch_size * number_boxes_per_sample * 4
  const int locCount = N * perBatchBoxesSize;
  /*
   * shareLocation
   * Bounding box are shared among all classes, i.e., a bounding box could be
   * classified as any candidate class. Otherwise Bounding box are designed for
   * specific classes, i.e., a bounding box could be classified as one certain
   * class or not (binary classification).
   */
  const int numLocClasses = shareLocation ? 1 : numClasses;

  size_t bboxDataSize =
      detectionForwardBBoxDataSize(N, perBatchBoxesSize, DataType::kFLOAT);
  void* bboxDataRaw = workspace;
  cudaMemcpyAsync(bboxDataRaw, locData, bboxDataSize, cudaMemcpyDeviceToDevice,
                  stream);

  /*
   * bboxDataRaw format:
   * [batch size, numPriors (per sample), numLocClasses, 4]
   */
  // float for now
  void* bboxData;
  size_t bboxPermuteSize = detectionForwardBBoxPermuteSize(
      shareLocation, N, perBatchBoxesSize, DataType::kFLOAT);
  void* bboxPermute =
      nextWorkspacePtr(reinterpret_cast<int8_t*>(bboxDataRaw), bboxDataSize);

  /*
   * After permutation, bboxData format:
   * [batch_size, numLocClasses, numPriors (per sample) (numPredsPerClass), 4]
   * This is equivalent to swapping axis
   */
  if (!shareLocation) {
    auto status = permuteData(stream, locCount, numLocClasses, numPredsPerClass,
                              rotated ? 5 : 4, DataType::kFLOAT, false,
                              bboxDataRaw, bboxPermute);
    ASSERT(status == STATUS_SUCCESS);
    bboxData = bboxPermute;
  } else {
    /*
     * If shareLocation, numLocClasses = 1
     * No need to permute data on linear memory
     */
    bboxData = bboxDataRaw;
  }

  /*
   * Conf data format
   * [batch size, numPriors * param.numClasses, 1, 1]
   */
  const int numScores = N * perBatchScoresSize;
  size_t totalScoresSize = detectionForwardPreNMSSize(N, perBatchScoresSize);
  void* scores =
      nextWorkspacePtr(reinterpret_cast<int8_t*>(bboxPermute), bboxPermuteSize);

  // need a conf_scores
  /*
   * After permutation, bboxData format:
   * [batch_size, numClasses, numPredsPerClass, 1]
   */
  auto status = permuteData(stream, numScores, numClasses, numPredsPerClass, 1,
                            DataType::kFLOAT, confSigmoid, confData, scores);
  ASSERT(status == STATUS_SUCCESS);

  size_t indicesSize = detectionForwardPreNMSSize(N, perBatchScoresSize);
  void* indices =
      nextWorkspacePtr(reinterpret_cast<int8_t*>(scores), totalScoresSize);

  size_t postNMSScoresSize =
      detectionForwardPostNMSSize(N, numClasses, topKVal);
  size_t postNMSIndicesSize =
      detectionForwardPostNMSSize(N, numClasses, topKVal);
  void* postNMSScores =
      nextWorkspacePtr(reinterpret_cast<int8_t*>(indices), indicesSize);
  void* postNMSIndices = nextWorkspacePtr(
      reinterpret_cast<int8_t*>(postNMSScores), postNMSScoresSize);

  void* sortingWorkspace = nextWorkspacePtr(
      reinterpret_cast<int8_t*>(postNMSIndices), postNMSIndicesSize);
  // Sort the scores so that the following NMS could be applied.

  status = sortScoresPerClass(
      stream, N, numClasses, numPredsPerClass, backgroundLabelId,
      scoreThreshold, DataType::kFLOAT, scores, indices, sortingWorkspace);
  ASSERT(status == STATUS_SUCCESS);

  // This is set to true as the input bounding boxes are of the format [ymin,
  // xmin, ymax, xmax]. The default implementation assumes [xmin, ymin, xmax,
  // ymax]
  bool flipXY = false;
  // NMS
  if (rotated) {
    // status = allClassRotatedNMS(
    //     stream, N, numClasses, numPredsPerClass, topKVal, iouThreshold,
    //     shareLocation, isNormalized, DataType::kFLOAT, DataType::kFLOAT,
    //     bboxData, scores, indices, postNMSScores, postNMSIndices, flipXY);
  } else {
    status = allClassNMS(stream, N, numClasses, numPredsPerClass, topKVal,
                         iouThreshold, shareLocation, isNormalized,
                         DataType::kFLOAT, DataType::kFLOAT, bboxData, scores,
                         indices, postNMSScores, postNMSIndices, flipXY);
  }

  ASSERT(status == STATUS_SUCCESS);

  // Sort the bounding boxes after NMS using scores
  status = sortScoresPerImage(stream, N, numClasses * topKVal, DataType::kFLOAT,
                              postNMSScores, postNMSIndices, scores, indices,
                              sortingWorkspace);

  ASSERT(status == STATUS_SUCCESS);

  // Gather data from the sorted bounding boxes after NMS
  status = gatherNMSOutputs(
      stream, shareLocation, N, numPredsPerClass, numClasses, topKVal,
      keepTopKVal, DataType::kFLOAT, DataType::kFLOAT, indices, scores,
      bboxData, nmsedDets, nmsedLabels, nmsedIndex, clipBoxes, rotated);

  ASSERT(status == STATUS_SUCCESS);

  return STATUS_SUCCESS;
}

// WORKSPACE SIZES
size_t proposalsForwardNMSWorkspaceSize(int N, int A, int H, int W,
                                        int nmsMaxOut) {
  return N * A * H * W * 5 * 5 * sizeof(float) + (1 << 22);
}

size_t proposalsForwardBboxWorkspaceSize(int N, int A, int H, int W) {
  return N * A * H * W * 4 * sizeof(float);
}
size_t proposalForwardFgScoresWorkspaceSize(int N, int A, int H, int W) {
  return N * A * H * W * sizeof(float) * 2;
}

size_t proposalsInferenceWorkspaceSize(int N, int A, int H, int W,
                                       int nmsMaxOut) {
  size_t wss[3];
  wss[0] = proposalsForwardNMSWorkspaceSize(N, A, H, W, nmsMaxOut);
  wss[1] = proposalsForwardBboxWorkspaceSize(N, A, H, W);
  wss[2] = proposalForwardFgScoresWorkspaceSize(N, A, H, W);
  return calculateTotalWorkspaceSize(wss, 3);
}
size_t RPROIInferenceFusedWorkspaceSize(int N, int A, int H, int W,
                                        int nmsMaxOut) {
  return proposalsInferenceWorkspaceSize(N, A, H, W, nmsMaxOut);
}
// NOLINTEND
