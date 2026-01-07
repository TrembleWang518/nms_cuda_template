// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin
#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_KERNELS_KERNEL_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_KERNELS_KERNEL_H_
// NOLINTBEGIN
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvInferRuntimeCommon.h>

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <stdexcept>

#define ASSERT(assertion)                                                    \
  {                                                                          \
    if (!(assertion)) {                                                      \
      std::cerr << "#assertion" << __FILE__ << "," << __LINE__ << std::endl; \
      abort();                                                               \
    }                                                                        \
  }

#define CUASSERT(status_)                                             \
  {                                                                   \
    auto s_ = status_;                                                \
    if (s_ != cudaSuccess) {                                          \
      std::cerr << __FILE__ << ", " << __LINE__ << ", " << s_ << ", " \
                << cudaGetErrorString(s_) << std::endl;               \
    }                                                                 \
  }
#define CUBLASASSERT(status_)                                               \
  {                                                                         \
    auto s_ = status_;                                                      \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                      \
      std::cerr << __FILE__ << ", " << __LINE__ << ", " << s_ << std::endl; \
    }                                                                       \
  }
#define CUERRORMSG(status_)                                                 \
  {                                                                         \
    auto s_ = status_;                                                      \
    if (s_ != 0)                                                            \
      std::cerr << __FILE__ << ", " << __LINE__ << ", " << s_ << std::endl; \
  }

#ifndef DEBUG

#define CHECK(status)         \
  do {                        \
    if (status != 0) abort(); \
  } while (0)

#define ASSERT_PARAM(exp)                \
  do {                                   \
    if (!(exp)) return STATUS_BAD_PARAM; \
  } while (0)

#define ASSERT_FAILURE(exp) ASSERT((exp))

#define CSC(call, err)               \
  do {                               \
    cudaError_t cudaStatus = call;   \
    if (cudaStatus != cudaSuccess) { \
      return err;                    \
    }                                \
  } while (0)

#define DEBUG_PRINTF(...) \
  do {                    \
  } while (0)

#else

#define ASSERT_PARAM(exp)                                                   \
  do {                                                                      \
    if (!(exp)) {                                                           \
      fprintf(stderr, "Bad param - " #exp ", %s:%d\n", __FILE__, __LINE__); \
      return STATUS_BAD_PARAM;                                              \
    }                                                                       \
  } while (0)

#define ASSERT_FAILURE(exp)                                               \
  do {                                                                    \
    if (!(exp)) {                                                         \
      fprintf(stderr, "Failure - " #exp ", %s:%d\n", __FILE__, __LINE__); \
      return STATUS_FAILURE;                                              \
    }                                                                     \
  } while (0)

#define CSC(call, err)                                   \
  do {                                                   \
    cudaError_t cudaStatus = call;                       \
    if (cudaStatus != cudaSuccess) {                     \
      printf("%s %d CUDA FAIL %s\n", __FILE__, __LINE__, \
             cudaGetErrorString(cudaStatus));            \
      return err;                                        \
    }                                                    \
  } while (0)

#define CHECK(status)                                          \
  {                                                            \
    if (status != 0) {                                         \
      DEBUG_PRINTF("%s %d CUDA FAIL %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(status));                \
      abort();                                                 \
    }                                                          \
  }

#define DEBUG_PRINTF(...) \
  do {                    \
    printf(__VA_ARGS__);  \
  } while (0)

#endif

#define DEBUG_ENABLE 0

typedef enum {
  STATUS_SUCCESS = 0,
  STATUS_FAILURE = 1,
  STATUS_BAD_PARAM = 2,
  STATUS_NOT_SUPPORTED = 3,
  STATUS_NOT_INITIALIZED = 4
} pluginStatus_t;

typedef pluginStatus_t frcnnStatus_t;
typedef nvinfer1::DataType DType_t;
// typedef nvinfer1::plugin::DLayout_t DLayout_t;

template <typename T>
struct Bbox {
  T xmin, ymin, xmax, ymax;
  Bbox(T xmin, T ymin, T xmax, T ymax)
      : xmin(xmin), ymin(ymin), xmax(xmax), ymax(ymax) {}
  Bbox() = default;
};

inline size_t getElementSize(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kFLOAT:
      return 4;
    case nvinfer1::DataType::kHALF:
      return 2;
    // case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kINT8:
      return 1;
    default:
      throw std::runtime_error("Invalid DataType.");
  }
  throw std::runtime_error("Invalid DataType.");
  return 0;
}

size_t get_cuda_arch(int devID);

int8_t* alignPtr(int8_t* ptr, uintptr_t to);

int8_t* nextWorkspacePtr(int8_t* ptr, uintptr_t previousWorkspaceSize);

void setUniformOffsets(cudaStream_t stream, int num_segments, int offset,
                       int* d_offsets);

pluginStatus_t allClassNMS(cudaStream_t stream, int num, int num_classes,
                           int num_preds_per_class, int top_k,
                           float nms_threshold, bool share_location,
                           bool isNormalized, nvinfer1::DataType DT_SCORE,
                           nvinfer1::DataType DT_BBOX, void* bbox_data,
                           void* beforeNMS_scores, void* beforeNMS_index_array,
                           void* afterNMS_scores, void* afterNMS_index_array,
                           bool flipXY = false);

size_t detectionForwardBBoxDataSize(int N, int C1, nvinfer1::DataType DT_BBOX);

size_t detectionForwardBBoxPermuteSize(bool shareLocation, int N, int C1,
                                       nvinfer1::DataType DT_BBOX);

size_t sortScoresPerClassWorkspaceSize(int num, int num_classes,
                                       int num_preds_per_class,
                                       nvinfer1::DataType DT_CONF);

size_t sortScoresPerImageWorkspaceSize(int num_images, int num_items_per_image,
                                       nvinfer1::DataType DT_SCORE);

pluginStatus_t sortScoresPerImage(cudaStream_t stream, int num_images,
                                  int num_items_per_image,
                                  nvinfer1::DataType DT_SCORE,
                                  void* unsorted_scores,
                                  void* unsorted_bbox_indices,
                                  void* sorted_scores,
                                  void* sorted_bbox_indices, void* workspace);

pluginStatus_t sortScoresPerClass(cudaStream_t stream, int num, int num_classes,
                                  int num_preds_per_class,
                                  int background_label_id,
                                  float confidence_threshold,
                                  nvinfer1::DataType DT_SCORE,
                                  void* conf_scores_gpu, void* index_array_gpu,
                                  void* workspace);

size_t calculateTotalWorkspaceSize(size_t* workspaces, int count);

pluginStatus_t permuteData(cudaStream_t stream, int nthreads, int num_classes,
                           int num_data, int num_dim,
                           nvinfer1::DataType DT_DATA, bool confSigmoid,
                           const void* data, void* new_data);

size_t detectionForwardPreNMSSize(int N, int C2);

size_t detectionForwardPostNMSSize(int N, int numClasses, int topK);

pluginStatus_t gatherNMSOutputs(cudaStream_t stream, bool shareLocation,
                                int numImages, int numPredsPerClass,
                                int numClasses, int topK, int keepTopK,
                                nvinfer1::DataType DT_BBOX,
                                nvinfer1::DataType DT_SCORE,
                                const void* indices, const void* scores,
                                const void* bboxData, void* nmsedDets,
                                void* nmsedLabels, void* nmsedIndex = nullptr,
                                bool clipBoxes = true, bool rotated = false);

size_t detectionInferenceWorkspaceSize(bool shareLocation, int N, int C1,
                                       int C2, int numClasses,
                                       int numPredsPerClass, int topK,
                                       nvinfer1::DataType DT_BBOX,
                                       nvinfer1::DataType DT_SCORE);

pluginStatus_t nmsInference(
    cudaStream_t stream, const int N, const int perBatchBoxesSize,
    const int perBatchScoresSize, const bool shareLocation,
    const int backgroundLabelId, const int numPredsPerClass,
    const int numClasses, const int topK, const int keepTopK,
    const float scoreThreshold, const float iouThreshold,
    const nvinfer1::DataType DT_BBOX, const void* locData,
    const nvinfer1::DataType DT_SCORE, const void* confData, void* nmsedDets,
    void* nmsedLabels, void* nmsedIndex, void* workspace, bool isNormalized,
    bool confSigmoid, bool clipBoxes, bool rotated = false);

pluginStatus_t generateAnchorsLaunch(
    cudaStream_t stream,
    int32_t numRatios,  // number of ratios
    float* ratios,      // ratio array
    int32_t numScales,  // number of scales
    float* scales,      // scale array
    int32_t baseSize,   // size of the base anchor (baseSize x baseSize)
    float* anchors);    // output anchors (numRatios x numScales)

extern size_t proposalsForwardNMSWorkspaceSize(int32_t N, int32_t A, int32_t H,
                                               int32_t W, int32_t nmsMaxOut);

extern size_t proposalsForwardBboxWorkspaceSize(int32_t N, int32_t A, int32_t H,
                                                int32_t W);

extern size_t proposalForwardFgScoresWorkspaceSize(int32_t N, int32_t A,
                                                   int32_t H, int32_t W);

extern size_t proposalsInferenceWorkspaceSize(int32_t N, int32_t A, int32_t H,
                                              int32_t W, int32_t nmsMaxOut);

extern size_t RPROIInferenceFusedWorkspaceSize(int32_t N, int32_t A, int32_t H,
                                               int32_t W, int32_t nmsMaxOut);
namespace nvinfer1 {
namespace plugin {

typedef enum { NCHW = 0, NC4HW = 1, NC32HW = 2 } DLayout_t;
typedef enum { NOT_ALIGNED = 0, ALIGNED = 1 } ROILayout_t;
typedef enum { THRUST = 0, CUB = 1 } SortType_t;

extern pluginStatus_t extractFgScores(
    cudaStream_t stream, int32_t N, int32_t A, int32_t H, int32_t W,
    nvinfer1::DataType tScores, nvinfer1::plugin::DLayout_t lScores,
    void const* scores, nvinfer1::DataType tFgScores,
    nvinfer1::plugin::DLayout_t lFgScores, void* fgScores);

pluginStatus_t bboxDeltas2Proposals(
    cudaStream_t stream,
    int32_t N,                      // batch size
    int32_t A,                      // number of anchors
    int32_t H,                      // last feature map H
    int32_t W,                      // last feature map W
    int32_t featureStride,          // feature stride
    float minBoxSize,               // minimum allowed box size before scaling
    float const* imInfo,            // image info (nrows, ncols, image scale)
    float const* anchors,           // input anchors
    nvinfer1::DataType tDeltas,     // type of input deltas
    DLayout_t lDeltas,              // layout of input deltas
    void const* deltas,             // input deltas
    nvinfer1::DataType tProposals,  // type of output proposals
    DLayout_t lProposals,           // layout of output proposals
    void* proposals,                // output proposals
    nvinfer1::DataType tScores,     // type of output scores
    DLayout_t lScores,              // layout of output scores
    void* scores);  // output scores (the score associated with too small box
                    // will be set to -inf)
}  // namespace plugin
}  // namespace nvinfer1

pluginStatus_t nms(
    cudaStream_t stream,
    int32_t N,           // batch size
    int32_t R,           // number of ROIs (region of interest) per image
    int32_t preNmsTop,   // number of proposals before applying NMS
    int32_t nmsMaxOut,   // number of remaining proposals after applying NMS
    float iouThreshold,  // IoU threshold
    nvinfer1::DataType tFgScores,            // type of foreground scores
    nvinfer1::plugin::DLayout_t lFgScores,   // layout of foreground scores
    void* fgScores,                          // foreground scores
    nvinfer1::DataType tProposals,           // type of proposals
    nvinfer1::plugin::DLayout_t lProposals,  // layout of proposals
    void const* proposals,                   // proposals
    void* workspace,                         // workspace
    nvinfer1::DataType tRois,                // type of ROIs
    nvinfer1::plugin::ROILayout_t lRois,     // layout of ROIs
    void* rois,                              // ROIs
    nvinfer1::DataType tRoiScores,           // type of ROI Scores
    nvinfer1::plugin::DLayout_t lRoiScores,  // layout of ROI Scores
    nvinfer1::plugin::SortType_t sort_type,  // sort type: THRUST or CUB
    void* roiScores,                         // ROI Scores
    int* count                               // count
);

template <typename T>
void bboxDecodingClipXYXY(cudaStream_t stream, const T* bbox_preds,
                          const T* rois, const T* im_info, T* bbox_decodes,
                          const int batch_size, const int num_rois,
                          const int num_class);

template <typename T>
void bboxDecodingClipXYWH(cudaStream_t stream, const T* bbox_preds,
                          const T* rois, const T* im_info, T* bbox_decodes,
                          const int batch_size, const int num_rois,
                          const int num_class);

frcnnStatus_t bboxDeltas2ProposalsLaunch(
    cudaStream_t stream, const int N, const int A, const int H, const int W,
    const int featureStride, const float minBoxSize, const float* imInfo,
    const float* anchors, const DType_t t_deltas,
    const nvinfer1::plugin::DLayout_t l_deltas, const void* deltas,
    const DType_t t_proposals, const nvinfer1::plugin::DLayout_t l_proposals,
    void* proposals, const DType_t t_scores,
    const nvinfer1::plugin::DLayout_t l_scores, void* scores);
// NOLINTEND
#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_KERNELS_KERNEL_H_
