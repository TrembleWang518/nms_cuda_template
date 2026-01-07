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

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/batched_nms/plugin.h"

using nvinfer1::plugin::TRTBatchedNMS;
using nvinfer1::plugin::TRTBatchedNMSCreator;

size_t TRTBatchedNMS::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
                                       int, const nvinfer1::PluginTensorDesc*,
                                       int) const noexcept {
  size_t batch_size = inputs[0].dims.d[0];
  size_t boxes_size =
      inputs[0].dims.d[1] * inputs[0].dims.d[2] * inputs[0].dims.d[3];
  size_t score_size = inputs[1].dims.d[1] * inputs[1].dims.d[2];
  size_t num_rois = inputs[0].dims.d[1];
  bool shareLocation = (inputs[0].dims.d[2] == 1);
  int topk = mParam.topK > 0 && mParam.topK <= inputs[1].dims.d[1]
                 ? mParam.topK
                 : inputs[1].dims.d[1];

  size_t ws = detectionInferenceWorkspaceSize(
      shareLocation, batch_size, boxes_size, score_size, mParam.numClasses,
      num_rois, topk, DataType::kFLOAT, DataType::kFLOAT);
  ws += sizeof(float) * batch_size * num_rois * mParam.numClasses * 4;
  return ws;
}

int32_t TRTBatchedNMS::enqueue(nvinfer1::PluginTensorDesc const* inputDesc,
                               nvinfer1::PluginTensorDesc const*,
                               void const* const* inputs, void* const* outputs,
                               void* workspace, cudaStream_t stream) noexcept {
  const float* const bboxDelta = static_cast<const float*>(inputs[0]);
  const float* const bboxScore = static_cast<const float*>(inputs[1]);
  const float* const rois = static_cast<const float*>(inputs[2]);
  const float* const imInfo = static_cast<const float*>(inputs[3]);

  void* nmsedDets = outputs[0];
  void* nmsedLabels = outputs[1];
  void* nmsedIndex = mReturnIndex ? outputs[2] : nullptr;

  int32_t batch_size = inputDesc[0].dims.d[0];
  int32_t num_rois = inputDesc[0].dims.d[1];
  int32_t boxes_size = num_rois * mParam.numClasses * inputDesc[0].dims.d[3];
  int32_t score_size = inputDesc[1].dims.d[1] * inputDesc[1].dims.d[2];
  bool shareLocation = (inputDesc[0].dims.d[2] == 1);

  int32_t topk =
      mParam.topK > 0 && mParam.topK <= num_rois ? mParam.topK : num_rois;
  bool rotated = false;

  float* bbox_decodes = reinterpret_cast<float*>(workspace);
  void* nmsWorkspace = nextWorkspacePtr(
      (int8_t*)bbox_decodes,  // NOLINT
      sizeof(float) * batch_size * num_rois * mParam.numClasses * 4);

  bboxDecodingClipXYWH<float>(stream, bboxDelta, rois, imInfo, bbox_decodes,
                              batch_size, num_rois, mParam.numClasses);

  auto status =
      nmsInference(stream, batch_size, boxes_size, score_size, shareLocation,
                   mParam.backgroundLabelId, num_rois, mParam.numClasses, topk,
                   mParam.keepTopK, mParam.scoreThreshold, mParam.iouThreshold,
                   DataType::kFLOAT, bbox_decodes, DataType::kFLOAT, bboxScore,
                   nmsedDets, nmsedLabels, nmsedIndex, nmsWorkspace,
                   mParam.isNormalized, false, mClipBoxes, rotated);
  ASSERT_FAILURE(status == STATUS_SUCCESS);

  return 0;
}

nvinfer1::PluginFieldCollection TRTBatchedNMSCreator::mFC{};
std::vector<nvinfer1::PluginField> TRTBatchedNMSCreator::mPluginAttributes{};
REGISTER_TENSORRT_PLUGIN(TRTBatchedNMSCreator);
