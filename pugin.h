      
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

#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_BATCHED_NMS_PLUGIN_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_BATCHED_NMS_PLUGIN_H_

_Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"");

#include <thrust/sort.h>

#include <cstdint>
#include <string>
#include <vector>

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/common.h"
#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"

static const char* PLUGIN_NAME{"TRTBatchedNMS"};
static const char* PLUGIN_VERSION{"1"};

namespace nvinfer1 {
namespace plugin {

enum NMSReturnType { RETURN_DETS = 1, RETURN_INDEX = 1 << 1 };

class TRTBatchedNMS final : public nvinfer1::IPluginV2DynamicExt {
 public:
  TRTBatchedNMS(const std::string& name, nvinfer1::plugin::NMSParameters param,
                bool returnIndex)
      : mName(name), mParam(param), mReturnIndex(returnIndex) {}

  TRTBatchedNMS(const std::string name, const void* data, size_t length)
      : mName(name) {
    deserialize_value(&data, &length, &mParam);
    deserialize_value(&data, &length, &mClipBoxes);
    deserialize_value(&data, &length, &mReturnIndex);
  }

  nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {
    auto* plugin = new TRTBatchedNMS(mName, mParam, mReturnIndex);
    plugin->setPluginNamespace(getPluginNamespace());
    plugin->setClipParam(mClipBoxes);
    return plugin;
  }

  DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs,
                                int32_t,
                                IExprBuilder& exprBuilder) noexcept override {
    DimsExprs ret;
    switch (outputIndex) {
      case 0:
        ret.nbDims = 3;
        ret.d[0] = inputs[0].d[0];
        ret.d[1] = exprBuilder.constant(mParam.keepTopK);
        ret.d[2] = exprBuilder.constant(5);
        break;
      case 1:
        ret.nbDims = 2;
        ret.d[0] = inputs[0].d[0];
        ret.d[1] = exprBuilder.constant(mParam.keepTopK);
        break;
      case 2:
        ret.d[0] = inputs[0].d[0];
        ret.d[1] = exprBuilder.constant(mParam.keepTopK);
        ret.nbDims = 2;
      default:
        break;
    }
    return ret;
  }

  bool supportsFormatCombination(int pos,
                                 const nvinfer1::PluginTensorDesc* inOut, int,
                                 int) noexcept override {
    if (pos == 5 || pos == 6) {
      return inOut[pos].type == nvinfer1::DataType::kINT32 &&
             inOut[pos].format == nvinfer1::TensorFormat::kLINEAR;
    }
    return inOut[pos].type == nvinfer1::DataType::kFLOAT &&
           inOut[pos].format == nvinfer1::TensorFormat::kLINEAR;
  }

  void configurePlugin(const DynamicPluginTensorDesc*, int32_t,
                       const DynamicPluginTensorDesc*,
                       int32_t) noexcept override {}

  size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc*, int32_t,
                          const nvinfer1::PluginTensorDesc*,
                          int32_t) const noexcept override;

  int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc,
                  nvinfer1::PluginTensorDesc const* outputDesc,
                  void const* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override;

  nvinfer1::DataType getOutputDataType(int index,
                                       const nvinfer1::DataType* inputTypes,
                                       int) const noexcept override {
    if (index == 1 || index == 2) {
      return nvinfer1::DataType::kINT32;
    }
    return inputTypes[0];
  }

  void setClipParam(bool clip) { mClipBoxes = clip; }

  // IPluginV2 Methods
  char const* getPluginType() const noexcept override { return PLUGIN_NAME; }

  char const* getPluginVersion() const noexcept override {
    return PLUGIN_VERSION;
  }

  int32_t getNbOutputs() const noexcept override {
    int num = mReturnIndex ? 3 : 2;
    return num;
  }

  int32_t initialize() noexcept override { return 0; }

  void terminate() noexcept override {}

  size_t getSerializationSize() const noexcept override {
    return sizeof(NMSParameters) + sizeof(mClipBoxes) + sizeof(mReturnIndex);
  }

  void serialize(void* buffer) const noexcept override {
    serialize_value(&buffer, mParam);
    serialize_value(&buffer, mClipBoxes);
    serialize_value(&buffer, mReturnIndex);
  }

  void destroy() noexcept override { delete this; }

  void setPluginNamespace(char const* pluginNamespace) noexcept override {
    mNamespace = pluginNamespace;
  }

  char const* getPluginNamespace() const noexcept override {
    return mNamespace.c_str();
  }

 private:
  std::string mName;
  std::string mNamespace;
  nvinfer1::plugin::NMSParameters mParam;
  bool mClipBoxes;
  bool mReturnIndex;
};

class TRTBatchedNMSCreator final : public nvinfer1::IPluginCreator {
 public:
  TRTBatchedNMSCreator() {
    mPluginAttributes.emplace_back("background_label_id", nullptr,
                                   PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("num_classes", nullptr,
                                   PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("topk", nullptr, PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("keep_topk", nullptr,
                                   PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("score_threshold", nullptr,
                                   PluginFieldType::kFLOAT32, 1);
    mPluginAttributes.emplace_back("iou_threshold", nullptr,
                                   PluginFieldType::kFLOAT32, 1);
    mPluginAttributes.emplace_back("is_normalized", nullptr,
                                   PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("clip_boxes", nullptr,
                                   PluginFieldType::kINT32, 1);
    mPluginAttributes.emplace_back("return_index", nullptr,
                                   PluginFieldType::kINT32, 1);
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
  }

  const char* getPluginName() const noexcept override { return PLUGIN_NAME; }

  const char* getPluginVersion() const noexcept override {
    return PLUGIN_VERSION;
  }

  const PluginFieldCollection* getFieldNames() noexcept override {
    return &mFC;
  }

  IPluginV2DynamicExt* createPlugin(
      const char* name, const PluginFieldCollection* fc) noexcept override {
    const PluginField* fields = fc->fields;
    bool clipBoxes = true;
    bool returnIndex = false;
    nvinfer1::plugin::NMSParameters params{};

    for (int i = 0; i < fc->nbFields; ++i) {
      const char* attrName = fields[i].name;
      if (!strcmp(attrName, "background_label_id")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kINT32);
        params.backgroundLabelId = *(static_cast<const int*>(fields[i].data));
      } else if (!strcmp(attrName, "num_classes")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kINT32);
        params.numClasses = *(static_cast<const int*>(fields[i].data));
      } else if (!strcmp(attrName, "topk")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kINT32);
        params.topK = *(static_cast<const int*>(fields[i].data));
      } else if (!strcmp(attrName, "keep_topk")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kINT32);
        params.keepTopK = *(static_cast<const int*>(fields[i].data));
      } else if (!strcmp(attrName, "score_threshold")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kFLOAT32);
        params.scoreThreshold = *(static_cast<const float*>(fields[i].data));
      } else if (!strcmp(attrName, "iou_threshold")) {
        // ADS_ASSERT(fields[i].type == PluginFieldType::kFLOAT32);
        params.iouThreshold = *(static_cast<const float*>(fields[i].data));
      } else if (!strcmp(attrName, "is_normalized")) {
        params.isNormalized = *(static_cast<const bool*>(fields[i].data));
      } else if (!strcmp(attrName, "clip_boxes")) {
        clipBoxes = *(static_cast<const bool*>(fields[i].data));
      } else if (!strcmp(attrName, "return_index")) {
        returnIndex = *(static_cast<const bool*>(fields[i].data));
      }
    }

    TRTBatchedNMS* plugin = new TRTBatchedNMS(name, params, returnIndex);
    plugin->setClipParam(clipBoxes);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
  }

  IPluginV2DynamicExt* deserializePlugin(
      const char* name, const void* serialData,
      size_t serialLength) noexcept override {
    TRTBatchedNMS* plugin = new TRTBatchedNMS(name, serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
  }

  void setPluginNamespace(const char* pluginNamespace) noexcept override {
    mNamespace = pluginNamespace;
  }

  const char* getPluginNamespace() const noexcept override {
    return mNamespace.c_str();
  }

 private:
  static nvinfer1::PluginFieldCollection mFC;
  static std::vector<nvinfer1::PluginField> mPluginAttributes;
  std::string mNamespace;
};

}  // namespace plugin
}  // namespace nvinfer1
_Pragma("GCC diagnostic pop");
#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_BATCHED_NMS_PLUGIN_H_

    