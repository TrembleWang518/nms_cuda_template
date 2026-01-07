// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin

#ifndef MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_CUB_HELPER_H_
#define MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_CUB_HELPER_H_
#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"

#include "cub/cub.cuh"
template <typename KeyT, typename ValueT>
size_t cubSortPairsWorkspaceSize(int num_items, int num_segments) {
  size_t temp_storage_bytes = 0;
  cub::DeviceSegmentedRadixSort::SortPairsDescending(
      static_cast<void*>(nullptr), temp_storage_bytes,
      static_cast<const KeyT*>(nullptr), static_cast<KeyT*>(nullptr),
      static_cast<const ValueT*>(nullptr), static_cast<ValueT*>(nullptr),
      num_items,     // # items
      num_segments,  // # segments
      static_cast<const int*>(nullptr), static_cast<const int*>(nullptr));
  return temp_storage_bytes;
}

template <typename T>
size_t cubInclusiveSumWorkspaceSize(int num_items) {
  size_t temp_storage_bytes = 0;
  cub::DeviceScan::InclusiveSum(static_cast<void*>(nullptr), temp_storage_bytes,
                                static_cast<const T*>(nullptr),
                                static_cast<T*>(nullptr), num_items);
  return temp_storage_bytes;
}

#endif  // MIPILOT_MODULES_L3_PERCEPTION_COMMON_INFERENCE_TRT_PLUGINS_COMMON_CUB_HELPER_H_
