// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin
#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/common.h"
#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"

template <typename T, int ROI_DIM = 4>
__global__ void bboxDecodingClipXYXYKernel(const T* bbox_preds, const T* rois,
                                           const T* im_info, T* bbox_decodes,
                                           const int batch_size,
                                           const int num_rois,
                                           const int num_class) {
  T roi_scaled[ROI_DIM];
  CUDA_1D_KERNEL_LOOP(idx, num_rois * batch_size) {
    const int batch_idx = idx / num_rois;
    const int roi_idx = idx % num_rois;
    for (int i = 0; i < ROI_DIM; i++) {
      roi_scaled[i] = rois[idx * ROI_DIM + i] / im_info[batch_idx * 3 + 2];
    }
    T x1 = roi_scaled[0];
    T y1 = roi_scaled[1];
    T x2 = roi_scaled[2];
    T y2 = roi_scaled[3];
    T width = roi_scaled[2] - roi_scaled[0] + T(1);
    T height = roi_scaled[3] - roi_scaled[1] + T(1);

    const T* bbox_preds_offset = bbox_preds +
                                 batch_idx * num_rois * num_class * 4 +
                                 roi_idx * num_class * 4;
    T* bbox_decodes_offset = bbox_decodes +
                             batch_idx * num_rois * num_class * 4 +
                             roi_idx * num_class * 4;

    for (int i = 0; i < num_class; i++) {
      T dx1 = bbox_preds_offset[i * 4 + 0];
      T dy1 = bbox_preds_offset[i * 4 + 1];
      T dx2 = bbox_preds_offset[i * 4 + 2];
      T dy2 = bbox_preds_offset[i * 4 + 3];

      T pred_x1 = dx1 * width + x1;
      T pred_y1 = dy1 * height + y1;
      T pred_x2 = dx2 * width + x2;
      T pred_y2 = dy2 * height + y2;

      pred_x1 = max(min(pred_x1, im_info[batch_idx * 3 + 1] - T(1)), T(0));
      pred_y1 = max(min(pred_y1, im_info[batch_idx * 3 + 0] - T(1)), T(0));
      pred_x2 = max(min(pred_x2, im_info[batch_idx * 3 + 1] - T(1)), T(0));
      pred_y2 = max(min(pred_y2, im_info[batch_idx * 3 + 0] - T(1)), T(0));

      bbox_decodes_offset[i * 4 + 0] = pred_x1;
      bbox_decodes_offset[i * 4 + 1] = pred_y1;
      bbox_decodes_offset[i * 4 + 2] = pred_x2;
      bbox_decodes_offset[i * 4 + 3] = pred_y2;
    }
  }
}

template <typename T>
void bboxDecodingClipXYXY(cudaStream_t stream, const T* bbox_preds,
                          const T* rois, const T* im_info, T* bbox_decodes,
                          const int batch_size, const int num_rois,
                          const int num_class) {
  dim3 grid(DIVUP(batch_size * num_rois, TPB));
  dim3 block(TPB);
  bboxDecodingClipXYXYKernel<<<grid, block, 0, stream>>>(
      bbox_preds, rois, im_info, bbox_decodes, batch_size, num_rois, num_class);
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, int ROI_DIM = 4>
__global__ void bboxDecodingClipXYWHKernel(const T* bbox_preds, const T* rois,
                                           const T* im_info, T* bbox_decodes,
                                           const int batch_size,
                                           const int num_rois,
                                           const int num_class) {
  T roi_scaled[ROI_DIM];
  CUDA_1D_KERNEL_LOOP(idx, num_rois * batch_size) {
    const int batch_idx = idx / num_rois;
    const int roi_idx = idx % num_rois;
    for (int i = 0; i < ROI_DIM; i++) {
      roi_scaled[i] = rois[idx * ROI_DIM + i] / im_info[batch_idx * 3 + 2];
    }
    T width = roi_scaled[2] - roi_scaled[0] + T(1);
    T height = roi_scaled[3] - roi_scaled[1] + T(1);
    T ctr_x = roi_scaled[0] + 0.5F * (width - 1);
    T ctr_y = roi_scaled[1] + 0.5F * (height - 1);

    const T* bbox_preds_offset = bbox_preds +
                                 batch_idx * num_rois * num_class * 4 +
                                 roi_idx * num_class * 4;
    T* bbox_decodes_offset = bbox_decodes +
                             batch_idx * num_rois * num_class * 4 +
                             roi_idx * num_class * 4;

    for (int i = 0; i < num_class; i++) {
      T dx = bbox_preds_offset[i * 4 + 0];
      T dy = bbox_preds_offset[i * 4 + 1];
      T dw = bbox_preds_offset[i * 4 + 2];
      T dh = bbox_preds_offset[i * 4 + 3];

      T pred_ctr_x = dx * width + ctr_x;
      T pred_ctr_y = dy * height + ctr_y;
      T pred_w = exp(dw) * width;
      T pred_h = exp(dh) * height;

      T offset_w = 0.5F * (pred_w - 1.0F);
      T offset_h = 0.5F * (pred_h - 1.0F);

      bbox_decodes_offset[i * 4 + 0] = max(
          min(pred_ctr_x - offset_w, im_info[batch_idx * 3 + 1] - T(1)), T(0));
      bbox_decodes_offset[i * 4 + 1] = max(
          min(pred_ctr_y - offset_h, im_info[batch_idx * 3 + 0] - T(1)), T(0));
      bbox_decodes_offset[i * 4 + 2] = max(
          min(pred_ctr_x + offset_w, im_info[batch_idx * 3 + 1] - T(1)), T(0));
      bbox_decodes_offset[i * 4 + 3] = max(
          min(pred_ctr_y + offset_h, im_info[batch_idx * 3 + 0] - T(1)), T(0));
    }
  }
}

template <typename T>
void bboxDecodingClipXYWH(cudaStream_t stream, const T* bbox_preds,
                          const T* rois, const T* im_info, T* bbox_decodes,
                          const int batch_size, const int num_rois,
                          const int num_class) {
  dim3 grid(DIVUP(batch_size * num_rois, TPB));
  dim3 block(TPB);
  bboxDecodingClipXYWHKernel<<<grid, block, 0, stream>>>(
      bbox_preds, rois, im_info, bbox_decodes, batch_size, num_rois, num_class);
  CUDA_CHECK(cudaGetLastError());
}

template void bboxDecodingClipXYXY(cudaStream_t stream, const float* bbox_preds,
                                   const float* rois, const float* im_info,
                                   float* bbox_decodes, const int batch_size,
                                   const int num_rois, const int num_class);

template void bboxDecodingClipXYWH(cudaStream_t stream, const float* bbox_preds,
                                   const float* rois, const float* im_info,
                                   float* bbox_decodes, const int batch_size,
                                   const int num_rois, const int num_class);
