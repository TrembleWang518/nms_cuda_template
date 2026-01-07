// Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
// modify from
// https://github.com/NVIDIA/TensorRT/tree/master/plugin/batchedNMSPlugin
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

#include <string>
#include <vector>

#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/cub_helper.h"
#include "mipilot/modules/L3/perception/common/inference/trt_plugins/common/kernels/kernel.h"
// NOLINTBEGIN
using nvinfer1::plugin::DLayout_t;
using nvinfer1::plugin::ROILayout_t;
using nvinfer1::plugin::SortType_t;

constexpr uintptr_t ALIGNMENT = 1UL << 20;

template <typename TFloat>
__device__ __host__ inline float IoU(const Bbox<TFloat>& a,
                                     const Bbox<TFloat>& b) {
  TFloat left = max(a.xmin, b.xmin), right = min(a.xmax, b.xmax);
  TFloat top = max(a.ymin, b.ymin), bottom = min(a.ymax, b.ymax);
  TFloat width = max((TFloat)(right - left + (TFloat)1.0F), (TFloat)0.0F);
  TFloat height = max((TFloat)(bottom - top + (TFloat)1.0F), (TFloat)0.0F);
  TFloat interS = width * height;
  TFloat Sa = (a.xmax - a.xmin + (TFloat)1) * (a.ymax - a.ymin + (TFloat)1);
  TFloat Sb = (b.xmax - b.xmin + (TFloat)1) * (b.ymax - b.ymin + (TFloat)1);
  return static_cast<float>(interS) / static_cast<float>(Sa + Sb - interS);
}

// NMS KERNEL WITH SCORE OUTPUT
// NMS KERNEL FOR SMALL BATCH SIZE
template <typename T_SCORES, typename T_PROPOSALS, typename T_ROIS,
          ROILayout_t L_ROIS, typename T_ROISCORES, int DIM, int TSIZE>
// DIM = BlockDim.x
// TSIZE = (preNmsTopN + blockSize - 1) / blockSize - 1
__global__ __launch_bounds__(DIM) void nmsKernel1(
    int* found,
    const int propSize,  // 1个batch内的proposal size = A*H*W,总的proposal size
                         // 应该乘以batch size N
    T_SCORES const* __restrict__ preNmsScores,
    Bbox<T_PROPOSALS> const* __restrict__ preNmsProposals,
    T_ROISCORES* __restrict__ afterNmsScores,
    T_ROIS* __restrict__ afterNmsProposals,
    const int preNmsTopN,  // Nms前proposal number, 在本程序中为6000
    const float nmsThres,  // merge proposals的IOU阈值门限，在本程序中为0.7
    const int afterNmsTopN)  // Nms前proposal number, 在本程序中为300
{
  __shared__ bool
      kept_boxes[TSIZE * DIM];  // DIM对应BlockDim.x，本程序中blockSize = 1024;
  // 一个thread处理一个proposal,1024个线程并行处理preNmsproposals中的1024个。总共需要处理preNmsTopN/1024次。
  int kept = 0;
  int batch_offset =
      blockIdx.x * propSize;  // 总的proposal size = N*A*H*W.
                              // 每个batch中proposal索引首地址为n*A*H*W
  int max_box_idx = batch_offset + preNmsTopN;
  int batch_offset_out = blockIdx.x * afterNmsTopN;

  int flag_idx[TSIZE];   // TSIZE = (preNmsTopN + blockSize - 1) / blockSize - 1
  int boxes_idx[TSIZE];  // TSIZE = (preNmsTopN + blockSize - 1) / blockSize - 1
  // T_SCORES cur_scores[TSIZE];
  Bbox<T_PROPOSALS>
      cur_boxes[TSIZE];  // TSIZE = (preNmsTopN + blockSize - 1) / blockSize - 1

// initialize kept_boxes
#pragma unroll
  for (int i = 0; i < TSIZE; i++) {
    boxes_idx[i] = threadIdx.x + batch_offset + DIM * i;
    flag_idx[i] = threadIdx.x +
                  DIM * i;  // flag_idx 属于[0 + BlockDim.x * 0, BlockDim.x-1
                            // + BlockDim.x * (TSIZE-1)]

    if (boxes_idx[i] < max_box_idx) {
      cur_boxes[i] = preNmsProposals[boxes_idx[i]];
      // cur_scores[i] = preNmsScores[boxes_idx[i]];
      kept_boxes[flag_idx[i]] = true;
    } else {
      kept_boxes[flag_idx[i]] = false;
      boxes_idx[i] = -1.0F;
      flag_idx[i] = -1.0F;
    }
  }

  int ref_box_idx = 0 + batch_offset;

  // remove the overlapped boxes
  while ((kept < afterNmsTopN) && (ref_box_idx < max_box_idx)) {
    Bbox<T_PROPOSALS> ref_box;
    T_SCORES ref_score;
    ref_box = preNmsProposals[ref_box_idx];
    ref_score = preNmsScores[ref_box_idx];

#pragma unroll
    for (int i = 0; i < TSIZE; i++) {
      if (boxes_idx[i] > ref_box_idx) {
        if (IoU(ref_box, cur_boxes[i]) > nmsThres) {
          kept_boxes[flag_idx[i]] = false;
        }
      } else if (boxes_idx[i] == ref_box_idx) {
        if (L_ROIS == ROILayout_t::NOT_ALIGNED) {
          int old = atomicAdd(found, 1);
          afterNmsProposals[old * 5 + 0] = blockIdx.x;
          afterNmsProposals[old * 5 + 1] = ref_box.xmin;
          afterNmsProposals[old * 5 + 2] = ref_box.ymin;
          afterNmsProposals[old * 5 + 3] = ref_box.xmax;
          afterNmsProposals[old * 5 + 4] = ref_box.ymax;
          afterNmsScores[old] = ref_score;
        }
        if (L_ROIS == ROILayout_t::ALIGNED) {
          afterNmsProposals[(batch_offset_out + kept) * 4 + 0] = ref_box.xmin;
          afterNmsProposals[(batch_offset_out + kept) * 4 + 1] = ref_box.ymin;
          afterNmsProposals[(batch_offset_out + kept) * 4 + 2] = ref_box.xmax;
          afterNmsProposals[(batch_offset_out + kept) * 4 + 3] = ref_box.ymax;
          afterNmsScores[batch_offset_out + kept] = ref_score;
        }
      }
    }
    __syncthreads();

    do {  // 遍历，跳过要合并的proposal box编号，直到
      ref_box_idx++;
    } while (!kept_boxes[ref_box_idx - batch_offset] &&
             ref_box_idx < max_box_idx);

    kept++;
  }

  if (L_ROIS == ROILayout_t::ALIGNED) {
    if (threadIdx.x == 0) {
      found[blockIdx.x] = 0;
    }
  }
}

// NMS KERNEL FOR LARGE BATCH SIZE
template <typename T_SCORES, typename T_PROPOSALS, typename T_ROIS,
          ROILayout_t L_ROIS, typename T_ROISCORES, int DIM, int TSIZE>
__global__ __launch_bounds__(DIM) void nmsKernel2(
    int* found, const int propSize, T_SCORES const* __restrict__ scores,
    Bbox<T_PROPOSALS> const* __restrict__ proposals,
    T_ROISCORES* __restrict__ filtered_scores, T_ROIS* __restrict__ filtered,
    const int preNmsTopN, const float nmsThres, const int afterNmsTopN) {
  Bbox<T_PROPOSALS> const* cProposals = proposals + blockIdx.x * propSize;
  T_SCORES const* cScores = scores + blockIdx.x * propSize;

  Bbox<T_PROPOSALS> t[TSIZE];
  T_SCORES ts[TSIZE];
  uint64_t del = 0;

  for (int i = 0; i < TSIZE; i++) {
    if (i < TSIZE - 1 || i * DIM + threadIdx.x < preNmsTopN) {
      t[i] = cProposals[i * DIM + threadIdx.x];
      ts[i] = cScores[i * DIM + threadIdx.x];
    }
  }

  __shared__ Bbox<T_PROPOSALS> last;
  __shared__ bool kept;
  __shared__ int foundBatch;
  if (threadIdx.x == 0) foundBatch = 0;

  for (int i = 0; i < TSIZE; i++) {
    for (int j = 0; j < DIM; j++) {
      int offset = i * DIM;
      int index = offset + j;
      if (index >= preNmsTopN) break;

      __syncthreads();

      if (threadIdx.x == j) {
        kept = 0 == (del & ((uint64_t)1 << i));
        last = t[i];

        if (kept) {
          if (L_ROIS == ROILayout_t::NOT_ALIGNED) {
            int old = atomicAdd(found, 1);
            filtered[old * 5 + 0] = blockIdx.x;
            filtered[old * 5 + 1] = t[i].xmin;
            filtered[old * 5 + 2] = t[i].ymin;
            filtered[old * 5 + 3] = t[i].xmax;
            filtered[old * 5 + 4] = t[i].ymax;
            filtered_scores[old] = ts[i];
          }
          if (L_ROIS == ROILayout_t::ALIGNED) {
            int cnt = blockIdx.x * afterNmsTopN + foundBatch;
            filtered[cnt * 4 + 0] = t[i].xmin;
            filtered[cnt * 4 + 1] = t[i].ymin;
            filtered[cnt * 4 + 2] = t[i].xmax;
            filtered[cnt * 4 + 3] = t[i].ymax;
            filtered_scores[cnt] = ts[i];
          }
          foundBatch++;
        }
      }

      __syncthreads();

      if (foundBatch == afterNmsTopN) {
        if (L_ROIS == ROILayout_t::ALIGNED) {
          if (threadIdx.x == 0) {
            found[blockIdx.x] = foundBatch;
          }
        }
        return;
      }

      if (kept) {
        Bbox<T_PROPOSALS> test = last;

        for (int k = 0; k < TSIZE; k++) {
          if (index < k * DIM + threadIdx.x &&
              IoU<T_PROPOSALS>(test, t[k]) > nmsThres) {
            del |= (uint64_t)1 << k;
          }
        }
      }
    }
  }

  if (L_ROIS == ROILayout_t::ALIGNED) {
    if (threadIdx.x == 0) {
      found[blockIdx.x] = 0;
    }
  }
}

template <typename T_SCORES, typename T_PROPOSALS, DLayout_t L_PROPOSALS,
          typename T_ROIS, ROILayout_t L_ROIS, typename T_ROISCORES>
frcnnStatus_t nmsLaunch(cudaStream_t stream, int* found, const int batch,
                        const int propSize, void* proposals, void* scores,
                        void* filtered, void* filteredScore,
                        const int preNmsTopN, const float nmsThres,
                        const int afterNmsTopN) {
  const int blockSize = 1024;

#define P3(tsize)                                                           \
  nmsKernel1<T_SCORES, T_PROPOSALS, T_ROIS, L_ROIS, T_ROISCORES, blockSize, \
             (tsize)>
#define P4(tsize)                                                           \
  nmsKernel2<T_SCORES, T_PROPOSALS, T_ROIS, L_ROIS, T_ROISCORES, blockSize, \
             (tsize)>

  void (*kernel[64])(int*, int, T_SCORES const*, Bbox<T_PROPOSALS> const*,
                     T_ROISCORES*, T_ROIS*, int, float, int) = {
      P3(1),  P3(2),  P3(3),  P3(4),  P3(5),  P3(6),  P3(7),  P3(8),
      P3(9),  P3(10), P3(11), P3(12), P4(13), P4(14), P4(15), P4(16),
      P4(17), P4(18), P4(19), P4(20), P4(21), P4(22), P4(23), P4(24),
      P4(25), P4(26), P4(27), P4(28), P4(29), P4(30), P4(31), P4(32),
      P4(33), P4(34), P4(35), P4(36), P4(37), P4(38), P4(39), P4(40),
      P4(41), P4(42), P4(43), P4(44), P4(45), P4(46), P4(47), P4(48),
      P4(49), P4(50), P4(51), P4(52), P4(53), P4(54), P4(55), P4(56),
      P4(57), P4(58), P4(59), P4(60), P4(61), P4(62), P4(63), P4(64)};

  if (L_ROIS == ROILayout_t::NOT_ALIGNED) {
    ASSERT_FAILURE(found != NULL);
  }
  ASSERT_FAILURE(preNmsTopN < 64 * blockSize);

  if (L_ROIS == ROILayout_t::NOT_ALIGNED)
    CUASSERT(
        cudaMemsetAsync(static_cast<void*>(found), 0, sizeof(int), stream));

  CUASSERT(cudaMemsetAsync(filtered, 0,
                           batch * afterNmsTopN * 4 * sizeof(T_ROIS), stream));

  CUASSERT(cudaMemsetAsync(filteredScore, 0,
                           batch * afterNmsTopN * 1 * sizeof(T_ROISCORES),
                           stream));

  kernel[(preNmsTopN + blockSize - 1) / blockSize -
         1]<<<batch, blockSize, 0, stream>>>(
      found, propSize, reinterpret_cast<T_SCORES*>(scores),
      reinterpret_cast<Bbox<T_PROPOSALS>*>(proposals),
      reinterpret_cast<T_ROISCORES*>(filteredScore),
      reinterpret_cast<T_ROIS*>(filtered), preNmsTopN, nmsThres, afterNmsTopN);

  CSC(cudaGetLastError(), STATUS_FAILURE);

  return STATUS_SUCCESS;
}

template <typename T_SCORES, typename T_ROIS, ROILayout_t L_ROIS,
          typename T_ROISCORES>
frcnnStatus_t nmsGpuThrust(cudaStream_t stream, const int N, const int R,
                           const int preNmsTop, const int nmsMaxOut,
                           const float iouThreshold,
                           // const float       minBoxSize,
                           // const float *     imInfo,
                           void* fgScores, const void* proposals,
                           void* workspace, void* rois, void* roiScores,
                           int* count) {
  // trtplus::CudaContextTimer<> timer;
  int8_t* vworkspace =
      alignPtr(reinterpret_cast<int8_t*>(workspace), ALIGNMENT);

  vworkspace = vworkspace + N + 1;
  vworkspace = alignPtr(vworkspace, ALIGNMENT);

  T_SCORES* scoresOut = reinterpret_cast<T_SCORES*>(vworkspace);
  vworkspace = reinterpret_cast<int8_t*>(scoresOut + N * R);
  vworkspace = alignPtr(vworkspace, ALIGNMENT);
  Bbox<T_ROIS>* proposalsOut = (Bbox<T_ROIS>*)vworkspace;
  vworkspace = reinterpret_cast<int8_t*>(proposalsOut + N * R);
  vworkspace = alignPtr(vworkspace, ALIGNMENT);
  CUASSERT(cudaMemcpyAsync(static_cast<void*>(scoresOut), fgScores,
                           N * R * sizeof(T_SCORES), cudaMemcpyDeviceToDevice,
                           stream));
  CUASSERT(cudaMemcpyAsync(static_cast<void*>(proposalsOut), proposals,
                           N * R * sizeof(Bbox<T_ROIS>),
                           cudaMemcpyDeviceToDevice, stream));
  thrust::device_ptr<T_SCORES> score_dev_p(scoresOut);
  thrust::device_ptr<Bbox<T_ROIS>> proposal_dev_p(proposalsOut);
  auto thrust_ctx = thrust::cuda::par.on(stream);
  for (int i = 0; i < N; ++i) {  // NOLINT
    thrust::stable_sort_by_key(
        thrust_ctx, score_dev_p + i * R, score_dev_p + (i + 1) * R,
        proposal_dev_p + i * R, thrust::greater<T_SCORES>());
  }

  CUASSERT(cudaGetLastError());

  frcnnStatus_t error =
      nmsLaunch<T_SCORES, T_ROIS, DLayout_t::NC4HW, T_ROIS, L_ROIS,
                T_ROISCORES>(stream, count, N, R, proposalsOut, scoresOut, rois,
                             roiScores, preNmsTop, iouThreshold, nmsMaxOut);

  CUASSERT(cudaGetLastError());

  // trtplus::CudaContextTimer<> timer;
  // Generate offsets
  // std::cout << "setOffset time " << timer.report()/1000.0 << std::endl;

  if (error != STATUS_SUCCESS) {
    return error;
  }

  return STATUS_SUCCESS;
}

template <typename T_SCORES, typename T_ROIS, ROILayout_t L_ROIS,
          typename T_ROISCORES>
frcnnStatus_t nmsGpuCub(cudaStream_t stream, const int N, const int R,
                        const int preNmsTop, const int nmsMaxOut,
                        const float iouThreshold, void* fgScores,
                        const void* proposals, void* workspace, void* rois,
                        void* roiScores, int* count) {
  T_SCORES* scoresOut = reinterpret_cast<T_SCORES*>(workspace);
  Bbox<T_ROIS>* proposalsOut = reinterpret_cast<Bbox<T_ROIS>*>(nextWorkspacePtr(
      reinterpret_cast<int8_t*>(scoresOut), N * R * sizeof(T_SCORES)));
  int* d_offsets = reinterpret_cast<int*>(nextWorkspacePtr(
      reinterpret_cast<int8_t*>(proposalsOut), N * R * sizeof(Bbox<T_ROIS>)));
  void* d_temp_storage = reinterpret_cast<void*>(nextWorkspacePtr(
      reinterpret_cast<int8_t*>(d_offsets), (N + 1) * sizeof(int)));

  setUniformOffsets(stream, N, R, d_offsets);

  size_t temp_storage_bytes =
      cubSortPairsWorkspaceSize<T_SCORES, Bbox<T_ROIS>>(N * R, N);
  cub::DeviceSegmentedRadixSort::SortPairsDescending(
      d_temp_storage, temp_storage_bytes, reinterpret_cast<T_SCORES*>(fgScores),
      scoresOut, reinterpret_cast<Bbox<T_ROIS>*>(const_cast<void*>(proposals)),
      proposalsOut, N * R, N, d_offsets, d_offsets + 1, 0, 8 * sizeof(T_SCORES),
      stream);

  CUASSERT(cudaGetLastError());

  frcnnStatus_t error =
      nmsLaunch<T_SCORES, T_ROIS, DLayout_t::NC4HW, T_ROIS, L_ROIS,
                T_ROISCORES>(stream, count, N, R, proposalsOut, scoresOut, rois,
                             roiScores, preNmsTop, iouThreshold, nmsMaxOut);

  CUASSERT(cudaGetLastError());

  if (error != STATUS_SUCCESS) {
    return error;
  }

  return STATUS_SUCCESS;
}

typedef frcnnStatus_t (*nmsOutputScoreFun)(cudaStream_t,
                                           const int,    // N
                                           const int,    // R
                                           const int,    // preNmsTop
                                           const int,    // nmsMaxOut
                                           const float,  // iouThreshold
                                           // const float,       // minBoxSize
                                           // const float *,     // imInfo
                                           void*,        // fgScores
                                           const void*,  // proposals,
                                           void*,        // workspace,
                                           void*,        // rois
                                           void*,        // rois score
                                           int*);        // count
struct nmsOutputScoreLaunchConfig {
  DType_t t_fgScores;
  DLayout_t l_fgScores;
  DType_t t_proposals;
  DLayout_t l_proposals;
  DType_t t_rois;
  ROILayout_t l_rois;
  DType_t t_roiScores;
  DLayout_t l_roiScores;
  SortType_t sort_type;
  nmsOutputScoreFun function;  // NOLINT

  nmsOutputScoreLaunchConfig(DType_t t_fgScores, DLayout_t l_fgScores,
                             DType_t t_proposals, DLayout_t l_proposals,
                             DType_t t_rois, ROILayout_t l_rois,
                             DType_t t_roiScores, DLayout_t l_roiScores,
                             SortType_t sort_type, nmsOutputScoreFun function)
      : t_fgScores(t_fgScores),
        l_fgScores(l_fgScores),
        t_proposals(t_proposals),
        l_proposals(l_proposals),
        t_rois(t_rois),
        l_rois(l_rois),
        t_roiScores(t_roiScores),
        l_roiScores(l_roiScores),
        sort_type(sort_type),
        function(function) {}

  nmsOutputScoreLaunchConfig(DType_t t_fgScores, DLayout_t l_fgScores,
                             DType_t t_proposals, DLayout_t l_proposals,
                             DType_t t_rois, ROILayout_t l_rois,
                             DType_t t_roiScores, DLayout_t l_roiScores,
                             SortType_t sort_type)
      : t_fgScores(t_fgScores),
        l_fgScores(l_fgScores),
        t_proposals(t_proposals),
        l_proposals(l_proposals),
        t_rois(t_rois),
        l_rois(l_rois),
        t_roiScores(t_roiScores),
        l_roiScores(l_roiScores),
        sort_type(sort_type) {}

  bool operator==(const nmsOutputScoreLaunchConfig& other) const {
    return (t_fgScores == other.t_fgScores) &&
           (l_fgScores == other.l_fgScores) &&
           (t_proposals == other.t_proposals) &&
           (l_proposals == other.l_proposals) && (t_rois == other.t_rois) &&
           (l_rois == other.l_rois) && (t_roiScores == other.t_roiScores) &&
           (l_roiScores == other.l_roiScores) && (sort_type == other.sort_type);
  }
};

static std::vector<nmsOutputScoreLaunchConfig> nmsOutputScoreLCVec;
#define FLOAT32 nvinfer1::DataType::kFLOAT
bool initNmsOutputScoreLC_init() noexcept {
  nmsOutputScoreLCVec.reserve(3);
  nmsOutputScoreLCVec.push_back(nmsOutputScoreLaunchConfig(
      FLOAT32, DLayout_t::NCHW, FLOAT32, DLayout_t::NC4HW, FLOAT32,
      ROILayout_t::NOT_ALIGNED, FLOAT32, DLayout_t::NCHW, SortType_t::THRUST,
      nmsGpuThrust<float, float, ROILayout_t::NOT_ALIGNED, float>));
  nmsOutputScoreLCVec.push_back(nmsOutputScoreLaunchConfig(
      FLOAT32, DLayout_t::NCHW, FLOAT32, DLayout_t::NC4HW, FLOAT32,
      ROILayout_t::ALIGNED, FLOAT32, DLayout_t::NCHW, SortType_t::THRUST,
      nmsGpuThrust<float, float, ROILayout_t::ALIGNED, float>));
  nmsOutputScoreLCVec.push_back(nmsOutputScoreLaunchConfig(
      FLOAT32, DLayout_t::NCHW, FLOAT32, DLayout_t::NC4HW, FLOAT32,
      ROILayout_t::ALIGNED, FLOAT32, DLayout_t::NCHW, SortType_t::CUB,
      nmsGpuCub<float, float, ROILayout_t::ALIGNED, float>));
  return true;
}

static bool initializedNmsOutputScoreLC = initNmsOutputScoreLC_init();

frcnnStatus_t nms(cudaStream_t stream, const int N, const int R,
                  const int preNmsTop, const int nmsMaxOut,
                  const float iouThreshold, const DType_t t_fgScores,
                  const DLayout_t l_fgScores, void* fgScores,
                  const DType_t t_proposals, const DLayout_t l_proposals,
                  const void* proposals, void* workspace, const DType_t t_rois,
                  const ROILayout_t l_rois, void* rois,
                  const DType_t t_roiScores, const DLayout_t l_roiScores,
                  const SortType_t sort_type, void* roiScores, int* count) {
  if (!initializedNmsOutputScoreLC) {
    return STATUS_NOT_INITIALIZED;
  }
  nmsOutputScoreLaunchConfig lc(t_fgScores, l_fgScores, t_proposals,
                                l_proposals, t_rois, l_rois, t_roiScores,
                                l_roiScores, sort_type);
  for (unsigned i = 0; i < nmsOutputScoreLCVec.size(); i++) {  // NOLINT
    if (nmsOutputScoreLCVec[i] == lc) {
      return nmsOutputScoreLCVec[i].function(stream, N, R, preNmsTop, nmsMaxOut,
                                             iouThreshold, fgScores, proposals,
                                             workspace, rois, roiScores, count);
    }
  }
  return STATUS_BAD_PARAM;
}
// NOLINTEND
