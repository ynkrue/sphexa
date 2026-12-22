/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Exchange between the GPUs of a node for the global sweep
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#include <algorithm>
#include <stdexcept>
#include <nvshmem_host.h>

#include "cstone/cuda/errorcheck.cuh"
#include "cstone/cuda/gpu_config.cuh"
#include "cstone/focus/exchange_global.hpp"
#include "cstone/primitives/math.hpp"
#include "region_exchange_gpu.h"

namespace cstone
{

//! @brief upper bound of peers per round, the kernel gets them by value because the offsets are on the host
constexpr int maxRegionPeers = 8;

//! @brief the nodes to store for each peer and the buffers of the peers
struct RegionStores
{
    int                  numPeers;
    const TreeNodeIndex* nodes[maxRegionPeers];
    TreeNodeIndex        numNodes[maxRegionPeers];
    uint64_t*            peerBuffer[maxRegionPeers];
};

//! @brief stores the nodes for all peers, then waits for the own ones
__global__ void regionExchangeKernel(RegionStores stores, const TreeNodeIndex* waitNodes, TreeNodeIndex numWait,
                                     uint32_t* globParts, int partsPerNode, const uint64_t* buffer, uint32_t flag)
{
    std::size_t tid    = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = std::size_t(gridDim.x) * blockDim.x;

    for (int peer = 0; peer < stores.numPeers; ++peer)
    {
        for (std::size_t i = tid; i < std::size_t(stores.numNodes[peer]) * partsPerNode; i += stride)
        {
            std::size_t part = std::size_t(stores.nodes[peer][i / partsPerNode]) * partsPerNode + i % partsPerNode;
            storeLL(stores.peerBuffer[peer] + part, globParts[part], flag);
        }
    }

    for (std::size_t i = tid; i < std::size_t(numWait) * partsPerNode; i += stride)
    {
        std::size_t part = std::size_t(waitNodes[i / partsPerNode]) * partsPerNode + i % partsPerNode;
        globParts[part]  = waitLL(buffer + part, flag);
    }
}

//! @brief number of blocks of the kernel that are resident at once
static int residentBlocks(int numThreads)
{
    int blocksPerSm;
    checkGpuErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, regionExchangeKernel, numThreads, 0));
    return GpuConfig::smCount * blocksPerSm;
}

void regionExchangeGpu(execution::Gpu exec, const SweepLists<execution::Gpu>& lists, int round, uint32_t* globParts,
                       int partsPerNode, const LLBuffer& buffer)
{
    constexpr int    numThreads = 256;
    static const int maxBlocks  = residentBlocks(numThreads);

    TreeNodeIndex recvFirst = lists.recvOffsets[lists.recvRoundOffsets[round]];
    TreeNodeIndex numWait   = lists.recvOffsets[lists.recvRoundOffsets[round + 1]] - recvFirst;
    TreeNodeIndex maxNodes  = numWait;

    RegionStores  stores{};
    TreeNodeIndex sendFirst = lists.sendRoundOffsets[round];
    stores.numPeers         = lists.sendRoundOffsets[round + 1] - sendFirst;
    if (stores.numPeers > maxRegionPeers) { throw std::runtime_error("too many peers in a region round"); }
    for (int peer = 0; peer < stores.numPeers; ++peer)
    {
        TreeNodeIndex m         = sendFirst + peer;
        int           pe        = lists.sendPeers[m] % nvshmem_n_pes(); // the ranks of a node are consecutive
        stores.nodes[peer]      = rawPtr(lists.sendIdx) + lists.sendOffsets[m];
        stores.numNodes[peer]   = lists.sendOffsets[m + 1] - lists.sendOffsets[m];
        stores.peerBuffer[peer] = static_cast<uint64_t*>(nvshmem_ptr(buffer.data, pe));
        maxNodes                = std::max(maxNodes, stores.numNodes[peer]);
    }
    if (maxNodes == 0) { return; }

    // a cooperative launch that it never holds back the stores for the peers
    unsigned numBlocks = std::min<std::size_t>(iceil(std::size_t(maxNodes) * partsPerNode, numThreads), maxBlocks);
    cudaLaunchAttribute cooperative;
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{numBlocks, numThreads, 0, exec, &cooperative, 1};
    checkGpuErrors(cudaLaunchKernelEx(&config, regionExchangeKernel, stores, rawPtr(lists.recvIdx) + recvFirst, numWait,
                                      globParts, partsPerNode, buffer.data, buffer.flag));
}

} // namespace cstone
