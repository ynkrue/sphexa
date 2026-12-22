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

#pragma once

#include <cstdint>

#include "cstone/cuda/nvshmem.hpp"
#include "cstone/execution.hpp"

namespace cstone
{

template<class Exec>
struct SweepLists;

/*! @brief exchanges the nodes of one round with direct stores between the GPUs of a node
 *
 * @param[in]    round         a round of @p lists with peers on the same node only
 * @param[inout] globParts     values of all global nodes as 32-bit parts
 * @param[in]    partsPerNode  number of 32-bit parts per node
 * @param[in]    buffer        prepared for this sweep with the size of @p globParts
 *
 * A rank receives each node at most once per sweep, so all rounds share the buffer, which is indexed like globParts.
 */
extern void regionExchangeGpu(execution::Gpu exec, const SweepLists<execution::Gpu>& lists, int round,
                              uint32_t* globParts, int partsPerNode, const LLBuffer& buffer);

} // namespace cstone
