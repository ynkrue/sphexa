/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief NVSHMEM initialization on the ranks of one node and flagged stores between their GPUs
 */

#pragma once

#include <cstdint>
#include <mpi.h>

#include "cstone/cuda/annotation.hpp"

namespace cstone
{

/*! @brief initializes NVSHMEM on the node communicator of @p comm and finalizes it on destruction
 *
 * Must be destroyed before MPI_Finalize.
 */
class NvshmemScope
{
public:
    /*! @brief split the node communicator and initialize NVSHMEM on it
     *
     * @param[in] comm  communicator whose ranks are grouped by node
     */
    explicit NvshmemScope(MPI_Comm comm);

    //! @brief finalize NVSHMEM and free the node communicator
    ~NvshmemScope();

    NvshmemScope(const NvshmemScope&)            = delete;
    NvshmemScope& operator=(const NvshmemScope&) = delete;

private:
    MPI_Comm nodeComm_;
};

/*! @brief number of ranks per region for the global sweep
 *
 * Collective over @p comm. Returns the number of NVSHMEM PEs if every node has the same number
 * of PEs and its ranks are consecutive in @p comm, otherwise 1.
 *
 * @param[in] comm  communicator the NvshmemScope was constructed with
 */
int nvshmemRegionSize(MPI_Comm comm);

/*! @brief stores 32 bits of data together with a flag, for the memory of a peer GPU or the own one
 *
 * The flag is in the upper 32 bits. An aligned 8-byte store is a single access, so data and flag arrive together.
 */
HOST_DEVICE_FUN inline void storeLL(uint64_t* dest, uint32_t data, uint32_t flag)
{
    *reinterpret_cast<volatile uint64_t*>(dest) = uint64_t(flag) << 32 | data;
}

//! @brief waits until the flag of a storeLL has arrived and returns its data
HOST_DEVICE_FUN inline uint32_t waitLL(const uint64_t* src, uint32_t flag)
{
    uint64_t packed;
    do
    {
        packed = *reinterpret_cast<const volatile uint64_t*>(src);
    } while (uint32_t(packed >> 32) != flag);
    return uint32_t(packed);
}

} // namespace cstone
