/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief NVSHMEM initialization on the ranks of one node
 */

#pragma once

#include <mpi.h>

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

} // namespace cstone
