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

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <nvshmem.h>
#include <nvshmemx.h>

#include "cstone/cuda/errorcheck.cuh"
#include "nvshmem.hpp"

namespace cstone
{

NvshmemScope::NvshmemScope(MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);
    // key = rank, so the PE order follows the rank order
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm_);

    // NVSHMEM needs the device of each rank set before init
    int nodeRank, numDevices;
    MPI_Comm_rank(nodeComm_, &nodeRank);
    checkGpuErrors(cudaGetDeviceCount(&numDevices));
    checkGpuErrors(cudaSetDevice(nodeRank % numDevices));

    // The proxy thread of NVSHMEM polls and takes a core from the OpenMP threads.
    setenv("NVSHMEM_REMOTE_TRANSPORT", "none", 1);
    setenv("NVSHMEM_DISABLE_LOCAL_ONLY_PROXY", "true", 1);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_mpi_comm_args(&nodeComm_, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    if (nvshmemx_init_status() < NVSHMEM_STATUS_IS_INITIALIZED)
    {
        throw std::runtime_error("NVSHMEM initialization failed");
    }
}

NvshmemScope::~NvshmemScope()
{
    nvshmem_finalize();
    MPI_Comm_free(&nodeComm_);
}

int nvshmemRegionSize(MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    bool initialized = nvshmemx_init_status() >= NVSHMEM_STATUS_IS_INITIALIZED;
    int  numPes      = initialized ? nvshmem_n_pes() : 1;
    int  consecutive = initialized && (rank - nvshmem_my_pe()) % numPes == 0;

    // min of consecutive, min of numPes, min of -numPes (negated max)
    int local[3] = {consecutive, numPes, -numPes};
    int global[3];
    MPI_Allreduce(local, global, 3, MPI_INT, MPI_MIN, comm);

    bool uniform = global[0] == 1 && global[1] == -global[2];
    if (!uniform && rank == 0)
    {
        fprintf(stderr, "NVSHMEM regions not uniform or not consecutive in rank, falling back to region size 1\n");
    }
    return uniform ? numPes : 1;
}

void prepareLL(LLBuffer& buffer, std::size_t size)
{
    ++buffer.flag;
    if (size <= buffer.size) { return; }

    if (buffer.data) { nvshmem_free(buffer.data); }
    buffer.size = size + size / 4;
    buffer.data = static_cast<uint64_t*>(nvshmem_calloc(buffer.size, sizeof(uint64_t)));
    if (!buffer.data) { throw std::runtime_error("NVSHMEM heap is too small, set NVSHMEM_SYMMETRIC_SIZE"); }
    buffer.peers.resize(nvshmem_n_pes());
    for (int pe = 0; pe < int(buffer.peers.size()); ++pe)
    {
        buffer.peers[pe] = static_cast<uint64_t*>(nvshmem_ptr(buffer.data, pe));
    }
    // a peer must not store into the buffer before it is zeroed
    checkGpuErrors(cudaDeviceSynchronize());
    nvshmem_barrier_all();
}

} // namespace cstone
