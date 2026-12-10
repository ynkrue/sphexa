/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Point-to-point global exchange with a k-ary butterfly relay
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <cassert>
#include <span>
#include <type_traits>
#include <vector>
#include <mpi.h>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/domain/domaindecomp.hpp"
#include "cstone/primitives/mpi_cuda.cuh"
#include "cstone/primitives/mpi_wrappers.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/sfc/common.hpp"
#include "cstone/tree/octree.hpp"

namespace cstone
{

/*! @brief sweep lists, the node indices on exec's memory, the offsets on the host
 *
 * The send and recv offsets map each message to its contiguous set of nodes.
 * The round offsets are indexed by round and point to its messages,
 * or to its nodes for the compute list.
 */
template<class Exec>
struct SweepLists
{
    template<class V>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<V>, std::vector<V>>;

    std::vector<int>           sendPeers, recvPeers;
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets;
    std::vector<TreeNodeIndex> sendRoundOffsets, recvRoundOffsets, computeRoundOffsets;
    AccVector<TreeNodeIndex>   sendIdx, recvIdx, computeIdx;
};

//! @brief adds one compute-only round per node level in node span
template<class Exec, class KeyType>
void addRounds(OctreeView<const KeyType> tree, std::span<const TreeNodeIndex> nodes, SweepLists<Exec>& lists,
               std::vector<TreeNodeIndex>& computeIdx)
{
    auto        level = [&](std::size_t k) { return decodePrefixLength(tree.prefixes[nodes[k]]); };
    std::size_t k     = 0;
    do
    {
        // group by level to enforce the child-parent dependencies of the upsweep
        for (std::size_t begin = k; k < nodes.size() && level(k) == level(begin); ++k)
        {
            computeIdx.push_back(nodes[k]);
        }
        lists.sendRoundOffsets.push_back(lists.sendPeers.size());
        lists.recvRoundOffsets.push_back(lists.recvPeers.size());
        lists.computeRoundOffsets.push_back(computeIdx.size());
    } while (k < nodes.size());
}

/*! @brief Build a round based k-ary butterfly relay from the global nodes requested by this rank.
 *
 * @param[in]  tree     fully linked global octree, on the host
 * @param[in]  targets  global node indices requested by this rank
 * @param[out] lists    sweep lists, reuses the capacity of the previous lists
 *
 * Each round groups up to eight ranks, or a larger prime factor of the rank count.
 * Walk the sweep rounds backwards. In a previous round either a peer owns the node
 * and sends it or the node must be computed here. Requests received from peers
 * become sends in the sweep.
 */
template<class Exec, class KeyType>
void createSweepLists(Exec, OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                      std::span<const TreeNodeIndex> targets, SweepLists<Exec>& lists, MPI_Comm comm)
{
    int rank, numRanks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &numRanks);
    constexpr int mpiTag = static_cast<int>(P2pTags::globalExchange) + 1;

    struct Round
    {
        int                                     stride, myPos;
        std::vector<std::vector<TreeNodeIndex>> send, recv;
        std::vector<TreeNodeIndex>              compute;
    };

    std::vector<Round>         rounds;
    std::vector<TreeNodeIndex> needed(targets.begin(), targets.end()), nextNeeded, children;
    std::sort(needed.begin(), needed.end());
    int span = numRanks;
    while (true)
    {
        // largest divisor of span up to 8, else the smallest prime factor
        int numSubspans = std::min(span, 8);
        while (span % numSubspans != 0)
        {
            --numSubspans;
        }
        if (span > 1 && numSubspans == 1)
        {
            for (numSubspans = 9; span % numSubspans != 0;)
            {
                ++numSubspans;
            }
        }
        int   stride    = span / numSubspans;
        int   firstRank = rank - rank % span;
        int   myPos     = (rank - firstRank) / stride;
        auto& round     = rounds.emplace_back(Round{stride, myPos, {}, {}, {}});
        round.send.resize(numSubspans);
        round.recv.resize(numSubspans);

        // Merge the two index sorted (level, sfc) streams of nodes and children.
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        nextNeeded.clear();
        children.clear();
        std::size_t i = 0, j = 0;
        while (i < needed.size() || j < children.size())
        {
            auto fromNeeded   = i < needed.size() ? needed[i] : tree.numNodes;
            auto fromChildren = j < children.size() ? children[j] : tree.numNodes;
            auto node         = std::min(fromNeeded, fromChildren);
            if (node == fromNeeded) { ++i; }
            if (node == fromChildren) { ++j; }
            TreeNodeIndex firstChild = tree.childOffsets[node];
            auto [keyStart, keyEnd]  = decodePlaceholderBit2K(tree.prefixes[node]);
            assert(assignment[firstRank] <= keyStart);
            assert(keyEnd <= assignment[firstRank + span]);
            if (span > 1)
            {
                int peerPos = 0;
                while (peerPos + 1 < numSubspans && assignment[firstRank + (peerPos + 1) * stride] <= keyStart)
                {
                    ++peerPos;
                }
                if (keyEnd <= assignment[firstRank + (peerPos + 1) * stride])
                {
                    if (peerPos == myPos) { nextNeeded.push_back(node); }
                    else
                    {
                        round.recv[peerPos].push_back(node);
                    }
                    continue;
                }
            }
            if (firstChild)
            {
                round.compute.push_back(node);
                for (int c = 0; c < 8; ++c)
                {
                    children.push_back(firstChild + c);
                }
            }
        }
        std::reverse(round.compute.begin(), round.compute.end());
        if (span == 1) { break; } // the last round is local, no requests to exchange

        // one request list per peer
        std::vector<MPI_Request> mpiRequests;
        for (int peerPos = 0; peerPos < numSubspans; ++peerPos)
        {
            if (peerPos == myPos) { continue; }
            int peer = rank + (peerPos - myPos) * stride;
            mpiSendAsync(round.recv[peerPos].data(), round.recv[peerPos].size(), peer, mpiTag, mpiRequests, comm);
        }
        // Merge each received request into the sorted next needed nodes
        for (int peerPos = 0; peerPos < numSubspans; ++peerPos)
        {
            if (peerPos == myPos) { continue; }
            int        peer = rank + (peerPos - myPos) * stride;
            MPI_Status status;
            MPI_Probe(peer, mpiTag, comm, &status);
            int count;
            mpiGetCount<TreeNodeIndex>(&status, &count);
            auto& request = round.send[peerPos];
            request.resize(count);
            mpiRecvSync(request.data(), count, peer, mpiTag, MPI_STATUS_IGNORE, comm);
            nextNeeded.insert(nextNeeded.end(), request.begin(), request.end());
            std::inplace_merge(nextNeeded.begin(), nextNeeded.end() - count, nextNeeded.end());
        }
        MPI_Waitall(int(mpiRequests.size()), mpiRequests.data(), MPI_STATUSES_IGNORE);
        needed.swap(nextNeeded);
        span = stride;
    }

    // build the lists for the sweep
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendPeers.clear();
    lists.recvPeers.clear();
    lists.sendOffsets = lists.recvOffsets = {0};
    lists.sendRoundOffsets = lists.recvRoundOffsets = lists.computeRoundOffsets = {0};
    for (auto it = rounds.rbegin(); it != rounds.rend(); ++it)
    {
        for (int peerPos = 0; peerPos < int(it->send.size()); ++peerPos)
        {
            int peer = rank + (peerPos - it->myPos) * it->stride;
            if (!it->send[peerPos].empty())
            {
                lists.sendPeers.push_back(peer);
                sendIdx.insert(sendIdx.end(), it->send[peerPos].begin(), it->send[peerPos].end());
                lists.sendOffsets.push_back(sendIdx.size());
            }
            if (!it->recv[peerPos].empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), it->recv[peerPos].begin(), it->recv[peerPos].end());
                lists.recvOffsets.push_back(recvIdx.size());
            }
        }
        addRounds(tree, it->compute, lists, computeIdx);
    }
    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
}

/*! @brief exchange and compute the global nodes of this rank round by round
 *
 * @param[inout] globQ         values of all global nodes, own leaves already set
 * @param[in]    upsweepNodes  computes nodes from their children
 *
 * Each round sends its messages, receives its messages and computes its nodes.
 * The local rounds only compute.
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, MPI_Comm comm)
{
    assert(sendBuf.size() >= lists.sendIdx.size());
    assert(recvBuf.size() >= lists.recvIdx.size());
    constexpr int mpiTag = static_cast<int>(P2pTags::globalExchange);

    // without GPU-aware MPI the messages go through host buffers
    constexpr bool stage = execution::HaveGpu<Exec>{} && !useGpuDirect;
    std::vector<Q, util::DefaultInitAdaptor<Q>> sendHost(stage ? sendBuf.size() : 0);
    std::vector<Q, util::DefaultInitAdaptor<Q>> recvHost(stage ? recvBuf.size() : 0);
    Q* sendMpi = stage ? sendHost.data() : sendBuf.data();
    Q* recvMpi = stage ? recvHost.data() : recvBuf.data();

    std::span<const TreeNodeIndex> sendIdx(rawPtr(lists.sendIdx), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(rawPtr(lists.recvIdx), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(rawPtr(lists.computeIdx), lists.computeIdx.size());
    int                            numRounds = int(lists.sendRoundOffsets.size()) - 1;

    // post all receives first
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = 0; m < lists.recvPeers.size(); ++m)
    {
        mpiRecvAsync(recvMpi + lists.recvOffsets[m], lists.recvOffsets[m + 1] - lists.recvOffsets[m],
                     lists.recvPeers[m], mpiTag, recvRequests, comm);
    }

    for (int round = 0; round < numRounds; ++round)
    {
        // the messages of a round are contiguous
        TreeNodeIndex sendFirst = lists.sendRoundOffsets[round], sendLast = lists.sendRoundOffsets[round + 1];
        if (sendFirst != sendLast)
        {
            TreeNodeIndex first = lists.sendOffsets[sendFirst];
            TreeNodeIndex count = lists.sendOffsets[sendLast] - first;
            gather(exec, sendIdx.subspan(first, count), globQ.data(), sendBuf.data() + first);
            if constexpr (stage) { memcpyD2HAsync(exec, sendBuf.data() + first, count, sendMpi + first); }
            if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
            for (TreeNodeIndex m = sendFirst; m < sendLast; ++m)
            {
                mpiSendAsync(sendMpi + lists.sendOffsets[m], lists.sendOffsets[m + 1] - lists.sendOffsets[m],
                             lists.sendPeers[m], mpiTag, sendRequests, comm);
            }
        }

        TreeNodeIndex recvFirst = lists.recvRoundOffsets[round], recvLast = lists.recvRoundOffsets[round + 1];
        if (recvFirst != recvLast)
        {
            TreeNodeIndex first = lists.recvOffsets[recvFirst];
            TreeNodeIndex count = lists.recvOffsets[recvLast] - first;
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            if constexpr (stage) { memcpyH2DAsync(exec, recvMpi + first, count, recvBuf.data() + first); }
            scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data());
        }

        TreeNodeIndex first = lists.computeRoundOffsets[round];
        TreeNodeIndex count = lists.computeRoundOffsets[round + 1] - first;
        upsweepNodes(computeIdx.subspan(first, count), globQ.data());
    }

    // Finish device access before the next sweep reuses the buffers.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace cstone
