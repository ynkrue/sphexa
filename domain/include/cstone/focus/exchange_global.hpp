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
#include <deque>
#include <span>
#include <type_traits>
#include <vector>
#include <mpi.h>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/domain/domaindecomp.hpp"
#include "cstone/focus/region_exchange_gpu.h"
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
 * A region flag marks a round whose messages are handled by the region exchange.
 */
template<class Exec>
struct SweepLists
{
    template<class V>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<V>, std::vector<V>>;

    std::vector<int>           sendPeers, recvPeers;
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets;
    std::vector<TreeNodeIndex> sendRoundOffsets, recvRoundOffsets, computeRoundOffsets;
    std::vector<char>          regionFlags;
    AccVector<TreeNodeIndex>   sendIdx, recvIdx, computeIdx;
};

//! @brief closes one setup round in sweep order and splits compute nodes by tree level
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

/*! @brief adds all lists to nodes, keeping them sorted and unique
 *
 * @param[inout] nodes    sorted and unique
 * @param[in]    lists    each sorted and unique
 * @param[inout] scratch  work space, keeps capacity between calls
 */
inline void mergeLists(std::vector<TreeNodeIndex>& nodes, const std::vector<std::vector<TreeNodeIndex>>& lists,
                       std::vector<TreeNodeIndex>& scratch)
{
    for (const auto& list : lists)
    {
        scratch.resize(nodes.size() + list.size());
        auto end = std::set_union(nodes.begin(), nodes.end(), list.begin(), list.end(), scratch.begin());
        scratch.resize(end - scratch.begin());
        nodes.swap(scratch);
    }
}

//! @brief sends one list to each peer (even if empty), and receives one list from each peer
inline void exchangeLists(const std::vector<int>& peers, const std::vector<std::vector<TreeNodeIndex>>& sendLists,
                          std::vector<std::vector<TreeNodeIndex>>& recvLists, int tag, MPI_Comm comm)
{
    std::vector<MPI_Request> mpiRequests;
    for (std::size_t k = 0; k < peers.size(); ++k)
    {
        mpiSendAsync(sendLists[k].data(), sendLists[k].size(), peers[k], tag, mpiRequests, comm);
    }
    recvLists.resize(peers.size());
    // receive async in arrival order
    std::vector<char> received(peers.size(), 0);
    for (std::size_t numReceived = 0; numReceived < peers.size();)
    {
        for (std::size_t k = 0; k < peers.size(); ++k)
        {
            int        arrived = 0;
            MPI_Status status;
            if (!received[k]) { MPI_Iprobe(peers[k], tag, comm, &arrived, &status); }
            if (!arrived) { continue; }
            int count;
            mpiGetCount<TreeNodeIndex>(&status, &count);
            recvLists[k].resize(count);
            mpiRecvSync(recvLists[k].data(), count, peers[k], tag, MPI_STATUS_IGNORE, comm);
            received[k] = 1;
            ++numReceived;
        }
    }
    MPI_Waitall(int(mpiRequests.size()), mpiRequests.data(), MPI_STATUSES_IGNORE);
}

/*! @brief Build a round based k-ary butterfly relay from the global nodes requested by this rank.
 *
 * @param[in]  tree             fully linked global octree, on the host
 * @param[in]  targets          global node indices requested by this rank
 * @param[out] lists            sweep lists for send, recv and compute
 * @param[in]  regionSize       ranks per region, the ranks of a region are consecutive
 *
 * Builds the lists backwards from targets, grouping ranks into rounds of up to 8 groups, or of up to
 * 8 * regionSize regions when aggregating per region, so each rank has up to about 8 partners per round.
 * A node must either be requested from a owner or computed locally. Requests received during setup 
 * become sends during the sweep. Optionally, requests can be aggregated per region (e.g. over
 * faster network layers). Ranks first combine and deduplicate requests within each region. They
 * then exchange the requested nodes between distinct regions, with each exchange serving all ranks
 * in the region.
 */
template<class Exec, class KeyType>
void createSweepLists(Exec, OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                      std::span<const TreeNodeIndex> targets, SweepLists<Exec>& lists, MPI_Comm comm, int regionSize = 1)
{
    int rank, numRanks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &numRanks);
    assert(numRanks % regionSize == 0);
    constexpr int mpiTag = static_cast<int>(P2pTags::globalExchange) + 1;

    struct Round
    {
        std::vector<int>                        peers;
        std::vector<std::vector<TreeNodeIndex>> send, recv;
        std::vector<TreeNodeIndex>              compute;
        char                                    regionFlag = 0;
    };

    std::deque<Round>          rounds; // keeps references valid when the exchange round is added
    std::vector<TreeNodeIndex> needed(targets.begin(), targets.end()), nextNeeded, children, scratch;

    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
    int groupSize = numRanks;
    while (true)
    {
        bool aggregated     = regionSize > 1 && groupSize > regionSize;
        int  regionsInGroup = aggregated ? groupSize / regionSize : groupSize;
        int  maxNumGroups   = aggregated ? 8 * regionSize : 8;
        // largest divisor of regionsInGroup up to maxNumGroups, else the smallest factor above it
        int numGroups = std::min(regionsInGroup, maxNumGroups);
        while (regionsInGroup % numGroups != 0)
        {
            --numGroups;
        }
        if (regionsInGroup > 1 && numGroups == 1)
        {
            for (numGroups = maxNumGroups + 1; regionsInGroup % numGroups != 0;)
            {
                ++numGroups;
            }
        }
        int  stride     = groupSize / numGroups;
        int  groupStart = rank - rank % groupSize;
        int  myIndex    = (rank - groupStart) / stride;
        auto peerRank   = [&](int peerIndex) { return rank + (peerIndex - myIndex) * stride; };

        std::vector<KeyType> subgroupKeys(numGroups + 1);
        for (int k = 0; k <= numGroups; ++k)
        {
            subgroupKeys[k] = assignment[groupStart + k * stride];
        }
        auto subgroupOf = [&](KeyType keyStart)
        {
            return int(std::upper_bound(subgroupKeys.begin(), subgroupKeys.end(), keyStart) - subgroupKeys.begin()) - 1;
        };
        auto& round = rounds.emplace_back();
        // Rounds that stay in one region, including the intra-region phase of an aggregated round.
        round.regionFlag = regionSize > 1 && groupSize > 1;
        
        std::vector<std::vector<TreeNodeIndex>> requests(numGroups), toLocalRank(aggregated ? regionSize : 0);
        // Merge the two index sorted (level, sfc) streams of nodes and children.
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
            assert(assignment[groupStart] <= keyStart);
            assert(keyEnd <= assignment[groupStart + groupSize]);
            if (groupSize > 1)
            {
                int peerIndex = subgroupOf(keyStart);
                if (keyEnd <= subgroupKeys[peerIndex + 1])
                {
                    if (peerIndex == myIndex) { nextNeeded.push_back(node); }
                    else
                    {
                        (aggregated ? toLocalRank[peerIndex % regionSize] : requests[peerIndex]).push_back(node);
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
        if (groupSize == 1) { break; } // the last round is local, no requests to exchange

        int localRank = rank % regionSize;
        if (aggregated)
        {
            // Intra-region round where local rank j % regionSize collects the requests of the region to subgroup j.
            auto handled = std::move(toLocalRank[localRank]);
            toLocalRank.erase(toLocalRank.begin() + localRank);
            for (int peerLocalRank = 0; peerLocalRank < regionSize; ++peerLocalRank)
            {
                if (peerLocalRank != localRank) { round.peers.push_back(rank - localRank + peerLocalRank); }
            }
            exchangeLists(round.peers, toLocalRank, round.send, mpiTag, comm);
            round.recv = std::move(toLocalRank);

            // The requests are those of the whole region to the subgroups this rank handles.
            mergeLists(handled, round.send, scratch);
            for (auto node : handled)
            {
                requests[subgroupOf(decodePlaceholderBit(tree.prefixes[node]))].push_back(node);
            }
        }

        // Exchange the requests with the partners.
        auto& exchange = aggregated ? rounds.emplace_back() : rounds.back();
        for (int peerIndex = 0; peerIndex < numGroups; ++peerIndex)
        {
            if (peerIndex == myIndex || (aggregated && peerIndex % regionSize != localRank)) { continue; }
            int partner = aggregated ? peerRank(peerIndex) - localRank + myIndex % regionSize : peerRank(peerIndex);
            exchange.peers.push_back(partner);
            exchange.recv.push_back(std::move(requests[peerIndex]));
        }
        exchangeLists(exchange.peers, exchange.recv, exchange.send, mpiTag, comm);
        mergeLists(nextNeeded, exchange.send, scratch); // relay the requested nodes to later rounds
        needed.swap(nextNeeded);
        groupSize = stride;
    }

    // build the lists for the sweep
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendPeers.clear();
    lists.recvPeers.clear();
    lists.sendOffsets = lists.recvOffsets = {0};
    lists.sendRoundOffsets = lists.recvRoundOffsets = lists.computeRoundOffsets = {0};
    lists.regionFlags.clear();
    for (auto it = rounds.rbegin(); it != rounds.rend(); ++it)
    {
        for (int peerIndex = 0; peerIndex < int(it->peers.size()); ++peerIndex)
        {
            int peer = it->peers[peerIndex];
            if (!it->send[peerIndex].empty())
            {
                lists.sendPeers.push_back(peer);
                sendIdx.insert(sendIdx.end(), it->send[peerIndex].begin(), it->send[peerIndex].end());
                lists.sendOffsets.push_back(sendIdx.size());
            }
            if (!it->recv[peerIndex].empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), it->recv[peerIndex].begin(), it->recv[peerIndex].end());
                lists.recvOffsets.push_back(recvIdx.size());
            }
        }
        lists.regionFlags.push_back(it->regionFlag); // the messages go with the first sweep round
        addRounds(tree, it->compute, lists, computeIdx);
        lists.regionFlags.resize(lists.computeRoundOffsets.size() - 1, 0);
    }

    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
}

/*! @brief exchange and compute the global nodes of this rank round by round
 *
 * @param[inout] globQ           values of all global nodes, own leaves already set
 * @param[in]    upsweepNodes    computes nodes from their children
 * @param[inout] regionBuffer    used by flagged rounds, which need NVSHMEM
 *
 * Each round sends its messages, receives its messages and computes its nodes.
 * The local rounds only compute. Flagged rounds don't do any MPI communication,
 * the region exchange delivers their nodes. The ranks of a node must not start
 * a sweep while another one is still in the previous sweep.
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, LLBuffer& regionBuffer, MPI_Comm comm)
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
    int                            numRounds = int(lists.computeRoundOffsets.size()) - 1;

    constexpr bool useRegions   = execution::HaveGpu<Exec>{} && useNvshmem;
    constexpr int  partsPerNode = sizeof(Q) / sizeof(uint32_t);
    if constexpr (useRegions)
    {
        static_assert(sizeof(Q) % sizeof(uint32_t) == 0);
        bool haveRegions = std::count(lists.regionFlags.begin(), lists.regionFlags.end(), 1);
        if (haveRegions) { prepareLL(regionBuffer, globQ.size() * partsPerNode); }
    }

    // post all receives first
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (int round = 0; round < numRounds; ++round)
    {
        for (TreeNodeIndex m = lists.recvRoundOffsets[round]; m < lists.recvRoundOffsets[round + 1]; ++m)
        {
            if (useRegions && lists.regionFlags[round])
            {
                recvRequests.push_back(MPI_REQUEST_NULL); // null request to keep message mapping
            }
            else
            {
                mpiRecvAsync(recvMpi + lists.recvOffsets[m], lists.recvOffsets[m + 1] - lists.recvOffsets[m],
                             lists.recvPeers[m], mpiTag, recvRequests, comm);
            }
        }
    }

    for (int round = 0; round < numRounds; ++round)
    {
        TreeNodeIndex computeFirst = lists.computeRoundOffsets[round];
        TreeNodeIndex computeCount = lists.computeRoundOffsets[round + 1] - computeFirst;
        auto          roundCompute = computeIdx.subspan(computeFirst, computeCount);
        bool          regionRound  = useRegions && lists.regionFlags[round];
        if constexpr (useRegions)
        {
            if (regionRound)
            {
                regionExchangeGpu(exec, lists, round, reinterpret_cast<uint32_t*>(globQ.data()), partsPerNode,
                                  regionBuffer);
            }
        }

        // the messages of a round are contiguous
        TreeNodeIndex sendFirst = lists.sendRoundOffsets[round], sendLast = lists.sendRoundOffsets[round + 1];
        if (!regionRound && sendFirst != sendLast)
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
        if (!regionRound && recvFirst != recvLast)
        {
            TreeNodeIndex first = lists.recvOffsets[recvFirst];
            TreeNodeIndex count = lists.recvOffsets[recvLast] - first;
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            if constexpr (stage) { memcpyH2DAsync(exec, recvMpi + first, count, recvBuf.data() + first); }
            scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data());
        }

        upsweepNodes(roundCompute, globQ.data());
    }

    // Finish device access before the next sweep reuses the buffers.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace cstone
