#include <algorithm>
#include <cstdint>
#include "mra/misc/device_batch_pool.h"
#include "mra/misc/packed_member.h"

namespace mra::detail {

  /* One warp per descriptor, grid-stride over descriptors. */
  __global__ void grouped_copy_scatter_kernel(const GroupedCopyDesc* __restrict__ descs, std::uint32_t num_descs,
                                              const unsigned char* __restrict__ src)
  {
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned warps_per_block = blockDim.x / warpSize;
    const unsigned num_warps = gridDim.x * warps_per_block;
    for (unsigned d = blockIdx.x * warps_per_block + threadIdx.x / warpSize; d < num_descs; d += num_warps) {
      const GroupedCopyDesc desc = descs[d];
      unsigned char* dst = static_cast<unsigned char*>(desc.dst);
      if (desc.src_offset == GroupedCopyDesc::zero_fill) {
        for (std::uint32_t i = lane; i < desc.size; i += warpSize) dst[i] = 0;
      } else {
        const unsigned char* s = src + desc.src_offset;
        for (std::uint32_t i = lane; i < desc.size; i += warpSize) dst[i] = s[i];
      }
    }
  }

  /* Phase 1: every thread copies 16-byte words (bytes if either side is not aligned) of
   * [0, total) from host to dev. Phase 2: one warp per descriptor, as
   * grouped_copy_scatter_kernel, with the descriptors and sources read from host. The
   * phases are independent: no source of phase 2 is read from dev. */
  __global__ void grouped_copy_from_host_kernel(const unsigned char* __restrict__ host, unsigned char* __restrict__ dev,
                                                std::size_t total, const GroupedCopyDesc* __restrict__ descs,
                                                std::uint32_t num_descs, const unsigned char* __restrict__ src)
  {
    const std::size_t nthreads = std::size_t(gridDim.x) * blockDim.x;
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t done = 0;
    if (((reinterpret_cast<std::uintptr_t>(host) | reinterpret_cast<std::uintptr_t>(dev)) & 15) == 0) {
      const std::size_t nvec = total / 16;
      const uint4* hv = reinterpret_cast<const uint4*>(host);
      uint4* dv = reinterpret_cast<uint4*>(dev);
      for (std::size_t i = tid; i < nvec; i += nthreads) dv[i] = hv[i];
      done = nvec * 16;
    }
    for (std::size_t i = done + tid; i < total; i += nthreads) dev[i] = host[i];

    const unsigned lane = threadIdx.x % warpSize;
    const unsigned warps_per_block = blockDim.x / warpSize;
    const unsigned num_warps = gridDim.x * warps_per_block;
    for (unsigned d = blockIdx.x * warps_per_block + threadIdx.x / warpSize; d < num_descs; d += num_warps) {
      const GroupedCopyDesc desc = descs[d];
      unsigned char* dst = static_cast<unsigned char*>(desc.dst);
      if (desc.src_offset == GroupedCopyDesc::zero_fill) {
        for (std::uint32_t i = lane; i < desc.size; i += warpSize) dst[i] = 0;
      } else {
        const unsigned char* s = src + desc.src_offset;
        for (std::uint32_t i = lane; i < desc.size; i += warpSize) dst[i] = s[i];
      }
    }
  }

  void launch_grouped_copy_from_host(const unsigned char* host, unsigned char* dev, std::size_t total,
                                     std::size_t descs_off, std::uint32_t num_descs, std::size_t src_off,
                                     ttg::device::Stream stream)
  {
    constexpr unsigned threads = 128;
    constexpr unsigned warps_per_block = threads / 32;
    const std::size_t copy_blocks = (total / 16 + threads - 1) / threads;
    const std::size_t desc_blocks = (num_descs + warps_per_block - 1) / warps_per_block;
    const unsigned blocks = static_cast<unsigned>(std::clamp<std::size_t>(std::max(copy_blocks, desc_blocks), 1, 256));
    CALL_KERNEL(grouped_copy_from_host_kernel, blocks, threads, 0, stream,
                (host, dev, total, reinterpret_cast<const GroupedCopyDesc*>(host + descs_off), num_descs,
                 host + src_off));
  }

  void launch_grouped_copy_scatter(const GroupedCopyDesc* descs, std::uint32_t num_descs,
                                   const unsigned char* src, ttg::device::Stream stream)
  {
    // The kernel uses the device's actual warpSize; 32 only sizes the grid.
    constexpr unsigned threads = 128;
    constexpr unsigned warps_per_block = threads / 32;
    const unsigned blocks = std::min<unsigned>((num_descs + warps_per_block - 1) / warps_per_block, 256);
    CALL_KERNEL(grouped_copy_scatter_kernel, blocks, threads, 0, stream, (descs, num_descs, src));
  }

  /**
   * One block per member (grid-stride): copies the member's record from pinned memory into
   * the device region, writes its arguments into the argument array of their launch group
   * with their fields completed (PackedFixup), the item offsets of its arguments, and the
   * record's copies to the member's buffers. See mra/misc/packed_member.h.
   */
  __global__ void packed_member_scatter_kernel(const PackedScatterParams p)
  {
    __shared__ PackedMemberEntry e;
    __shared__ std::uint32_t rank[packed_max_args];  // index of each argument in its group
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned warp = threadIdx.x / warpSize;
    const unsigned nwarps = blockDim.x / warpSize;
    for (std::uint32_t m = blockIdx.x; m < p.num_members; m += gridDim.x) {
      if (threadIdx.x == 0) e = p.entries[m];
      __syncthreads();
      unsigned char* rec = p.dev + e.dev_off;
      if (((reinterpret_cast<std::uintptr_t>(e.record) | reinterpret_cast<std::uintptr_t>(rec)) & 15) == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(e.record);
        uint4* dst = reinterpret_cast<uint4*>(rec);
        for (std::uint32_t i = threadIdx.x; i < e.bytes / 16; i += blockDim.x) dst[i] = src[i];
      } else {
        for (std::uint32_t i = threadIdx.x; i < e.bytes; i += blockDim.x) rec[i] = e.record[i];
      }
      __syncthreads();
      const PackedRecordHeader& h = *reinterpret_cast<const PackedRecordHeader*>(rec);
      const PackedArgInfo* info = reinterpret_cast<const PackedArgInfo*>(rec + h.info_off);
      if (threadIdx.x == 0) {
        std::uint32_t count[packed_max_groups] = {};
        size_type items[packed_max_groups] = {};
        for (std::uint32_t i = 0; i < h.num_args && i < packed_max_args; ++i) {
          const std::uint32_t g = info[i].group;
          rank[i] = count[g]++;
          p.offsets[g][e.arg_base[g] + rank[i]] = e.item_base[g] + items[g];
          items[g] += info[i].n_items;
        }
      }
      __syncthreads();
      auto arg_at = [&](std::uint32_t i) {
        const std::uint32_t g = info[i].group;
        return p.args[g] + std::size_t(e.arg_base[g] + rank[i]) * p.arg_size;
      };
      /* arguments: one warp each, in 8-byte words (an argument holds pointers) */
      for (std::uint32_t i = warp; i < h.num_args; i += nwarps) {
        const std::uint64_t* src = reinterpret_cast<const std::uint64_t*>(rec + h.args_off + std::size_t(i) * h.arg_size);
        std::uint64_t* dst = reinterpret_cast<std::uint64_t*>(arg_at(i));
        for (std::uint32_t w = lane; w < h.arg_size / 8; w += warpSize) dst[w] = src[w];
      }
      __syncthreads();
      const std::uint64_t* ptrs = reinterpret_cast<const std::uint64_t*>(rec + h.ptrs_off);
      const PackedFixup* fixups = reinterpret_cast<const PackedFixup*>(rec + h.fixups_off);
      for (std::uint32_t f = threadIdx.x; f < h.num_fixups; f += blockDim.x) {
        const PackedFixup fx = fixups[f];
        unsigned char* field = arg_at(fx.arg) + fx.byte_off;
        if (fx.ptr == PackedFixup::record) {
          *reinterpret_cast<size_type*>(field) += e.dev_off;
        } else if (fx.ptr == PackedFixup::host_record) {
          *reinterpret_cast<std::uint64_t*>(field) += reinterpret_cast<std::uint64_t>(e.record);
        } else {
          *reinterpret_cast<std::uint64_t*>(field) += ptrs[fx.ptr];
        }
      }
      /* copies: one warp each */
      const PackedCopy* copies = reinterpret_cast<const PackedCopy*>(rec + h.copies_off);
      for (std::uint32_t c = warp; c < h.num_copies; c += nwarps) {
        const PackedCopy pc = copies[c];
        if (ptrs[pc.ptr] == 0) continue;  // a buffer without device memory
        unsigned char* dst = reinterpret_cast<unsigned char*>(ptrs[pc.ptr]) + pc.dst_off;
        const unsigned char* src = rec + pc.src_off;
        for (std::uint32_t i = lane; i < pc.size; i += warpSize) dst[i] = src[i];
      }
      __syncthreads();  // e and rank are reused by the next member
    }
    if (blockIdx.x == 0 && threadIdx.x < packed_max_groups) {
      const unsigned g = threadIdx.x;
      p.offsets[g][p.num_args[g]] = p.total_items[g];
    }
  }

  void launch_packed_member_scatter(const PackedScatterParams& params, ttg::device::Stream stream)
  {
    if (params.num_members == 0) return;
    constexpr unsigned threads = 128;
    const unsigned blocks = std::min<unsigned>(params.num_members, 1024);
    CALL_KERNEL(packed_member_scatter_kernel, blocks, threads, 0, stream, (params));
  }

} // namespace mra::detail
