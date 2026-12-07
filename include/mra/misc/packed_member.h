#ifndef MRA_MISC_PACKED_MEMBER_H
#define MRA_MISC_PACKED_MEMBER_H

/**
 * Batch members that pack their own launch arguments.
 *
 * A batch leader (submit_*_batch_leader) runs on the device manager thread and used to
 * gather every member's arguments, work items and sparsity bytes into one buffer. That
 * data was written by the worker threads that ran the members' task bodies, so the
 * leader paid a cache miss for almost every line it read, per member, on the one thread
 * that feeds the device.
 *
 * Here a member writes everything it contributes into a record in pinned memory of its
 * own, on the worker thread, before ttg::device::select(): its arguments (with offsets in
 * place of the device addresses of its buffers, which are only known once the data is on
 * the device), the item counts of its launches, its work items and sparsity bytes, and
 * where each goes. After select() (on the manager) it only writes the device addresses
 * of its buffers into the record (PackedMemberBuilder::resolve) and passes a
 * PackedMemberRef to ttg::device::coop(). The leader (submit_packed_batch) reads one
 * PackedMemberRef per member and launches packed_member_scatter_kernel, which reads each
 * member's record from pinned memory, copies it to the device, writes the arguments of
 * every launch into one array per launch group with the addresses filled in, the item
 * offsets of each group, and copies the sparsity bytes to the members' buffers. The
 * batched kernels then run as before.
 *
 * MRA_TTG_MEMBER_PACK=0 disables it (where the members support it).
 */

#ifndef MRA_ENABLE_HOST

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttg/env.h>

#include "mra/misc/device_batch_pool.h"

namespace mra::detail {

  inline bool pack_members_on_workers() {
    static const bool pack = [] {
      const char* v = std::getenv("MRA_TTG_MEMBER_PACK");
      return v == nullptr || std::string(v) != "0";
    }();
    return pack;
  }

  /* launch groups of a batch: the arguments of each group form one array (one kernel launch) */
  inline constexpr std::uint32_t packed_max_groups = 2;
  /* arguments per member record */
  inline constexpr std::uint32_t packed_max_args = 64;

  /**
   * Start of a member record. Everything else is at the offsets given here, from the start
   * of the record; all of them, and the record's size, are multiples of 16.
   */
  struct PackedRecordHeader {
    std::uint32_t bytes;
    std::uint32_t num_args;
    std::uint32_t arg_size;
    std::uint32_t args_off;     // Arg[num_args]
    std::uint32_t info_off;     // PackedArgInfo[num_args]
    std::uint32_t num_fixups;
    std::uint32_t fixups_off;   // PackedFixup[num_fixups]
    std::uint32_t num_copies;
    std::uint32_t copies_off;   // PackedCopy[num_copies]
    std::uint32_t num_ptrs;
    std::uint32_t ptrs_off;     // std::uint64_t[num_ptrs]: device addresses, written after select()
    std::uint32_t pad;
  };

  struct PackedArgInfo {
    std::uint32_t group;
    size_type n_items;
  };

  /** a field of an argument that is completed on the device */
  struct PackedFixup {
    /* ptr value: add the record's offset in the device region to a size_type field */
    static constexpr std::uint32_t record = ~std::uint32_t(0);
    /* ptr value: add the record's host address to a pointer field */
    static constexpr std::uint32_t host_record = ~std::uint32_t(0) - 1;
    std::uint32_t arg;       // index of the argument in the record
    std::uint32_t byte_off;  // of the field in the argument
    std::uint32_t ptr;       // add the address of buffer `ptr` to a pointer field, or `record`
  };

  /** size bytes from offset src_off of the record to byte dst_off of buffer `ptr` */
  struct PackedCopy {
    std::uint32_t src_off;
    std::uint32_t size;
    std::uint32_t ptr;
    std::uint32_t dst_off;
  };

  /**
   * Frees a record. Records come from TTG's size-class pinned pool rather than
   * DeviceAllocator: every member allocates one on its worker and the leader frees them in
   * an on_complete callback, and the Umpire pool behind DeviceAllocator serializes all of
   * that on one process-wide mutex (it showed up as pthread_mutex_lock under finalize()).
   * The size-class pool serves these from per-thread caches.
   */
  struct PackedRecordDeleter {
    std::size_t bytes = 0;
    void operator()(unsigned char* p) const noexcept { ttg::detail::pinned_pool().deallocate(p, bytes); }
  };

  /** a member's record: uninitialized pinned memory, which finalize() writes in full */
  using packed_record_type = std::unique_ptr<unsigned char[], PackedRecordDeleter>;

  inline packed_record_type make_packed_record(std::size_t bytes) {
    static_assert(ttg::detail::pinned_pool_t::alignment >= 16, "records need 16-byte alignment");
    return packed_record_type(static_cast<unsigned char*>(ttg::detail::pinned_pool().allocate(bytes)),
                              PackedRecordDeleter{bytes});
  }

  /**
   * The records of a batch's members, returned by the leader's submit_packed_batch. The
   * launch reads them until the leader's stream work completed: the leader adds
   * release_on_complete(records) to the sends of its forward(), which frees them once
   * the task completed, off the thread managing the device.
   */
  using PackedRecords = std::vector<packed_record_type>;

  inline auto release_on_complete(PackedRecords&& records) {
    return ttg::device::on_complete([r = std::move(records)]() mutable { PackedRecords{}.swap(r); });
  }

  /** what a member passes to coop() */
  struct PackedMemberRef {
    const unsigned char* record = nullptr;  // pinned host memory, device-addressable at the same address
    packed_record_type* owner = nullptr;    // holds the record; the leader takes it over
    std::uint32_t bytes = 0;
    std::uint32_t num_args[packed_max_groups] = {};
    size_type num_items[packed_max_groups] = {};
  };

  /** the leader's table entry of a member (pinned, read by the scatter kernel) */
  struct PackedMemberEntry {
    const unsigned char* record;
    std::uint32_t bytes;
    std::uint32_t dev_off;                      // of the record's copy in the device region
    std::uint32_t arg_base[packed_max_groups];  // index of its first argument of each group
    size_type item_base[packed_max_groups];     // its first item of each group
  };

  struct PackedScatterParams {
    const PackedMemberEntry* entries;  // device-addressable
    std::uint32_t num_members;
    std::uint32_t arg_size;
    unsigned char* dev;                          // the records' copies; base of PackedFixup::record offsets
    unsigned char* args[packed_max_groups];      // num_args[g] arguments each
    size_type* offsets[packed_max_groups];       // num_args[g]+1 item offsets each
    std::uint32_t num_args[packed_max_groups];
    size_type total_items[packed_max_groups];
  };

  /** Defined in src/kernels/batch_pool.cc. */
  void launch_packed_member_scatter(const PackedScatterParams& params, ttg::device::Stream stream);

  /**
   * Builds a member's record (see the top of this file). Before select(): buffer(),
   * payload(), copy() and add_arg() describe the record, finalize() writes it into pinned
   * memory. After select(): resolve() writes the buffers' device addresses into it.
   * The leader takes the record over (submit_packed_batch, see PackedRecords): a member
   * resumed from coop() may complete before its batch's stream work did, so nothing the
   * launch uses may live in the member's frame unless the member waits for its stream work.
   */
  template <typename Arg>
  class PackedMemberBuilder {
    static_assert(alignof(Arg) <= 16);
    static constexpr std::uint32_t align16(std::size_t n) { return static_cast<std::uint32_t>((n + 15) & ~std::size_t(15)); }
    static constexpr std::uint32_t payload_begin = align16(sizeof(PackedRecordHeader));

    struct buffer_ref_t {
      const void* buffer;
      std::uintptr_t (*address)(const void*);
    };

    std::vector<Arg> m_args;
    std::vector<PackedArgInfo> m_info;
    std::vector<PackedFixup> m_fixups;
    std::vector<PackedCopy> m_copies;
    std::vector<unsigned char> m_payload;
    std::vector<buffer_ref_t> m_buffers;
    std::vector<std::uint32_t> m_tail_fixups;  // indices into m_fixups
    packed_record_type m_record;
    std::uint32_t m_ptrs_off = 0;
    std::size_t m_tail = 0;
    PackedMemberRef m_ref;

  public:
    /** index of a ttg::Buffer whose device address the record needs */
    template <typename Buffer>
    std::uint32_t buffer(const Buffer& b) {
      for (std::uint32_t i = 0; i < m_buffers.size(); ++i) {
        if (m_buffers[i].buffer == &b) return i;
      }
      m_buffers.push_back({&b, +[](const void* p) {
                             return reinterpret_cast<std::uintptr_t>(static_cast<const Buffer*>(p)->current_device_ptr());
                           }});
      return static_cast<std::uint32_t>(m_buffers.size() - 1);
    }

    /** n bytes of payload: their offset in the record, and where to write them (until the next call) */
    std::pair<std::uint32_t, unsigned char*> payload(std::size_t n) {
      const std::size_t off = align16(m_payload.size());
      m_payload.resize(off + n);
      return {payload_begin + static_cast<std::uint32_t>(off), m_payload.data() + off};
    }

    std::uint32_t payload(const void* src, std::size_t n) {
      auto [off, dst] = payload(n);
      if (n > 0) std::memcpy(dst, src, n);
      return off;
    }

    /** copy n bytes of the record at src_off to byte dst_off of buffer buf */
    void copy(std::uint32_t src_off, std::size_t n, std::uint32_t buf, std::size_t dst_off) {
      if (n == 0) return;
      m_copies.push_back({src_off, static_cast<std::uint32_t>(n), buf, static_cast<std::uint32_t>(dst_off)});
    }

    /**
     * Appends an argument of launch group `group` with n_items items. fix(arg) is called on
     * the stored copy to set its device-dependent fields with point() and record_offset().
     */
    template <typename Fn>
    void add_arg(std::uint32_t group, size_type n_items, const Arg& arg, Fn&& fix) {
      if (group >= packed_max_groups) throw std::logic_error("PackedMemberBuilder: launch group out of range");
      if (m_args.size() >= packed_max_args) throw std::logic_error("PackedMemberBuilder: too many arguments");
      m_args.push_back(arg);
      m_info.push_back({group, n_items});
      m_ref.num_args[group] += 1;
      m_ref.num_items[group] += n_items;
      fix(m_args.back());
    }

    /** view (a field of the last argument) points at element elem_off of buffer buf */
    template <typename View>
    void point(Arg& arg, View& view, std::uint32_t buf, std::size_t elem_off) {
      using value_type = typename View::value_type;
      auto& ptr = view.storage_ref();
      ptr = reinterpret_cast<value_type*>(elem_off * sizeof(value_type));
      add_fixup(arg, &ptr, buf);
    }

    /** a raw pointer field of the last argument points at element elem_off of buffer buf */
    template <typename U>
    void point(Arg& arg, U*& field, std::uint32_t buf, std::size_t elem_off) {
      field = reinterpret_cast<U*>(elem_off * sizeof(U));
      add_fixup(arg, &field, buf);
    }

    /**
     * n bytes behind the record, in pinned memory that is not copied to the device and
     * lives as long as the record: for results a kernel writes through the record's host
     * address (host_record_offset), which nobody reads back. Returns their offset in the
     * record; call before finalize().
     */
    std::uint32_t tail(std::size_t n) {
      const std::size_t off = align16(m_tail);
      m_tail = off + n;
      return static_cast<std::uint32_t>(off);  // completed by finalize()
    }

    /** a pointer field of the last argument points at offset tail_off of tail() */
    template <typename U>
    void host_record_offset(Arg& arg, U*& field, std::uint32_t tail_off) {
      field = reinterpret_cast<U*>(std::uintptr_t(tail_off));
      add_fixup(arg, &field, PackedFixup::host_record);
      m_tail_fixups.push_back(static_cast<std::uint32_t>(m_fixups.size() - 1));
    }

    /** a size_type field of the last argument holds an offset into the record (from payload()) */
    void record_offset(Arg& arg, size_type& field) {
      add_fixup(arg, &field, PackedFixup::record);
    }

    /** writes the record into pinned memory */
    void finalize() {
      const std::uint32_t args_off = align16(payload_begin + m_payload.size());
      const std::uint32_t info_off = align16(args_off + m_args.size() * sizeof(Arg));
      const std::uint32_t fixups_off = align16(info_off + m_info.size() * sizeof(PackedArgInfo));
      const std::uint32_t copies_off = align16(fixups_off + m_fixups.size() * sizeof(PackedFixup));
      m_ptrs_off = align16(copies_off + m_copies.size() * sizeof(PackedCopy));
      const std::uint32_t bytes = align16(m_ptrs_off + m_buffers.size() * sizeof(std::uint64_t));
      /* the tail's offsets start behind the copied bytes: complete the fields pointing there */
      for (std::uint32_t f : m_tail_fixups) {
        const PackedFixup& fx = m_fixups[f];
        auto* field = reinterpret_cast<unsigned char*>(&m_args[fx.arg]) + fx.byte_off;
        std::uintptr_t v;
        std::memcpy(&v, field, sizeof(v));
        v += bytes;
        std::memcpy(field, &v, sizeof(v));
      }
      m_record = make_packed_record(bytes + align16(m_tail));
      unsigned char* r = m_record.get();
      PackedRecordHeader h{};
      h.bytes = bytes;
      h.num_args = static_cast<std::uint32_t>(m_args.size());
      h.arg_size = static_cast<std::uint32_t>(sizeof(Arg));
      h.args_off = args_off;
      h.info_off = info_off;
      h.num_fixups = static_cast<std::uint32_t>(m_fixups.size());
      h.fixups_off = fixups_off;
      h.num_copies = static_cast<std::uint32_t>(m_copies.size());
      h.copies_off = copies_off;
      h.num_ptrs = static_cast<std::uint32_t>(m_buffers.size());
      h.ptrs_off = m_ptrs_off;
      std::memcpy(r, &h, sizeof(h));
      if (!m_payload.empty()) std::memcpy(r + payload_begin, m_payload.data(), m_payload.size());
      if (!m_args.empty()) std::memcpy(r + args_off, static_cast<const void*>(m_args.data()), m_args.size() * sizeof(Arg));
      if (!m_info.empty()) std::memcpy(r + info_off, m_info.data(), m_info.size() * sizeof(PackedArgInfo));
      if (!m_fixups.empty()) std::memcpy(r + fixups_off, m_fixups.data(), m_fixups.size() * sizeof(PackedFixup));
      if (!m_copies.empty()) std::memcpy(r + copies_off, m_copies.data(), m_copies.size() * sizeof(PackedCopy));
      m_ref.record = r;
      m_ref.owner = &m_record;
      m_ref.bytes = bytes;
      /* the record holds all of it now */
      m_args = {};
      m_info = {};
      m_fixups = {};
      m_copies = {};
      m_payload = {};
      m_tail_fixups = {};
    }

    /** after select(): writes the device addresses of the buffers into the record */
    const PackedMemberRef& resolve() {
      auto* ptrs = reinterpret_cast<std::uint64_t*>(m_record.get() + m_ptrs_off);
      for (std::size_t i = 0; i < m_buffers.size(); ++i) {
        ptrs[i] = m_buffers[i].address(m_buffers[i].buffer);
      }
      return m_ref;
    }

    const PackedMemberRef& ref() const { return m_ref; }

  private:
    void add_fixup(const Arg& arg, const void* field, std::uint32_t ptr) {
      const auto byte_off = static_cast<const unsigned char*>(field) - reinterpret_cast<const unsigned char*>(&arg);
      if (&arg != &m_args.back() || byte_off < 0 || std::size_t(byte_off) >= sizeof(Arg)) {
        throw std::logic_error("PackedMemberBuilder: the field is not in the last argument");
      }
      m_fixups.push_back({static_cast<std::uint32_t>(m_args.size() - 1), static_cast<std::uint32_t>(byte_off), ptr});
    }
  };

  /** what submit_packed_batch hands to its launch function, all on the device */
  struct PackedBatch {
    unsigned char* dev;                       // staged: base of the members' payload offsets
    unsigned char* args[packed_max_groups];
    size_type* offsets[packed_max_groups];
    std::uint32_t num_args[packed_max_groups];
    size_type total_items[packed_max_groups];
  };

  /**
   * The leader's part: called by the batch leader with the batch_view of a coop() whose
   * argument I is each member's PackedMemberRef. Lays out the device region, queues the
   * scatter kernel and then launch(const PackedBatch&, slot, stream) on the current stream
   * (slot: the pool's slot of the launch, e.g. for GroupedBatchPool::ensure_scratch).
   * Returns the members' records, which the leader keeps until its task completed (see
   * PackedRecords). A member with an empty PackedMemberRef (no record) takes no part;
   * without any record, nothing is launched.
   */
  template <typename Arg, std::size_t I, typename BatchView, typename Launch>
  [[nodiscard]] PackedRecords submit_packed_batch(BatchView& batch, GroupedBatchPool<Arg>& pool, Launch&& launch) {
    auto align16 = [](std::size_t n) { return (n + 15) & ~std::size_t(15); };
    std::size_t nb = 0;
    for (std::size_t m = 0; m < batch.size(); ++m) {
      if (batch[m].template get<I>().bytes > 0) ++nb;
    }
    if (nb == 0) return {};
    auto& slot = pool.acquire(0, 0, 0);
    PackedRecords records;
    records.reserve(nb);

    /* the table of members, in the slot's pinned buffer */
    const std::size_t table_bytes = nb * sizeof(PackedMemberEntry);
    if (slot.packed.size() < table_bytes) grow_pinned_bytes(slot.packed, table_bytes + table_bytes / 4, 0);
    auto* entries = reinterpret_cast<PackedMemberEntry*>(slot.packed.data());
    PackedBatch b{};
    std::size_t rec_off = 0;
    for (std::size_t m = 0, i = 0; m < batch.size(); ++m) {
      const PackedMemberRef& ref = batch[m].template get<I>();
      if (ref.bytes == 0) continue;
      PackedMemberEntry e;
      e.record = ref.record;
      e.bytes = ref.bytes;
      e.dev_off = static_cast<std::uint32_t>(rec_off);
      for (std::uint32_t g = 0; g < packed_max_groups; ++g) {
        e.arg_base[g] = b.num_args[g];
        e.item_base[g] = b.total_items[g];
        b.num_args[g] += ref.num_args[g];
        b.total_items[g] += ref.num_items[g];
      }
      entries[i++] = e;
      rec_off += ref.bytes;
      if (ref.owner != nullptr) records.push_back(std::move(*ref.owner));
    }
    if (rec_off >= PackedFixup::record) throw std::runtime_error("submit_packed_batch: records exceed 32-bit offsets");

    /* the device region: [records | arguments of each group | item offsets of each group] */
    std::size_t args_off[packed_max_groups], offsets_off[packed_max_groups];
    std::size_t total = align16(rec_off);
    for (std::uint32_t g = 0; g < packed_max_groups; ++g) {
      args_off[g] = total;
      total = align16(total + b.num_args[g] * sizeof(Arg));
    }
    for (std::uint32_t g = 0; g < packed_max_groups; ++g) {
      offsets_off[g] = total;
      total = align16(total + (b.num_args[g] + 1) * sizeof(size_type));
    }
    auto stream = ttg::device::current_stream();
    unsigned char* dev = nullptr;
    if (stream == ttg::device::detail::current_stream_ts) {
      dev = static_cast<unsigned char*>(stream_scratch(pool.device_id, total, pool.packed_stats));
    }
    if (dev == nullptr) {
      slot.dev_packed.grow(pool.device_id, total);
      dev = slot.dev_packed.get();
    }
    b.dev = dev;
    for (std::uint32_t g = 0; g < packed_max_groups; ++g) {
      b.args[g] = dev + args_off[g];
      b.offsets[g] = reinterpret_cast<size_type*>(dev + offsets_off[g]);
    }

    /* the table as the device addresses it */
    if (slot.packed_host != slot.packed.data()) {
      void* mapped = nullptr;
#if defined(MRA_ENABLE_CUDA)
      check_cuda_rt(cudaHostGetDevicePointer(&mapped, slot.packed.data(), 0), "cudaHostGetDevicePointer");
#elif defined(MRA_ENABLE_HIP)
      check_hip_rt(hipHostGetDevicePointer(&mapped, slot.packed.data(), 0), "hipHostGetDevicePointer");
#endif
      slot.packed_host = slot.packed.data();
      slot.packed_mapped = static_cast<const unsigned char*>(mapped);
    }
    /* the records are pinned memory (the size-class pool draws its slabs from TTG's pinned
     * QuickPool): the kernel reads them at their host address, which holds with unified
     * addressing; checked once */
    static const bool same_address = [&] {
      void* mapped = nullptr;
#if defined(MRA_ENABLE_CUDA)
      check_cuda_rt(cudaHostGetDevicePointer(&mapped, const_cast<unsigned char*>(entries[0].record), 0),
                    "cudaHostGetDevicePointer");
#elif defined(MRA_ENABLE_HIP)
      check_hip_rt(hipHostGetDevicePointer(&mapped, const_cast<unsigned char*>(entries[0].record), 0),
                   "hipHostGetDevicePointer");
#endif
      return mapped == entries[0].record;
    }();
    if (!same_address) {
      throw std::runtime_error("submit_packed_batch: pinned memory is not addressed by the device at its host address");
    }

    PackedScatterParams p{};
    p.entries = reinterpret_cast<const PackedMemberEntry*>(slot.packed_mapped);
    p.num_members = static_cast<std::uint32_t>(nb);
    p.arg_size = static_cast<std::uint32_t>(sizeof(Arg));
    p.dev = dev;
    for (std::uint32_t g = 0; g < packed_max_groups; ++g) {
      p.args[g] = b.args[g];
      p.offsets[g] = b.offsets[g];
      p.num_args[g] = b.num_args[g];
      p.total_items[g] = b.total_items[g];
    }
    launch_packed_member_scatter(p, stream);
    launch(static_cast<const PackedBatch&>(b), slot, stream);
    pool.mark_submitted(slot, stream);
    return records;
  }

}  // namespace mra::detail

#endif  // MRA_ENABLE_HOST

#endif  // MRA_MISC_PACKED_MEMBER_H
