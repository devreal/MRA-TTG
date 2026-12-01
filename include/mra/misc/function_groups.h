#ifndef MRA_MISC_FUNCTION_GROUPS_H
#define MRA_MISC_FUNCTION_GROUPS_H

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mra/misc/key.h"

namespace mra {

  // Maximum number of functions per group
  // If we have less functions we group everything into one group.
  // If we have more, we split them into groups.
  static constexpr size_type MAX_SINGLE_GROUP_SIZE = 1024;

#if 0
  /// A pmap that spatially decomposes the domain and by default slightly overdcomposes to attempt to load balance
  template <Dimension NDIM>
  class PartitionPmap {
  public:
    enum class Type { CYCLIC, BLOCK };
  private:
    int nproc;
    Type type;
    Level target_level;
  public:
    // Default is to try to distribute single chunks
    // but the user can specify an oversubscribe factor
    PartitionPmap(int factor = 1, unsigned nblocks = 1, Type type = Type::BLOCK, int nproc = ttg::default_execution_context()::size())
    : nproc(nproc)
    , type(type)
    {

      /* the minimum number of levels needed in 3D: (nproc*factor)**(1/8) */
      target_level = std::ceil(std::pow(float(nproc * factor), 1.0/(1<<NDIM)));
    }

    /// Find the owner of a given key
    HashValue operator()(const Key<NDIM>& key) const {
      HashValue hash = 0;
      auto compute_hash = [&](const Key<NDIM>& k) {
        for (Dimension d = 0; d < NDIM; ++d) {
          hash = (hash << NDIM) + k.translation(d);
        }
      };
      if (key.level() <= target_level) {
        return compute_hash(key) % nproc;
      }
      else {
        /* find the parent at the target level and use the parent's process */
        auto parent = key.parent(key.level() - target_level);
        auto hash = compute_hash(parent);
        if (type == Type::BLOCK) {
          return hash / nproc; // cluster as many neighboring nodes as possible
        } else {
          return hash % nproc; // cycle through neighboring nodes
        }
      }
    }
  };
#endif // 0


  class ProcessInfo {
    ttg::World m_world;

  public:
    ProcessInfo(ttg::World& world)
    : m_world(world)
    { }

    int num_pes() const { return m_world.size(); }
    int my_rank() const { return m_world.rank(); }
  };

  class DeviceInfo {
  public:
    int num_pes() const { return ttg::device::num_devices(); }
    int my_rank() const { return ttg::device::current_device(); }
  };


  enum class GroupDistribution {
    BLOCK, //< Block distribution: each group is assigned to a set of PE
    FULL,  //< Full distribution: each PE is involved in all groups
    SINGLE_PE, //< Single distribution: each group is assigned to a single PE
    INVALID,
  };


  template<typename PEInfo>
  class DefaultGroupManager {

  public:
    using peinfo_type = PEInfo;

  private:
    size_type m_num_funcs;
    FunctionGroup m_num_groups;
    GroupDistribution m_distribution;
    PEInfo m_peinfo;

    size_type compute_groups_per_pe() const {
      switch (m_distribution) {
        case GroupDistribution::BLOCK:
        {
          if (m_num_groups <= m_peinfo.num_pes()) {
            return 1; // one group per PE
          } else {
            return (m_num_groups + m_peinfo.num_pes() - 1) / m_peinfo.num_pes(); // round up
          }
        }
        case GroupDistribution::FULL:
          return m_num_groups; // all processes get all groups
        case GroupDistribution::SINGLE_PE:
          return (m_num_groups + m_peinfo.num_pes() - 1) / m_peinfo.num_pes(); // each group is assigned to a single PE
        default:
          throw std::runtime_error("Invalid distribution type");
      }
    }

    size_type compute_pes_per_group() const {
      int groups_per_pe = compute_groups_per_pe();
      switch (m_distribution) {
        case GroupDistribution::BLOCK:
        {
          int pes_per_group;
          if (m_num_groups >= m_peinfo.num_pes()) {
            pes_per_group = 1; // one group per PE
          } else {
            pes_per_group = m_peinfo.num_pes() / m_num_groups; // round up
          }
          return pes_per_group;
        }
        case GroupDistribution::FULL:
          return m_peinfo.num_pes(); // all processes get all groups
        case GroupDistribution::SINGLE_PE:
          return 1; // each group is assigned to a single PE
        default:
          throw std::runtime_error("Invalid distribution type");
      }
    }

    std::pair<FunctionGroup, FunctionGroup> local_group_range() const {
      /* compute the groups I am responsible for */
      std::pair<FunctionGroup, FunctionGroup> local_range;
      size_type groups_per_pe = compute_groups_per_pe();
      size_type pes_per_group = compute_pes_per_group();
      switch (m_distribution) {
        case GroupDistribution::BLOCK:
          if (pes_per_group == 1) {
            assert(groups_per_pe >= 1);
            FunctionGroup start_group = m_peinfo.my_rank() * groups_per_pe;
            FunctionGroup end_group = std::min(static_cast<FunctionGroup>(start_group + groups_per_pe), m_num_groups);
            local_range = {start_group, end_group};
          } else {
            /* more than one PE per group, one group per PE */
            assert(groups_per_pe == 1);
            FunctionGroup start_group = m_peinfo.my_rank() / pes_per_group;
            FunctionGroup end_group = std::min(static_cast<FunctionGroup>(start_group + 1), m_num_groups);
            local_range = {start_group, end_group};
          }
          break;
        case GroupDistribution::FULL:
          local_range = {0, m_num_groups};
          break;
        case GroupDistribution::SINGLE_PE:
        {
          assert(groups_per_pe >= 1);
          FunctionGroup start_group = m_peinfo.my_rank() * groups_per_pe;
          FunctionGroup end_group = std::min(static_cast<FunctionGroup>(start_group + groups_per_pe), m_num_groups);
          local_range = {start_group, end_group};
          break;
        }
        default:
          throw std::runtime_error("Invalid distribution type");
      }
      return local_range;
    }

  public:
    DefaultGroupManager(GroupDistribution dist,
                        size_type num_funcs,
                        FunctionGroup num_groups,
                        PEInfo peinfo)
    : m_num_funcs(num_funcs)
    , m_num_groups(num_groups)
    , m_distribution(dist)
    , m_peinfo(peinfo)
    { }

    /**
     * Returns the number of functions.
     */
    size_type num_functions() const {
      return m_num_funcs;
    }

    /**
     * Returns the number of groups.
     */
    FunctionGroup num_groups() const {
      return m_num_groups;
    }

    /**
     * Returns the used distribution.
     */
    GroupDistribution distribution() const {
      return m_distribution;
    }

    /**
     * Returns the number of PEs used for computation of distributions.
     */
    int num_pes() const {
      return m_peinfo.num_pes();
    }

    /**
     * Returns the number of groups the current process is involved with.
     */
    FunctionGroup num_local_groups() const {
      auto local_groups = local_group_range();
      return local_groups.second - local_groups.first;
    }

    template<typename Fn>
    void foreach_local_group(Fn&& fn) {
      auto local_groups = local_group_range();
      for (int i = local_groups.first; i < local_groups.second; ++i) {
        if (!fn(i)) break;
      }
    }

#if 0
    /* SIGH! Clang17 still does not support std::generator :/ */
    std::generator<int> local_groups() const {
      switch (m_distribution) {
        case GroupDistribution::BLOCK: {
          int groups_per_pe = (m_num_groups + m_num_pe - 1) / m_num_pe;
          int start_group = ttg::default_execution_context().rank() * groups_per_pe;
          int end_group = std::min(first_group + groups_per_pe, m_num_groups);
          for (int i = start_group; i < end_group; ++i) {
            co_yield i;
          }
          break;
        }
        case GroupDistribution::FULL: {
          for (int i = 0; i < m_num_groups; ++i) {
            co_yield i;
          }
          break;
        }
        default:
          throw std::runtime_error("Invalid distribution type");
      }
    }
#endif // 0

    /**
     * Returns the size of each group.
     */
    size_type group_size(size_type group) const {
      size_type group_size = (m_num_funcs + m_num_groups - 1) / m_num_groups; // round up
      if (group < m_num_groups - 1) {
        return group_size; // all but the last group have the same size
      } else {
        return m_num_funcs - (group_size * (m_num_groups - 1)); // last group may be smaller
      }
    }

    /**
     * Returns the range of processes [start, end) that a group is assigned to.
     * For example, with the FULL distribution, the range is [0, world_size).
     * With the BLOCK distribution, if there are 8 groups and 4 processes,
     * the first group is assigned to processes 0 and 1, the second group to processes 2 and 3, and so on.
     * If there are more groups than processes, then each process gets multiple groups
     * (e.g., process 0 gets groups 0, 1; process 1 gets 2, 3; ...).
     */
    std::pair<int, int> group_pes(FunctionGroup group) const {
      assert(group < m_num_groups);
      switch (m_distribution) {
        case GroupDistribution::BLOCK: {
          if (m_num_groups <= m_peinfo.num_pes()) {
            /* more processes than groups: one group per process */
            int start_pe = group;
            int end_pe = start_pe + 1;
            return {start_pe, end_pe};
          }
          int pes_per_group = compute_pes_per_group();
          int groups_per_pe = compute_groups_per_pe();
          int start_pe;
          if (pes_per_group > 1) {
            start_pe = group * pes_per_group;
          } else {
            start_pe = group / groups_per_pe;
          }
          int end_pe = std::min(start_pe + pes_per_group, m_peinfo.num_pes());
          return {start_pe, end_pe};
        }
        case GroupDistribution::FULL:
          return {0, m_peinfo.num_pes()}; // all processes are involved in all groups
        case GroupDistribution::SINGLE_PE: {
          int start_pe = group % m_peinfo.num_pes();
          return {start_pe, start_pe + 1};
        }
        default:
          throw std::runtime_error("Invalid distribution type");
      }
    }

    /**
     * Maps the index of a function to its group.
     */
    size_type group_index(size_type func_idx) const {
      size_type group_size = (m_num_funcs + m_num_groups - 1) / m_num_groups; // round up
      return (func_idx) / group_size;
    }

    /**
     * Returns the default group distribution.
     * If we compile for execution on the host, we use FULL distribution,
     * i.e., all processes get all groups.
     * If we compile for execution on the device and have more than MAX_SINGLE_GROUP_SIZE,
     * we use BLOCK distribution so that we distributed groups evenly across processes.
     */
    static GroupDistribution suggest_distribution(size_type num_functions) {
#if MRA_ENABLE_HOST
      return GroupDistribution::FULL; // default distribution is FULL on host
#else
      if (MAX_SINGLE_GROUP_SIZE > num_functions) {
        return GroupDistribution::FULL; // if we have less functions than MAX_SINGLE_GROUP_SIZE, use FULL distribution
      } else {
        return GroupDistribution::BLOCK; // otherwise, use BLOCK distribution
      }
#endif // MRA_ENABLE_HOST
    }

    /**
     * Suggests the number of groups based on the number of functions.
     * Up to MAX_SINGLE_GROUP_SIZE, we use one group. Beyond that, we split into evenly
     * sized groups. For example, if we have 1500 functions we suggest 2 groups of 750 functions each.
     */
    static FunctionGroup suggest_num_groups(size_type num_functions) {
#if MRA_ENABLE_HOST
      return num_functions; // on host, we use one group per function
#else  // MRA_ENABLE_HOST
      if (num_functions <= MAX_SINGLE_GROUP_SIZE) {
        return 1; // if we have less functions than MAX_SINGLE_GROUP_SIZE, use 1 group
      } else {
        return (num_functions + MAX_SINGLE_GROUP_SIZE - 1) / MAX_SINGLE_GROUP_SIZE; // round up to the nearest group size
      }
#endif // MRA_ENABLE_HOST
    }
  };

  /**
   * Creates a group manager with the given number of functions and groups.
   * If number of groups is -1, we use the default suggested by DefaultGroupManager::suggest_num_groups.
   */
  template<typename PEInfo>
  auto make_group_manager(
    size_type num_functions,
    size_type num_groups,
    PEInfo&& peinfo,
    GroupDistribution distribution = GroupDistribution::INVALID)
  {
    using GroupManager = DefaultGroupManager<PEInfo>;
    if (num_groups == 0) {
      num_groups = GroupManager::suggest_num_groups(num_functions);
    }
    if (distribution == GroupDistribution::INVALID) {
      distribution = GroupManager::suggest_distribution(num_functions);
    }
    return std::make_shared<GroupManager>(distribution, num_functions,
                                          num_groups, std::forward<PEInfo>(peinfo));
  }


  /**
   * A simple group manager for a single group distributed across all processes.
   */


  class SimpleGroupManager {

  private:
    size_type m_num_funcs;

  public:
    SimpleGroupManager(size_type num_funcs)
    : m_num_funcs(num_funcs)
    { }

    /**
     * Returns the number of functions.
     */
    size_type num_functions() const {
      return m_num_funcs;
    }

    /**
     * Returns the number of groups.
     */
    FunctionGroup num_groups() const {
      return 1;
    }

    /**
     * Returns the used distribution.
     */
    GroupDistribution distribution() const {
      return GroupDistribution::FULL;
    }

    /**
     * Returns the number of PEs used for computation of distributions.
     */
    int num_pes() const {
      return ttg::default_execution_context().size();
    }

    /**
     * Returns the number of groups the current process is involved with.
     */
    FunctionGroup num_local_groups() const {
      return 1;
    }

    template<typename Fn>
    void foreach_local_group(Fn&& fn) {
      fn(1);
    }

    /**
     * Returns the size of each group.
     */
    size_type group_size(size_type group) const {
      return m_num_funcs;
    }

    /**
     * Returns the range of processes [start, end) that a group is assigned to.
     * For example, with the FULL distribution, the range is [0, world_size).
     * With the BLOCK distribution, if there are 8 groups and 4 processes,
     * the first group is assigned to processes 0 and 1, the second group to processes 2 and 3, and so on.
     * If there are more groups than processes, then each process gets multiple groups
     * (e.g., process 0 gets groups 0, 1; process 1 gets 2, 3; ...).
     */
    std::pair<int, int> group_pes(FunctionGroup group) const {
      return std::pair<int, int>(0, ttg::default_execution_context().size());
    }

    /**
     * Maps the index of a function to its group.
     */
    size_type group_index(size_type func_idx) const {
      return 0;
    }

    /**
     * Returns the default group distribution.
     * If we compile for execution on the host, we use FULL distribution,
     * i.e., all processes get all groups.
     * If we compile for execution on the device and have more than MAX_SINGLE_GROUP_SIZE,
     * we use BLOCK distribution so that we distributed groups evenly across processes.
     */
    static GroupDistribution suggest_distribution(size_type num_functions) {
      return GroupDistribution::FULL;
    }

    /**
     * Suggests the number of groups based on the number of functions.
     * Up to MAX_SINGLE_GROUP_SIZE, we use one group. Beyond that, we split into evenly
     * sized groups. For example, if we have 1500 functions we suggest 2 groups of 750 functions each.
     */
    static FunctionGroup suggest_num_groups(size_type num_functions) {
      return 1;
    }
  };



  /**
   * Places the groups of a set of functions on sets of processes. With at most as many
   * groups as processes, group b gets a contiguous range of about nproc/ngroup processes (the
   * first nproc % ngroup groups one more); with more groups than processes, contiguous runs of
   * groups share a process. The functions of a group are then spread over its processes only, and
   * operations local to the functions stay within it.
   *
   * Groups that share a process also share its devices: each has a slot (s, n), the s-th of the
   * n groups on its process, and takes the s-th of n contiguous shares of the process's devices
   * (group_devices); a group with processes of its own has the slot (0, 1), all devices.
   */
  class FunctionGroupProcs {
    FunctionGroup m_num_groups;
    int m_num_pes;
    std::vector<std::pair<int, int>> m_ranges;   // explicit process ranges, if not empty
    std::vector<std::pair<int, int>> m_slots;    // their slots, if not empty (default: (0, 1))

  public:
    explicit FunctionGroupProcs(FunctionGroup num_groups = 1, int num_pes = ttg::default_execution_context().size())
    : m_num_groups(num_groups)
    , m_num_pes(num_pes)
    {
      if (num_groups < 1 || num_pes < 1) throw std::invalid_argument("FunctionGroupProcs: need a group and a process");
    }

    /// groups on explicit processes: group b on the processes ranges[b] = [first, last), e.g., the
    /// pairs of groups of two sets, each on the processes of one of its groups
    FunctionGroupProcs(std::vector<std::pair<int, int>> ranges, int num_pes, std::vector<std::pair<int, int>> slots = {})
    : m_num_groups(FunctionGroup(ranges.size()))
    , m_num_pes(num_pes)
    , m_ranges(std::move(ranges))
    , m_slots(std::move(slots))
    {
      if (m_ranges.empty() || num_pes < 1) throw std::invalid_argument("FunctionGroupProcs: need a group and a process");
      for (const auto& [first, last] : m_ranges) {
        if (first < 0 || first >= last || last > num_pes) throw std::invalid_argument("FunctionGroupProcs: invalid process range");
      }
      if (!m_slots.empty() && m_slots.size() != m_ranges.size())
        throw std::invalid_argument("FunctionGroupProcs: one slot per group");
      for (const auto& [s, n] : m_slots) {
        if (n < 1 || s < 0 || s >= n) throw std::invalid_argument("FunctionGroupProcs: invalid slot");
      }
    }

    /// groups placed as the groups homes[i] of this one: on their processes, in their slots (e.g.,
    /// the pairs of groups of two sets, each computed where one of its groups is)
    FunctionGroupProcs placed_as(const std::vector<FunctionGroup>& homes) const {
      std::vector<std::pair<int, int>> ranges, slots;
      for (FunctionGroup h : homes) {
        ranges.push_back(group_pes(h));
        slots.push_back(group_slot(h));
      }
      return FunctionGroupProcs(std::move(ranges), m_num_pes, std::move(slots));
    }

    FunctionGroup num_groups() const { return m_num_groups; }

    int num_pes() const { return m_num_pes; }

    /// the processes [first, last) of group b
    std::pair<int, int> group_pes(FunctionGroup b) const {
      assert(b >= 0 && b < m_num_groups);
      if (!m_ranges.empty()) return m_ranges[b];
      if (m_num_groups <= m_num_pes) {
        const int base = m_num_pes / m_num_groups, extra = m_num_pes % m_num_groups;
        const int first = b*base + std::min<int>(b, extra);
        return {first, first + base + (b < extra ? 1 : 0)};
      }
      const int pe = int((long(b) * m_num_pes) / m_num_groups);
      return {pe, pe + 1};
    }

    /// the slot (s, n) of group b: the s-th of the n groups on its process ((0, 1) for a group
    /// with processes of its own)
    std::pair<int, int> group_slot(FunctionGroup b) const {
      assert(b >= 0 && b < m_num_groups);
      if (!m_ranges.empty()) return m_slots.empty() ? std::pair<int, int>{0, 1} : m_slots[b];
      if (m_num_groups <= m_num_pes) return {0, 1};
      /* the groups on process pe are [ceil(pe*nb/np), ceil((pe+1)*nb/np)) */
      const long nb = m_num_groups, np = m_num_pes;
      const long pe = (long(b) * np) / nb;
      const long first = (pe * nb + np - 1) / np, last = ((pe + 1) * nb + np - 1) / np;
      return {int(b - first), int(last - first)};
    }

    /// the devices [first, last) of group b among the num_devices of each of its processes:
    /// its slot's share of them, or, with more groups on the process than devices, one device
    /// shared with others
    std::pair<int, int> group_devices(FunctionGroup b, int num_devices) const {
      const auto [s, n] = group_slot(b);
      if (num_devices < 1) return {0, 1};
      if (n <= num_devices) return {s * num_devices / n, (s + 1) * num_devices / n};
      const int d = int((long(s) * num_devices) / n);
      return {d, d + 1};
    }

    /// whether process pe is one of the processes of group b
    bool is_member(FunctionGroup b, int pe) const {
      const auto [first, last] = group_pes(b);
      return first <= pe && pe < last;
    }
  };


  /**
   * An explicit layout of a set of N functions in groups: group b holds the functions
   * [offset(b), offset(b) + group_size(b)) of the set, in order; the sizes may differ. A function's
   * index within the nodes of its group is its local index. The groups are placed on
   * processes (FunctionGroupProcs); the group manager interface (FunctionSet, make_start) counts as local
   * the groups whose processes include this process.
   */
  class FunctionGroupLayout {
    std::vector<size_type> m_offsets;   // num_groups + 1, ascending, from 0
    FunctionGroupProcs m_procs;
    int m_rank;

  public:
    /// groups of the given sizes, placed by procs (which must have as many groups)
    FunctionGroupLayout(const std::vector<size_type>& sizes, FunctionGroupProcs procs,
                int rank = ttg::default_execution_context().rank())
    : m_offsets(1, 0)
    , m_procs(procs)
    , m_rank(rank)
    {
      if (sizes.empty() || sizes.size() != std::size_t(procs.num_groups()))
        throw std::invalid_argument("FunctionGroupLayout: one size per group of procs");
      for (size_type s : sizes) m_offsets.push_back(m_offsets.back() + s);
    }

    /// N functions in num_groups groups whose sizes differ by at most one, on num_pes processes
    static FunctionGroupLayout even(size_type num_functions, FunctionGroup num_groups = 1,
                            int num_pes = ttg::default_execution_context().size(),
                            int rank = ttg::default_execution_context().rank()) {
      if (num_groups < 1 || size_type(num_groups) > std::max<size_type>(num_functions, 1))
        throw std::invalid_argument("FunctionGroupLayout::even: between 1 and num_functions groups");
      std::vector<size_type> sizes(num_groups);
      for (FunctionGroup b = 0; b < num_groups; ++b)
        sizes[b] = num_functions/num_groups + (size_type(b) < num_functions % num_groups ? 1 : 0);
      return FunctionGroupLayout(sizes, FunctionGroupProcs(num_groups, num_pes), rank);
    }

    size_type num_functions() const { return m_offsets.back(); }

    FunctionGroup num_groups() const { return FunctionGroup(m_offsets.size() - 1); }

    size_type group_size(FunctionGroup b) const {
      assert(b >= 0 && b < num_groups());
      return m_offsets[b+1] - m_offsets[b];
    }

    /// the index in the set of the first function of group b
    size_type offset(FunctionGroup b) const {
      assert(b >= 0 && b <= num_groups());
      return m_offsets[b];
    }

    /// the index in the set of function `local` of group b
    size_type global_index(FunctionGroup b, size_type local) const {
      assert(local < group_size(b));
      return m_offsets[b] + local;
    }

    /// the group and local index of function `global` of the set
    std::pair<FunctionGroup, size_type> locate(size_type global) const {
      assert(global < num_functions());
      const auto it = std::upper_bound(m_offsets.begin(), m_offsets.end(), global);
      const FunctionGroup b = FunctionGroup(it - m_offsets.begin() - 1);
      return {b, global - m_offsets[b]};
    }

    /// the group of function `global` of the set
    size_type group_index(size_type global) const { return locate(global).first; }

    /// the processes of the groups
    const FunctionGroupProcs& procs() const { return m_procs; }

    /// the processes [first, last) of group b
    std::pair<int, int> group_pes(FunctionGroup b) const { return m_procs.group_pes(b); }

    int num_pes() const { return m_procs.num_pes(); }

    GroupDistribution distribution() const {
      return (num_groups() == 1) ? GroupDistribution::FULL : GroupDistribution::BLOCK;
    }

    /// the number of groups whose processes include this process
    FunctionGroup num_local_groups() const {
      FunctionGroup n = 0;
      for (FunctionGroup b = 0; b < num_groups(); ++b) n += m_procs.is_member(b, m_rank);
      return n;
    }

    /// fn(b) for the groups whose processes include this process, until fn returns false
    template<typename Fn>
    void foreach_local_group(Fn&& fn) const {
      for (FunctionGroup b = 0; b < num_groups(); ++b) {
        if (m_procs.is_member(b, m_rank) && !fn(b)) break;
      }
    }
  };


  template<Dimension NDIM, typename GroupManager>
  class GroupedPartitionKeymap {

  public:
    static constexpr Dimension ndim() { return NDIM; }

  private:
    std::shared_ptr<GroupManager> m_group_manager;
    Level m_target_level; // Target level for partitioning

  public:
    GroupedPartitionKeymap(std::shared_ptr<GroupManager> group_manager,
                           const Level target_level=0)
    : m_group_manager(std::move(group_manager))
    , m_target_level(target_level)
    {
      int num_pe = m_group_manager->num_pes();
      if (m_target_level <= 0) {
        m_target_level = 1;
        int p = num_pe-1;
        while (p) {
          p >>= NDIM;
          m_target_level++;
        }
      }
    }

    /**
     * Maps a key to a process.
     * The key is used to determine the group, and the group is mapped to processes.
     */
    int operator()(const Key<NDIM>& key) const {
      auto group_procs = m_group_manager->group_pes(key.group());

      // Compute the hash value at the target level
      HashValue hash;
      if (key.level() <= m_target_level) {
        hash = key.hash();
      }
      else {
        hash = key.parent(key.level() - m_target_level).hash();
      }

      // Map the hash value to a process within the group range
      int num_pe = group_procs.second - group_procs.first;
      return (num_pe > 0) ? (group_procs.first + hash%num_pe) : 0;
    }

    /// Returns the group manager
    std::shared_ptr<GroupManager> group_manager() const {
      return m_group_manager;
    }

    /// Returns the target level for partitioning
    int initial_level() const {
      return m_target_level;
    }
  };

#if 0
  // Deduction guide for PartitionKeymap
  template<Dimension NDIM, typename GroupManagerT>
  PartitionKeymap(GroupManagerT&& group_manager, int np,
                  const Level target_level) -> PartitionKeymap<NDIM, GroupManagerT>;
#endif // 0


  /**
   * Creates a partition keymap for the given number of functions and world.
   * If the number of groups is 0, it will be computed based on the number of processes and functions.
   * The target level is used to determine the level at which the tree is partitioned in each group.
   * If the target level is 0, it will be computed based on the number of processes.
   * The group manager is created with the suggested number of groups and distribution.
   */
  template<Dimension NDIM>
  auto make_procmap(size_type num_functions, FunctionGroup num_groups = 1, const Level target_level=0,
                    ttg::World world = ttg::default_execution_context()) {
    using GroupManager = DefaultGroupManager<ProcessInfo>;
    return GroupedPartitionKeymap<NDIM, GroupManager>(
                make_group_manager(num_functions,
                                   num_groups > 0 ? std::min(static_cast<size_type>(num_groups), num_functions)
                                                   : GroupManager::suggest_num_groups(num_functions),
                                   ProcessInfo(world),
                                   (num_groups > world.size())
                                                   ? GroupDistribution::BLOCK
                                                   : GroupManager::suggest_distribution(num_functions)),
                target_level);
  }

  /**
   * Returns a device map for the given number of functions and and devics.
   * We use the procmap to determine the initial level, at least one level below the procmap.
   *
   */
  template<Dimension NDIM>
  auto make_devicemap(const GroupedPartitionKeymap<NDIM, DefaultGroupManager<ProcessInfo>>& procmap) {
    using GroupManager = DefaultGroupManager<DeviceInfo>;
    // set the initial level so we have at least one high-level node per device
    int num_devs = ttg::device::num_devices();
    int target_level = procmap.initial_level() + (num_devs + 7) / 8; // Adjust initial level based on number of devices
    return GroupedPartitionKeymap<NDIM, GroupManager>(
              make_group_manager(procmap.group_manager()->num_functions(),
                                 procmap.group_manager()->num_local_groups(),
                                 DeviceInfo(),
                                 GroupDistribution::FULL),
              target_level);
  }

} // namespace mra



#endif // MRA_MISC_FUNCTION_GROUPS_H
