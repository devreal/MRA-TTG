#ifndef HAVE_MRA_FUNCTIONSET_H
#define HAVE_MRA_FUNCTIONSET_H

#include "mra/misc/function_groups.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/misc/key.h"
#include "mra/misc/hash.h"
#include "mra/misc/functiondata.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/tensor.h"


namespace mra {

  /**
   * A set of functions that can be evaluated in parallel.
   * Given a key, the FunctionSet returns a view of the functions
   * that belong to the group encoded in the key.
   *
   */
  template <typename FunctionType, typename GroupManager>
  class FunctionSet {

  public:

    using tensor_type = DenseTensor<FunctionType, 1>;
    using view_type = typename tensor_type::view_type;

    using function_type = FunctionType;

  private:
    tensor_type                    m_tensor;     // Number of groups for this function set
    std::shared_ptr<GroupManager> m_groupman;   // group manager for this function set

    static size_type accumulate_local_group_sizes(const std::shared_ptr<GroupManager>& groupman) {
      // Default implementation assumes each group has the same size
      size_type size = 0;
      groupman->foreach_local_group([&](FunctionGroup group){
        size += groupman->group_size(group);
        return true; // continue iterating
      });
      return size;
    }

    size_type offset_for_group(FunctionGroup group) const {
      // a group manager with a global layout (FunctionGroupLayout) knows the offset of each group
      if constexpr (requires { m_groupman->offset(group); }) {
        return m_groupman->offset(group);
      }
      // otherwise the functions of the local groups are stored one after the other
      size_type offset = 0;
      m_groupman->foreach_local_group([&](FunctionGroup b) {
        if (b == group) {
          return false; // stop iterating
        }
        offset += m_groupman->group_size(b);
        return true; // continue iterating
      });
      return offset;
    }

  public:

    FunctionSet(std::shared_ptr<GroupManager> groupman)
    : m_tensor(groupman->num_functions())
    , m_groupman(std::move(groupman))
    { }

    /// Returns the number of groups for this function set
    size_type num_functions() const {
      return m_groupman->num_functions();
    }

    size_type num_groups() const {
      return m_groupman->num_groups();
    }

    size_type num_local_groups() const {
      return m_groupman->num_local_groups();
    }

    size_type num_local_functions() const {
      return accumulate_local_group_sizes(m_groupman);
    }

    /**
     * Returns the number of functions for the given key.
     */
    template<Dimension NDIM>
    size_type num_functions(const Key<NDIM>& key) const {
      return m_groupman->group_size(key.group());
    }

    /**
     * Returns the view for all functions in the set.
     */
    const view_type current_view() const {
      return m_tensor.current_view();
    }

    /**
     * Returns the index, in the whole set, of the first function of the key's group, e.g., to
     * pick the per-function data (operators) of the functions of a node.
     */
    template<Dimension NDIM>
    size_type global_offset(const Key<NDIM>& key) const {
      if constexpr (requires { m_groupman->offset(key.group()); }) {
        return m_groupman->offset(key.group());
      }
      size_type offset = 0;
      for (FunctionGroup b = 0; b < key.group(); ++b) offset += m_groupman->group_size(b);
      return offset;
    }

    /**
     * Returns the view for the given key.
     */
    template<Dimension NDIM>
    const view_type current_view(const Key<NDIM>& key) const {
      // Default implementation returns the current view for the key
      size_type offset = offset_for_group(key.group());

      //std::cout << "Current view for key " << key << " at offset " << offset << std::endl;

      // view at proper offset
      return view_type(m_tensor.current_view().data() + offset, {num_functions(key)});
    }

    template<Dimension NDIM>
    const view_type host_view(const Key<NDIM>& key) const {
      // Default implementation returns the host view for the key
      size_type offset = offset_for_group(key.group());

      // view at proper offset
      return view_type(m_tensor.buffer().host_ptr() + offset, {num_functions(key)});
    }

    /**
     * Returns the group manager of this function set.
     */
    const std::shared_ptr<GroupManager>& groupman() const {
      return m_groupman;
    }

    /**
     * Returns the buffer containing the functions.
     */
    const auto& buffer() const {
      return m_tensor.buffer();
    }
  };

  template<typename FunctionType, typename GroupManager>
  std::shared_ptr<FunctionSet<FunctionType, GroupManager>>
  make_functionset(const std::shared_ptr<GroupManager>& groupman) {
    return std::make_shared<FunctionSet<FunctionType, GroupManager>>(groupman);
  }

  template<typename FunctionType>
  std::shared_ptr<FunctionSet<FunctionType, SimpleGroupManager>>
  make_functionset(size_type num_functions) {
    return std::make_shared<FunctionSet<FunctionType, SimpleGroupManager>>(SimpleGroupManager(num_functions));
  }

} // namespace mra

#endif // HAVE_MRA_FUNCTIONSET_H