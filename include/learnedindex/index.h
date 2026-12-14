// =============================================================================
// index.h — two ways to use any index type.
//
// 1. Static (compile-time) interface. Any type with these members is an
//    index:
//        void        build(KeyView)
//        Position    lookup(Key) const noexcept
//        std::string name() const
//        std::size_t memory_bytes() const noexcept
//    Code templated on the index type (such as the benchmark hot loop) calls
//    lookup() directly, so it can inline it, with no indirect call per query.
//    `is_index_v<T>` checks the interface at compile time (C++17 has no
//    concepts, so this uses the detection idiom).
//
// 2. Dynamic (run-time) interface. `IIndex` is an abstract base class, and
//    `IndexAdapter<T>` wraps any static index behind it. Use this when the
//    index type is chosen at run time (a registry, a plugin, a C API). Each
//    lookup then costs one virtual call, and the benchmark reports that cost
//    as a separate row.
// =============================================================================
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "learnedindex/types.h"

namespace learnedindex {

// ---------------------------- static interface ------------------------------

template <class T, class = void>
struct is_index : std::false_type {};

// True only if every expression below compiles and has the right type.
template <class T>
struct is_index<T, std::void_t<decltype(std::declval<T&>().build(std::declval<KeyView>())),
                               decltype(std::declval<const T&>().lookup(Key{})),
                               decltype(std::declval<const T&>().name()),
                               decltype(std::declval<const T&>().memory_bytes())>>
    : std::bool_constant<
          std::is_same_v<decltype(std::declval<const T&>().lookup(Key{})), Position> &&
          noexcept(std::declval<const T&>().lookup(Key{}))> {};

template <class T>
inline constexpr bool is_index_v = is_index<T>::value;

// ---------------------------- dynamic interface -----------------------------

class IIndex {
 public:
  virtual ~IIndex() = default;
  virtual void build(KeyView sorted_keys) = 0;
  virtual Position lookup(Key key) const noexcept = 0;
  virtual std::string name() const = 0;
  virtual std::size_t memory_bytes() const noexcept = 0;

 protected:
  IIndex() = default;
  IIndex(const IIndex&) = default;
  IIndex& operator=(const IIndex&) = default;
};

// Wraps a statically-typed index behind the virtual interface.
template <class Impl>
class IndexAdapter final : public IIndex {
  static_assert(is_index_v<Impl>, "IndexAdapter<Impl>: Impl does not model the index interface");

 public:
  // Forwards constructor arguments to the wrapped index.
  template <class... Args>
  explicit IndexAdapter(Args&&... args) : impl_(std::forward<Args>(args)...) {}

  void build(KeyView sorted_keys) override { impl_.build(sorted_keys); }
  Position lookup(Key key) const noexcept override { return impl_.lookup(key); }
  std::string name() const override { return impl_.name(); }
  std::size_t memory_bytes() const noexcept override { return impl_.memory_bytes(); }

  Impl& impl() noexcept { return impl_; }
  const Impl& impl() const noexcept { return impl_; }

 private:
  Impl impl_;
};

// Convenience factory: make_index<RecursiveModelIndex>(10000).
template <class Impl, class... Args>
std::unique_ptr<IIndex> make_index(Args&&... args) {
  return std::make_unique<IndexAdapter<Impl>>(std::forward<Args>(args)...);
}

}  // namespace learnedindex
