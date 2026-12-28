#pragma once

#include <vector>

#include "problem.h"

namespace stowage {

enum class Order {
  kTime,      // as the program allocates them, like a first-fit allocator
  kSize,      // largest first, as TensorFlow Lite's greedy-by-size planner does
  kArea,      // largest size times lifetime first
  kLifetime,  // longest-lived first
};

// Places buffers one at a time, each at the lowest offset where it fits among
// the ones already placed.
std::vector<Bytes> first_fit(const std::vector<Buffer>& buffers, Order order);

}  // namespace stowage
