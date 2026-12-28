#pragma once

#include <cstdint>
#include <vector>

#include "problem.h"

namespace stowage {

struct PlanOptions {
  // Stop at the first plan that is no higher than this. Zero means as low as possible.
  Bytes capacity = 0;
  Bytes alignment = 1;       // offsets are multiples of this
  double time_limit = 10.0;  // seconds of search after the greedy planners
  unsigned threads = 1;      // more threads search from different random seeds
  std::uint64_t seed = 0;
};

struct Plan {
  std::vector<Bytes> offsets;
  Bytes height = 0;
  // Proven: no placement is lower than this. The plan is optimal when the two are equal.
  Bytes lower_bound = 0;
  std::uint64_t nodes = 0;
  bool searched = false;  // false when a greedy planner already reached the bound

  bool optimal() const { return height == lower_bound; }
};

Plan make_plan(const std::vector<Buffer>& buffers, const PlanOptions& options);

}  // namespace stowage
