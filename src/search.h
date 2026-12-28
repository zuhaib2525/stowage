#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

#include "problem.h"

namespace stowage {

enum class Outcome { kPlaced, kImpossible, kGaveUp };

struct SearchResult {
  Outcome outcome = Outcome::kGaveUp;
  std::vector<Bytes> offsets;  // only when placed
  std::uint64_t nodes = 0;
  std::uint64_t restarts = 0;
};

struct SearchOptions {
  std::chrono::steady_clock::time_point deadline;
  std::uint64_t seed = 0;
  const std::atomic<bool>* cancel = nullptr;
};

// Decides whether all buffers, whose sizes must be positive, fit below `capacity`. Complete: with
// enough time it either finds a placement or shows that there is none.
SearchResult search(const Sections& sections, const std::vector<Buffer>& buffers, Bytes capacity,
                    const SearchOptions& options);

}  // namespace stowage
