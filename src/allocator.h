#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace stowage {

// One allocation of a recorded run. Times count allocations and frees together.
struct Allocation {
  std::int64_t size;
  std::int64_t begin;
  std::int64_t end;  // -1 if it was still alive when the recording stopped
};

struct ReplayStats {
  std::uint64_t planned = 0;    // served from the arena
  std::uint64_t kept = 0;       // expected to outlive the run, so never planned
  std::uint64_t unplanned = 0;  // did not match the recording
};

// Recording and replaying affect PyTorch CPU allocations made by the calling
// thread between start and stop. Other threads are left alone. A thread can do
// one of the two at a time.
void start_recording();
std::vector<Allocation> stop_recording();

// A single block of memory with a fixed place for every allocation of a run.
class Arena {
 public:
  // An offset of -1 marks an allocation to pass on to the regular allocator.
  Arena(std::vector<std::int64_t> sizes, std::vector<std::int64_t> offsets, std::int64_t height);
  // Tensors that still live in the arena keep its memory alive.
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  void start();
  ReplayStats stop();

 private:
  struct Script;
  std::unique_ptr<Script> script_;
};

}  // namespace stowage
