#pragma once

#include <cstdint>
#include <vector>

namespace stowage {

using Bytes = std::int64_t;

// A block of memory that must stay intact from step `begin` up to, but not
// including, step `end`.
struct Buffer {
  std::int64_t begin;
  std::int64_t end;
  Bytes size;
};

// Time cut at every point where some buffer starts or ends. Between two cuts
// nothing changes, so each buffer covers a contiguous range of sections.
struct Sections {
  struct Span {
    int first;
    int last;  // exclusive
  };
  std::vector<Span> spans;  // one per buffer
  std::vector<Bytes> load;  // total size of the live buffers, per section
};

// Throws std::invalid_argument for empty lifetimes, negative sizes, or totals
// that do not fit in 63 bits.
Sections make_sections(const std::vector<Buffer>& buffers);

// No placement can be lower than the largest amount of memory live at once.
Bytes peak_load(const Sections& sections);

// The height of a placement. Throws std::logic_error if two buffers that are
// live at the same time overlap in memory.
Bytes checked_height(const std::vector<Buffer>& buffers, const std::vector<Bytes>& offsets);

}  // namespace stowage
