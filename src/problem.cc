#include "problem.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace stowage {

Sections make_sections(const std::vector<Buffer>& buffers) {
  std::vector<std::int64_t> cuts;
  Bytes total = 0;
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& b = buffers[i];
    if (b.begin >= b.end) {
      throw std::invalid_argument("buffer " + std::to_string(i) + " has an empty lifetime");
    }
    if (b.size < 0)
      throw std::invalid_argument("buffer " + std::to_string(i) + " has a negative size");
    // Half the range, so that adding any two heights is always safe.
    if (b.size > std::numeric_limits<Bytes>::max() / 2 - total) {
      throw std::invalid_argument("the buffers add up to more than 2^62 bytes");
    }
    total += b.size;
    cuts.push_back(b.begin);
    cuts.push_back(b.end);
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

  const auto section_of = [&](std::int64_t step) {
    return static_cast<int>(std::lower_bound(cuts.begin(), cuts.end(), step) - cuts.begin());
  };
  Sections result;
  result.load.assign(cuts.empty() ? 0 : cuts.size() - 1, 0);
  for (const Buffer& b : buffers) {
    const Sections::Span span{section_of(b.begin), section_of(b.end)};
    result.spans.push_back(span);
    for (int s = span.first; s < span.last; ++s) result.load[static_cast<std::size_t>(s)] += b.size;
  }
  return result;
}

Bytes peak_load(const Sections& sections) {
  if (sections.load.empty()) return 0;
  return *std::max_element(sections.load.begin(), sections.load.end());
}

Bytes checked_height(const std::vector<Buffer>& buffers, const std::vector<Bytes>& offsets) {
  if (offsets.size() != buffers.size()) throw std::logic_error("one offset per buffer is required");
  Bytes height = 0;
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& a = buffers[i];
    if (offsets[i] < 0)
      throw std::logic_error("buffer " + std::to_string(i) + " has a negative offset");
    height = std::max(height, offsets[i] + a.size);
    for (std::size_t j = 0; j < i; ++j) {
      const Buffer& b = buffers[j];
      const bool same_time = a.begin < b.end && b.begin < a.end;
      const bool same_place = offsets[i] < offsets[j] + b.size && offsets[j] < offsets[i] + a.size;
      if (same_time && same_place) {
        throw std::logic_error("buffers " + std::to_string(j) + " and " + std::to_string(i) +
                               " overlap");
      }
    }
  }
  return height;
}

}  // namespace stowage
