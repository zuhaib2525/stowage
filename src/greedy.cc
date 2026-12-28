#include "greedy.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace stowage {

std::vector<Bytes> first_fit(const std::vector<Buffer>& buffers, Order order) {
  const auto rank = [order](const Buffer& b) -> std::pair<double, double> {
    const auto size = static_cast<double>(b.size);
    const auto life = static_cast<double>(b.end - b.begin);
    switch (order) {
      case Order::kTime:
        return {-static_cast<double>(b.begin), 0.0};
      case Order::kSize:
        return {size, life};
      case Order::kArea:
        return {size * life, size};
      case Order::kLifetime:
        return {life, size};
    }
    return {};
  };
  std::vector<std::size_t> sequence(buffers.size());
  std::iota(sequence.begin(), sequence.end(), std::size_t{0});
  std::stable_sort(sequence.begin(), sequence.end(), [&](std::size_t a, std::size_t b) {
    return rank(buffers[a]) > rank(buffers[b]);
  });

  std::vector<Bytes> offsets(buffers.size(), 0);
  std::vector<std::size_t> placed;  // sorted by offset
  for (const std::size_t i : sequence) {
    const Buffer& b = buffers[i];
    Bytes offset = 0;
    for (const std::size_t j : placed) {
      const Buffer& other = buffers[j];
      if (b.begin >= other.end || other.begin >= b.end) continue;
      if (offset + b.size <= offsets[j]) break;
      offset = std::max(offset, offsets[j] + other.size);
    }
    offsets[i] = offset;
    const auto at =
        std::upper_bound(placed.begin(), placed.end(), offset,
                         [&](Bytes value, std::size_t j) { return value < offsets[j]; });
    placed.insert(at, i);
  }
  return offsets;
}

}  // namespace stowage
