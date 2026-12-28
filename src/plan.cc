#include "plan.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "greedy.h"
#include "search.h"

namespace stowage {
namespace {

using Clock = std::chrono::steady_clock;

SearchResult search_on(unsigned threads, const Sections& sections,
                       const std::vector<Buffer>& buffers, Bytes capacity,
                       Clock::time_point deadline, std::uint64_t seed) {
  if (threads <= 1) return search(sections, buffers, capacity, {deadline, seed, nullptr});
  std::atomic<bool> decided{false};
  std::mutex mutex;
  SearchResult answer;
  std::uint64_t nodes = 0;
  std::vector<std::thread> workers;
  for (unsigned t = 0; t < threads; ++t) {
    workers.emplace_back([&, t] {
      SearchResult result = search(sections, buffers, capacity, {deadline, seed + t, &decided});
      const std::lock_guard lock(mutex);
      nodes += result.nodes;
      if (result.outcome == Outcome::kGaveUp || answer.outcome != Outcome::kGaveUp) return;
      answer = std::move(result);
      decided = true;
    });
  }
  for (std::thread& worker : workers) worker.join();
  answer.nodes = nodes;
  return answer;
}

}  // namespace

Plan make_plan(const std::vector<Buffer>& buffers, const PlanOptions& options) {
  if (options.alignment <= 0) throw std::invalid_argument("the alignment must be positive");
  if (options.threads == 0) throw std::invalid_argument("at least one thread is required");
  Plan plan;
  plan.offsets.assign(buffers.size(), 0);

  // Work in the largest unit that divides every rounded size. Empty buffers take
  // no space and would only confuse the search.
  std::vector<Buffer> scaled;
  std::vector<std::size_t> index;
  Bytes unit = 0;
  make_sections(buffers);  // validates the input before any arithmetic on it
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].size == 0) continue;
    Buffer b = buffers[i];
    b.size = (b.size + options.alignment - 1) / options.alignment * options.alignment;
    unit = std::gcd(unit, b.size);
    scaled.push_back(b);
    index.push_back(i);
  }
  if (scaled.empty()) return plan;
  for (Buffer& b : scaled) b.size /= unit;
  const Sections sections = make_sections(scaled);

  std::vector<Bytes> best;
  Bytes height = 0;
  for (const Order order : {Order::kSize, Order::kArea, Order::kLifetime, Order::kTime}) {
    std::vector<Bytes> offsets = first_fit(scaled, order);
    const Bytes h = checked_height(scaled, offsets);
    if (best.empty() || h < height) {
      best = std::move(offsets);
      height = h;
    }
  }

  // Aim for the lower bound first, since that is where most plans end up. After
  // that, bisect: `aim` skips targets that ran out of time, `proven` does not.
  Bytes proven = peak_load(sections);
  Bytes aim = std::max(proven, options.capacity / unit);
  const auto start = Clock::now();
  const auto budget = std::chrono::duration<double>(std::max(options.time_limit, 0.0));
  const auto deadline = start + std::chrono::duration_cast<Clock::duration>(budget);
  Bytes target = aim;
  while (aim < height && Clock::now() < deadline) {
    plan.searched = true;
    const auto now = Clock::now();
    const auto half = options.capacity > 0 ? deadline : now + (deadline - now) / 2;
    const SearchResult result =
        search_on(options.threads, sections, scaled, target, half, options.seed);
    plan.nodes += result.nodes;
    if (result.outcome == Outcome::kPlaced) {
      best = result.offsets;
      height = checked_height(scaled, best);
    } else {
      aim = target + 1;
      if (result.outcome == Outcome::kImpossible) proven = aim;
    }
    target = aim + (height - aim) / 2;
  }

  for (std::size_t i = 0; i < scaled.size(); ++i) plan.offsets[index[i]] = best[i] * unit;
  plan.height = height * unit;
  plan.lower_bound = proven * unit;
  return plan;
}

}  // namespace stowage
