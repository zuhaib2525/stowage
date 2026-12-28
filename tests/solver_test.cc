// Compares the planner with exhaustive search on small random problems. Usage:
//   solver_test [CASES] [SEED]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "../src/greedy.h"
#include "../src/plan.h"
#include "../src/search.h"

using namespace stowage;

namespace {

#define CHECK(condition)                                                   \
  do {                                                                     \
    if (!(condition)) {                                                    \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (false)

// Some optimal placement comes from adding the buffers in order of offset, each as
// low as it goes, so trying every order finds the optimum.
void try_every_order(const std::vector<Buffer>& buffers, std::vector<bool>& used,
                     std::vector<Bytes>& offsets, std::size_t placed, Bytes height, Bytes& best) {
  if (height >= best) return;
  if (placed == buffers.size()) {
    best = height;
    return;
  }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (used[i]) continue;
    offsets[i] = 0;
    for (std::size_t j = 0; j < buffers.size(); ++j) {
      if (used[j] && buffers[i].begin < buffers[j].end && buffers[j].begin < buffers[i].end) {
        offsets[i] = std::max(offsets[i], offsets[j] + buffers[j].size);
      }
    }
    used[i] = true;
    try_every_order(buffers, used, offsets, placed + 1,
                    std::max(height, offsets[i] + buffers[i].size), best);
    used[i] = false;
  }
}

Bytes exhaustive_height(const std::vector<Buffer>& buffers) {
  std::vector<bool> used(buffers.size());
  std::vector<Bytes> offsets(buffers.size());
  Bytes best = std::numeric_limits<Bytes>::max();
  try_every_order(buffers, used, offsets, 0, 0, best);
  return best;
}

std::vector<Buffer> random_buffers(std::mt19937& rng, int count) {
  const int steps = 2 + static_cast<int>(rng() % 9);
  const int sizes = 1 + static_cast<int>(rng() % 9);
  std::vector<Buffer> buffers;
  for (int i = 0; i < count; ++i) {
    const auto begin = static_cast<std::int64_t>(rng() % static_cast<unsigned>(steps));
    const auto end = begin + 1 + static_cast<std::int64_t>(rng() % static_cast<unsigned>(steps));
    buffers.push_back({begin, end, 1 + static_cast<Bytes>(rng() % static_cast<unsigned>(sizes))});
  }
  return buffers;
}

// Problems whose optimum is above their peak load are rare, and the smallest have
// eight buffers. These were found by random search. Changing one a little gives
// problems that are close to the edge on either side.
std::vector<Buffer> nearly_impossible_buffers(std::mt19937& rng) {
  static const std::vector<std::vector<Buffer>> known{
      {{5, 6, 2}, {4, 6, 2}, {3, 5, 1}, {2, 5, 1}, {0, 1, 1}, {1, 3, 2}, {2, 4, 1}, {0, 2, 2}},
      {{5, 8, 3}, {7, 8, 2}, {4, 7, 1}, {3, 7, 1}, {1, 2, 3}, {1, 4, 2}, {0, 1, 1}, {2, 5, 2}},
      {{3, 7, 4}, {5, 8, 3}, {3, 5, 1}, {2, 4, 4}, {7, 8, 5}, {4, 6, 1}, {1, 3, 5}, {4, 6, 1}},
      {{6, 8, 1}, {4, 8, 1}, {8, 9, 2}, {7, 10, 3}, {5, 7, 2}, {1, 6, 3}, {7, 9, 1}, {0, 4, 3}},
      {{0, 4, 4}, {1, 8, 2}, {7, 10, 3}, {8, 10, 4}, {1, 6, 1}, {0, 1, 3}, {5, 8, 2}, {5, 6, 2}},
      {{4, 6, 2}, {5, 6, 2}, {0, 3, 2}, {0, 2, 2}, {2, 5, 1}, {3, 5, 1}, {2, 4, 1}, {3, 4, 1}},
  };
  std::vector<Buffer> buffers = known[rng() % known.size()];
  const Bytes scale = 1 + static_cast<Bytes>(rng() % 3);
  for (Buffer& b : buffers) b.size *= scale;
  for (auto change = rng() % 3; change > 0; --change) {
    Buffer& b = buffers[rng() % buffers.size()];
    switch (rng() % 3) {
      case 0:
        b.size = std::max<Bytes>(1, b.size + (rng() % 2 == 0 ? 1 : -1));
        break;
      case 1:
        b.begin = std::max<std::int64_t>(0, b.begin - 1);
        break;
      default:
        ++b.end;
    }
  }
  std::shuffle(buffers.begin(), buffers.end(), rng);
  return buffers;
}

template <typename Exception>
bool throws(const std::function<void()>& action) {
  try {
    action();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

void matches_exhaustive_search(int cases, unsigned seed) {
  std::mt19937 rng(seed);
  int above_load = 0;
  for (int i = 0; i < cases; ++i) {
    const std::vector<Buffer> buffers = i % 2 == 0
                                            ? nearly_impossible_buffers(rng)
                                            : random_buffers(rng, 1 + static_cast<int>(rng() % 7));
    const Sections sections = make_sections(buffers);
    const Bytes best = exhaustive_height(buffers);
    above_load += best > peak_load(sections);

    const SearchOptions options{std::chrono::steady_clock::now() + std::chrono::seconds(60), rng(),
                                nullptr};
    const SearchResult found = search(sections, buffers, best, options);
    CHECK(found.outcome == Outcome::kPlaced);
    CHECK(checked_height(buffers, found.offsets) <= best);
    CHECK(search(sections, buffers, best - 1, options).outcome == Outcome::kImpossible);

    const Plan plan = make_plan(buffers, {.time_limit = 60.0, .threads = i % 50 == 0 ? 2u : 1u});
    CHECK(checked_height(buffers, plan.offsets) == plan.height);
    CHECK(plan.height == best);
    CHECK(plan.optimal());
  }
  // Otherwise the peak load would settle nearly every case and the search would go untested.
  CHECK(above_load > cases / 10);
}

// Cuts a full rectangle into buffers, so a perfect packing is known to exist.
void repacks_a_cut_rectangle() {
  std::mt19937 rng(5);
  for (int round = 0; round < 20; ++round) {
    struct Rect {
      std::int64_t t0, t1;
      Bytes y0, y1;
    };
    std::vector<Rect> rects{{0, 64, 0, 4096}};
    while (rects.size() < 40) {
      const std::size_t i = rng() % rects.size();
      const Rect r = rects[i];
      if (rng() % 2 == 0 && r.t1 - r.t0 > 1) {
        const auto t =
            r.t0 + 1 + static_cast<std::int64_t>(rng() % static_cast<unsigned>(r.t1 - r.t0 - 1));
        rects[i].t1 = t;
        rects.push_back({t, r.t1, r.y0, r.y1});
      } else if (r.y1 - r.y0 > 1) {
        const auto y =
            r.y0 + 1 + static_cast<Bytes>(rng() % static_cast<unsigned>(r.y1 - r.y0 - 1));
        rects[i].y1 = y;
        rects.push_back({r.t0, r.t1, y, r.y1});
      }
    }
    std::vector<Buffer> buffers;
    for (const Rect& r : rects) buffers.push_back({r.t0, r.t1, r.y1 - r.y0});
    std::shuffle(buffers.begin(), buffers.end(), rng);
    const Plan plan = make_plan(buffers, {.time_limit = 60.0});
    CHECK(checked_height(buffers, plan.offsets) == 4096);
  }
}

void handles_edges() {
  CHECK(make_plan({}, {}).height == 0);
  CHECK(make_plan({{0, 5, 0}, {1, 2, 0}}, {}).height == 0);
  CHECK(throws<std::invalid_argument>([] { make_plan({{3, 3, 1}}, {}); }));
  CHECK(throws<std::invalid_argument>([] { make_plan({{0, 1, -1}}, {}); }));
  CHECK(throws<std::invalid_argument>([] { make_plan({{0, 1, 1}}, {.alignment = 0}); }));
  const Bytes huge = std::numeric_limits<Bytes>::max() / 3;
  CHECK(throws<std::invalid_argument>([&] { make_plan({{0, 1, huge}, {0, 1, huge}}, {}); }));
  CHECK(throws<std::logic_error>([] { checked_height({{0, 2, 4}, {1, 3, 4}}, {0, 3}); }));

  const std::vector<Buffer> odd{{0, 2, 100}, {1, 3, 1}, {2, 4, 65}};
  const Plan aligned = make_plan(odd, {.alignment = 64});
  for (const Bytes offset : aligned.offsets) CHECK(offset % 64 == 0);
  CHECK(aligned.height == 192);

  // Sizes with no common factor and a height past 2^31 take the 64-bit search.
  const Bytes g = Bytes{1} << 31;
  const std::vector<Buffer> large{{0, 2, g + 1}, {1, 3, g}, {2, 4, g + 3}, {3, 5, 7}, {0, 5, g}};
  const Plan wide = make_plan(large, {.time_limit = 60.0});
  CHECK(checked_height(large, wide.offsets) == wide.height);
  CHECK(wide.height == exhaustive_height(large));

  const std::vector<Buffer> stop_early{{0, 2, 3}, {1, 3, 3}, {2, 4, 3}};
  CHECK(make_plan(stop_early, {.capacity = 100}).height <= 100);
}

}  // namespace

int main(int argc, char** argv) {
  handles_edges();
  repacks_a_cut_rectangle();
  matches_exhaustive_search(argc > 1 ? std::atoi(argv[1]) : 3000,
                            argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 1);
  std::puts("ok");
}
