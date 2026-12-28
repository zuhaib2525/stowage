#include "search.h"

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <tuple>

namespace stowage {
namespace {

std::uint64_t mix(std::uint64_t x) {
  x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ x >> 27) * 0x94D049BB133111EBULL;
  return x ^ x >> 31;
}

struct Key {
  std::uint64_t a = 0;
  std::uint64_t b = 0;

  void add(std::uint64_t value) {
    a += mix(value + 0x9E3779B97F4A7C15ULL);
    b += mix(value ^ 0xD6E8FEB86659FD93ULL);
  }
  bool operator==(const Key&) const = default;
};

// Remembers situations that are known to be dead ends. A newer entry simply
// overwrites an older one in the same slot, so memory use is fixed.
class DeadEnds {
 public:
  explicit DeadEnds(std::size_t buffers)
      : slots_(std::bit_ceil(std::clamp<std::size_t>(buffers * buffers * 16, 1 << 10, 1 << 20))) {}
  bool contains(const Key& key) const { return slots_[key.a & (slots_.size() - 1)] == key; }
  void insert(const Key& key) { slots_[key.a & (slots_.size() - 1)] = key; }

 private:
  std::vector<Key> slots_;
};

// Places buffers from the bottom up. Every placement can be pushed down until
// each buffer rests on the floor or on another buffer, and those placements can
// all be built by always adding the next buffer in order of offset. So it is
// enough to try, at each step, the buffers that could come next in that order.
//
// The core idea and the use of per-section waste are from MiniMalloc (Moffitt,
// ASPLOS 2023). The cache of dead ends and the restarts guided by past conflicts
// are additions. docs/DESIGN.md has the argument for why the pruning is safe.
//
// Heights are kept in `Unit`. With 32 bits the scans over sections vectorise well.
template <typename Unit>
class Search {
 public:
  Search(const Sections& sections, const std::vector<Buffer>& buffers, Bytes capacity,
         const SearchOptions& options)
      : spans_(sections.spans),
        buffers_(buffers),
        capacity_(static_cast<Unit>(capacity)),
        options_(options),
        load_(sections.load.begin(), sections.load.end()),
        conflicts_(buffers.size(), 1.0),
        dead_ends_(buffers.size()),
        random_(options.seed) {
    std::map<std::tuple<int, int, Bytes>, int> kinds;
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      const auto next = static_cast<int>(kinds.size());
      size_.push_back(static_cast<Unit>(buffers[i].size));
      kind_.push_back(kinds.try_emplace({spans_[i].first, spans_[i].last, buffers[i].size}, next)
                          .first->second);
    }
  }

  SearchResult run() {
    SearchResult result;
    if (std::any_of(load_.begin(), load_.end(), [&](Unit l) { return l > capacity_; })) {
      result.outcome = Outcome::kImpossible;
      return result;
    }
    for (std::uint64_t round = 0;; ++round) {
      // Easy problems fall to a short run with the right order. Some need the same
      // orders with more patience, and the rest need the lessons from past conflicts.
      const std::uint64_t phase = round / kOrders;
      const bool plain = phase == 0 || phase == 3;
      choose_priorities(static_cast<int>(round % kOrders), plain            ? 0.0
                                                           : round % 2 == 0 ? 0.1
                                                                            : 0.3);
      follow_conflicts_ = !plain;
      if (round == kOrders) std::fill(conflicts_.begin(), conflicts_.end(), 1.0);
      nodes_left_ =
          phase == 3 ? kPatientNodes : kRoundNodes << std::min<std::uint64_t>(round / 400, 20);
      floor_.assign(load_.size(), 0);
      waiting_ = load_;
      offsets_.assign(buffers_.size(), 0);
      stopped_ = false;

      Frame& root = frame(0);
      root.members.resize(buffers_.size());
      std::iota(root.members.begin(), root.members.end(), 0);
      std::sort(root.members.begin(), root.members.end(),
                [&](int x, int y) { return span(x).first < span(y).first; });
      const bool placed = split(0, 0);
      result.nodes = nodes_;
      result.restarts = round;
      if (placed) {
        result.outcome = Outcome::kPlaced;
        result.offsets.assign(offsets_.begin(), offsets_.end());
        return result;
      }
      if (!stopped_) {
        result.outcome = Outcome::kImpossible;
        return result;
      }
      if (out_of_time_) return result;
    }
  }

 private:
  static constexpr std::uint64_t kOrders = 5;
  static constexpr std::uint64_t kRoundNodes = 2000;
  static constexpr std::uint64_t kPatientNodes = 30000;
  static constexpr Unit kUnset = std::numeric_limits<Unit>::max();

  struct Candidate {
    int buffer;
    Unit offset;
    double priority;
  };

  struct Group {
    std::size_t begin;  // range of members
    std::size_t end;
    int reach;  // end of the last section
  };

  // Scratch space for one level of the recursion, reused between visits.
  struct Frame {
    std::vector<int> members;  // unplaced buffers, by first section
    std::vector<Unit> rest;    // lowest offset any member can take, per section
    std::vector<Candidate> candidates;
    std::vector<Group> groups;
    std::vector<Unit> saved_floor;
    std::vector<Unit> saved_waiting;
  };

  const Sections::Span& span(int buffer) const { return spans_[static_cast<std::size_t>(buffer)]; }
  Unit size(int buffer) const { return size_[static_cast<std::size_t>(buffer)]; }
  Unit& floor(int section) { return floor_[static_cast<std::size_t>(section)]; }
  Unit& waiting(int section) { return waiting_[static_cast<std::size_t>(section)]; }

  Frame& frame(std::size_t depth) {
    while (frames_.size() <= depth) frames_.emplace_back();
    return frames_[depth];
  }

  // Ranks buffers by a combination of the largest load they live through, their
  // lifetime and their area. No single combination works for every problem.
  void choose_priorities(int order, double noise) {
    std::uniform_real_distribution<double> wobble(1.0 - noise, 1.0 + noise);
    std::vector<std::array<double, 3>> rank(buffers_.size());
    for (std::size_t i = 0; i < buffers_.size(); ++i) {
      const auto range = load_.begin();
      const double peak =
          static_cast<double>(*std::max_element(range + spans_[i].first, range + spans_[i].last));
      const double scale = noise > 0.0 ? wobble(random_) : 1.0;
      const double life = static_cast<double>(buffers_[i].end - buffers_[i].begin) * scale;
      const double area = life * static_cast<double>(buffers_[i].size);
      const double load = noise > 0.0 ? peak * (1.0 + 0.1 * (wobble(random_) - 1.0)) : peak;
      switch (order) {
        case 0:
          rank[i] = {load, life, area};
          break;
        case 1:
          rank[i] = {load, area, life};
          break;
        case 2:
          rank[i] = {life, area, load};
          break;
        case 3:
          rank[i] = {area, load, life};
          break;
        default:
          rank[i] = {static_cast<double>(buffers_[i].size) * scale, life, load};
      }
    }
    std::vector<std::size_t> sequence(buffers_.size());
    std::iota(sequence.begin(), sequence.end(), std::size_t{0});
    std::stable_sort(sequence.begin(), sequence.end(),
                     [&](std::size_t x, std::size_t y) { return rank[x] > rank[y]; });
    priority_.resize(buffers_.size());
    const double n = static_cast<double>(buffers_.size());
    for (std::size_t i = 0; i < sequence.size(); ++i) {
      priority_[sequence[i]] = 1.0 / (static_cast<double>(i) + n / 4.0);
    }
  }

  // Separates the members of the frame into groups that share no section and
  // places each on its own. If any group is a dead end, so is the whole.
  bool split(std::size_t depth, Unit last_offset) {
    Frame& f = frame(depth);
    const std::vector<int>& members = f.members;
    if (members.empty()) return true;
    const int first = span(members.front()).first;
    int reach = first;
    f.groups.clear();
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (span(members[i]).first >= reach) f.groups.push_back({i, i, reach});
      reach = std::max(reach, span(members[i]).last);
      f.groups.back().end = i + 1;
      f.groups.back().reach = reach;
    }
    if (f.groups.size() == 1) return place(depth, last_offset, first, reach);

    // Small groups first: if one of them is a dead end, it shows sooner.
    std::stable_sort(f.groups.begin(), f.groups.end(), [](const Group& x, const Group& y) {
      return x.end - x.begin < y.end - y.begin;
    });
    f.saved_floor.assign(floor_.begin() + first, floor_.begin() + reach);
    f.saved_waiting.assign(waiting_.begin() + first, waiting_.begin() + reach);
    for (const Group& g : f.groups) {
      frame(depth + 1).members.assign(members.begin() + static_cast<std::ptrdiff_t>(g.begin),
                                      members.begin() + static_cast<std::ptrdiff_t>(g.end));
      if (!place(depth + 1, last_offset, span(members[g.begin]).first, g.reach)) {
        // Groups before this one were placed and have to be taken out again.
        std::copy(f.saved_floor.begin(), f.saved_floor.end(), floor_.begin() + first);
        std::copy(f.saved_waiting.begin(), f.saved_waiting.end(), waiting_.begin() + first);
        return false;
      }
    }
    return true;
  }

  // Tries every member that could be the next one up. `first` and `reach` are the
  // sections that the members cover between them.
  bool place(std::size_t depth, Unit last_offset, int first, int reach) {
    if (should_stop()) return false;
    Frame& f = frame(depth);
    const std::vector<int>& members = f.members;
    f.rest.assign(static_cast<std::size_t>(reach - first), kUnset);
    f.candidates.clear();

    Key key;
    Unit lowest_top = kUnset;
    for (const int m : members) {
      const Sections::Span range = span(m);
      const Unit* const floors = floor_.data();
      Unit resting = 0;
      for (int s = range.first; s < range.last; ++s) resting = std::max(resting, floors[s]);
      const Unit offset = std::max(resting, last_offset);
      if (offset > capacity_ - size(m)) {
        conflicts_[static_cast<std::size_t>(m)] += 1.0;
        return false;
      }
      const Unit top = offset + size(m);
      lowest_top = std::min(lowest_top, top);
      Unit* const rests = f.rest.data();
      for (int s = range.first - first; s < range.last - first; ++s) {
        rests[s] = std::min(rests[s], offset);
      }
      // A buffer that would float above what is under it belongs earlier in the
      // order, where it has already been tried.
      const bool floating = resting < last_offset;
      key.add(static_cast<std::uint64_t>(kind_[static_cast<std::size_t>(m)]) << 1 |
              static_cast<std::uint64_t>(floating));
      if (!floating) f.candidates.push_back({m, offset, 0.0});
    }

    // Whatever lies below the lowest member in a section is lost for good.
    for (int s = first; s < reach; ++s) {
      if (waiting(s) == 0) continue;
      const Unit rest = f.rest[static_cast<std::size_t>(s - first)];
      if (rest > capacity_ - waiting(s)) {
        blame(members, s);
        return false;
      }
      key.add(mix(static_cast<std::uint64_t>(rest)) + static_cast<std::uint64_t>(s));
    }
    if (dead_ends_.contains(key)) return false;

    // Starting at or above `lowest_top` would leave room to slide another buffer
    // underneath, so a solution that does it has an equivalent that does not.
    std::erase_if(f.candidates, [&](const Candidate& c) { return c.offset >= lowest_top; });
    for (Candidate& c : f.candidates) {
      const auto i = static_cast<std::size_t>(c.buffer);
      c.priority = priority_[i] * (follow_conflicts_ ? conflicts_[i] : 1.0);
    }
    std::sort(f.candidates.begin(), f.candidates.end(), [](const Candidate& x, const Candidate& y) {
      if (x.offset != y.offset) return x.offset < y.offset;
      if (x.priority != y.priority) return x.priority > y.priority;
      return x.buffer < y.buffer;
    });

    for (std::size_t i = 0; i < f.candidates.size(); ++i) {
      const Candidate c = f.candidates[i];
      const auto same = [&](const Candidate& other) {
        return kind_[static_cast<std::size_t>(other.buffer)] ==
               kind_[static_cast<std::size_t>(c.buffer)];
      };
      const auto tried = f.candidates.begin() + static_cast<std::ptrdiff_t>(i);
      if (std::any_of(f.candidates.begin(), tried, same)) continue;
      const Sections::Span range = span(c.buffer);
      f.saved_floor.assign(floor_.begin() + range.first, floor_.begin() + range.last);
      for (int s = range.first; s < range.last; ++s) {
        floor(s) = c.offset + size(c.buffer);
        waiting(s) -= size(c.buffer);
      }
      offsets_[static_cast<std::size_t>(c.buffer)] = c.offset;
      std::vector<int>& rest = frame(depth + 1).members;
      rest.clear();
      std::copy_if(members.begin(), members.end(), std::back_inserter(rest),
                   [&](int m) { return m != c.buffer; });
      if (split(depth + 1, c.offset)) return true;
      std::copy(f.saved_floor.begin(), f.saved_floor.end(), floor_.begin() + range.first);
      for (int s = range.first; s < range.last; ++s) waiting(s) += size(c.buffer);
      if (stopped_) return false;
    }
    dead_ends_.insert(key);
    return false;
  }

  void blame(const std::vector<int>& members, int section) {
    for (const int m : members) {
      if (span(m).first > section) break;
      if (section < span(m).last) conflicts_[static_cast<std::size_t>(m)] += 1.0;
    }
  }

  bool should_stop() {
    ++nodes_;
    if (nodes_left_-- == 0) stopped_ = true;
    if (nodes_ % 256 == 0 &&
        (std::chrono::steady_clock::now() >= options_.deadline ||
         (options_.cancel != nullptr && options_.cancel->load(std::memory_order_relaxed)))) {
      stopped_ = out_of_time_ = true;
    }
    return stopped_;
  }

  const std::vector<Sections::Span>& spans_;
  const std::vector<Buffer>& buffers_;
  const Unit capacity_;
  const SearchOptions options_;
  const std::vector<Unit> load_;
  std::vector<Unit> size_;

  std::vector<int> kind_;      // equal for buffers that are interchangeable
  std::vector<Unit> floor_;    // top of what has been placed, per section
  std::vector<Unit> waiting_;  // total size still to be placed, per section
  std::vector<Unit> offsets_;
  std::vector<double> priority_;
  std::vector<double> conflicts_;  // how often each buffer was part of a dead end
  bool follow_conflicts_ = false;
  std::deque<Frame> frames_;  // stable addresses, as frames are added during the recursion
  // Being a dead end does not depend on the order in which things were tried, so
  // what one round learns is still true in the next.
  DeadEnds dead_ends_;
  std::mt19937_64 random_;
  std::uint64_t nodes_ = 0;
  std::uint64_t nodes_left_ = 0;
  bool stopped_ = false;
  bool out_of_time_ = false;
};

}  // namespace

SearchResult search(const Sections& sections, const std::vector<Buffer>& buffers, Bytes capacity,
                    const SearchOptions& options) {
  if (capacity < std::numeric_limits<std::int32_t>::max() && peak_load(sections) <= capacity) {
    return Search<std::int32_t>(sections, buffers, capacity, options).run();
  }
  return Search<Bytes>(sections, buffers, capacity, options).run();
}

}  // namespace stowage
