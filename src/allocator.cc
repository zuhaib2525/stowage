#include "allocator.h"

#include <c10/core/Allocator.h>
#include <c10/core/CPUAllocator.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace stowage {
namespace {

// How far ahead to look for a matching size when a run skips some allocations.
constexpr std::size_t kLookahead = 64;

// Memory behind one arena. Blocks can be freed by any thread and at any time,
// including after the Arena object is gone.
struct Region {
  char* base = nullptr;
  std::size_t size = 0;
  std::map<std::size_t, std::size_t> live;  // start and end of each block in use
  bool abandoned = false;                   // the Arena is gone

  // Whatever the recording says, a block is only handed out if nothing that is
  // still in use overlaps it.
  bool reserve(std::size_t begin, std::size_t end) {
    const auto next = live.lower_bound(begin);
    if (next != live.end() && next->first < end) return false;
    if (next != live.begin() && std::prev(next)->second > begin) return false;
    live.emplace_hint(next, begin, end);
    return true;
  }
};

struct Recording {
  std::vector<Allocation> allocations;
  std::unordered_map<void*, std::size_t> alive;
  std::int64_t clock = 0;
};

struct Replay {
  const std::vector<std::int64_t>* sizes;
  const std::vector<std::int64_t>* offsets;
  Region* region;
  std::size_t next = 0;
  ReplayStats stats;
};

struct Session {
  std::optional<Recording> recording;
  std::optional<Replay> replay;
  bool active() const { return recording || replay; }
};

thread_local Session session;

// Guards the regions and every recording, since any thread may free a block.
std::mutex mutex;
// By base address. Never destroyed, because tensors may be freed during process exit.
auto& regions = *new std::map<char*, std::unique_ptr<Region>>;
Recording* current_recording = nullptr;  // one at a time in the whole process

c10::Allocator* regular = nullptr;

void release(void* data) {
  {
    const std::lock_guard lock(mutex);
    if (current_recording != nullptr) {
      const auto it = current_recording->alive.find(data);
      if (it != current_recording->alive.end()) {
        current_recording->allocations[it->second].end = current_recording->clock++;
        current_recording->alive.erase(it);
      }
    }
    auto* const address = static_cast<char*>(data);
    auto it = regions.upper_bound(address);
    if (it != regions.begin()) {
      Region& region = *(--it)->second;
      if (address < region.base + region.size) {
        region.live.erase(static_cast<std::size_t>(address - region.base));
        if (region.abandoned && region.live.empty()) {
          regular->raw_deallocate(region.base);
          regions.erase(it);
        }
        return;
      }
    }
  }
  regular->raw_deallocate(data);
}

class PlanningAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(std::size_t size) override {
    if (!session.active() || size == 0) return regular->allocate(size);
    void* data = session.replay ? replay(*session.replay, size) : nullptr;
    if (data == nullptr) data = regular->raw_allocate(size);
    if (session.recording) {
      const std::lock_guard lock(mutex);
      Recording& r = *session.recording;
      r.alive[data] = r.allocations.size();
      r.allocations.push_back({static_cast<std::int64_t>(size), r.clock++, -1});
    }
    return {data, data, &release, c10::Device(c10::DeviceType::CPU)};
  }

  // Also right for blocks that came from the regular allocator.
  c10::DeleterFnPtr raw_deleter() const override { return &release; }

  void copy_data(void* to, const void* from, std::size_t count) const override {
    default_copy_data(to, from, count);
  }

 private:
  static void* replay(Replay& r, std::size_t size) {
    const auto wanted = static_cast<std::int64_t>(size);
    const std::size_t limit = std::min(r.next + kLookahead, r.sizes->size());
    std::size_t i = r.next;
    while (i < limit && (*r.sizes)[i] != wanted) ++i;
    if (i == limit) {
      ++r.stats.unplanned;
      return nullptr;
    }
    r.next = i + 1;
    const std::int64_t offset = (*r.offsets)[i];
    if (offset < 0) {
      ++r.stats.kept;
      return nullptr;
    }
    const std::lock_guard lock(mutex);
    const auto begin = static_cast<std::size_t>(offset);
    if (!r.region->reserve(begin, begin + size)) {
      ++r.stats.unplanned;
      return nullptr;
    }
    ++r.stats.planned;
    return r.region->base + begin;
  }
};

// The allocator is put in place once and stays. It passes everything through
// unless the calling thread is recording or replaying.
void install() {
  static std::once_flag once;
  std::call_once(once, [] {
    regular = c10::GetCPUAllocator();
    if (regular->raw_deleter() == nullptr) {
      throw std::runtime_error("the current PyTorch CPU allocator cannot be wrapped");
    }
    static PlanningAllocator allocator;
    c10::SetCPUAllocator(&allocator);
  });
}

void require_idle() {
  if (session.active()) {
    throw std::logic_error("this thread is already recording or replaying");
  }
}

}  // namespace

void start_recording() {
  install();
  require_idle();
  const std::lock_guard lock(mutex);
  if (current_recording != nullptr) throw std::logic_error("another thread is recording");
  session.recording.emplace();
  current_recording = &*session.recording;
}

std::vector<Allocation> stop_recording() {
  if (!session.recording) throw std::logic_error("this thread is not recording");
  const std::lock_guard lock(mutex);
  std::vector<Allocation> result = std::move(session.recording->allocations);
  current_recording = nullptr;
  session.recording.reset();
  return result;
}

struct Arena::Script {
  std::vector<std::int64_t> sizes;
  std::vector<std::int64_t> offsets;
  Region* region = nullptr;
};

Arena::Arena(std::vector<std::int64_t> sizes, std::vector<std::int64_t> offsets,
             std::int64_t height) {
  if (sizes.size() != offsets.size())
    throw std::invalid_argument("one offset per size is required");
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] <= 0) throw std::invalid_argument("sizes must be positive");
    if (offsets[i] >= 0 && (offsets[i] > height || sizes[i] > height - offsets[i])) {
      throw std::invalid_argument("allocation " + std::to_string(i) + " does not fit in the arena");
    }
  }
  install();
  script_ = std::make_unique<Script>();
  script_->sizes = std::move(sizes);
  script_->offsets = std::move(offsets);
  auto region = std::make_unique<Region>();
  region->size = static_cast<std::size_t>(std::max<std::int64_t>(height, 1));
  region->base = static_cast<char*>(regular->raw_allocate(region->size));
  script_->region = region.get();
  const std::lock_guard lock(mutex);
  regions.emplace(region->base, std::move(region));
}

Arena::~Arena() {
  if (session.replay && session.replay->region == script_->region) session.replay.reset();
  const std::lock_guard lock(mutex);
  Region* const region = script_->region;
  region->abandoned = true;
  if (region->live.empty()) {
    regular->raw_deallocate(region->base);
    regions.erase(region->base);
  }
}

void Arena::start() {
  require_idle();
  session.replay = Replay{&script_->sizes, &script_->offsets, script_->region, 0, {}};
}

ReplayStats Arena::stop() {
  if (!session.replay || session.replay->region != script_->region) {
    throw std::logic_error("this thread is not replaying this arena");
  }
  const ReplayStats stats = session.replay->stats;
  session.replay.reset();
  return stats;
}

}  // namespace stowage
