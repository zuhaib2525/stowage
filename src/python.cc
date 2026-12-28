#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "allocator.h"
#include "greedy.h"
#include "plan.h"

namespace py = pybind11;
using namespace stowage;

namespace {

using Row = std::tuple<std::int64_t, std::int64_t, std::int64_t>;  // begin, end, size

std::vector<Buffer> to_buffers(const std::vector<Row>& rows) {
  std::vector<Buffer> buffers;
  buffers.reserve(rows.size());
  for (const auto& [begin, end, size] : rows) buffers.push_back({begin, end, size});
  return buffers;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  py::class_<Plan>(m, "Plan")
      .def_readonly("offsets", &Plan::offsets)
      .def_readonly("height", &Plan::height)
      .def_readonly("lower_bound", &Plan::lower_bound)
      .def_readonly("searched", &Plan::searched);
  m.def(
      "make_plan",
      [](const std::vector<Row>& rows, Bytes alignment, double time_limit, unsigned threads,
         std::uint64_t seed) {
        const std::vector<Buffer> buffers = to_buffers(rows);
        const py::gil_scoped_release unlocked;
        return make_plan(
            buffers,
            {.alignment = alignment, .time_limit = time_limit, .threads = threads, .seed = seed});
      },
      py::arg("buffers"), py::arg("alignment"), py::arg("time_limit"), py::arg("threads"),
      py::arg("seed"));

  py::enum_<Order>(m, "Order")
      .value("TIME", Order::kTime)
      .value("SIZE", Order::kSize)
      .value("AREA", Order::kArea)
      .value("LIFETIME", Order::kLifetime);
  m.def("first_fit", [](const std::vector<Row>& rows, Order order) {
    return first_fit(to_buffers(rows), order);
  });
  m.def("checked_height", [](const std::vector<Row>& rows, const std::vector<Bytes>& offsets) {
    return checked_height(to_buffers(rows), offsets);
  });

  m.def("start_recording", &start_recording);
  m.def("stop_recording", [] {
    std::vector<Row> rows;
    for (const Allocation& a : stop_recording()) rows.emplace_back(a.begin, a.end, a.size);
    return rows;
  });
  py::class_<Arena>(m, "Arena")
      .def(py::init<std::vector<std::int64_t>, std::vector<std::int64_t>, std::int64_t>())
      .def("start", &Arena::start)
      .def("stop", [](Arena& arena) {
        const ReplayStats stats = arena.stop();
        return py::make_tuple(stats.planned, stats.kept, stats.unplanned);
      });
}
