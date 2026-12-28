// Reads buffers as CSV (id,lower,upper,size), plans them and writes the same rows with
// an offset column. The format is the one MiniMalloc uses, so its files work here.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../src/plan.h"

namespace {

[[noreturn]] void usage() {
  std::fputs(
      "usage: stowage [--capacity BYTES] [--time-limit SECONDS] [--threads N] [--seed N] [--align "
      "BYTES]\n"
      "               [--quiet] FILE.csv\n",
      stderr);
  std::exit(2);
}

struct Row {
  std::string id;
  stowage::Buffer buffer;
};

std::vector<Row> read_rows(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(file, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "id,lower,upper,size") {
    throw std::runtime_error(path + ": the first line must be id,lower,upper,size");
  }
  std::vector<Row> rows;
  for (int number = 2; std::getline(file, line); ++number) {
    if (line.empty()) continue;
    std::istringstream fields(line);
    Row row;
    char c1 = 0;
    char c2 = 0;
    std::getline(fields, row.id, ',');
    fields >> row.buffer.begin >> c1 >> row.buffer.end >> c2 >> row.buffer.size;
    if (!fields || c1 != ',' || c2 != ',' || !(fields >> std::ws).eof()) {
      throw std::runtime_error(path + ", line " + std::to_string(number) + ": expected 4 fields");
    }
    rows.push_back(row);
  }
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  stowage::PlanOptions options;
  bool quiet = false;
  std::string path;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      const auto value = [&]() -> std::string {
        if (++i == argc) usage();
        return argv[i];
      };
      if (flag == "--capacity") {
        options.capacity = std::stoll(value());
      } else if (flag == "--time-limit") {
        options.time_limit = std::stod(value());
      } else if (flag == "--threads") {
        options.threads = static_cast<unsigned>(std::stoul(value()));
      } else if (flag == "--seed") {
        options.seed = std::stoull(value());
      } else if (flag == "--align") {
        options.alignment = std::stoll(value());
      } else if (flag == "--quiet") {
        quiet = true;
      } else if (flag.starts_with("--") || !path.empty()) {
        usage();
      } else {
        path = flag;
      }
    }
    if (path.empty()) usage();

    const std::vector<Row> rows = read_rows(path);
    std::vector<stowage::Buffer> buffers;
    for (const Row& row : rows) buffers.push_back(row.buffer);
    const auto start = std::chrono::steady_clock::now();
    const stowage::Plan plan = stowage::make_plan(buffers, options);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (!quiet) {
      std::puts("id,lower,upper,size,offset");
      for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i].id << ',' << buffers[i].begin << ',' << buffers[i].end << ','
                  << buffers[i].size << ',' << plan.offsets[i] << '\n';
      }
      std::cout.flush();
    }
    std::fprintf(stderr, "height %lld, lower bound %lld%s, %.3f s, %llu nodes\n",
                 static_cast<long long>(plan.height), static_cast<long long>(plan.lower_bound),
                 plan.optimal() ? " (optimal)" : "", elapsed.count(),
                 static_cast<unsigned long long>(plan.nodes));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "stowage: %s\n", error.what());
    return 1;
  }
}
