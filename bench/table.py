#!/usr/bin/env python3
"""Print the README's tables from the files in bench/results."""

import json
import pathlib
import statistics
import sys

RESULTS = pathlib.Path(__file__).parent / "results"
MIB = 2**20


def median(values):
    return statistics.median(v if v is not None else float("inf") for v in values)


def main():
    machine = sys.argv[1] if len(sys.argv) > 1 else "xeon-2vcpu"
    load = lambda name: json.loads((RESULTS / f"{name}-{machine}.json").read_text())  # noqa: E731

    print("| Problem | Buffers | MiniMalloc | stowage, median | stowage, range |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, p in load("solver")["problems"].items():
        ours = p["stowage"]
        print(f"| {name} | {p['buffers']} | {median(p['minimalloc']):.2f} s | {median(ours):.2f} s | "
              f"{min(ours):.2f} to {max(ours):.2f} s |")

    print("\n| Buffers | MiniMalloc solved | stowage solved | MiniMalloc, median | stowage, median |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    unseen = load("unseen")
    for size, times in unseen["sizes"].items():
        cells = []
        for solver in ("minimalloc", "stowage"):
            middle = median(times[solver])
            solved = sum(t is not None for t in times[solver])
            cells.append((f"{solved} of {len(times[solver])}",
                          f"{middle:.2f} s" if middle < unseen["limit"] else "over the limit"))
        print(f"| {size} | {cells[0][0]} | {cells[1][0]} | {cells[0][1]} | {cells[1][1]} |")

    models = load("models")
    print("\n| Workload | Memory for the steps | with stowage | Step time | with stowage |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, runs in models["workloads"].items():
        used, times = [], []
        for mode in ("default", "planned"):
            used.append(statistics.median(r["peak_resident"] - r["idle_resident"] for r in runs[mode]) / MIB)
            times.append(statistics.median(r["step_seconds"] for r in runs[mode]) * 1000)
        print(f"| {name} | {used[0]:,.0f} MiB | {used[1]:,.0f} MiB ({used[1] / used[0] - 1:+.0%}) | "
              f"{times[0]:,.0f} ms | {times[1]:,.0f} ms |")

    print("\n| Workload | Allocations | Arena | above the lower bound | largest-first | in program order | Planning |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, runs in models["workloads"].items():
        plan = runs["plan"]
        above = [f"{plan[key] / plan['lower_bound'] - 1:.2%}" if plan[key] != plan["lower_bound"] else "0"
                 for key in ("arena", "first_fit_size", "first_fit_time")]
        print(f"| {name} | {plan['allocations']:,} | {plan['arena'] / MIB:.1f} MiB | {' | '.join(above)} | "
              f"{plan['plan_seconds']:.2f} s |")


if __name__ == "__main__":
    main()
