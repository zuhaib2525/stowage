#!/usr/bin/env python3
"""Time stowage and MiniMalloc on MiniMalloc's own set of hard problems.

Both get the capacity that the set specifies and stop at the first plan that fits.
Build both projects first, then pass the path of a MiniMalloc checkout.
"""

import argparse
import json
import pathlib
import platform
import re
import statistics
import subprocess
import time

CAPACITY = 1048576
HERE = pathlib.Path(__file__).parent


def seconds(command, limit):
    """Wall time, or None if the program failed or ran out of time, and its output."""
    start = time.perf_counter()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit + 5)
    except subprocess.TimeoutExpired:
        return None, ""
    taken = time.perf_counter() - start
    return (taken if done.returncode == 0 else None), done.stdout + done.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minimalloc", type=pathlib.Path)
    parser.add_argument("--stowage", type=pathlib.Path, default=HERE.parent / "build" / "stowage")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--limit", type=float, default=60, help="seconds per run")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    commit = subprocess.check_output(["git", "-C", args.minimalloc, "rev-parse", "HEAD"], text=True)
    report = {"cpu": cpu(), "system": platform.platform(), "limit": args.limit,
              "minimalloc": commit.strip(), "problems": {}}
    for path in sorted((args.minimalloc / "benchmarks" / "challenging").glob("*.csv")):
        reference = []
        for _ in range(3):
            taken, output = seconds([args.minimalloc / "build" / "minimalloc",
                                     f"--capacity={CAPACITY}", f"--input={path}",
                                     "--output=/dev/null"], args.limit)
            reference.append(taken)
        ours = []
        for seed in range(args.seeds):
            taken, output = seconds([args.stowage, "--quiet", "--capacity", str(CAPACITY),
                                     "--time-limit", str(args.limit), "--seed", str(seed), path],
                                    args.limit)
            height = int(re.search(r"height (\d+)", output)[1])
            ours.append(taken if height <= CAPACITY else None)
        name = path.name.split(".")[0]
        report["problems"][name] = {"buffers": len(path.read_text().splitlines()) - 1,
                                    "minimalloc": reference, "stowage": ours}
        solved = sorted(t if t is not None else float("inf") for t in ours)
        print(f"{name}  MiniMalloc {statistics.median(reference):6.2f} s   stowage median "
              f"{statistics.median(solved):6.2f} s, range {solved[0]:.2f} to {solved[-1]:.2f}",
              flush=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")


def cpu():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                       text=True).strip()
    return re.search(r"model name\s*: (.*)", pathlib.Path("/proc/cpuinfo").read_text())[1]


if __name__ == "__main__":
    main()
