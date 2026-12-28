#!/usr/bin/env python3
"""Compare stowage and MiniMalloc on generated problems that neither was tuned on.

A full block is cut into rectangles at random and half of them then lose up to 12% of
their size. All of them still fit, and both solvers are asked to show it. The slack is
what makes this hard: in a perfect puzzle a wrong choice fails at once, but here it can
go unnoticed for long.
"""

import argparse
import json
import pathlib
import random
import re
import statistics
import tempfile

from solver import HERE, cpu, seconds

STEPS, CAPACITY = 60, 1024


def cut_block(rng, count):
    rectangles = [(0, STEPS, 0, CAPACITY)]
    while len(rectangles) < count:
        # Cutting larger pieces first keeps the sizes from becoming extreme.
        weights = [((b - a) * (d - c)) ** 0.5 for a, b, c, d in rectangles]
        i = rng.choices(range(len(rectangles)), weights)[0]
        a, b, c, d = rectangles[i]
        if rng.random() < 0.5:
            t = round(a + (b - a) * rng.uniform(0.15, 0.85))
            if a < t < b:
                rectangles[i : i + 1] = [(a, t, c, d), (t, b, c, d)]
        else:
            y = round(c + (d - c) * rng.uniform(0.15, 0.85))
            if c < y < d:
                rectangles[i : i + 1] = [(a, b, c, y), (a, b, y, d)]
    rng.shuffle(rectangles)
    return [(a, b, max(1, round((d - c) * (1 - 0.12 * rng.random()))) if rng.random() < 0.5 else d - c)
            for a, b, c, d in rectangles]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minimalloc", type=pathlib.Path)
    parser.add_argument("--stowage", type=pathlib.Path, default=HERE.parent / "build" / "stowage")
    parser.add_argument("--problems", type=int, default=15, help="per size")
    parser.add_argument("--limit", type=float, default=10, help="seconds per run")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    report = {"cpu": cpu(), "limit": args.limit, "sizes": {}}
    path = pathlib.Path(tempfile.mkdtemp()) / "problem.csv"
    for count in (60, 100, 140, 200):
        times = {"minimalloc": [], "stowage": []}
        for number in range(args.problems):
            rows = cut_block(random.Random(f"{count}-{number}"), count)
            path.write_text("id,lower,upper,size\n" + "".join(
                f"{i},{a},{b},{size}\n" for i, (a, b, size) in enumerate(rows)))
            taken, _ = seconds([args.minimalloc / "build" / "minimalloc", f"--capacity={CAPACITY}",
                                f"--timeout={int(args.limit)}s", f"--input={path}",
                                "--output=/dev/null"], args.limit)
            times["minimalloc"].append(taken if taken and taken < args.limit else None)
            taken, output = seconds([args.stowage, "--quiet", "--time-limit", str(args.limit),
                                     "--capacity", str(CAPACITY), path], args.limit)
            height = int(re.search(r"height (\d+)", output)[1])
            times["stowage"].append(taken if height <= CAPACITY else None)
        report["sizes"][count] = times
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        summary = [f"{name} solved {sum(t is not None for t in ts)}/{len(ts)}, median "
                   f"{statistics.median([t if t is not None else float('inf') for t in ts]):.3f} s"
                   for name, ts in times.items()]
        print(f"{count} buffers: {'; '.join(summary)}", flush=True)


if __name__ == "__main__":
    main()
