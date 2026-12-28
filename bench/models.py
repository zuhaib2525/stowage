#!/usr/bin/env python3
"""Compare PyTorch's CPU allocator with a planned arena on models from torchvision.

One process records a step and saves the plan. After that, every measurement runs in a
fresh process from its first step and the two modes alternate, because the C library
changes how it serves large allocations as a process gets older. Linux only: the peak
resident memory comes from /proc.
"""

import argparse
import json
import pathlib
import platform
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time

WORKLOADS = ["resnet50 train", "vit_b_16 train", "densenet121 train", "mobilenet_v3_large train",
             "resnet50 infer", "efficientnet_b0 infer", "deeplabv3_mobilenet_v3_large infer"]
WARM_UP = 3
STEPS = 10


def make_step(workload):
    import torch
    import torchvision.models as models

    name, kind = workload.split()
    torch.manual_seed(0)
    segmentation = name.startswith("deeplab")
    model = (models.segmentation if segmentation else models).__dict__[name](
        weights=None, **({"weights_backbone": None} if segmentation else {}))
    batch = 4 if name.startswith("vit") or segmentation else 8
    images, labels = torch.randn(batch, 3, 224, 224), torch.randint(1000, (batch,))
    if kind == "infer":
        model.eval()

        def step():
            with torch.inference_mode():
                return model(images)
        return step

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def step():
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        # At the end and not at the start, so that gradients do not outlive the step.
        optimizer.zero_grad(set_to_none=True)
        return loss.detach()
    return step


def status(field):
    text = pathlib.Path("/proc/self/status").read_text()
    return int(re.search(rf"{field}:\s+(\d+) kB", text)[1]) * 1024


def record(workload, plan_path):
    import stowage
    from stowage import _native

    step = make_step(workload)
    step()
    step()
    _, trace = stowage.record(step)
    start = time.perf_counter()
    arena = trace.plan(time_limit=10)
    arena.save(plan_path)
    plan_seconds = time.perf_counter() - start
    rounded = [(begin, end, -(-size // 64) * 64) for begin, end, size in trace.temporary]
    result = {"plan_seconds": plan_seconds, "arena": arena.size,
              "lower_bound": arena.lower_bound, "allocations": len(trace.temporary),
              "requested": sum(size for _, _, size in trace.temporary), "peak": trace.peak}
    for order in ("TIME", "SIZE", "AREA", "LIFETIME"):
        offsets = _native.first_fit(rounded, getattr(_native.Order, order))
        result[f"first_fit_{order.lower()}"] = _native.checked_height(rounded, offsets)
    return result


def measure(workload, mode, plan_path):
    import torch

    import stowage

    step = make_step(workload)
    arena = stowage.Arena.load(plan_path) if mode == "planned" else None

    def run():
        if arena is None:
            return step()
        with arena:
            return step()

    # Restart the high-water mark, so that importing and building the model do not count.
    pathlib.Path("/proc/self/clear_refs").write_text("5")
    idle = status("VmRSS")
    for _ in range(WARM_UP):
        run()
    before = resource.getrusage(resource.RUSAGE_SELF)
    times = []
    for _ in range(STEPS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    after = resource.getrusage(resource.RUSAGE_SELF)
    return {"step_seconds": statistics.median(times), "peak_resident": status("VmHWM"),
            "idle_resident": idle, "threads": torch.get_num_threads(),
            "faults_per_step": (after.ru_minflt - before.ru_minflt) / STEPS,
            "unplanned": arena.last.unplanned if arena else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--only", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.only:
        mode, workload, plan_path = args.only
        result = (record(workload, plan_path) if mode == "record"
                  else measure(workload, mode, plan_path))
        args.output.write_text(json.dumps(result))
        return

    import torch
    import torchvision

    cpu = re.search(r"model name\s*: (.*)", pathlib.Path("/proc/cpuinfo").read_text())[1]
    report = {"cpu": cpu, "system": platform.platform(), "torch": torch.__version__,
              "torchvision": torchvision.__version__, "steps": STEPS, "workloads": {}}
    scratch = pathlib.Path(tempfile.mkdtemp())

    def fresh_process(mode, workload):
        subprocess.run([sys.executable, __file__, "--output", scratch / "result.json", "--only",
                        mode, workload, scratch / "plan.json"], check=True)
        return json.loads((scratch / "result.json").read_text())

    for workload in WORKLOADS:
        plan = fresh_process("record", workload)
        runs = {"default": [], "planned": []}
        for _ in range(args.repeats):
            for mode, results in runs.items():
                results.append(fresh_process(mode, workload))
        report["workloads"][workload] = {"plan": plan, **runs}
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        shown = [f"{mode}: {statistics.median(r['step_seconds'] for r in results) * 1000:.0f} ms, "
                 f"{statistics.median(r['peak_resident'] for r in results) / 2**20:.0f} MiB"
                 for mode, results in runs.items()]
        print(f"{workload:36} {'   '.join(shown)}", flush=True)


if __name__ == "__main__":
    main()
