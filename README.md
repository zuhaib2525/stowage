# stowage

Runs PyTorch CPU workloads inside one block of memory that is planned in advance. It records the allocations of
one training or inference step, finds a place for each of them, and serves later steps from that plan.

![Every allocation of a ResNet-50 training step, packed into one block](docs/resnet50-train.svg)

*One training step of ResNet-50. Each rectangle is an allocation: time runs to the right, memory upwards.
1,693 allocations that add up to 4,415 MiB fit in 705 MiB, which is the least possible.*

```python
import stowage

@stowage.planned
def step(images, labels):
    loss = loss_function(model(images), labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.detach()
```

The first call records and the following ones replay. The model and the optimizer need no changes, and results
are bit-identical.

## Results

**On real models.** Peak memory used by the steps, on top of the loaded model, in a fresh process. Median of 3
processes for each side.

| Workload | Memory for the steps | with stowage | Step time | with stowage |
| --- | ---: | ---: | ---: | ---: |
| resnet50 train | 1,163 MiB | 827 MiB (-29%) | 1,842 ms | 1,973 ms |
| vit_b_16 train | 949 MiB | 831 MiB (-12%) | 2,116 ms | 2,203 ms |
| densenet121 train | 1,224 MiB | 1,065 MiB (-13%) | 1,468 ms | 1,459 ms |
| mobilenet_v3_large train | 562 MiB | 396 MiB (-30%) | 413 ms | 409 ms |
| resnet50 infer | 170 MiB | 98 MiB (-42%) | 406 ms | 496 ms |
| efficientnet_b0 infer | 171 MiB | 104 MiB (-39%) | 120 ms | 137 ms |
| deeplabv3_mobilenet_v3_large infer | 67 MiB | 65 MiB (-3%) | 104 ms | 104 ms |

This saves memory, not time. The step times differ in both directions, by no more than two runs of the same
configuration do on this machine. ResNet-50 inference looks slower here, but when both variants took turns in one
process, stowage was 4% faster.

**Of the solver.** Placing buffers with known lifetimes in the least memory is NP-hard.
[MiniMalloc](https://github.com/google/minimalloc) from Google is a strong solver for it and comes with eleven hard
problems. Both solvers get the same capacity, on one thread. stowage uses randomness, so it ran with ten
different seeds.

| Problem | Buffers | MiniMalloc | stowage, median | stowage, range |
| --- | ---: | ---: | ---: | ---: |
| A | 154 | 5.51 s | 0.07 s | 0.03 to 0.07 s |
| B | 170 | 3.71 s | 1.90 s | 0.05 to 4.51 s |
| C | 203 | 0.68 s | 0.06 s | 0.03 to 0.23 s |
| D | 213 | 3.69 s | 0.59 s | 0.48 to 0.86 s |
| E | 215 | 3.96 s | 1.55 s | 0.80 to 16.02 s |
| F | 296 | 6.30 s | 0.01 s | 0.01 to 0.01 s |
| G | 308 | 1.36 s | 0.16 s | 0.08 to 0.17 s |
| H | 316 | 2.01 s | 0.62 s | 0.08 to 0.98 s |
| I | 374 | 4.32 s | 2.93 s | 1.17 to 52.29 s |
| J | 409 | 1.64 s | 0.02 s | 0.02 to 0.02 s |
| K | 454 | 0.66 s | 0.15 s | 0.14 to 0.24 s |

stowage is faster in the median on all eleven, but its worst runs on B, E and I are slower than MiniMalloc. Its
restart settings were chosen while looking at these problems. So here is a second set, generated at random and not used
for tuning, with a limit of 10 seconds:

| Buffers | MiniMalloc solved | stowage solved | MiniMalloc, median | stowage, median |
| ---: | ---: | ---: | ---: | ---: |
| 60 | 19 of 20 | 20 of 20 | 0.00 s | 0.00 s |
| 100 | 18 of 20 | 20 of 20 | 0.01 s | 0.01 s |
| 140 | 9 of 20 | 16 of 20 | over the limit | 0.03 s |
| 200 | 5 of 20 | 12 of 20 | over the limit | 0.47 s |

MiniMalloc solved none that stowage did not.

**Of the plans.** The peak of live memory is a lower bound for any plan. Greedy planners come close to it on these
models, and the search closes most of the rest:

| Workload | Allocations | Arena | above the lower bound | largest-first | in program order | Planning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 train | 1,693 | 705.1 MiB | 0 | 0.36% | 11.67% | 1.51 s |
| vit_b_16 train | 1,066 | 467.3 MiB | 0 | 0.75% | 2.34% | 0.07 s |
| densenet121 train | 3,922 | 998.5 MiB | 0.12% | 0.12% | 1.08% | 10.11 s |
| mobilenet_v3_large train | 1,880 | 344.4 MiB | 0 | 0.38% | 7.27% | 0.18 s |
| resnet50 infer | 378 | 85.8 MiB | 0 | 0 | 21.43% | 0.00 s |
| efficientnet_b0 infer | 565 | 88.8 MiB | 0 | 0 | 10.34% | 0.00 s |
| deeplabv3_mobilenet_v3_large infer | 513 | 30.6 MiB | 0 | 0 | 19.99% | 0.00 s |

**Setup.** Virtual machine with 2 vCPUs (Intel Xeon, 2.10 GHz), Linux, GCC 13.3, PyTorch 2.16.0, torchvision
0.29.2, glibc's allocator as the baseline. Batches of 8 images (4 for ViT and DeepLab) at 224 × 224 and random weights. Raw
numbers are in [bench/results](bench/results).

## Install

You need a C++20 compiler, CMake 3.24, and PyTorch 2.4 or later. The extension is compiled against the PyTorch
that is already installed.

```sh
pip install torch scikit-build-core pybind11
pip install --no-build-isolation git+https://github.com/zuhaib2525/stowage
```

Every push is tested on Linux and on macOS with Apple silicon.

## Use

Recording once and reusing the plan in later processes gives the lowest memory use, because the recording itself
runs in ordinary memory:

```python
_, trace = stowage.record(step, images, labels)
arena = trace.plan(time_limit=10)
print(arena.size, arena.optimal)
arena.save("step.plan")

# in another process
arena = stowage.Arena.load("step.plan")
for images, labels in batches:
    with arena:
        step(images, labels)
print(arena.last)  # Replay(planned=1693, kept=1, unplanned=0)
```

- Record the second or third step. The first one also creates things that stay, such as momentum buffers.
- Clear gradients at the end of the step. If they live until the next one, they cannot be part of the plan.
- Batches with a new shape need a new plan. Until then they run correctly, but partly in ordinary memory.

The solver also works on its own, on the CSV files that MiniMalloc uses:

```sh
cmake -S . -B build && cmake --build build
build/stowage --time-limit 10 buffers.csv
```

## How it works

```mermaid
flowchart LR
  S[One step] -->|allocations and frees| R[Trace]
  R --> G[Greedy planners]
  G -->|above the lower bound| B[Branch and bound]
  G -->|optimal| P[Plan]
  B --> P
  P --> A[Arena]
  N[Next steps] -->|allocate| C{Is the place free?}
  A --> C
  C -->|yes| U[Planned address]
  C -->|no| D[Ordinary allocator]
```

- **Allocator.** stowage wraps PyTorch's CPU allocator, so it sees every tensor, including those of optimizers and
  the scratch memory of kernels.
- **Safety.** The plan is never trusted. Before an address is handed out, the arena checks that nothing alive
  overlaps it. A step that differs from the recorded one falls back to ordinary memory where it differs.
- **Solver.** Branch and bound in the style of MiniMalloc, plus a cache of dead ends that survives restarts, and
  restarts that focus on the buffers that caused past conflicts.

[docs/DESIGN.md](docs/DESIGN.md) explains the search, why its shortcuts are safe, and how it is tested.

## Limitations

- CPU only. CUDA has its own caching allocator, which would need a separate implementation.
- Only the thread that runs the step is planned. Scratch memory that kernels allocate on worker threads is not.
- Results that outlive the step are not planned.
- The order of operations is taken as given. Reordering them can lower the peak further.
- Steps with data-dependent shapes gain little, because their allocations differ each time.
- Allocations served by stowage do not show up in PyTorch's memory profiler.

## License

[MIT](LICENSE)
