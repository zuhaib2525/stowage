# Design

stowage has two halves that only share a list of buffers: a solver that places buffers with known lifetimes in
as little memory as possible, and an allocator that makes PyTorch use such a placement.

## The placement problem

Each buffer has a size and a time during which it must stay intact. Buffers that are alive at the same time must
not overlap in memory. The goal is the lowest total height. This is dynamic storage allocation, which is
NP-hard, and it can be drawn as packing rectangles that may slide up and down but not sideways.

The largest amount of memory alive at any one time is a lower bound. A plan that reaches it is optimal. Four
greedy planners run first. If none reaches the bound, a search takes over.

## The search

The search answers a yes or no question: do all buffers fit below a given capacity? `make_plan` first asks for
the lower bound itself, with half of the time limit, and then bisects.

**What is tried.** Any placement can be pushed down until every buffer rests on the ground or on another one.
Such a placement can be rebuilt by adding buffers in order of offset. So at each step it is enough to try the
buffers that could come next in that order, each at the lowest offset it can take.

**When a branch is cut.**

- *Waste.* Time is cut into sections in which nothing starts or ends. In each section, whatever lies between the
  current surface and the lowest place any remaining buffer could take is lost. If that and the sizes still
  to be placed exceed the capacity, the branch is dead.
- *Room underneath.* If some remaining buffer would fit entirely below a candidate, the candidate cannot be
  next. A solution that skips the lower buffer can be improved by sliding it down, so another branch has it.
- *Independence.* Remaining buffers that share no section with each other are solved as separate groups. If one
  group fails, the others are not tried in other ways.

These ideas follow MiniMalloc (Moffitt, ASPLOS 2023). Two things are added.

**Dead ends are remembered.** What can still happen depends only on which buffers remain, the lowest place left in
each section, and which buffers would float above their support. The absolute surface below that does not matter.
A hash of those three is stored when a branch fails. Different orders of placing the same buffers often lead to
the same situation, and it is then recognised. The table has a fixed size and new entries replace old ones. A
hash match is not verified. With 128-bit hashes the chance of a false match is negligible, but it is not zero.

The third part of the key is easy to miss. The first version left it out and reported a solvable problem as
impossible.

**Restarts follow past conflicts.** No single order of trying candidates works for every problem. The search runs
in rounds with a limit on the number of steps. The first five rounds use fixed orders. Later rounds add random
noise and prefer buffers that were often involved in dead ends, similar to conflict-driven heuristics in SAT
solvers. Remembered dead ends stay valid between rounds, because failing does not depend on the order of the
attempts.

Heights are 32-bit integers after dividing by their common factor, when they fit. The inner loops over sections
then use vector instructions.

## The allocator

PyTorch asks a `c10::Allocator` for all CPU tensor memory. stowage installs its own, once. It passes everything on
to the previous allocator unless the calling thread is recording or replaying.

**Recording** notes the size of each allocation, and when it and each free happen. Memory that is still alive when
the recording stops, such as a loss that is returned, is marked and will not be planned.

**Replaying** goes through the recorded list. An allocation gets its planned address if its size is next on the list
or at most 64 places ahead. The second case covers runs that skip something.

**The plan is never trusted.** The arena keeps a map of the blocks in use. Before an address is handed out, its
range is checked against that map. If it is taken, or if no recorded size matches, the regular allocator serves
the request. A program that behaves differently from its recording therefore loses the benefit, not its data.

**Why not rewrite the model's graph instead?** The first plan was to trace the model with `make_fx` and pass `out=`
tensors that point into the arena. On CPU, `convolution` and `native_layer_norm` have no kernel that writes into a
given tensor. PyTorch provides an `out=` version that computes into new memory and copies, which defeats the
purpose. Working at the allocator also covers optimizers, scratch memory of kernels and code that cannot be
traced.

**Threads.** Only the thread that starts a recording or replay is affected. The order in which other threads allocate
changes from run to run, so it cannot be planned. PyTorch runs the backward pass of CPU tensors on the calling
thread. Any thread may free a block.

**Lifetime.** Tensors may outlive the `Arena` object. Its memory is returned when the last of them is gone.

## Testing

- The solver is compared with exhaustive search on random problems of up to eight buffers. Problems whose optimum
  lies above the lower bound are very rare at that size, so half of the cases are small changes to six known
  ones. Both answers are checked: that the optimum is reached and that one unit less is impossible.
- Rectangles cut from a full block have a known perfect packing, which the solver has to find.
- The allocator runs random programs that fill every tensor with its own value and check it for as long as the
  tensor lives. They replay the recorded program and then others in which up to 80% of the sizes are different.
- A training run in an arena must give bit-identical weights to one without.
- The overlap check was removed, then broken in one direction, and the arena was freed too early. The tests caught
  all three.
- The solver tests run under the address, undefined behaviour and thread sanitizers.

## References

- Moffitt. *MiniMalloc: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning.* ASPLOS 2023.
- Sekiyama, Imai, Negishi, Kawachiya. *Profile-guided memory optimization for deep neural networks.* 2018.
- Pisarchyk, Lee. *Efficient Memory Management for Deep Neural Net Inference.* 2020.
- Fomin, Koryabkin, Sheludko. *Peak-Memory Schedules You Can Trust.* 2026. It reorders operations, which stowage
  does not do.
