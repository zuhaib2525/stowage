import functools
import json
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Callable, NamedTuple

from . import _native

ALIGNMENT = 64  # what PyTorch guarantees for CPU tensors


class Replay(NamedTuple):
    """What happened to the allocations of one replayed run."""

    planned: int
    kept: int
    unplanned: int


@dataclass(frozen=True)
class Trace:
    """The allocations of one run, as (begin, end, size) in the order they were made.

    Times count allocations and frees. ``end`` is -1 for memory that outlives the run,
    such as its results.
    """

    allocations: list[tuple[int, int, int]]

    @property
    def temporary(self) -> list[tuple[int, int, int]]:
        return [a for a in self.allocations if a[1] >= 0]

    @property
    def peak(self) -> int:
        """The most temporary memory in use at once, with sizes as requested."""
        changes = [(begin, size) for begin, _, size in self.temporary]
        changes += [(end, -size) for _, end, size in self.temporary]
        peak = current = 0
        for _, change in sorted(changes):
            current += change
            peak = max(peak, current)
        return peak

    def plan(self, time_limit: float = 10.0, threads: int = 1, seed: int = 0) -> "Arena":
        """Give every temporary allocation a fixed place in a single block of memory."""
        plan = _native.make_plan(self.temporary, ALIGNMENT, time_limit, threads, seed)
        return Arena(self, plan.offsets, plan.lower_bound)


def record(function: Callable, *args, **kwargs) -> tuple[Any, Trace]:
    """Call ``function`` and return its result with a trace of its allocations.

    Only the calling thread is watched. Kernels may allocate scratch memory on other
    threads, which stays with PyTorch's own allocator.
    """
    _native.start_recording()
    try:
        result = function(*args, **kwargs)
    finally:
        allocations = _native.stop_recording()
    return result, Trace(allocations)


class Arena:
    """A block of memory and a script for using it.

    Use it as a context manager around a run that allocates like the recorded one.
    Allocations that do not match go to PyTorch's allocator, and so does any whose place
    is still taken, so a different run is slower but never wrong.
    """

    def __init__(self, trace: Trace, offsets: list[int], lower_bound: int):
        rounded = [(begin, end, -(-size // ALIGNMENT) * ALIGNMENT)
                   for begin, end, size in trace.temporary]
        self.trace = trace
        self.offsets = offsets  # of trace.temporary, in the same order
        self.size: int = _native.checked_height(rounded, offsets)
        self.lower_bound = lower_bound
        self.last: Replay | None = None
        places = iter(offsets)
        script = [next(places) if end >= 0 else -1 for _, end, _ in trace.allocations]
        self._native = _native.Arena([size for _, _, size in trace.allocations], script, self.size)

    def save(self, path: str | PathLike) -> None:
        """Write the plan to a file, so that another process can start with it."""
        Path(path).write_text(json.dumps({
            "stowage_plan": 1, "allocations": self.trace.allocations, "offsets": self.offsets,
            "lower_bound": self.lower_bound}))

    @staticmethod
    def load(path: str | PathLike) -> "Arena":
        content = json.loads(Path(path).read_text())
        if not isinstance(content, dict) or content.get("stowage_plan") != 1:
            raise ValueError(f"{path} is not a plan written by this version of stowage")
        trace = Trace([tuple(a) for a in content["allocations"]])
        return Arena(trace, content["offsets"], content["lower_bound"])

    @property
    def optimal(self) -> bool:
        """Whether no plan for this trace could use a smaller block."""
        return self.size == self.lower_bound

    def __enter__(self) -> "Arena":
        self._native.start()
        return self

    def __exit__(self, *_) -> None:
        self.last = Replay(*self._native.stop())


def planned(function: Callable | None = None, *, time_limit: float = 10.0, threads: int = 1):
    """Make ``function`` run in planned memory.

    The first call records. Later calls replay, until one stops matching, for example
    because a batch has a new shape. The call after that records again.
    """
    if function is None:
        return functools.partial(planned, time_limit=time_limit, threads=threads)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if wrapper.arena is None:
            result, trace = record(function, *args, **kwargs)
            wrapper.arena = trace.plan(time_limit, threads)
            return result
        with wrapper.arena:
            result = function(*args, **kwargs)
        if wrapper.arena.last.unplanned > 0:
            wrapper.arena = None
        return result

    wrapper.arena = None
    return wrapper
