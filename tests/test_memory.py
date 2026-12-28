import gc
import random
import threading

import pytest
import torch
import torch.nn.functional as F

import stowage
from stowage import _native


def make_step(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
        torch.nn.Flatten(), torch.nn.Linear(8 * 16 * 16, 32), torch.nn.GELU(), torch.nn.Linear(32, 5))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    def step(batch=4):
        images, labels = torch.randn(batch, 3, 16, 16), torch.randint(5, (batch,))
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        return loss.detach()

    return model, step


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.state_dict().values()])



def test_training_is_bit_identical():
    expected_model, expected_step = make_step()
    expected = [expected_step() for _ in range(6)]
    model, step = make_step()
    actual = [step(), step()]
    loss, trace = stowage.record(step)
    actual.append(loss)
    arena = trace.plan()
    for _ in range(3):
        with arena:
            actual.append(step())
        assert arena.last.unplanned == 0
        assert arena.last.planned == len(trace.temporary) > 0
    assert torch.equal(torch.stack(actual), torch.stack(expected))
    assert torch.equal(weights(model), weights(expected_model))


def test_plan_covers_the_peak_and_nothing_overlaps():
    _, step = make_step()
    step()
    _, trace = stowage.record(step)
    arena = trace.plan()
    assert trace.peak <= arena.lower_bound <= arena.size
    rounded = [(begin, end, -(-size // 64) * 64) for begin, end, size in trace.temporary]
    assert _native.checked_height(rounded, arena.offsets) == arena.size
    assert all(offset % 64 == 0 for offset in arena.offsets)


def test_a_saved_plan_serves_a_new_program_from_its_first_step(tmp_path):
    _, step = make_step()
    step()
    _, trace = stowage.record(step)
    trace.plan().save(tmp_path / "step.json")

    expected_model, expected_step = make_step(seed=1)
    for _ in range(3):
        expected_step()
    model, step = make_step(seed=1)
    arena = stowage.Arena.load(tmp_path / "step.json")
    for i in range(3):
        with arena:
            step()
        # The first step also creates the momentum buffers, which the plan does not have.
        assert arena.last.unplanned == 0 or i == 0
        assert arena.last.planned > 2 * arena.last.unplanned
    assert torch.equal(weights(model), weights(expected_model))

    (tmp_path / "other.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="not a plan"):
        stowage.Arena.load(tmp_path / "other.json")


def test_a_different_run_is_still_correct():
    _, step = make_step()
    step()
    _, trace = stowage.record(step)
    arena = trace.plan()
    _, plain = make_step(seed=3)
    _, replayed = make_step(seed=3)
    for batch in (7, 1, 4):
        torch.manual_seed(batch)
        expected = plain(batch)
        torch.manual_seed(batch)
        with arena:
            actual = replayed(batch)
        assert torch.equal(actual, expected)


def test_a_tensor_kept_against_the_plan_is_not_overwritten():
    kept = []

    def work(keep=False):
        first = torch.full((1000,), 1.0)
        if keep:
            kept.append(first)
        del first
        return float(torch.full((1000,), 2.0).sum())

    _, trace = stowage.record(work)
    arena = trace.plan()
    assert arena.size < 2 * 4000  # the two take turns in the same place
    with arena:
        assert work(keep=True) == 2000.0
    assert arena.last.unplanned == 1
    assert torch.equal(kept[0], torch.ones(1000))
    with arena:
        work()
    assert torch.equal(kept[0], torch.ones(1000))


def test_memory_outlives_the_arena_object():
    def work():
        return torch.arange(5000)

    _, trace = stowage.record(lambda: work() is None)
    arena = trace.plan()
    with arena:
        survivor = work()
    assert arena.last.planned == 1
    del arena
    gc.collect()
    others = [torch.zeros(5000) for _ in range(50)]
    assert torch.equal(survivor, torch.arange(5000)) and others


def test_another_thread_may_free_and_allocates_normally():
    def work():
        shared = [torch.ones(3000)]
        other = threading.Thread(target=lambda: (shared.pop(), torch.zeros(3000)))
        other.start()
        other.join()
        return float(torch.full((3000,), 4.0)[0])

    _, trace = stowage.record(work)
    assert len(trace.allocations) == len(trace.temporary) == 2
    arena = trace.plan()
    for _ in range(20):
        with arena:
            assert work() == 4.0
        assert arena.last == stowage.Replay(planned=2, kept=0, unplanned=0)


def test_errors_leave_a_clean_state():
    with pytest.raises(ZeroDivisionError):
        stowage.record(lambda: 1 / 0)
    _, trace = stowage.record(lambda: torch.ones(10).sum().item())
    arena = trace.plan()
    with pytest.raises(ZeroDivisionError), arena:
        1 / 0
    with arena, pytest.raises(RuntimeError, match="already"), arena:
        pass
    with pytest.raises(RuntimeError, match="not recording"):
        _native.stop_recording()
    with pytest.raises(ValueError, match="does not fit"):
        _native.Arena([100], [1], 100)


def test_planned_follows_shape_changes():
    _, step = make_step()
    step = stowage.planned(step)
    step(4)
    first = step.arena
    step(4)
    assert step.arena is None  # the first call also set up momentum buffers
    step(4)
    step(4)
    assert step.arena is not None and step.arena is not first
    assert step.arena.last.unplanned == 0
    step(9)
    assert step.arena is None
    step(9)
    step(9)
    assert step.arena.last.unplanned == 0


@pytest.mark.parametrize("seed", range(30))
def test_random_programs_never_corrupt_memory(seed):
    """Fill every tensor with its own value and check it for as long as the tensor lives."""

    def program(rng, drift):
        live = []
        for value in range(300):
            if live and rng.random() < 0.5:
                tensor, expected = live.pop(rng.randrange(len(live)))
                assert bool((tensor == expected).all())
                del tensor
            else:
                size = rng.choice([16, 100, 1000, 5000, 20000])
                if drift.random() < rate:
                    size += drift.randrange(50)
                live.append((torch.full((size,), value, dtype=torch.int32), value))
            if drift.random() < rate and live:
                live.append(live.pop(0))
        for tensor, expected in live:
            assert bool((tensor == expected).all())

    rate = 0.0
    _, trace = stowage.record(program, random.Random(seed), random.Random(0))
    arena = trace.plan(time_limit=1.0)
    with arena:
        program(random.Random(seed), random.Random(0))
    assert arena.last.unplanned == 0
    unplanned = 0
    for run, rate in enumerate((0.02, 0.2, 0.8)):
        with arena:
            program(random.Random(seed + run % 2), random.Random(run))
        unplanned += arena.last.unplanned
    assert unplanned > 0
