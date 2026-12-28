"""Run a PyTorch CPU workload inside one block of memory planned in advance."""

import torch  # noqa: F401  The extension needs PyTorch's libraries to be loaded.

from .memory import Arena, Replay, Trace, planned, record

__all__ = ["Arena", "Replay", "Trace", "planned", "record"]
