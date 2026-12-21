"""Memory-safe context manager around `BreakpointController` for concept/attribution sweeps.

`Breakpoint.list_of_breakpoints` is a class-level registry that retains references to every
created `Breakpoint` (and its `.trace` tensor) unless explicitly popped. Wrapping hook
sessions in `ScopedBreakpointSession` guarantees handle removal and global-registry cleanup
even when an exception occurs.
"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

from torch import nn

from src.models.utils.hook import Breakpoint, BreakpointController


class ScopedBreakpointSession:
    """Attach non-leaking forward hooks to `model` and tear them down deterministically."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.controller = BreakpointController()
        self._registered_keys: list[str] = []
        self._breakpoints: list[Breakpoint] = []

    def add(
        self,
        target: str | nn.Module,
        callback: Callable[..., Any],
        *,
        name: str = "scoped",
        position: str = "after",
        mutate: bool = False,
        kwargs: dict[str, Any] | None = None,
    ) -> Breakpoint:
        """Register a uniquely named `Breakpoint` that will be popped on session exit."""
        unique_key = f"{name}_{uuid4().hex}"
        bp = Breakpoint(unique_key, callback=callback, mutate=mutate, kwargs=kwargs)
        self.controller.add_breakpoint(self.model, target, bp, position=position)
        self._registered_keys.append(unique_key)
        self._breakpoints.append(bp)
        return bp

    def close(self) -> None:
        """Remove all PyTorch hook handles, clear traces, and pop global registry keys."""
        self.controller.clear()
        for bp in self._breakpoints:
            bp.trace = None
        for key in self._registered_keys:
            Breakpoint.list_of_breakpoints.pop(key, None)
        self._breakpoints.clear()
        self._registered_keys.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
