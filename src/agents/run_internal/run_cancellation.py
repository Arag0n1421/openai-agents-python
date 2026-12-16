"""Cooperative cancellation for explicitly owned, non-streaming Runner tasks."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, Literal, TypeVar

from ..exceptions import (
    _await_data_redacted_error_boundary,
    _data_redacted_cancellation_source,
    _prepare_data_redacted_error,
)

_T = TypeVar("_T")
_Phase = Literal["running", "persisting", "protected"]


class _Owner:
    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None
        self.phase: _Phase = "running"
        self.cancelled = False
        self.children: dict[asyncio.Task[Any], _Owner] = {}

    def cancel(self) -> None:
        interrupt = not self.cancelled or self.phase == "persisting"
        self.cancelled = True
        if interrupt and self.phase != "protected" and self.task is not None:
            self.task.cancel()
        for child in self.children.values():
            child.cancel()

    async def drain_children(self) -> None:
        # Recovery can immediately reuse a sandbox left behind by a failed batch.
        if self.children:
            with _cleanup_phase("protected"):
                for child in self.children.values():
                    if not child.cancelled:
                        child.cancel()
                await asyncio.wait(tuple(self.children))

    @asynccontextmanager
    async def manage(self, parent: _Owner | None) -> AsyncIterator[None]:
        task = asyncio.current_task()
        assert task is not None
        if self.cancelled or (
            parent is not None and (parent.cancelled or parent.phase == "protected")
        ):
            raise asyncio.CancelledError
        self.task = task
        if parent is not None:
            parent.children[task] = self
        token = _owner.set(self)
        try:
            try:
                yield
            finally:
                # Keep the owner closed to late registrations after its task exits.
                self.phase = "protected"
                await self.drain_children()
            if self.cancelled:
                raise asyncio.CancelledError
        finally:
            _owner.reset(token)
            if parent is not None:
                del parent.children[task]
            self.task = None

    async def run(self, work: Callable[[], Awaitable[_T]], parent: _Owner | None = None) -> _T:
        async with self.manage(parent):
            return await work()


_owner: ContextVar[_Owner | None] = ContextVar("run_owner", default=None)


def _run_with_cancellation(work: Callable[[], Awaitable[_T]]) -> Coroutine[Any, Any, _T]:
    """Directly await one run in its own scope, forgoing new sandbox saves on cancellation."""
    # Keep the callback and the root task inside the Runner's redaction boundary.
    return _await_data_redacted_error_boundary(lambda: _run_in_scope(work))


async def _run_in_scope(work: Callable[[], Awaitable[_T]]) -> _T:
    owner = _Owner()
    root = asyncio.create_task(owner.run(work))
    try:
        # Unlike a direct await, wait never forwards repeated cancellation into cleanup.
        await asyncio.wait((root,))
    except asyncio.CancelledError:
        while not root.done():
            owner.cancel()
            try:
                await asyncio.wait((root,))
            except asyncio.CancelledError:
                continue
        if not root.cancelled():
            root.exception()
        raise
    try:
        return root.result()
    except asyncio.CancelledError as error:
        redacted = _redacted_task_cancellation(error)
        if redacted is None:
            raise
        raise redacted from None


def _redacted_task_cancellation(error: asyncio.CancelledError) -> BaseException | None:
    if sys.version_info >= (3, 11):
        return None
    source = _data_redacted_cancellation_source(error, nested=True)
    return _prepare_data_redacted_error(source) if source is not None else None


def _in_run_scope() -> bool:
    return _owner.get() is not None


def _tool_invocation_cancelled() -> bool:
    # Queued SDK tool tasks inherit the enclosing run's stop signal before batch teardown.
    owner = _owner.get()
    return owner is not None and owner.cancelled


def _current_owner() -> _Owner | None:
    owner = _owner.get()
    return owner if owner is not None and owner.task is asyncio.current_task() else None


def _owner_cancelled() -> bool:
    owner = _current_owner()
    return owner is not None and owner.cancelled


@contextmanager
def _cleanup_phase(phase: _Phase) -> Iterator[None]:
    """Defer a requested cancellation until the runner has released all its resources."""
    owner = _current_owner()
    if owner is None or owner.phase == "protected":
        yield
        return
    previous = owner.phase
    owner.phase = phase
    try:
        yield
    except asyncio.CancelledError:
        if not owner.cancelled:
            raise
    finally:
        owner.phase = previous


@contextmanager
def _runner_scope(*, independent: bool = False) -> Iterator[None]:
    """Isolate inherited contexts and deliver a deferred stop before returning a result."""
    if not _in_run_scope():
        yield
        return
    owner = None if independent else _current_owner()
    # A run awaited by a protected disposer belongs to that cleanup callback.
    if owner is None or owner.phase == "protected":
        token = _owner.set(None)
        try:
            yield
        finally:
            _owner.reset(token)
        return
    if owner.cancelled:
        raise asyncio.CancelledError
    yield
    if owner.cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def _agent_tool_invocation() -> AsyncIterator[_Owner | None]:
    """Only the SDK scheduler may attach an agent tool to a run."""
    parent = _owner.get()
    if parent is None:
        yield None
        return
    child = _Owner()
    async with child.manage(parent):
        yield child


def _cancel_owned_invocation(task: asyncio.Task[Any]) -> bool:
    parent = _owner.get()
    child = parent.children.get(task) if parent is not None else None
    if child is None:
        return False
    if not child.cancelled:
        child.cancel()
    return True


async def _await_timed_agent_tool(owner: _Owner, tool: asyncio.Future[Any], timeout: float) -> Any:
    # The wrapper owns timeout recovery. Its deadline stops only the tool task, while
    # a parent stop cancels both without forwarding cancellation into protected work.
    try:
        await asyncio.wait((tool,), timeout=timeout)
        if tool.done():
            return tool.result()
        owner.cancel()
        await asyncio.wait((tool,))
    except asyncio.CancelledError:
        # A sibling stop also cancels the wrapper. Let the batch report an earlier child failure.
        if not tool.done():
            await asyncio.wait((tool,))
        if not tool.cancelled():
            tool.result()
        raise
    if tool.cancelled():
        raise asyncio.TimeoutError
    return tool.result()
