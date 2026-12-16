"""Cooperative cancellation for explicitly owned, non-streaming Runner tasks."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, ParamSpec, TypeVar

from ..exceptions import (
    _await_data_redacted_error_boundary,
    _data_redacted_cancellation_source,
    _detach_data_redacted_error_traceback,
    _prepare_data_redacted_error,
)

_T = TypeVar("_T")
_P = ParamSpec("_P")
_RunRole = Literal["primary", "agent_tool", "callback"]
_Phase = Literal["running", "persisting", "protected"]


@dataclass
class _Callback:
    parent: _Owner | _Callback
    run: _Owner | None = None
    finished: asyncio.Future[None] | None = None
    stop_reason: Literal["cancel", "sibling_failure"] | None = None
    stop_delivered: bool = False

    @property
    def cancelled(self) -> bool:
        # Selection is synchronous even when a shield waiter has yet to forward the stop.
        return self.stop_reason is not None or self.parent.cancelled


# Only explicitly scheduled siblings can defer cancellation from their coordinator.
_callbacks: ContextVar[dict[asyncio.Future[Any], _Callback] | None] = ContextVar(
    "run_callbacks", default=None
)


class _Owner:
    def __init__(self, role: _RunRole = "primary") -> None:
        self.task: asyncio.Task[Any] | None = None
        self.phase: _Phase = "running"
        self.role: _RunRole = role
        self.independent = role == "callback"
        self.parent: _Owner | _Callback | None = None
        self.stopped = False
        self.children: dict[asyncio.Task[Any], _Owner] = {}

    @property
    def cancelled(self) -> bool:
        # A queued child can observe selection before its waiter delivers cancellation.
        return self.stopped or (self.parent is not None and self.parent.cancelled)

    def cancel(self) -> None:
        interrupt = not self.stopped or self.phase == "persisting"
        self.stopped = True
        # A reentrant run controls interruption of the shared task until it returns.
        if (
            interrupt
            and self.phase != "protected"
            and self.task is not None
            and self.task not in self.children
        ):
            self.task.cancel()
        for child in self.children.values():
            child.cancel()

    def cancel_active_children(self) -> None:
        for child in self.children.values():
            if not child.stopped:
                child.cancel()

    async def drain_children(self) -> None:
        # Recovery can immediately reuse a sandbox left behind by a failed batch.
        pending: list[asyncio.Future[Any]] = list(self.children)
        pending.extend(_stop_callback_runs())
        if pending:
            with _cleanup_phase("protected"):
                self.cancel_active_children()
                await asyncio.wait(pending)

    @asynccontextmanager
    async def manage(self, parent: _Owner | _Callback | None) -> AsyncIterator[None]:
        task = asyncio.current_task()
        assert task is not None
        self.parent = parent
        if self.cancelled or (isinstance(parent, _Owner) and parent.phase == "protected"):
            raise asyncio.CancelledError
        self.task = task
        if isinstance(parent, _Owner):
            parent.children[task] = self
        elif isinstance(parent, _Callback):
            # A detached callback owes only the lifetime of the run it directly awaits.
            parent.run = self
            parent.finished = asyncio.get_running_loop().create_future()
        token = _scope.set(self)
        callbacks = _callbacks.set({})
        try:
            try:
                yield
            finally:
                # Keep the owner closed to late registrations after its task exits.
                self.phase = "protected"
                await self.drain_children()
            _raise_if_stopped()
        finally:
            _callbacks.reset(callbacks)
            _scope.reset(token)
            if isinstance(parent, _Owner):
                del parent.children[task]
            elif isinstance(parent, _Callback):
                assert parent.finished is not None
                parent.finished.set_result(None)
                parent.finished = None
                parent.run = None
            self.task = None

    async def run(self, work: Callable[[], Awaitable[_T]], parent: _Owner | None = None) -> _T:
        async with self.manage(parent):
            return await work()


_scope: ContextVar[_Owner | None] = ContextVar("run_scope", default=None)


def _in_run_scope() -> bool:
    return _stop_source() is not None


def _run_with_cancellation(
    work: Callable[[], Awaitable[_T]], *, parent: _Owner | None = None
) -> Coroutine[Any, Any, _T]:
    """Directly await one run in its own scope, forgoing new sandbox saves on cancellation."""
    # Keep the callback and the root task inside the Runner's redaction boundary.
    return _await_data_redacted_error_boundary(lambda: _run_in_scope(work, parent))


async def _run_in_scope(work: Callable[[], Awaitable[_T]], parent: _Owner | None) -> _T:
    owner = _Owner()
    root = asyncio.create_task(owner.run(work, parent))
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


def _create_callback_task(work: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
    callbacks = _callbacks.get()
    parent = _stop_source()
    if callbacks is None or parent is None:
        return asyncio.create_task(work)

    async def run() -> _T:
        # Eager tasks can reach cleanup before create_task returns.
        task = asyncio.current_task()
        assert task is not None
        callbacks[task] = _Callback(parent)
        try:
            return await work
        finally:
            del callbacks[task]

    def close_if_cancelled(task: asyncio.Task[_T]) -> None:
        # Cancellation before the first step leaves the wrapped coroutine unawaited.
        if task.cancelled():
            work.close()

    task = asyncio.create_task(run())
    task.add_done_callback(close_if_cancelled)
    return task


def _request_callback_stop(task: asyncio.Future[Any], *, sibling_failure: bool = False) -> bool:
    """Signal descendants and let an active run control interruption of its task."""
    callbacks = _callbacks.get()
    callback = callbacks.get(task) if callbacks is not None else None
    if callback is None:
        return False
    if callback.stop_reason is None or not sibling_failure:
        callback.stop_reason = "sibling_failure" if sibling_failure else "cancel"
    if callback.run is None:
        return False
    callback.run.cancel()
    return True


def _cancel_turn_task(task: asyncio.Future[Any], *, sibling_failure: bool = False) -> None:
    if not task.done() and not _request_callback_stop(task, sibling_failure=sibling_failure):
        task.cancel()


async def _cancel_and_drain_turn_tasks(*tasks: asyncio.Task[Any], redeliver: bool = False) -> None:
    """Cancel pending turn tasks once and observe their cleanup before returning."""
    # Delegated tools have their own scopes. Stop them at the turn owner's decision,
    # before a ready child can resume ahead of its model task's cancellation.
    if (owner := _current_owner()) is not None:
        owner.cancel_active_children()
    for task in tasks:
        _cancel_turn_task(task)
    await _drain_cancelled_tasks(*tasks, redeliver=redeliver)


async def _drain_cancelled_tasks(*tasks: asyncio.Future[Any], redeliver: bool = True) -> None:
    """Preserve provider cleanup while respecting repeated stops for scheduled callbacks."""
    drain = asyncio.gather(*tasks, return_exceptions=True)
    if not _in_run_scope():
        await drain
        return
    try:
        await asyncio.shield(drain)
    except asyncio.CancelledError:
        callbacks = _callbacks.get()
        while not drain.done():
            # A turn coordinator may already be draining a cancelled model provider.
            if redeliver and callbacks:
                for task in tasks:
                    if task in callbacks:
                        _cancel_turn_task(task)
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError:
                continue
        raise


def _redacted_task_cancellation(error: asyncio.CancelledError) -> BaseException | None:
    if sys.version_info >= (3, 11):
        return None
    source = _data_redacted_cancellation_source(error, nested=True)
    return _prepare_data_redacted_error(source) if source is not None else None


def _stop_source() -> _Owner | _Callback | None:
    # Shared helpers can also run in application tasks that inherited our context.
    if _scope.get() is None:
        return None
    return _current_owner() or _current_callback()


def _stop_requested() -> bool:
    source = _stop_source()
    return source is not None and source.cancelled


def _raise_if_stopped(*, settling_tool: bool = False) -> None:
    """Check immediately before dispatching work that can run ahead of its waiter."""
    source = _stop_source()
    if source is None or not source.cancelled:
        return
    if settling_tool:
        # Only sibling failures give completed tools time to validate and publish results.
        ancestor = source
        while isinstance(ancestor, _Callback) and ancestor.stop_reason != "cancel":
            ancestor = ancestor.parent
        if not ancestor.cancelled:
            return
    # Task waiters can discard cancellation details. Record which callback's stop
    # reached the run so a batch can distinguish it from a tool cancelling itself.
    while source is not None:
        if isinstance(source, _Callback) and source.stop_reason is not None:
            source.stop_delivered = True
            break
        source = source.parent
    raise asyncio.CancelledError


async def _start_if_active(
    callback: Callable[_P, Awaitable[_T]], /, *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    """Check inside the queued task before starting work, leaving completion hooks alone."""
    _raise_if_stopped()
    return await callback(*args, **kwargs)


def _callback_stop_delivered() -> bool:
    callback = _current_callback()
    return callback is not None and callback.stop_delivered


def _current_owner() -> _Owner | None:
    owner = _scope.get()
    return owner if owner is not None and owner.task is asyncio.current_task() else None


def _current_callback() -> _Callback | None:
    callbacks = _callbacks.get()
    task = asyncio.current_task() if callbacks else None
    return callbacks.get(task) if callbacks is not None and task is not None else None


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
    try:
        if owner.independent:
            # Application runs keep normal persistence. Only their cleanup runs outside
            # the stop signal. SDK tools scheduled by the run retain their own owners.
            owner.phase = "protected"
            with _independent_runner_scope():
                yield
        else:
            owner.phase = phase
            try:
                yield
            except asyncio.CancelledError:
                if not owner.cancelled:
                    raise
    finally:
        owner.phase = previous


@contextmanager
def _agent_tool_run() -> Iterator[None]:
    """Only the SDK's own run reports its primary failure to the tool wrapper."""
    source = _current_owner()
    if source is None or source.role != "agent_tool":
        yield
        return
    source.role = "primary"
    try:
        yield
    finally:
        source.role = "agent_tool"


def _stop_callback_runs() -> list[asyncio.Future[None]]:
    # A batch may detach a callback. Wait only for the run it started.
    pending = []
    current = asyncio.current_task()
    for task, callback in (_callbacks.get() or {}).items():
        if task is not current and callback.finished is not None:
            pending.append(callback.finished)
            _cancel_turn_task(task)
    return pending


@contextmanager
def _independent_runner_scope() -> Iterator[None]:
    token = _scope.set(None)
    try:
        yield
    finally:
        _scope.reset(token)


@asynccontextmanager
async def _runner_scope() -> AsyncIterator[None]:
    """Release each run's descendants before its caller can recover or retry."""
    if _scope.get() is None:
        yield
        return
    source = _stop_source()
    if source is None or (isinstance(source, _Owner) and source.phase == "protected"):
        with _independent_runner_scope():
            yield
        return
    _raise_if_stopped()

    primary = isinstance(source, _Owner) and source.role == "primary"
    try:
        if isinstance(source, _Owner) and primary:
            source.role = "callback"
            try:
                yield
            finally:
                source.role = "primary"
        else:
            # Callback tasks and same-task reentry have identical ownership rules.
            async with _Owner("callback").manage(source):
                yield
    except Exception as error:
        # Preserve a primary error even when a deadline expires during release.
        # Suppress nested failures that could start application recovery after a stop.
        if not source.cancelled or primary:
            raise
        _detach_data_redacted_error_traceback(error)
    _raise_if_stopped()


@asynccontextmanager
async def _agent_tool_invocation() -> AsyncIterator[_Owner | None]:
    """Only the SDK scheduler may attach an agent tool to a run."""
    parent = _scope.get()
    if parent is None:
        yield None
        return
    child = _Owner("agent_tool")
    async with child.manage(parent):
        yield child


def _cancel_owned_invocations() -> None:
    parent = _scope.get()
    if parent is not None:
        parent.cancel_active_children()


def _cancel_owned_invocation(task: asyncio.Task[Any]) -> bool:
    parent = _scope.get()
    child = parent.children.get(task) if parent is not None else None
    if child is None:
        return False
    if not child.stopped:
        child.cancel()
    return True


async def _await_timed_tool(owner: _Owner | None, tool: asyncio.Future[Any], timeout: float) -> Any:
    # The wrapper owns timeout recovery. Its deadline stops only the tool task, while
    # a parent stop cancels both without forwarding cancellation into protected work.
    try:
        await asyncio.wait((tool,), timeout=timeout)
        if tool.done():
            return tool.result()
        if owner is None:
            _cancel_turn_task(tool)
        else:
            owner.cancel()
        await asyncio.wait((tool,))
    except asyncio.CancelledError:
        if owner is None:
            _cancel_turn_task(tool)
        # A sibling stop also cancels the wrapper. Let the batch report an earlier child failure.
        if not tool.done():
            await asyncio.wait((tool,))
        if not tool.cancelled():
            tool.result()
        raise
    if tool.cancelled():
        raise asyncio.TimeoutError
    return tool.result()
