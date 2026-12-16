from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agents import (
    Agent,
    ComputerProvider,
    ComputerTool,
    GuardrailFunctionOutput,
    OutputGuardrail,
    RunContextWrapper,
    RunHooks,
    Runner,
    ToolTimeoutError,
    UserError,
)
from agents.decorators import tool
from agents.exceptions import BaseExceptionGroup
from agents.run_internal.run_cancellation import _run_with_cancellation
from agents.run_internal.tool_execution import _FunctionToolBatchExecutor
from agents.sandbox import Manifest, SandboxAgent
from agents.sandbox.session.sandbox_session import SandboxSession
from agents.testing import ModelCall, ModelStep, ScriptedModel, assistant_message, function_call
from agents.tool_context import ToolContext
from tests.test_computer_tool_lifecycle import FakeComputer
from tests.utils.simple_session import SimpleListSession

from ._runtime_fakes import _FakeClient, _FakeSession, _sandbox_run_config


# The scripted sandbox does not expose suspension points in stop or provider deletion.
class _BlockingClient(_FakeClient):
    def __init__(self, session: _FakeSession) -> None:
        super().__init__(session)
        self.deleting = asyncio.Event()
        self.release = asyncio.Event()
        self.deleted = False

    async def delete(self, session: SandboxSession) -> SandboxSession:
        self.deleting.set()
        await self.release.wait()
        self.deleted = True
        return await super().delete(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["model", "hook", "save", "delete"])
async def test_cancellation_waits_for_release_and_allows_reuse(stage: str) -> None:
    entered = asyncio.Event()

    async def block() -> None:
        entered.set()
        await asyncio.Event().wait()

    class Session(_FakeSession):
        async def stop(self) -> None:
            await super().stop()
            if stage == "save":
                await block()

    async def respond(call: ModelCall) -> ModelStep:
        if stage == "model":
            await block()
        return ModelStep(output=[assistant_message("first")])

    session = Session(Manifest())
    client = _BlockingClient(session)
    if stage == "hook":
        client.session.register_pre_stop_hook(block)
    agent = SandboxAgent(
        name="worker",
        model=ScriptedModel([ModelStep.respond(respond), [assistant_message("second")]]),
    )
    task = asyncio.create_task(
        _run_with_cancellation(
            lambda: Runner.run(agent, "go", run_config=_sandbox_run_config(client))
        )
    )
    try:
        await asyncio.wait_for((client.deleting if stage == "delete" else entered).wait(), 3)
        task.cancel("first")
        await asyncio.wait_for(client.deleting.wait(), 3)
        task.cancel("second")
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        client.release.set()
        with pytest.raises(
            asyncio.CancelledError, match="first" if sys.version_info >= (3, 11) else None
        ):
            await asyncio.wait_for(task, 3)
    assert client.deleted and client.delete_calls == 1
    assert session.shutdown_calls == session.close_dependency_calls == 1
    assert session.stop_calls == int(stage in ("save", "delete"))
    other = _FakeClient(_FakeSession(Manifest()))
    result = await Runner.run(agent, "again", run_config=_sandbox_run_config(other))
    assert result.final_output == "second"
    assert other.inner_session.stop_calls == other.delete_calls == 1


def _control_deadline(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    # Drive only the agent tool deadline after the child reaches a known state.
    loop = asyncio.get_running_loop()
    call_later = loop.call_later
    timers: list[Callable[[], None]] = []

    def schedule(delay: float, callback: Any, *args: Any, **kwargs: Any) -> asyncio.TimerHandle:
        handle = call_later(delay, callback, *args, **kwargs)
        if delay == 123:

            def fire() -> None:
                if not handle.cancelled():
                    handle.cancel()
                    callback(*args)

            timers.append(fire)
        return handle

    monkeypatch.setattr(loop, "call_later", schedule)
    return lambda: timers.pop()()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["model", "delete", "approval"])
async def test_timeout_waits_for_cleanup_and_preserves_sibling(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    expire = _control_deadline(monkeypatch)
    started = asyncio.Event()
    deadline_fired = asyncio.Event()
    recovered = asyncio.Event()
    slow = _BlockingClient(_FakeSession(Manifest()))
    other = _FakeClient(_FakeSession(Manifest()))
    events: list[str] = []

    @tool(needs_approval=True)
    async def reserve() -> str:
        raise AssertionError("Approval required")

    async def extract(result: Any) -> str:
        events.append("extract")
        return "unexpected"

    async def respond(call: ModelCall) -> ModelStep:
        started.set()
        if stage == "approval":
            return ModelStep(output=[function_call("reserve", {}, call_id="approval")])
        if stage == "model":
            await asyncio.Event().wait()
        return ModelStep(output=[assistant_message("done")])

    async def sibling(call: ModelCall) -> ModelStep:
        await (started if stage == "model" else slow.deleting).wait()
        expire()
        deadline_fired.set()
        await recovered.wait()
        events.append("sibling")
        return ModelStep(output=[assistant_message("healthy")])

    def recover(ctx: Any, error: Exception) -> str:
        assert isinstance(error, ToolTimeoutError)
        assert slow.deleted and slow.inner_session.close_dependency_calls == 1
        events.append("timeout")
        recovered.set()
        return "unavailable"

    child = SandboxAgent(
        name="slow", tools=[reserve], model=ScriptedModel([ModelStep.respond(respond)])
    )
    healthy = SandboxAgent(name="other", model=ScriptedModel([ModelStep.respond(sibling)]))
    timed = child.as_tool(
        "slow", "Slow", run_config=_sandbox_run_config(slow), custom_output_extractor=extract
    )
    timed.timeout_seconds = 123
    timed.timeout_error_function = recover
    parent = Agent(
        name="parent",
        tools=[timed, healthy.as_tool("other", "Other", run_config=_sandbox_run_config(other))],
        model=ScriptedModel(
            [
                [function_call(name, {"input": "go"}, call_id=name) for name in ("slow", "other")],
                [assistant_message("ok")],
            ]
        ),
    )
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(deadline_fired.wait(), 3)
        await asyncio.wait_for(slow.deleting.wait(), 3)
        assert not task.done() and not recovered.is_set()
    finally:
        slow.release.set()
    result = await asyncio.wait_for(task, 3)
    assert result.final_output == "ok" and not result.interruptions
    assert events == ["timeout", "sibling"]
    assert slow.inner_session.stop_calls == int(stage != "model")
    assert slow.delete_calls == other.inner_session.stop_calls == other.delete_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["model", "save"])
@pytest.mark.parametrize("cancel_parent", [False, True])
async def test_sibling_failure_stops_child_before_late_deadline(
    stage: str, cancel_parent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()
    expire = _control_deadline(monkeypatch)
    interrupted = asyncio.Event()

    async def block() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            interrupted.set()
            raise

    class Session(_FakeSession):
        async def stop(self) -> None:
            await super().stop()
            await block()

    async def respond(call: ModelCall) -> ModelStep:
        if stage == "model":
            await block()
        return ModelStep(output=[assistant_message("done")])

    @tool(failure_error_function=None)
    async def fail() -> str:
        await entered.wait()
        raise RuntimeError("sibling failed")

    client = _BlockingClient(Session(Manifest()))
    child = SandboxAgent(name="child", model=ScriptedModel([ModelStep.respond(respond)]))
    delegated = child.as_tool("delegate", "Delegate", run_config=_sandbox_run_config(client))
    delegated.timeout_seconds = 123
    delegated.timeout_behavior = "raise_exception"
    parent = Agent(
        name="parent",
        tools=[delegated, fail],
        model=ScriptedModel(
            [
                [
                    function_call("delegate", {"input": "go"}, call_id="child"),
                    function_call("fail", {}, call_id="fail"),
                ]
            ]
        ),
    )
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(client.deleting.wait(), 3)
        assert interrupted.is_set()
        if cancel_parent:
            task.cancel()
        expire()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        client.release.set()
    if cancel_parent:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    else:
        with pytest.raises(UserError, match="sibling failed"):
            await asyncio.wait_for(task, 3)
    assert (
        client.deleted and client.delete_calls == client.inner_session.close_dependency_calls == 1
    )
    assert client.inner_session.stop_calls == int(stage == "save")


@pytest.mark.asyncio
async def test_timed_agent_preserves_local_cancellation_for_formatter() -> None:
    async def extract(result: Any) -> str:
        raise asyncio.CancelledError("extractor stopped")

    async def formatted_reason(scoped: bool) -> str:
        reasons: list[str] = []

        def recover(ctx: Any, error: Exception) -> str:
            reasons.append(str(error))
            return "handled"

        child = Agent(name="child", model=ScriptedModel([[assistant_message("done")]]))
        timed = child.as_tool(
            "ask", "Ask", custom_output_extractor=extract, failure_error_function=recover
        )
        timed.timeout_seconds = 10
        parent = Agent(
            name="parent",
            tools=[timed],
            model=ScriptedModel(
                [[function_call("ask", {"input": "go"}, call_id="ask")], [assistant_message("ok")]]
            ),
        )
        if scoped:
            await _run_with_cancellation(lambda: Runner.run(parent, "go"))
        else:
            await Runner.run(parent, "go")
        (reason,) = reasons
        return reason

    # Python versions differ in how they propagate a task's cancellation message.
    assert await formatted_reason(True) == await formatted_reason(False)


@pytest.mark.asyncio
@pytest.mark.parametrize("extractor_error", [False, True])
async def test_timed_agent_keeps_extractor_context_and_errors_local(extractor_error: bool) -> None:
    marker = ContextVar("marker", default="outer")
    seen = []

    async def extract(result: Any) -> str:
        marker.set("inner")
        if extractor_error:
            raise asyncio.TimeoutError("extractor failed")
        return "ok"

    class Hooks(RunHooks[Any]):
        async def on_tool_end(self, *args: Any, **kwargs: Any) -> None:
            seen.append(marker.get())

    child = Agent(name="child", model=ScriptedModel([[assistant_message("done")]]))
    timed = child.as_tool(
        "ask", "Ask", custom_output_extractor=extract, failure_error_function=None
    )
    timed.timeout_seconds = 10
    parent = Agent(
        name="parent",
        tools=[timed],
        model=ScriptedModel(
            [
                [function_call("ask", {"input": "go"}, call_id="call")],
                [assistant_message("finished")],
            ]
        ),
    )
    run = _run_with_cancellation(lambda: Runner.run(parent, "go", hooks=Hooks()))
    if extractor_error:
        with pytest.raises(UserError, match="extractor failed") as error:
            await run
        assert isinstance(error.value.__cause__, asyncio.TimeoutError)
    else:
        assert (await run).final_output == "finished"
        assert seen == ["outer"]


@pytest.mark.asyncio
async def test_protected_computer_disposal_can_delegate_to_an_agent_tool() -> None:
    disposed: list[str] = []
    delegate = Agent(name="delegate", model=ScriptedModel([[assistant_message("cleaned")]]))
    cleanup = Agent(
        name="cleanup",
        tools=[delegate.as_tool("clean", "Clean")],
        model=ScriptedModel(
            [
                [function_call("clean", {"input": "go"}, call_id="clean")],
                [assistant_message("done")],
            ]
        ),
    )

    async def dispose(*, run_context: Any, computer: FakeComputer) -> None:
        if computer.label == "first":
            result = await Runner.run(cleanup, "go")
            disposed.append(result.final_output)
        disposed.append(computer.label)

    def screen(label: str) -> ComputerTool:
        return ComputerTool(
            computer=ComputerProvider[FakeComputer](
                create=AsyncMock(return_value=FakeComputer(label)), dispose=dispose
            )
        )

    second = Agent(
        name="second", tools=[screen("second")], model=ScriptedModel([[assistant_message("ok")]])
    )
    first = Agent(
        name="first",
        tools=[screen("first")],
        handoffs=[second],
        model=ScriptedModel([[function_call("transfer_to_second", {}, call_id="handoff")]]),
    )
    result = await _run_with_cancellation(lambda: Runner.run(first, "go"))
    assert result.final_output == "ok"
    assert disposed == ["done", "first", "second"]


@pytest.mark.asyncio
async def test_cancellation_during_save_waits_for_computer_disposal() -> None:
    saving = asyncio.Event()
    disposing = asyncio.Event()
    release = asyncio.Event()
    disposed = []

    class Session(_FakeSession):
        async def stop(self) -> None:
            saving.set()
            await asyncio.Event().wait()

    async def dispose(*, run_context: Any, computer: FakeComputer) -> None:
        disposing.set()
        await release.wait()
        disposed.append(computer)

    computer = FakeComputer("screen")
    provider = ComputerProvider[FakeComputer](
        create=AsyncMock(return_value=computer), dispose=dispose
    )
    agent = SandboxAgent(
        name="worker",
        tools=[ComputerTool(computer=provider)],
        model=ScriptedModel([[assistant_message("done")]]),
    )
    client = _FakeClient(Session(Manifest()))
    task = asyncio.create_task(
        _run_with_cancellation(
            lambda: Runner.run(agent, "go", run_config=_sandbox_run_config(client))
        )
    )
    try:
        await asyncio.wait_for(saving.wait(), 3)
        task.cancel()
        await asyncio.wait_for(disposing.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert client.delete_calls == 1 and disposed == [computer]


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="The filesystem test session requires Unix.")
@pytest.mark.parametrize("stage", ["model", "before_flush"])
async def test_cancelled_memory_skips_new_work_without_undoing_writes(stage: str) -> None:
    from pathlib import Path

    from agents import RunConfig
    from agents.sandbox import SandboxRunConfig
    from agents.sandbox.memory.manager import _MEMORY_GENERATION_MANAGERS

    from ._filesystem_test_session import FilesystemTestSandboxClient
    from .test_memory import _memory_config, _phase_one_message

    entered = asyncio.Event()
    files: list[Path] = []
    unregistered: list[bool] = []

    async def block() -> None:
        entered.set()
        await asyncio.Event().wait()

    # Register a hook before the memory manager, and inspect persisted files before deletion.
    class Client(FilesystemTestSandboxClient):
        async def create(self, **kwargs: Any) -> SandboxSession:
            session = await super().create(**kwargs)
            if stage == "before_flush":
                session.register_pre_stop_hook(block)
            return session

        async def delete(self, session: SandboxSession) -> SandboxSession:
            files.extend(Path(session.state.manifest.root).rglob("*.jsonl"))
            unregistered.append(session not in _MEMORY_GENERATION_MANAGERS)
            return await super().delete(session)

    async def respond(call: ModelCall) -> ModelStep:
        if stage == "model":
            await block()
        return ModelStep(output=[assistant_message("done")])

    first = ScriptedModel([[_phase_one_message()]])
    second = ScriptedModel([[assistant_message("consolidated")]])
    agent = SandboxAgent(
        name="worker",
        model=ScriptedModel([ModelStep.respond(respond)]),
        capabilities=[_memory_config(phase_one_model=first, phase_two_model=second)],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=Client()))
    task = asyncio.create_task(
        _run_with_cancellation(lambda: Runner.run(agent, "go", run_config=config))
    )
    try:
        await asyncio.wait_for(entered.wait(), 3)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert unregistered == [True]
    assert bool(files) == (stage == "before_flush")
    assert not first.calls and not second.calls


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="The filesystem test session requires Unix.")
@pytest.mark.parametrize("stage", ["inference", "cleanup"])
async def test_cancellation_drains_phase_one_model_before_deletion(stage: str) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxRunConfig

    from ._filesystem_test_session import FilesystemTestSandboxClient
    from .test_memory import _memory_config, _phase_one_message

    started = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()
    events: list[str] = []

    async def respond(call: ModelCall) -> ModelStep:
        started.set()
        if stage == "inference":
            await asyncio.Event().wait()
        return ModelStep(output=[_phase_one_message()])

    # Hold phase-one model cleanup open so deletion cannot race past it unnoticed.
    class PhaseOneModel(ScriptedModel):
        async def _cleanup_on_run_end(self, owner: object) -> None:
            closing.set()
            await release.wait()
            events.append("closed")

    class Client(FilesystemTestSandboxClient):
        async def delete(self, session: SandboxSession) -> SandboxSession:
            events.append("deleted")
            return await super().delete(session)

    first = PhaseOneModel([ModelStep.respond(respond)])
    second = ScriptedModel([[assistant_message("consolidated")]])
    agent = SandboxAgent(
        name="worker",
        model=ScriptedModel([[assistant_message("done")]]),
        capabilities=[_memory_config(phase_one_model=first, phase_two_model=second)],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=Client()))
    task = asyncio.create_task(
        _run_with_cancellation(lambda: Runner.run(agent, "go", run_config=config))
    )
    try:
        await asyncio.wait_for((started if stage == "inference" else closing).wait(), 3)
        task.cancel()
        await asyncio.wait_for(closing.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not events
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert events == ["closed", "deleted"]
    assert not second.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_tool", [False, True])
async def test_background_runner_does_not_join_inherited_scope(direct_tool: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    background: list[asyncio.Task[Any]] = []

    async def respond(call: ModelCall) -> ModelStep:
        started.set()
        await release.wait()
        return ModelStep(output=[assistant_message("survived")])

    child = Agent(name="child", model=ScriptedModel([ModelStep.respond(respond)]))
    other = Agent(
        name="other",
        tools=[child.as_tool("ask", "Ask")],
        model=ScriptedModel(
            [
                [function_call("ask", {"input": "go"}, call_id="call")],
                [assistant_message("finished")],
            ]
        ),
    )

    async def outside() -> Any:
        if direct_tool:
            args = '{"input":"go"}'
            ctx = ToolContext(
                context=None, tool_name="ask", tool_call_id="outside", tool_arguments=args
            )
            return await child.as_tool("ask", "Ask").on_invoke_tool(ctx, args)
        return (await Runner.run(other, "other")).final_output

    async def launch(call: ModelCall) -> ModelStep:
        background.append(asyncio.create_task(outside()))
        await asyncio.Event().wait()
        raise AssertionError

    parent = Agent(name="parent", model=ScriptedModel([ModelStep.respond(launch)]))
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert not background[0].done()
    finally:
        release.set()
        await asyncio.gather(*background, return_exceptions=True)
    assert background[0].result() == ("survived" if direct_tool else "finished")


@pytest.mark.asyncio
async def test_parent_cancellation_does_not_format_child_failure() -> None:
    saving = asyncio.Event()
    failures: list[BaseException] = []

    class Session(_FakeSession):
        async def stop(self) -> None:
            saving.set()
            await asyncio.Event().wait()

    def format_error(ctx: Any, exc: BaseException) -> str:
        failures.append(exc)
        return "unexpected feedback"

    client = _FakeClient(Session(Manifest()))
    child = SandboxAgent(name="child", model=ScriptedModel([[assistant_message("done")]]))
    parent = Agent(
        name="parent",
        tools=[
            child.as_tool(
                "ask",
                "Ask",
                run_config=_sandbox_run_config(client),
                failure_error_function=format_error,
            )
        ],
        model=ScriptedModel([[function_call("ask", {"input": "go"}, call_id="call")]]),
    )
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(saving.wait(), 3)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert client.delete_calls == 1
    assert not failures


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "cancelled", "exception"])
async def test_outer_handler_can_immediately_reuse_nested_sandbox(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    timeout = failure == "timeout"
    expire = _control_deadline(monkeypatch)
    client = _BlockingClient(_FakeSession(Manifest()))
    leaf = SandboxAgent(
        name="leaf", model=ScriptedModel([[assistant_message("one")], [assistant_message("two")]])
    )
    middle_stopping = asyncio.Event()
    middle_tasks = []

    # Observe when the middle run has stopped scheduling tools and entered teardown.
    class MiddleModel(ScriptedModel):
        async def _cleanup_on_run_end(self, *args: Any, **kwargs: Any) -> None:
            middle_tasks.append(asyncio.current_task())
            middle_stopping.set()

    @tool(failure_error_function=None)
    async def stop() -> str:
        await client.deleting.wait()
        if failure == "exception":
            raise RuntimeError("sibling failed")
        raise asyncio.CancelledError

    calls = [function_call("leaf", {"input": "go"}, call_id="leaf")]
    if not timeout:
        calls.append(function_call("stop", {}, call_id="stop"))
    middle = Agent(
        name="middle",
        tools=[leaf.as_tool("leaf", "Leaf", run_config=_sandbox_run_config(client)), stop],
        model=MiddleModel([calls]),
    )
    reused: list[str] = []

    async def recover(ctx: Any, error: Exception) -> str:
        assert isinstance(error, ToolTimeoutError) == timeout
        if failure == "exception":
            assert "sibling failed" in str(error)
        assert client.deleted and client.inner_session.close_dependency_calls == 1
        other = _FakeClient(_FakeSession(Manifest()))
        result = await Runner.run(leaf, "retry", run_config=_sandbox_run_config(other))
        reused.append(result.final_output)
        return "retried"

    delegate = middle.as_tool("ask", "Ask", failure_error_function=recover)
    if timeout:
        delegate.timeout_seconds = 123
        delegate.timeout_error_function = recover
    parent = Agent(
        name="parent",
        tools=[delegate],
        model=ScriptedModel(
            [[function_call("ask", {"input": "go"}, call_id="middle")], [assistant_message("ok")]]
        ),
    )
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(client.deleting.wait(), 3)
        if timeout:
            expire()
        await asyncio.wait_for(middle_stopping.wait(), 3)
        assert middle_tasks[0] is not None and not middle_tasks[0].done()
    finally:
        client.release.set()
    assert (await asyncio.wait_for(task, 3)).final_output == "ok"
    assert reused == ["two"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during", ["delete", "timeout_handler", "failure_handler"])
async def test_parent_stop_drains_agent_invocation(
    cancel_during: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    expire = _control_deadline(monkeypatch)
    client = _BlockingClient(_FakeSession(Manifest()))
    started = asyncio.Event()
    recovering = asyncio.Event()
    finishing = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def respond(call: ModelCall) -> ModelStep:
        started.set()
        if cancel_during == "failure_handler":
            raise asyncio.CancelledError
        await asyncio.Event().wait()
        raise AssertionError

    async def recover(ctx: Any, error: Exception) -> str:
        recovering.set()
        try:
            await asyncio.Event().wait()
        finally:
            finishing.set()
            await release.wait()
            finished.set()
        raise AssertionError

    child = SandboxAgent(name="child", model=ScriptedModel([ModelStep.respond(respond)]))
    delegate = child.as_tool(
        "ask", "Ask", run_config=_sandbox_run_config(client), failure_error_function=recover
    )
    if cancel_during != "failure_handler":
        delegate.timeout_seconds = 123
        delegate.timeout_error_function = recover
    parent = Agent(
        name="parent",
        tools=[delegate],
        model=ScriptedModel([[function_call("ask", {"input": "go"}, call_id="ask")]]),
    )
    parent_stopping = asyncio.Event()
    parent_tasks = []

    async def run() -> Any:
        parent_tasks.append(asyncio.current_task())
        try:
            return await Runner.run(parent, "go")
        finally:
            parent_stopping.set()

    task = asyncio.create_task(_run_with_cancellation(run))
    try:
        await asyncio.wait_for(started.wait(), 3)
        if cancel_during != "failure_handler":
            expire()
        await asyncio.wait_for(client.deleting.wait(), 3)
        if cancel_during != "delete":
            client.release.set()
            await asyncio.wait_for(recovering.wait(), 3)
        task.cancel()
        if cancel_during != "delete":
            await asyncio.wait_for(finishing.wait(), 3)
        await asyncio.wait_for(parent_stopping.wait(), 3)
        assert parent_tasks[0] is not None and not parent_tasks[0].done()
        assert not task.done()
    finally:
        client.release.set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert client.deleted and client.delete_calls == 1
    assert recovering.is_set() == finished.is_set() == (cancel_during != "delete")


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["parent", "deadline", "none"])
async def test_child_failure_during_protected_delete(
    stop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _BlockingClient(_FakeSession(Manifest()))
    failure = RuntimeError("child failed")
    formatted: list[Exception] = []

    async def fail(call: ModelCall) -> ModelStep:
        raise failure

    async def format_error(ctx: Any, error: Exception) -> str:
        formatted.append(error)
        return "handled"

    child = SandboxAgent(name="child", model=ScriptedModel([ModelStep.respond(fail)]))
    delegated = child.as_tool(
        "ask", "Ask", run_config=_sandbox_run_config(client), failure_error_function=format_error
    )
    expire = _control_deadline(monkeypatch)
    if stop == "deadline":
        delegated.timeout_seconds = 123
    parent = Agent(
        name="parent",
        tools=[delegated],
        model=ScriptedModel(
            [
                [function_call("ask", {"input": "go"}, call_id="ask")],
                [assistant_message("ok")],
            ]
        ),
    )
    task = asyncio.create_task(_run_with_cancellation(lambda: Runner.run(parent, "go")))
    try:
        await asyncio.wait_for(client.deleting.wait(), 3)
        if stop == "parent":
            task.cancel()
        elif stop == "deadline":
            expire()
        # Let the stop request reach the owner while deletion is still suspended.
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        client.release.set()
    if stop == "parent":
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    elif stop == "deadline":
        with pytest.raises(UserError) as error:
            await asyncio.wait_for(task, 3)
        assert error.value.__cause__ is failure
    else:
        assert (await asyncio.wait_for(task, 3)).final_output == "ok"
    assert formatted == ([failure] if stop == "none" else [])
    assert (
        client.deleted and client.delete_calls == client.inner_session.close_dependency_calls == 1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["deadline", "sibling", "sibling_with_timer"])
async def test_stopped_agent_tool_keeps_grouped_session_failure_redacted(
    stop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    expire = _control_deadline(monkeypatch)
    loop = asyncio.get_running_loop()
    reported = asyncio.Event()
    reports: list[dict[str, Any]] = []

    def record_error(loop: asyncio.AbstractEventLoop, ctx: dict[str, Any]) -> None:
        reports.append(ctx)
        reported.set()

    # Suspend teardown after a rejected terminal output has triggered session persistence.
    class ChildModel(ScriptedModel):
        async def _cleanup_on_run_end(self, owner: object) -> None:
            entered.set()
            await release.wait()

    class Session(SimpleListSession):
        async def add_items(self, items: list[Any]) -> None:
            if any(
                isinstance(item, dict) and item.get("type") == "function_call_output"
                for item in items
            ):
                raise BaseExceptionGroup("session failure", [RuntimeError("private output")])
            await super().add_items(items)

    @tool
    def terminal() -> str:
        return "private output"

    @tool(failure_error_function=None)
    async def fail() -> str:
        await entered.wait()
        raise RuntimeError("sibling failed")

    def reject(
        ctx: RunContextWrapper[Any], agent: Agent[Any], output: Any
    ) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    child = Agent(
        name="child",
        model=ChildModel([[function_call("terminal", {}, call_id="terminal")]]),
        tools=[terminal],
        tool_use_behavior="stop_on_first_tool",
        output_guardrails=[OutputGuardrail(guardrail_function=reject)],
    )
    delegated = child.as_tool("ask", "Ask", session=Session())
    calls = [function_call("ask", {"input": "private input"}, call_id="ask")]
    if stop != "sibling":
        delegated.timeout_seconds = 123
    if stop != "deadline":
        calls.append(function_call("fail", {}, call_id="fail"))
    parent = Agent(name="parent", tools=[delegated, fail], model=ScriptedModel([calls]))

    async def run() -> None:
        try:
            await Runner.run(parent, "go")
        finally:
            release.set()

    previous = loop.get_exception_handler()
    if stop != "deadline":
        loop.set_exception_handler(record_error)
    task = asyncio.create_task(_run_with_cancellation(run))
    try:
        if stop == "deadline":
            await asyncio.wait_for(entered.wait(), 3)
            expire()
            await asyncio.sleep(0)
            release.set()
        with pytest.raises(UserError) as caught:
            await asyncio.wait_for(task, 3)
        if stop != "deadline":
            assert "sibling failed" in str(caught.value)
            await asyncio.wait_for(reported.wait(), 3)
            (report,) = reports
            # A failed task can restore its saved traceback when the handler calls result().
            assert "task" not in report and "future" not in report
            error = report["exception"]
            assert error.__traceback__ is None
        else:
            error = caught.value
    finally:
        release.set()
        loop.set_exception_handler(previous)
        await asyncio.gather(task, return_exceptions=True)
    assert isinstance(error, UserError)
    assert str(error) == "Error details are redacted."
    assert error.run_data is None
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("stop", ["sibling", "deadline"])
async def test_cancellation_stops_queued_function_tool_before_first_write(
    monkeypatch: pytest.MonkeyPatch,
    timed: bool,
    stop: str,
) -> None:
    expire = _control_deadline(monkeypatch)
    queued = asyncio.Event()
    resume = asyncio.Event()
    writes: list[str] = []

    @tool(timeout=10 if timed else None)
    async def write() -> str:
        writes.append("started")
        return "done"

    @tool(failure_error_function=None)
    async def fail() -> str:
        await queued.wait()
        raise RuntimeError("sibling failed")

    # Public hooks run before dispatch. Pause only the first write at the queued task boundary.
    invoke = _FunctionToolBatchExecutor._invoke_tool_and_run_post_invoke
    propagate = _FunctionToolBatchExecutor._raise_failure_after_draining_siblings

    async def pause_entry(batch: _FunctionToolBatchExecutor, **kwargs: Any) -> Any:
        if kwargs["func_tool"].name == "write" and not queued.is_set():
            queued.set()
            if stop == "deadline":
                expire()
                # The timed wrapper already yields once before its callback starts.
                if not timed:
                    await asyncio.sleep(0)
            else:
                await resume.wait()
        return await invoke(batch, **kwargs)

    async def resume_then_cancel(batch: _FunctionToolBatchExecutor, failure: Any) -> None:
        resume.set()
        if timed:
            # Let the timed wrapper queue its separate callback task before teardown.
            await asyncio.sleep(0)
        await propagate(batch, failure)

    monkeypatch.setattr(_FunctionToolBatchExecutor, "_invoke_tool_and_run_post_invoke", pause_entry)
    calls = [function_call("write", {}, call_id="write")]
    if stop == "sibling":
        monkeypatch.setattr(
            _FunctionToolBatchExecutor, "_raise_failure_after_draining_siblings", resume_then_cancel
        )
        calls.append(function_call("fail", {}, call_id="fail"))
    worker = Agent(
        name="worker",
        tools=[write, fail],
        model=ScriptedModel(
            [calls, [function_call("write", {}, call_id="retry")], [assistant_message("ok")]]
        ),
    )
    if stop == "deadline":
        delegate = worker.as_tool("ask", "Ask")
        delegate.timeout_seconds = 123
        delegate.timeout_behavior = "raise_exception"
        parent = Agent(
            name="parent",
            tools=[delegate],
            model=ScriptedModel([[function_call("ask", {"input": "go"}, call_id="ask")]]),
        )
        with pytest.raises(ToolTimeoutError) as caught:
            await asyncio.wait_for(_run_with_cancellation(lambda: Runner.run(parent, "go")), 3)
        assert caught.value.tool_name == "ask"
    else:
        with pytest.raises(UserError, match="sibling failed"):
            await asyncio.wait_for(_run_with_cancellation(lambda: Runner.run(worker, "go")), 3)
        assert resume.is_set()
    assert queued.is_set()
    assert writes == []

    result = await _run_with_cancellation(lambda: Runner.run(worker, "retry"))
    assert result.final_output == "ok"
    assert writes == ["started"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["hook", "delete"])
async def test_sibling_stop_precedes_ready_child_continuation(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _BlockingClient(_FakeSession(Manifest()))
    entered = asyncio.Event()
    resume = asyncio.Event()
    formatted: list[Exception] = []

    async def hook() -> None:
        entered.set()
        await resume.wait()

    async def respond(call: ModelCall) -> ModelStep:
        if stage == "delete":
            raise RuntimeError("child failed")
        return ModelStep(output=[assistant_message("done")])

    async def format_error(ctx: Any, error: Exception) -> str:
        formatted.append(error)
        return "handled"

    @tool(failure_error_function=None)
    async def fail() -> str:
        await (client.deleting if stage == "delete" else entered).wait()
        raise RuntimeError("sibling failed")

    if stage == "hook":
        client.session.register_pre_stop_hook(hook)
        client.release.set()

    # Queue the child just before batch teardown wakes the outer waiter.
    # The public API cannot order these two callbacks within the same loop turn.
    cancel = _FunctionToolBatchExecutor._cancel_tasks_once

    def release_then_cancel(
        batch: _FunctionToolBatchExecutor, tasks: set[asyncio.Task[Any]]
    ) -> None:
        if tasks:
            (client.release if stage == "delete" else resume).set()
        cancel(batch, tasks)

    monkeypatch.setattr(_FunctionToolBatchExecutor, "_cancel_tasks_once", release_then_cancel)
    child = SandboxAgent(name="child", model=ScriptedModel([ModelStep.respond(respond)]))
    delegated = child.as_tool(
        "ask", "Ask", run_config=_sandbox_run_config(client), failure_error_function=format_error
    )
    parent = Agent(
        name="parent",
        tools=[delegated, fail],
        model=ScriptedModel(
            [
                [
                    function_call("ask", {"input": "go"}, call_id="ask"),
                    function_call("fail", {}, call_id="fail"),
                ]
            ]
        ),
    )
    with pytest.raises(UserError, match="sibling failed"):
        await asyncio.wait_for(_run_with_cancellation(lambda: Runner.run(parent, "go")), 3)
    assert formatted == []
    assert client.inner_session.stop_calls == int(stage == "delete")
    assert (
        client.deleted and client.delete_calls == client.inner_session.close_dependency_calls == 1
    )


@pytest.mark.asyncio
async def test_background_sync_delegation_outlives_scoped_runner() -> None:
    release = asyncio.Event()
    background: list[asyncio.Task[str]] = []

    def run_sync() -> str:
        child = Agent(name="child", model=ScriptedModel([[assistant_message("child result")]]))
        agent = Agent(
            name="worker",
            tools=[child.as_tool("ask", "Ask")],
            model=ScriptedModel(
                [
                    [function_call("ask", {"input": "go"}, call_id="ask")],
                    [assistant_message("finished")],
                ]
            ),
        )
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return str(Runner.run_sync(agent, "go").final_output)
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    async def outside() -> str:
        await release.wait()
        return await asyncio.to_thread(run_sync)

    async def launch(call: ModelCall) -> ModelStep:
        # This task inherits the run context, but its worker starts only after the run exits.
        background.append(asyncio.create_task(outside()))
        return ModelStep(output=[assistant_message("done")])

    parent = Agent(name="parent", model=ScriptedModel([ModelStep.respond(launch)]))
    try:
        result = await _run_with_cancellation(lambda: Runner.run(parent, "go"))
        assert result.final_output == "done"
    finally:
        release.set()
        await asyncio.gather(*background, return_exceptions=True)
    assert background[0].result() == "finished"
