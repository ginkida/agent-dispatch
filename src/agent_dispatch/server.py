"""MCP server: exposes list_agents, dispatch, dispatch_session tools."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import math
import os
import shlex
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from . import __version__, runner, servers, usage
from .cache import DispatchCache
from .concurrency import DispatchLimiter
from .config import (
    CONFIG_LOAD_ERRORS,
    CONFIG_SAVE_ERRORS,
    auto_describe,
    collect_mcp_servers,
    config_lock,
    config_path,
    detect_dbs,
    detect_stacks,
    load_config,
    read_project_file,
    save_config,
    untrusted_project_files,
)
from .jobs import (
    ActiveSessionJobError,
    Job,
    JobStore,
    SessionBusyError,
    default_jobs_dir,
    is_valid_job_id,
)
from .models import (
    AgentConfig,
    DispatchConfig,
    DispatchResult,
    Settings,
    check_permission_mode,
    raised_permissions,
    validate_agent_name,
)
from .progress import ProgressBuffer

logger = logging.getLogger(__name__)

mcp = FastMCP(
    "agent-dispatch",
    instructions=(
        "This server lets you delegate tasks to Claude Code agents in other project "
        "directories. Each agent has its own MCP servers, CLAUDE.md, and tools.\n\n"
        "WHEN TO DISPATCH: Use dispatch when a task needs tools, files, or context "
        "from another project — database queries, container logs, API calls, reading "
        "code you don't have access to. Don't dispatch for things you can do yourself.\n\n"
        "HOW TO USE:\n"
        "1. list_agents() — see who's available and what they can do\n"
        "2. inspect_agent(name) — cheap detailed lookup (MCP, stack, CLAUDE.md preview)\n"
        "3. dispatch(agent, task) — one-shot delegation (cached)\n"
        "4. dispatch_session(agent, task, session_id?, group?) — multi-turn conversation. "
        "For a follow-up to an agent you dispatched within the last hour, pass the "
        "session_id from its result here instead of a fresh dispatch: the agent keeps "
        "its findings and its startup context is already cached (several times cheaper). "
        "After an hour a resume costs more than a fresh start: use it only when the "
        "answer builds on the agent's earlier findings. dispatch and dispatch_parallel "
        "items accept session_id too\n"
        "5. dispatch_parallel(dispatches, aggregate?) — concurrent tasks\n"
        "6. dispatch_stream(agent, task) — live progress updates\n"
        "7. dispatch_dialogue(requester, responder, topic) — two agents collaborate\n"
        "8. Always pass caller= (your project name) and goal= (why you need this)\n\n"
        "READING A RESULT: every dispatched agent runs under a dispatch protocol "
        "(non-interactive, leads with the outcome, ends with a STATUS line). Check "
        "`outcome` first: done = complete; partial / blocked = the agent says the "
        "work is unfinished and the result names what is missing — the `hint` "
        "tells you how to continue (usually dispatch_session with the session_id). "
        "Per-agent standing orders live in `instructions` (inspect_agent shows them; "
        "update_agent(instructions=...) sets them).\n\n"
        "GROUPS (coordinate a set of related projects):\n"
        "- list_groups() — see configured groups (code repos + gateway agents)\n"
        "- inspect_group(name) — the group's brief + members + shared facts\n"
        "- dispatch(agent, task, group=name) — agent must be a member; the "
        "group's shared_context (stack names, ids, conventions) is auto-prepended "
        "to your context. Works on dispatch, dispatch_session, dispatch_stream, "
        "dispatch_async, and per item in dispatch_parallel.\n\n"
        "TIMEOUTS: pass timeout_seconds= per call for known-long tasks (no config "
        "edit needed). If a dispatch times out anyway, the error includes a "
        "session_id — resume the partial work via dispatch_session(agent, "
        "'Continue where you left off', session_id=...) instead of restarting.\n"
        "ABORTED CALLS: if your client aborts or cancels a synchronous dispatch that is "
        "already running, the agent finishes and, while this server stays up, its result is "
        "saved: it then appears in dispatch_jobs(), read it with fetch_result(job_id) before "
        "sending the task again. A call still queued for a free slot is dropped.\n\n"
        "PERMISSIONS: a result may include denied_tools + hint — the agent "
        "finished but some tool calls were blocked, so the answer may be "
        "incomplete. By default only the user can grant more access, in a terminal: show them "
        "the command from the hint, then re-dispatch.\n\n"
        "ASYNC DISPATCH (don't block on long tasks):\n"
        "- dispatch_async(agent, task, group?, session_id?, return_ref?) — "
        "start a background job and return job_id. A pending or running job for the supplied "
        "session_id is reported as an error with active_job_id: wait for that job or cancel "
        "it. dispatch_session refuses such a session the same way.\n"
        "- dispatch_status(job_id) — check state, task and context previews, and progress\n"
        "- dispatch_wait(job_id, timeout_seconds?) — wait for completion. "
        "A wait timeout leaves the job running so you can wait again.\n"
        "- dispatch_cancel(job_id) — cancel a pending job, or kill a running one\n"
        "- dispatch_jobs(status?) — list recent async jobs\n\n"
        "SAVING CONTEXT for big results:\n"
        "- dispatch(..., return_ref=True) — returns just ref+summary, not full text\n"
        "- dispatch_async(..., return_ref=True) — a successful job's result in "
        "dispatch_status and dispatch_wait contains ref, summary, and the agent's session_id "
        "when available\n"
        "- fetch_result(ref, max_chars?) — load the full text only when needed\n\n"
        "MANAGING AGENTS:\n"
        "- add_agent(name, directory) — register a project, auto-generates description\n"
        "- update_agent(name, ...) — change permissions, timeout, model, etc.\n"
        "- remove_agent(name) — unregister an agent\n"
        "- cache_stats() / cache_clear() — monitor and manage result cache"
    ),
)

# Every tool is registered through this alias. A tool returning `str` otherwise
# gets a generated output schema, and FastMCP sends the text twice: as content
# and as structuredContent {"result": "<the same JSON, escaped again>"}. Claude
# Code shows the model the second copy, so agent answers arrived double-escaped.
_tool = functools.partial(mcp.tool, structured_output=False)

_cache: DispatchCache | None = None
_dispatch_limiter: DispatchLimiter | None = None
_job_store: JobStore | None = None
# Live Popen handles of running async jobs, keyed by job_id. In-memory on
# purpose: only the server that spawned a subprocess can kill it safely (a
# PID persisted to disk could be reused by an unrelated process after a
# restart). Registered by the worker via runner's on_proc callback.
_running_procs: dict[str, Any] = {}
# Jobs whose worker lives in THIS process, keyed by job_id -> "this server has
# cancelled it". Separate from _running_procs because ownership starts before
# mark_running while the Popen handle only exists once runner.dispatch_stream
# has spawned: keyed on the handle alone, a cancel landing in between was told
# "not started by this server" and the job ran to completion, billed. The flag
# lets on_proc kill a late spawn without trusting a disk read. Both dicts are
# guarded by _running_procs_lock.
_owned_jobs: dict[str, bool] = {}
_running_procs_lock = threading.Lock()
# Sessions with a synchronous turn in flight in THIS process. Touched only on
# the event-loop thread, so it needs no lock. An async job is visible to
# everyone through its file; a synchronous turn left no trace, and a caller
# retrying an aborted call started a second --resume beside the first.
_sync_sessions: set[str] = set()

_RESOLVED_MARKER = "[RESOLVED]"
_PARALLEL_ITEM_KEYS = frozenset(
    {
        "agent",
        "task",
        "context",
        "caller",
        "goal",
        "response_format",
        "return_ref",
        "summary_chars",
        "timeout_seconds",
        "group",
        "session_id",
    }
)
_JOB_GC_MAX_AGE_SECONDS = 7 * 24 * 3600  # 7 days
_DEFAULT_SUMMARY_CHARS = 500
_MAX_SUMMARY_CHARS = 100_000  # upper bound for return_ref summaries
_MAX_JOBS_LIMIT = 1000  # upper bound for dispatch_jobs pagination
_MIN_TIMEOUT_OVERRIDE = 10  # seconds; floor for per-call timeout_seconds
_MAX_TIMEOUT_OVERRIDE = 7200  # seconds; ceiling for per-call timeout_seconds
_JOB_PROGRESS_MAX_LINES = 20  # rolling tail kept in the job file
_JOB_PROGRESS_WRITE_INTERVAL = 1.0  # seconds between progress file writes
_JOB_HEARTBEAT_INTERVAL = 60.0  # seconds between liveness touches of a running job's file
_JOB_HEARTBEAT_GRACE = 300.0  # the heartbeat outlives the dispatch timeout by this much, no more


class ConfigLoadError(RuntimeError):
    """agents.yaml could not be read — reported to callers as a JSON error."""


def _get_config() -> DispatchConfig:
    """Load config fresh each call so new agents are picked up immediately."""
    try:
        return load_config()
    except CONFIG_LOAD_ERRORS as e:
        raise ConfigLoadError(f"Config at {config_path()} could not be loaded: {e}") from e


def _session_busy_payload(error: SessionBusyError) -> dict[str, str]:
    payload = {"error": str(error)}
    if error.job_id:
        payload["active_job_id"] = error.job_id
    return payload


def _io_guard(
    fn: Callable[..., Awaitable[str]],
) -> Callable[..., Awaitable[str]]:
    """Return the documented ``{"error": ...}`` envelope for a filesystem failure.

    Reading a broken config is not the only way a tool fails on I/O: a full disk,
    a read-only volume or an uncreatable jobs directory makes ``save_config`` and
    ``JobStore`` raise, and that used to escape as a raw exception. Runner-level
    I/O never reaches here — it is already turned into a ``DispatchResult``.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return await fn(*args, **kwargs)
        except OSError as e:
            logger.warning("%s: I/O error: %s", fn.__name__, e)
            return _dumps(
                {
                    "error": f"{fn.__name__} failed on I/O: {e}",
                    "hint": "Check free space and permissions on the config and jobs "
                    "directories (~/.config/agent-dispatch, or AGENT_DISPATCH_CONFIG / "
                    "AGENT_DISPATCH_JOBS_DIR).",
                },
                indent=2,
            )

    return wrapper


def _config_guard(
    fn: Callable[..., Awaitable[str]],
) -> Callable[..., Awaitable[str]]:
    """Return the documented ``{"error": ...}`` envelope for an unreadable config.

    Every tool loads the config on entry, so a YAML syntax error or a schema
    violation used to escape as a protocol-level exception with no remediation —
    including from the read-only tools an agent would reach for to diagnose it.
    ``functools.wraps`` keeps the signature FastMCP introspects intact.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return await fn(*args, **kwargs)
        except ConfigLoadError as e:
            logger.warning("%s: %s", fn.__name__, e)
            return _dumps(
                {
                    "error": str(e),
                    "hint": "Fix the YAML (or restore a backup), then retry. "
                    "'agent-dispatch doctor' points at the offending section.",
                },
                indent=2,
            )
        except SessionBusyError as e:
            return _dumps(_session_busy_payload(e))
        except CONFIG_SAVE_ERRORS as e:
            # Only the *write* path can get here: `_get_config` already wraps a
            # read-side YAMLError into ConfigLoadError above. See
            # config.CONFIG_SAVE_ERRORS for why this is not dead code.
            logger.warning("%s: config could not be rendered: %s", fn.__name__, e)
            return _dumps(
                {
                    "error": f"{fn.__name__} could not write {config_path()}: {e}",
                    "hint": "Nothing was changed — the previous config is intact "
                    "(the write is atomic). This is a bug: please report the "
                    "field that could not be serialized.",
                },
                indent=2,
            )

    # The I/O arm is identical for every tool — reuse it instead of duplicating.
    return _io_guard(wrapper)


def _dumps(payload: Any, indent: int | None = None, *, allow_nan: bool = True) -> str:
    """Serialize a tool response. Same as ``json.dumps`` but never escapes non-ASCII.

    ``json.dumps`` defaults to ``ensure_ascii=True``, which rewrites every
    non-ASCII character as a ``\\uXXXX`` escape: 6 bytes for what UTF-8 stores
    in 2, and a token sequence the model reads far worse than the character
    itself. On a real config with Russian descriptions one ``list_groups()``
    response carried **8520** such escapes and weighed 59 KB instead of 25 KB —
    context the calling session pays for on every call.

    Nothing is lost end to end: the stdio transport serializes the JSON-RPC
    envelope with pydantic's ``model_dump_json``, which emits raw UTF-8, so the
    unescaped text survives to the client. Pydantic is also why the dispatch
    tools (which return ``model_dump_json``) never had this problem while every
    ``json.dumps`` tool did — this makes the two agree.

    The encodability probe is not optional. Escaping is what currently makes a
    *lone surrogate* survivable: an agent that prints a literal ``\\udXXX``
    escape in its JSON output gets turned into an unencodable ``str`` by
    ``_parse_structured_response``'s ``json.loads`` (the subprocess-level
    ``errors="replace"`` cannot help — the surrogate is manufactured from
    perfectly ASCII input), and that value reaches here via ``parsed_result``.
    Handing it to the stdio ``TextIOWrapper(encoding="utf-8")`` raises
    ``UnicodeEncodeError`` *inside the transport, after the tool has already
    returned* — breaking "a tool answers or returns {"error": ...}; it never
    raises" at the one place no guard can catch it. Falling back to the escaped
    form costs ~13 µs on the largest realistic payload and keeps that contract.
    """
    text = json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=allow_nan)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(payload, indent=indent, allow_nan=allow_nan)
    return text


def _get_cache(config: DispatchConfig) -> DispatchCache | None:
    """Return the global cache instance, creating it on first call."""
    global _cache  # noqa: PLW0603
    cache_cfg = config.settings.cache
    if not cache_cfg.enabled:
        return None
    if _cache is None or _cache._ttl != cache_cfg.ttl or _cache._max_size != cache_cfg.max_size:
        _cache = DispatchCache(ttl=cache_cfg.ttl, max_size=cache_cfg.max_size)
    return _cache


def _cache_config_key(config: DispatchConfig, agent: str) -> str:
    """Snapshot dispatch inputs so external edits and late workers cannot serve stale data.

    Groups already enter the key through merged context. Operational settings
    do not change the agent's answer; model, permissions and protocol do.
    Capture once before awaiting work and reuse for both lookup and insertion.
    """
    return config.agents[agent].model_dump_json() + config.settings.model_dump_json(
        exclude={"cache", "max_concurrency", "job_retention_days", "usage_log"},
    )


def _get_dispatch_limiter(config: DispatchConfig) -> DispatchLimiter:
    """Reuse the same reservations across every dispatch path and config reload."""
    global _dispatch_limiter  # noqa: PLW0603
    if _dispatch_limiter is None:
        _dispatch_limiter = DispatchLimiter(config.settings.max_concurrency)
    else:
        _dispatch_limiter.resize(config.settings.max_concurrency)
    return _dispatch_limiter


# What a saved result is filed under: agent, task, context, caller, goal.
_Request = tuple[str, str, str | None, str | None, str | None]


async def _start_guarded(
    config: DispatchConfig,
    dispatch: Callable[[], DispatchResult],
    request: _Request,
) -> asyncio.Future[DispatchResult]:
    """Submit work with a reservation owned by the worker's completion future."""
    limiter = _get_dispatch_limiter(config)
    held = _held_results.get()

    def work() -> DispatchResult:
        result = dispatch()
        if held is not None:
            held.hand_over(result, request)
        return result

    await limiter.acquire_async()
    try:
        future = asyncio.ensure_future(asyncio.to_thread(work))
    except BaseException:
        limiter.release()
        raise

    def completed(done: asyncio.Future[DispatchResult]) -> None:
        limiter.release()
        # A disconnected caller may no longer await the worker. Retrieve its
        # exception so asyncio does not report an unobserved task failure.
        if not done.cancelled():
            done.exception()

    future.add_done_callback(completed)
    return future


def _find_session_holder(session_id: str) -> SessionBusyError | None:
    """The async job holding *session_id*, as an error. Blocking: takes the job lock."""
    try:
        active = _get_job_store().active_for_session(session_id)
    except OSError:
        # An unusable jobs dir means no async job can hold the session, so it
        # must not block a synchronous turn.
        return None
    return ActiveSessionJobError(*active) if active else None


def _sync_session_error(session_id: str) -> SessionBusyError | None:
    """The error for a session held by a synchronous turn of this server, if any."""
    if session_id not in _sync_sessions:
        return None
    # A synchronous worker has no job_id and cannot be cancelled, so name only
    # what the caller can really do.
    return SessionBusyError(
        f"Session {session_id} already has a turn running in this server. Wait for it to "
        "finish before sending another. If that call was aborted or cancelled on your side, "
        "it is still running: its result will be saved and listed by dispatch_jobs()."
    )


async def _reserve_session(session_id: str) -> None:
    """Hold *session_id* for a synchronous turn, or raise SessionBusyError.

    The reservation is added BEFORE the job files are scanned: dispatch_async
    checks the set and writes its record without an await in between, so
    whichever comes second sees the first. In-memory, hence per server: a turn
    in another Claude Code session is not seen (only async jobs are on disk).
    """
    if busy := _sync_session_error(session_id):
        raise busy
    _sync_sessions.add(session_id)
    try:
        # Off the event loop: the scan takes the cross-process job lock, which a
        # worker may hold through a slow write.
        holder = await asyncio.to_thread(_find_session_holder, session_id)
        if holder:
            raise holder
    except BaseException:
        _sync_sessions.discard(session_id)
        raise


def _persist_abandoned(
    result: DispatchResult,
    agent: str,
    task: str,
    context: str | None,
    caller: str | None,
    goal: str | None,
) -> None:
    """Store a paid result nobody is waiting for. Runs off the event loop; never raises."""
    if not result.success and not result.session_id:
        return  # nothing to read and nothing to resume
    try:
        job = _get_job_store().create_completed(
            agent,
            task,
            result,
            context=context,
            caller=caller,
            goal=goal,
            note="The caller went away before this result arrived; saved for fetch_result.",
        )
        logger.info("Saved the result of an abandoned dispatch to %s as %s", agent, job.id)
    except Exception:  # noqa: BLE001 - there is no caller left to report to
        logger.warning("Could not save an abandoned result from %s", agent, exc_info=True)


class _HeldResults:
    """Paid results of one tool call that its caller has not received yet.

    The worker thread hands its result over itself, under a lock: either the
    call is still alive and holds it, or the call is gone and the worker saves
    it. So every result is saved at most once, wherever the call was
    interrupted — including between two dispatches, and during interpreter
    shutdown, where asyncio cancels the futures but still joins the threads.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False
        self._held: list[tuple[DispatchResult, _Request]] = []

    def hand_over(self, result: DispatchResult, request: _Request) -> None:
        with self._lock:
            if not self._abandoned:
                self._held.append((result, request))
                return
        _persist_abandoned(result, *request)

    def forget(self, result: DispatchResult) -> None:
        """Drop a result that is already on disk (return_ref)."""
        with self._lock:
            self._held = [entry for entry in self._held if entry[0] is not result]

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            held, self._held = self._held, []
        if not held:
            return

        def save() -> None:
            for result, request in held:
                _persist_abandoned(result, *request)

        # The write takes the cross-process job lock: never on the event loop.
        # Not the loop's executor (it refuses work during shutdown) and not a
        # daemon thread: the interpreter must wait for the write.
        try:
            threading.Thread(target=save, name="dispatch-save").start()
        except RuntimeError:
            logger.warning("Could not save %d abandoned results", len(held), exc_info=True)


_held_results: ContextVar[_HeldResults | None] = ContextVar("held_results", default=None)


def _keeps_results(
    fn: Callable[..., Awaitable[str]],
) -> Callable[..., Awaitable[str]]:
    """Save this tool's paid results if the call ends without returning them.

    An interrupted turn cancels the call, and the client may abort it (a
    sleeping laptop is enough), but the worker runs on and is billed.
    Its result used to be dropped together with the session_id.
    Every tool that awaits a dispatch carries this under its error guard.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        held = _HeldResults()
        token = _held_results.set(held)
        try:
            return await fn(*args, **kwargs)
        except BaseException:
            held.abandon()
            raise
        finally:
            _held_results.reset(token)

    return wrapper


# Well inside the shortest limit seen (Claude Code: 30 minutes on stdio, 5 on HTTP).
_PROGRESS_INTERVAL = 60.0


def _reports_progress(
    fn: Callable[..., Awaitable[str]],
) -> Callable[..., Awaitable[str]]:
    """Tell the client about once a minute that this call is still working.

    Claude Code aborts a call that sends neither a response nor a progress
    notification for 30 minutes, while a dispatch may run for two hours. Log
    messages (``ctx.info``) do not reset that limit — checked live — so
    dispatch_stream was cut off as well. Every tool that waits carries this;
    it covers the time in the queue too.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        ctx = kwargs.get("ctx")
        if ctx is None:
            return await fn(*args, **kwargs)
        started = time.monotonic()

        async def beat() -> None:
            try:
                while True:
                    await asyncio.sleep(_PROGRESS_INTERVAL)
                    elapsed = time.monotonic() - started
                    await ctx.report_progress(
                        round(elapsed, 3), message=f"Still working, {elapsed / 60:.0f} min"
                    )
            except Exception:  # noqa: BLE001 - advisory: must never cost a paid result
                logger.debug("Stopped reporting progress", exc_info=True)

        task = asyncio.create_task(beat())
        try:
            return await fn(*args, **kwargs)
        finally:
            task.cancel()

    return wrapper


async def _dispatch_guarded(
    config: DispatchConfig,
    agent: str,
    task: str,
    agent_config: AgentConfig,
    settings: Settings,
    context: str | None = None,
    session_id: str | None = None,
    **kwargs: Any,
) -> DispatchResult:
    """Run ``runner.dispatch`` in a worker thread, holding the slot until it *ends*.

    ``async with sem:`` releases when the **coroutine** unwinds — but cancelling
    a coroutine does not stop the thread behind ``asyncio.to_thread``. So when a
    client cancels a tool call (an interrupted turn, a closed session), the
    ``claude`` subprocess keeps running and keeps costing money while its
    ``max_concurrency`` slot is already handed to someone else. The cap then
    stops bounding live processes: N cancellations mean up to N extra concurrent
    subprocesses, and each abandoned worker also keeps a thread out of the
    default executor (``min(32, cpu_count + 4)``) for the rest of its timeout —
    up to 7200s — which ``to_thread`` needs for every other dispatch.

    Shielding the future and releasing from its done-callback keeps the slot
    tied to the subprocess's real lifetime. Cancellation still propagates to the
    caller immediately; only the accounting is honest.

    A resumed session is reserved for exactly as long: raises SessionBusyError
    when another turn of it is in flight. A result that arrives after the caller
    was cancelled is saved as a finished job (see `_keeps_results`).
    """
    if session_id:
        await _reserve_session(session_id)
    try:
        future = await _start_guarded(
            config,
            functools.partial(
                runner.dispatch,
                agent,
                task,
                agent_config,
                settings,
                context,
                **({"session_id": session_id} if session_id else {}),
                **kwargs,
            ),
            (agent, task, context, kwargs.get("caller"), kwargs.get("goal")),
        )
    except BaseException:
        # Cancelled in the queue, or no thread: no worker will ever release it.
        if session_id:
            _sync_sessions.discard(session_id)
        raise
    if session_id:
        future.add_done_callback(lambda _done: _sync_sessions.discard(session_id))
    return await asyncio.shield(future)


def _store_as_ref(result: DispatchResult, request: _Request, summary_chars: int) -> dict:
    """Persist a live result for return_ref and build its compact payload.

    The dispatch is already paid for, so a failed write (a full disk) returns
    the whole answer inline instead of an error without it.
    """
    agent, task, context, caller, goal = request
    try:
        job = _get_job_store().create_completed(
            agent, task, result, context=context, caller=caller, goal=goal
        )
    except Exception as e:  # noqa: BLE001 - disk errors, and anything serialization raises
        logger.warning("Could not store the result of %s for return_ref", agent, exc_info=True)
        payload = json.loads(result.model_dump_json(exclude_none=True))
        note = f"return_ref was not honored, the full result is inline: {e}"
        payload["hint"] = f"{result.hint} {note}" if result.hint else note
        return payload
    if held := _held_results.get():
        held.forget(result)
    return _ref_payload(job.id, result, summary_chars)


def _apply_timeout(agent_config: AgentConfig, timeout_seconds: int) -> AgentConfig:
    """Return the agent config with a per-call timeout override applied.

    ``timeout_seconds <= 0`` means "use the agent's configured timeout" —
    the config is returned untouched. Positive values are clamped to
    [_MIN_TIMEOUT_OVERRIDE, _MAX_TIMEOUT_OVERRIDE] and applied via a copy so
    the shared config object is never mutated. Not part of the cache key:
    a result computed under one timeout is just as valid under another.
    """
    if timeout_seconds <= 0:
        return agent_config
    clamped = max(_MIN_TIMEOUT_OVERRIDE, min(int(timeout_seconds), _MAX_TIMEOUT_OVERRIDE))
    return agent_config.model_copy(update={"timeout": clamped})


def _record_cache_hit(config: DispatchConfig, agent: str, caller: str | None) -> None:
    """Journal a served-from-cache dispatch.

    Recorded here rather than in the runner because a cache hit never reaches
    it — and a journal that silently omitted every hit would overstate what the
    fleet actually costs to run and hide how much the cache is earning.
    """
    if config.settings.usage_log:
        usage.record(agent, ok=True, cached=True, caller=caller or None)


def _ref_payload(
    job_id: str,
    result: DispatchResult,
    summary_chars: int = _DEFAULT_SUMMARY_CHARS,
) -> dict:
    """Build the compact reference response for return_ref=True dispatches.

    Caller gets just enough to know what happened; fetch_result(ref) reads
    the full text on demand. Keeps the calling agent's context small.
    """
    chars = max(0, min(int(summary_chars), _MAX_SUMMARY_CHARS))
    text = result.result or ""
    size = len(text)
    summary = text[:chars] if chars else ""
    payload: dict = {
        "ref": job_id,
        "agent": result.agent,
        "success": result.success,
        "size": size,
        "summary_chars": min(size, chars) if chars else 0,
        "summary": summary,
    }
    if result.session_id:
        payload["session_id"] = result.session_id
    if result.cost_usd is not None:
        payload["cost_usd"] = result.cost_usd
    if result.duration_ms is not None:
        payload["duration_ms"] = result.duration_ms
    if result.num_turns is not None:
        payload["num_turns"] = result.num_turns
    if result.error:
        payload["error"] = result.error
    if result.error_type:
        payload["error_type"] = result.error_type
    if result.denied_tools:
        payload["denied_tools"] = result.denied_tools
    if result.outcome:
        payload["outcome"] = result.outcome
    if result.budget_exceeded:
        payload["budget_exceeded"] = True
    if result.hint:
        payload["hint"] = result.hint
    if result.parsed_result is not None:
        # Parsed JSON is structured and typically small — include it inline so
        # the caller can use it without a fetch round-trip.
        payload["parsed_result"] = result.parsed_result
    return payload


def _validate_timeout(timeout: int) -> str | None:
    """Reject a timeout that would brick the agent. 0 means "leave unchanged/default".

    A negative timeout reaches the process deadline, which raises
    TimeoutExpired immediately — every dispatch to that agent then fails with a
    nonsensical "timed out after -5s" until someone edits the YAML by hand.
    """
    if timeout and timeout < 1:
        return _dumps(
            {
                "error": f"timeout must be a positive number of seconds (got {timeout}); pass 0 to "
                "keep the agent's current value."
            }
        )
    return None


def _validate_budget(max_budget_usd: float, *, allow_clear: bool = False) -> str | None:
    """Validate a finite spend cap; updates may use a negative value to clear it.

    ``AgentConfig.max_budget_usd`` is ``ge=0``, but pydantic does not validate on
    assignment — and a negative value would reach the command line as
    ``--max-budget-usd -1``, a token the claude CLI parses as another flag.
    """
    if not math.isfinite(max_budget_usd):
        return _dumps({"error": "max_budget_usd must be a finite number."})
    if max_budget_usd < 0 and not allow_clear:
        return _dumps(
            {"error": f"max_budget_usd must be >= 0 (got {max_budget_usd}); 0 inherits defaults."}
        )
    return None


def _invalidate_agent_cache(config: DispatchConfig, name: str) -> None:
    """Drop cached dispatch results for an agent whose config just changed.

    Reclaims old entries immediately. The configuration snapshot in cache keys
    separately handles external edits and workers finishing after this call.
    """
    cache = _get_cache(config)
    if cache and (dropped := cache.invalidate_agent(name)):
        logger.info("Dropped %d cached result(s) for agent %r after a config change", dropped, name)


def _validate_agent(config: DispatchConfig, name: str) -> str | None:
    """Return an error JSON string if the agent doesn't exist, else None."""
    if name not in config.agents:
        available = ", ".join(config.agents.keys()) or "(none configured)"
        return _dumps({"error": f"Unknown agent: {name!r}. Available: {available}"})
    return None


def _validate_group(config: DispatchConfig, name: str) -> str | None:
    """Return an error JSON string if the group doesn't exist, else None."""
    if name not in config.groups:
        available = ", ".join(config.groups.keys()) or "(none configured)"
        return _dumps({"error": f"Unknown group: {name!r}. Available: {available}"})
    return None


def _validate_group_member(config: DispatchConfig, group: str, agent: str) -> str | None:
    """Return an error JSON string if (group, agent) is not a valid membership.

    Validates the group exists and `agent` is one of its members. A str|None
    validator (not a value-returning helper) so it plugs into the established
    walrus idiom: ``if err := _validate_group_member(...): return err``. The
    actual shared_context merge is a separate pure function (_merge_group_context)
    — this split keeps dispatch_parallel's up-front-rejection contract intact.
    """
    if not group:
        return None
    if err := _validate_group(config, group):
        return err
    members = [m.agent for m in config.groups[group].members]
    if agent not in members:
        if not members:
            return _dumps(
                {
                    "error": f"Group {group!r} has no members yet. Add some with "
                    "'agent-dispatch group add' or by editing agents.yaml."
                }
            )
        return _dumps(
            {
                "error": f"Agent {agent!r} is not a member of group {group!r}. "
                f"Members: {', '.join(members)}"
            }
        )
    return None


def _merge_group_context(config: DispatchConfig, group: str, context: str | None) -> str | None:
    """Fold a group's member-facing shared_context into the per-call context.

    Returns the effective context string (or None when both are empty). The
    group's shared_context is prepended as a labeled block so the member knows
    these are group-wide facts. Pure value function — assumes membership was
    already validated by the caller. Folding into the context STRING (rather
    than a new prompt section or cache-key field) keeps runner.py and cache.py
    untouched and the cache key correct: a different shared_context yields a
    different effective context and therefore a different key, while group=""
    leaves the context byte-identical to today (full backward compatibility).
    """
    if not group:
        return context or None
    shared = config.groups[group].shared_context.strip()
    ctx = (context or "").strip()
    if shared and ctx:
        return f"Shared context (group {group!r}):\n{shared}\n\n{ctx}"
    if shared:
        return f"Shared context (group {group!r}):\n{shared}"
    return context or None


def _validate_ref(ref: str) -> str | None:
    """Return an error JSON string if *ref* is not a valid job id, else None.

    Job ids/refs are uuid4 hex (32 hex chars). Rejecting anything else at the
    tool boundary blocks path-traversal attempts (``../../secret``) before they
    reach the JobStore.
    """
    if not is_valid_job_id(ref):
        return _dumps({"error": f"Invalid ref/job_id format: {ref!r} (expected a 32-char hex id)"})
    return None


def _parse_csv(value: str) -> list[str]:
    return [t.strip() for t in value.split(",") if t.strip()]


def _get_job_store() -> JobStore:
    """Return the global JobStore instance, creating it on first call."""
    global _job_store  # noqa: PLW0603
    if _job_store is None:
        _job_store = JobStore(default_jobs_dir())
    return _job_store


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@_tool()
@_config_guard
async def list_agents(ctx: Context | None = None) -> str:
    """List all configured agents with descriptions and health status.

    Call this first to see which agents are available and what they can do.
    Use the agent name in dispatch() or dispatch_session() calls.
    """
    config = _get_config()
    if not config.agents:
        return _dumps(
            {"error": "No agents configured. Run: agent-dispatch add <name> <directory>"},
            indent=2,
        )

    # One journal read for the whole listing, not one per agent: this is the
    # discovery call, and re-parsing the tail six times would undo the point.
    usage_profiles = usage.profiles() if config.settings.usage_log else {}

    agents = []
    for name, agent in config.agents.items():
        # is_dir() can raise OSError (PermissionError, network FS hiccup, etc.).
        # Fall back to "UNREADABLE" so a single broken agent doesn't crash the
        # whole listing — per CLAUDE.md's documented response shape.
        mcp_servers: list[str] = []
        stacks: list[str] = []
        dbs: list[str] = []
        try:
            healthy: bool | str = agent.directory.is_dir()
            has_claude_md = (agent.directory / "CLAUDE.md").exists() if healthy else False
            has_mcp_config = (agent.directory / ".mcp.json").exists() if healthy else False
            if healthy:
                # Cheap I/O: scans a handful of well-known files in the agent dir.
                # Surface these so callers can pick the right agent without
                # dispatching a probe.
                try:
                    mcp_servers = collect_mcp_servers(agent.directory)
                    stacks = detect_stacks(agent.directory)
                    dbs = detect_dbs(agent.directory)
                except OSError:
                    pass
        except OSError:
            healthy = "UNREADABLE"
            has_claude_md = False
            has_mcp_config = False
        entry: dict = {
            "name": name,
            "directory": str(agent.directory),
            "description": agent.description,
            "healthy": healthy,
            "has_claude_md": has_claude_md,
            "has_mcp_config": has_mcp_config,
        }
        if mcp_servers:
            entry["mcp_servers"] = mcp_servers
        if stacks:
            entry["stacks"] = stacks
        if dbs:
            entry["dbs"] = dbs
        if agent.permission_mode:
            entry["permission_mode"] = agent.permission_mode
        # Include when explicitly set (even []) to distinguish from inheriting defaults
        if agent.allowed_tools is not None:
            entry["allowed_tools"] = agent.allowed_tools
        if agent.disallowed_tools is not None:
            entry["disallowed_tools"] = agent.disallowed_tools
        if agent.capabilities:
            entry["capabilities"] = agent.capabilities
        if agent.risky_capabilities:
            entry["risky_capabilities"] = agent.risky_capabilities
        # Measured, not promised: how long this agent's real runs take and what
        # they cost, so a caller can size timeout_seconds without a probe.
        # Trimmed here (inspect_agent carries the full profile) — this listing
        # is read on every discovery pass and pays for every byte.
        if profile := usage_profiles.get(name):
            entry["typical"] = {
                k: profile[k]
                for k in ("median_seconds", "p90_seconds", "median_cost_usd")
                if k in profile
            }
        agents.append(entry)
    if ctx:
        await ctx.info(f"Found {len(agents)} configured agents")
    return _dumps(agents, indent=2)


def _read_preview(path, max_lines: int, max_chars: int) -> tuple[str, bool]:
    """Read a small preview from a file. Returns (text, truncated)."""
    try:
        text = read_project_file(path, errors="replace")
    except OSError:
        return "", False
    lines = text.splitlines()
    truncated = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[:max_chars]
        truncated = True
    return preview, truncated


@_tool()
@_config_guard
async def inspect_agent(
    name: str,
    preview_lines: int = 40,
    ctx: Context | None = None,
) -> str:
    """Inspect an agent's project without dispatching a claude session.

    Reads the agent's directory cheaply (no subprocess) and returns:
    directory, description, config fields, detected MCP servers/stacks/DBs,
    plus short previews of CLAUDE.md and README.md when present.

    Use this BEFORE dispatch_async/dispatch to confirm an agent has the
    right tools and context for your task — much cheaper than a probe
    dispatch.

    Args:
        name: Agent name (from list_agents).
        preview_lines: Max lines of CLAUDE.md / README.md to include
            (default 40, capped at 200). Pass 0 to omit previews.
    """
    config = _get_config()
    if err := _validate_agent(config, name):
        return err

    agent = config.agents[name]
    info: dict = {
        "name": name,
        "directory": str(agent.directory),
        "description": agent.description,
        "timeout": agent.timeout,
    }
    if agent.model:
        info["model"] = agent.model
    if agent.max_budget_usd is not None:
        info["max_budget_usd"] = agent.max_budget_usd
    if agent.permission_mode:
        info["permission_mode"] = agent.permission_mode
    if agent.allowed_tools is not None:
        info["allowed_tools"] = agent.allowed_tools
    if agent.disallowed_tools is not None:
        info["disallowed_tools"] = agent.disallowed_tools
    if agent.capabilities:
        info["capabilities"] = agent.capabilities
    if agent.risky_capabilities:
        info["risky_capabilities"] = agent.risky_capabilities
    if agent.instructions:
        info["instructions"] = agent.instructions
    if not agent.skills:
        info["skills"] = False
    if agent.strict_mcp:
        info["strict_mcp"] = True
    # What this agent has actually cost and taken, so the caller can size
    # timeout_seconds from data instead of from the description's prose.
    if config.settings.usage_log and (profile := usage.agent_profile(name)):
        info["typical"] = profile

    try:
        healthy = agent.directory.is_dir()
    except OSError:
        info["healthy"] = "UNREADABLE"
        return _dumps(info, indent=2)

    info["healthy"] = healthy
    if not healthy:
        return _dumps(info, indent=2)

    try:
        info["mcp_servers"] = collect_mcp_servers(agent.directory)
        info["stacks"] = detect_stacks(agent.directory)
        info["dbs"] = detect_dbs(agent.directory)
    except OSError as e:
        info["scan_error"] = str(e)

    info["has_claude_md"] = (agent.directory / "CLAUDE.md").exists()
    info["has_readme"] = (agent.directory / "README.md").exists()
    info["has_mcp_config"] = (agent.directory / ".mcp.json").exists()

    lines = max(0, min(int(preview_lines), 200))
    if lines > 0:
        char_cap = max(200, lines * 200)  # roughly 200 chars/line cap
        if info["has_claude_md"]:
            text, truncated = _read_preview(agent.directory / "CLAUDE.md", lines, char_cap)
            info["claude_md_preview"] = text
            if truncated:
                info["claude_md_truncated"] = True
        if info["has_readme"]:
            text, truncated = _read_preview(agent.directory / "README.md", lines, char_cap)
            info["readme_preview"] = text
            if truncated:
                info["readme_truncated"] = True

    if ctx:
        await ctx.info(f"Inspected {name} ({agent.directory})")

    return _dumps(info, indent=2)


@_tool()
@_config_guard
async def list_groups(ctx: Context | None = None) -> str:
    """List configured agent groups — cross-project working sets.

    A group bundles related agents (code projects + capability gateways such as
    infra or analytics) so one orchestrating session can coordinate work across
    them. This is a cheap, descriptive readout: it never spawns a claude
    subprocess and does no routing — you pick members by reading their hints.

    Then: inspect_group(name) for the full brief + members, and
    dispatch(agent, task, group=name) to auto-attach the group's shared facts.
    """
    config = _get_config()
    if not config.groups:
        return _dumps(
            {"error": "No groups configured. Create one: agent-dispatch group add <name>"},
            indent=2,
        )

    groups = []
    for name, grp in config.groups.items():
        unknown_members = set(config.unknown_group_members(grp))
        members = []
        for m in grp.members:
            entry: dict = {"agent": m.agent}
            if m.use_for:
                entry["use_for"] = m.use_for
            # Flag dangling refs (agent removed) instead of crashing — never
            # touch config.agents[m.agent] when it's unknown.
            if m.agent in unknown_members:
                entry["unknown"] = True
            else:
                try:
                    entry["healthy"] = config.agents[m.agent].directory.is_dir()
                except OSError:
                    entry["healthy"] = "UNREADABLE"
            members.append(entry)
        groups.append(
            {
                "name": name,
                "description": grp.description,
                "shared_context_present": bool(grp.shared_context.strip()),
                "member_count": len(grp.members),
                "members": members,
            }
        )
    if ctx:
        await ctx.info(f"Found {len(groups)} configured groups")
    return _dumps(groups, indent=2)


@_tool()
@_config_guard
async def inspect_group(name: str, ctx: Context | None = None) -> str:
    """Inspect one group: its orchestration brief, shared facts, and members.

    Returns the orchestrator-facing ``description`` (how to coordinate the
    group), the full member-facing ``shared_context`` (the facts auto-injected
    into dispatches made with group=), and the member list with each agent's
    ``use_for`` hint + health. For a deep dive on a specific member, call
    inspect_agent(member) — this tool deliberately stays a cheap membership +
    brief readout and does not duplicate inspect_agent's per-project scan.

    Args:
        name: Group name (from list_groups).
    """
    config = _get_config()
    if err := _validate_group(config, name):
        return err

    grp = config.groups[name]
    unknown_members = set(config.unknown_group_members(grp))
    members = []
    for m in grp.members:
        entry: dict = {"agent": m.agent}
        if m.use_for:
            entry["use_for"] = m.use_for
        if m.agent in unknown_members:
            entry["unknown"] = True
        else:
            agent = config.agents[m.agent]
            entry["directory"] = str(agent.directory)
            if agent.description:
                entry["description"] = agent.description
            try:
                entry["healthy"] = agent.directory.is_dir()
            except OSError:
                entry["healthy"] = "UNREADABLE"
        members.append(entry)

    info = {
        "name": name,
        "description": grp.description,
        "shared_context": grp.shared_context,
        "member_count": len(grp.members),
        "members": members,
    }
    if ctx:
        await ctx.info(f"Inspected group {name} ({len(members)} members)")
    return _dumps(info, indent=2)


@_tool()
@_config_guard
@_reports_progress
@_keeps_results
async def dispatch(
    agent: str,
    task: str,
    context: str = "",
    caller: str = "",
    goal: str = "",
    response_format: str = "",
    return_ref: bool = False,
    summary_chars: int = _DEFAULT_SUMMARY_CHARS,
    timeout_seconds: int = 0,
    group: str = "",
    ctx: Context | None = None,
    session_id: str = "",
) -> str:
    """Delegate a task to an agent in another project directory.

    The agent runs as a separate Claude Code session with its own MCP servers,
    CLAUDE.md, and project context. Results are cached by default.

    Args:
        agent: Name of the agent (from list_agents).
        task: The task to perform. Be specific and self-contained.
        context: Optional extra context — error messages, code snippets, etc.
        caller: Who is dispatching (your project/role) — helps the agent
            understand the request.
        goal: The broader objective this task serves — the agent can make
            better trade-offs when it knows *why*.
        response_format: ``"json"`` to ask the agent for a single JSON value.
            On success the parsed value is returned in ``parsed_result``.
            Leave empty for free-form text (default).
        return_ref: When True, persist the full result and return only a
            compact reference (ref id + summary preview + metadata). Use
            fetch_result(ref) to load the full text later. Saves caller
            context when the result is large.
        summary_chars: Max chars of the result text to include in the ref
            response (default 500; only relevant when return_ref=True).
        timeout_seconds: One-off timeout override for this call (0 = use the
            agent's configured timeout). Clamped to [10, 7200]. Use for tasks
            you know are long instead of editing the agent config. If a
            dispatch still times out, the error includes a session_id you can
            resume via dispatch_session.
        group: Optional group name (from list_groups). When set, the agent must
            be a member of the group, and the group's shared_context (member-
            facing facts) is auto-prepended to ``context``. Leave empty for a
            plain dispatch.
        session_id: Continue an earlier session of this agent instead of
            starting a new one, exactly as dispatch_session does (never
            cached; refused while another turn of the session is running).
    """
    config = _get_config()
    if err := _validate_agent(config, agent):
        return err
    if err := _validate_group_member(config, group, agent):
        return err

    rf = response_format or None
    # Fold the group's shared facts into the context once, then reuse the same
    # string at every cache/runner/persist site below — store-under-merged /
    # fetch-under-raw would otherwise make every group dispatch a cache miss.
    effective_context = _merge_group_context(config, group, context)

    # Check cache. caller/goal/response_format are part of the key because
    # they change the prompt sent to Claude and therefore the response.
    # A resumed turn builds on the session's history, which is not in the key.
    cache = None if session_id else _get_cache(config)
    cache_config_key = _cache_config_key(config, agent) if cache else None
    if cache:
        cached = cache.get(
            agent,
            task,
            effective_context,
            caller or None,
            goal or None,
            rf,
            config_key=cache_config_key,
        )
        if cached:
            _record_cache_hit(config, agent, caller)
            if ctx:
                await ctx.info(f"Cache hit for {agent} — returning cached result")
            if return_ref:
                # A cache hit must still honor return_ref, or the caller that
                # asked for a compact ref gets the full text inlined instead —
                # exactly the context blow-up it was avoiding (dispatch_parallel
                # already does this; see _run_one).
                store = _get_job_store()
                job = store.create_completed(
                    agent,
                    task,
                    cached,
                    context=effective_context,
                    caller=caller or None,
                    goal=goal or None,
                )
                payload = _ref_payload(job.id, cached, summary_chars)
                payload["cached"] = True
                return _dumps(payload, indent=2)
            cached_dict = json.loads(cached.model_dump_json(indent=2, exclude_none=True))
            cached_dict["cached"] = True
            return _dumps(cached_dict, indent=2)

    agent_config = _apply_timeout(config.agents[agent], timeout_seconds)
    if ctx:
        await ctx.info(f"Dispatching to {agent}: {task[:80]}...")

    result = await _dispatch_guarded(
        config,
        agent,
        task,
        agent_config,
        config.settings,
        effective_context,
        session_id or None,
        caller=caller or None,
        goal=goal or None,
        response_format=rf,
    )

    # Populate cache
    if cache:
        cache.put(
            agent,
            task,
            result,
            effective_context,
            caller or None,
            goal or None,
            rf,
            config_key=cache_config_key,
        )

    if return_ref:
        request = (agent, task, effective_context, caller or None, goal or None)
        return _dumps(_store_as_ref(result, request, summary_chars), indent=2)

    return result.model_dump_json(indent=2, exclude_none=True)


@_tool()
@_config_guard
@_reports_progress
@_keeps_results
async def dispatch_session(
    agent: str,
    task: str,
    session_id: str = "",
    context: str = "",
    caller: str = "",
    goal: str = "",
    response_format: str = "",
    timeout_seconds: int = 0,
    ctx: Context | None = None,
    group: str = "",
) -> str:
    """Multi-turn dispatch: continue a conversation with an agent.

    First call without session_id starts a new session. Use the returned
    session_id in subsequent calls to continue the conversation — the agent
    retains full context from previous turns.

    Also the recovery path for timeouts: when a dispatch times out, its error
    includes a session_id — pass it here with task="Continue where you left
    off" to salvage the partial work instead of restarting from scratch.

    Session dispatches are never cached because each turn builds on the prior.

    Cost: within about an hour of the session's last turn a resume is several
    times cheaper than a fresh dispatch. Later its whole history has to be
    written to the prompt cache again, typically 2-3x the startup of a fresh
    dispatch (more for long browser sessions). Resume an old session when the
    answer builds on what the agent found there; send a self-contained task as
    a fresh dispatch.

    Args:
        agent: Name of the agent.
        task: The task or follow-up message.
        session_id: Session ID from a previous call (empty for new session).
        context: Optional extra context.
        caller: Who is dispatching.
        goal: The broader objective.
        timeout_seconds: One-off timeout override (0 = agent default;
            clamped to [10, 7200]).
        group: Group name. The agent must be a member. Its shared_context
            is prepended to the caller's context.

    A session_id with another turn in flight is refused with ``error`` (and
    ``active_job_id`` when a dispatch_async job holds it): two concurrent
    ``--resume`` runs of one session corrupt each other's transcript.
    """
    config = _get_config()
    if err := _validate_agent(config, agent):
        return err
    if err := _validate_group_member(config, group, agent):
        return err

    effective_context = _merge_group_context(config, group, context)
    agent_config = _apply_timeout(config.agents[agent], timeout_seconds)
    if ctx:
        turn = "new session" if not session_id else f"resuming {session_id[:12]}..."
        await ctx.info(f"Dispatching to {agent} ({turn}): {task[:80]}...")

    result = await _dispatch_guarded(
        config,
        agent,
        task,
        agent_config,
        config.settings,
        effective_context,
        session_id or None,
        caller=caller or None,
        goal=goal or None,
        response_format=response_format or None,
    )
    return result.model_dump_json(indent=2, exclude_none=True)


@_tool()
@_config_guard
@_reports_progress
@_keeps_results
async def dispatch_parallel(
    dispatches: str,
    aggregate: str = "",
    ctx: Context | None = None,
) -> str:
    """Run multiple dispatch tasks in parallel and return all results at once.

    Much faster than sequential dispatch() calls when you need answers from
    several agents — all subprocesses run concurrently.

    Args:
        dispatches: JSON array of requests, each with "agent", "task", and
            optional "context", "caller", "goal", "response_format",
            "return_ref", "summary_chars", "timeout_seconds", "group" (the
            agent must be a member; its shared_context is auto-injected),
            "session_id" (continue that agent session; at most one item per
            session). Any other key rejects the call.
            Example:
            [
              {"agent": "infra", "task": "check pod logs for errors"},
              {"agent": "db", "task": "are all migrations applied?", "timeout_seconds": 900}
            ]
        aggregate: Optional agent name. When set, after all dispatches
            complete their results are sent to this agent for synthesis
            into a single coherent answer.
    """
    try:
        items = json.loads(dispatches)
    except (ValueError, RecursionError) as e:
        return _dumps({"error": f"Invalid JSON in dispatches: {e}"})

    if not isinstance(items, list) or not items:
        return _dumps({"error": "dispatches must be a non-empty JSON array"})

    config = _get_config()

    # Cap fan-out: each item spawns a claude subprocess. Without a bound a
    # caller could submit thousands of items and pile up coroutines/processes.
    max_items = max(100, config.settings.max_concurrency * 20)
    if len(items) > max_items:
        return _dumps(
            {
                "error": f"Too many dispatches: {len(items)} > {max_items}. "
                "Split into multiple calls or raise settings.max_concurrency.",
            }
        )

    shared_cache = _get_cache(config)

    # Validate structure and agents up front (including aggregator)
    sessions: set[str] = set()
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            return _dumps(
                {"error": f"dispatches[{i}] must be an object, got {type(item).__name__}"}
            )
        if "agent" not in item or "task" not in item:
            return _dumps({"error": f"dispatches[{i}] must have 'agent' and 'task' keys"})
        # An ignored key is a silently different dispatch: `session_id` used to be
        # dropped here, and the "follow-up" ran in a fresh session, success: true.
        if unknown := sorted(set(item) - _PARALLEL_ITEM_KEYS):
            return _dumps(
                {
                    "error": f"dispatches[{i}] has unknown keys: {', '.join(unknown)}. "
                    f"Allowed: {', '.join(sorted(_PARALLEL_ITEM_KEYS))}",
                }
            )
        # Type-check before _validate_agent: an unhashable value (list/dict)
        # would raise TypeError out of the `in` test, breaking the "tools always
        # return a JSON string" contract.
        if not isinstance(item["agent"], str) or not isinstance(item["task"], str):
            return _dumps({"error": f"dispatches[{i}].agent and .task must be strings"})
        if err := _validate_agent(config, item["agent"]):
            return err
        # Group membership is validated up front too — keeps the documented
        # contract that one bad item rejects the whole call before any paid
        # subprocess runs. The actual shared_context merge happens in _run_one.
        if item.get("group") and (
            err := _validate_group_member(config, str(item["group"]), item["agent"])
        ):
            return err
        # Numeric fields are coerced inside _run_one — validate here so a bad
        # value rejects the whole call before any dispatch runs (per contract),
        # instead of surfacing as a cryptic per-item int() error.
        for field in ("timeout_seconds", "summary_chars"):
            if item.get(field) is not None:  # JSON null = "not set"
                try:
                    int(item[field])
                except (TypeError, ValueError, OverflowError):
                    return _dumps(
                        {
                            "error": f"dispatches[{i}].{field} must be a number, "
                            f"got {item[field]!r}",
                        }
                    )
        # A saved or return_ref result is filed under these, and a record rejects
        # a non-string only after the dispatch was paid for.
        for field in ("context", "caller", "goal", "response_format", "session_id"):
            if item.get(field) is not None and not isinstance(item[field], str):
                return _dumps({"error": f"dispatches[{i}].{field} must be a string"})
        # A lone surrogate survives json.loads but cannot be passed to the CLI or
        # stored, and that would surface only after its siblings were started.
        try:
            for value in item.values():
                if isinstance(value, str):
                    value.encode("utf-8")
        except UnicodeEncodeError:
            return _dumps({"error": f"dispatches[{i}] contains invalid Unicode (lone surrogate)"})
        if item_session := item.get("session_id"):  # "" and null = a new session
            try:
                runner._reject_flaglike("session_id", item_session)
            except runner.ArgInjectionError as e:
                return _dumps({"error": f"dispatches[{i}]: {e}"})
            if item_session in sessions:
                return _dumps(
                    {
                        "error": f"dispatches[{i}] repeats session_id {item_session}: two "
                        "concurrent turns of one session corrupt each other. Merge the "
                        "tasks into one item or send them one after another.",
                    }
                )
            sessions.add(item_session)
    if aggregate:
        if err := _validate_agent(config, aggregate):
            return err
    # Read-only and last, so a busy session rejects the whole call before any
    # spend. The binding check is the reservation in _dispatch_guarded.
    for session in sessions:
        if busy := _sync_session_error(session) or await asyncio.to_thread(
            _find_session_holder, session
        ):
            return _dumps(_session_busy_payload(busy))

    if ctx:
        names = ", ".join(item["agent"] for item in items)
        await ctx.info(f"Dispatching in parallel to: {names}")

    async def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        name = item["agent"]
        task = item["task"]
        item_context = item.get("context") or None
        item_group = str(item["group"]) if item.get("group") else ""
        # Fold group shared_context once, reuse at every cache/runner/persist
        # site below (see dispatch()). Membership was validated up front.
        effective_context = (
            _merge_group_context(config, item_group, item_context) if item_group else item_context
        )
        item_caller = item.get("caller") or None
        item_goal = item.get("goal") or None
        item_rf = item.get("response_format") or None
        item_return_ref = bool(item.get("return_ref"))
        raw_summary = item.get("summary_chars")
        if raw_summary is None:  # absent or JSON null — use the default; 0 stays 0
            raw_summary = _DEFAULT_SUMMARY_CHARS
        item_summary_chars = max(0, min(int(raw_summary), _MAX_SUMMARY_CHARS))
        item_timeout = int(item.get("timeout_seconds") or 0)
        item_session = item.get("session_id") or None
        cache = None if item_session else shared_cache  # see dispatch()
        cache_config_key = _cache_config_key(config, name) if cache else None

        # Check cache (caller/goal/response_format are part of the key — see dispatch())
        if cache:
            cached = cache.get(
                name,
                task,
                effective_context,
                item_caller,
                item_goal,
                item_rf,
                config_key=cache_config_key,
            )
            if cached:
                _record_cache_hit(config, name, item_caller)
                if item_return_ref:
                    store = _get_job_store()
                    job = store.create_completed(
                        name,
                        task,
                        cached,
                        context=effective_context,
                        caller=item_caller,
                        goal=item_goal,
                    )
                    payload = _ref_payload(job.id, cached, item_summary_chars)
                    payload["cached"] = True
                    return payload
                d = json.loads(cached.model_dump_json(exclude_none=True))
                d["cached"] = True
                return d

        agent_config = _apply_timeout(config.agents[name], item_timeout)
        result = await _dispatch_guarded(
            config,
            name,
            task,
            agent_config,
            config.settings,
            effective_context,
            item_session,
            caller=item_caller,
            goal=item_goal,
            response_format=item_rf,
        )

        if cache:
            cache.put(
                name,
                task,
                result,
                effective_context,
                item_caller,
                item_goal,
                item_rf,
                config_key=cache_config_key,
            )

        if item_return_ref:
            request = (name, task, effective_context, item_caller, item_goal)
            return _store_as_ref(result, request, item_summary_chars)

        return json.loads(result.model_dump_json(exclude_none=True))

    results = await asyncio.gather(*[_run_one(item) for item in items], return_exceptions=True)

    output = []
    for item, res in zip(items, results, strict=True):
        if isinstance(res, Exception):
            output.append(
                {
                    "agent": item["agent"],
                    "success": False,
                    "result": "",
                    "error": str(res),
                    "error_type": "cli_error",
                }
            )
        else:
            output.append(res)

    # ---- Aggregation ----
    if not aggregate:
        return _dumps(output, indent=2)

    # Build a summary for the aggregator agent
    parts = []
    for item, res in zip(items, output, strict=True):
        status = "OK" if res.get("success") else "FAILED"
        if (outcome := res.get("outcome")) and outcome != "done":
            # The member itself says it did not finish — the aggregator must
            # not present a partial/blocked section as a complete answer.
            status = f"{status}, agent reports {outcome.upper()}"
        body = res.get("result")
        if not body and (summary := res.get("summary")):
            # A return_ref item carries no "result" — only a summary preview.
            # Without this the aggregator would be paid to synthesize empty
            # sections. Label it so it knows it is reading a truncated preview.
            status = f"{status}, preview of {res.get('size', len(summary))} chars"
            body = summary
        parts.append(f"## Agent: {item['agent']} [{status}]\n{body or res.get('error', '')}")
    summary = "\n\n".join(parts)

    if ctx:
        await ctx.info(f"Aggregating results via {aggregate}...")

    agg_task = (
        "Synthesize the results below into a single coherent answer. Highlight key "
        "findings, note any conflicts between agents, and provide actionable conclusions."
    )
    agg_config = config.agents[aggregate]
    agg_result = await _dispatch_guarded(
        config,
        aggregate,
        agg_task,
        agg_config,
        config.settings,
        summary,
        caller="dispatch_parallel",
        goal="aggregate parallel dispatch results",
    )

    return _dumps(
        {
            "individual_results": output,
            "aggregated": json.loads(agg_result.model_dump_json(exclude_none=True)),
        },
        indent=2,
    )


@_tool()
@_config_guard
@_reports_progress
@_keeps_results
async def dispatch_stream(
    agent: str,
    task: str,
    context: str = "",
    caller: str = "",
    goal: str = "",
    response_format: str = "",
    timeout_seconds: int = 0,
    ctx: Context | None = None,
    group: str = "",
) -> str:
    """Dispatch with streaming progress — see live updates as the agent works.

    Same as dispatch() but shows intermediate progress via log messages.
    Use this for long-running tasks where you want to monitor what the agent
    is doing while it works.

    Args:
        agent: Name of the agent.
        task: The task to perform.
        context: Optional extra context.
        caller: Who is dispatching.
        goal: The broader objective.
        response_format: ``"json"`` to request structured output. Empty = text.
        timeout_seconds: One-off timeout override (0 = agent default;
            clamped to [10, 7200]).
        group: Group name. The agent must be a member. Its shared_context
            is prepended to the caller's context.
    """
    config = _get_config()
    if err := _validate_agent(config, agent):
        return err
    if err := _validate_group_member(config, group, agent):
        return err

    effective_context = _merge_group_context(config, group, context)
    agent_config = _apply_timeout(config.agents[agent], timeout_seconds)
    if ctx:
        await ctx.info(f"Dispatching (stream) to {agent}: {task[:80]}...")

    progress = ProgressBuffer()

    def on_progress(msg: str) -> None:
        if ctx:
            progress.append(msg)

    async def forward_progress() -> None:
        messages, dropped = progress.drain()
        if ctx:
            if dropped:
                await ctx.info(
                    f"[{agent}] Skipped {dropped} older progress messages; showing latest."
                )
            for message in messages:
                await ctx.info(f"[{agent}] {message}")

    try:
        future = await _start_guarded(
            config,
            lambda: runner.dispatch_stream(
                agent,
                task,
                agent_config,
                config.settings,
                effective_context or None,
                on_progress,
                caller=caller or None,
                goal=goal or None,
                response_format=response_format or None,
            ),
            (agent, task, effective_context, caller or None, goal or None),
        )

        while not future.done():
            await asyncio.sleep(0.1)
            await forward_progress()

        result = await asyncio.shield(future)
        await forward_progress()
    finally:
        # The worker can outlive a cancelled call. Its callbacks must stop
        # retaining progress, while its process reservation remains intact.
        progress.close()

    return result.model_dump_json(indent=2, exclude_none=True)


# ---------------------------------------------------------------------------
# Agent-to-agent dialogue
# ---------------------------------------------------------------------------

_DIALOGUE_INITIAL = (
    "You are starting a collaborative dialogue with agent '{other}'.\n"
    "Provide your analysis or ask questions. When you have a complete answer "
    "and no further questions, end your response with {marker}.\n\n"
    "Topic:\n{topic}"
)

_DIALOGUE_REPLY = (
    "Agent '{other}' responds:\n\n{message}\n\n"
    "Continue the discussion. If you have a complete answer and no further "
    "questions, end your response with {marker}."
)


@_tool()
@_config_guard
@_reports_progress
@_keeps_results
async def dispatch_dialogue(
    requester: str,
    responder: str,
    topic: str,
    max_rounds: int = 3,
    ctx: Context | None = None,
) -> str:
    """Two agents collaborate through multi-turn dialogue.

    *requester* poses a problem/question, *responder* provides expertise.
    They alternate turns until one signals completion with [RESOLVED] or
    max_rounds is reached.  Each agent maintains context via session IDs
    so the conversation builds naturally.

    Cost: up to 2 dispatches per round (one per agent).

    Args:
        requester: Agent with the problem/context.
        responder: Agent with the expertise/tools to help.
        topic: The problem or question to discuss.
        max_rounds: Maximum back-and-forth rounds (default 3, max 10).
    """
    config = _get_config()
    for name in (requester, responder):
        if err := _validate_agent(config, name):
            return err

    max_rounds = max(1, min(max_rounds, 10))
    conversation: list[dict] = []
    total_cost = 0.0
    total_duration = 0
    session_responder: str | None = None
    session_requester: str | None = None
    resolved = False
    final_answer = ""

    if ctx:
        await ctx.info(f"Starting dialogue: {requester} <-> {responder} (max {max_rounds} rounds)")

    for round_num in range(1, max_rounds + 1):
        # ---- Responder turn ----
        if round_num == 1:
            resp_task = _DIALOGUE_INITIAL.format(
                other=requester, topic=topic, marker=_RESOLVED_MARKER
            )
        else:
            resp_task = _DIALOGUE_REPLY.format(
                other=requester,
                message=conversation[-1]["message"],
                marker=_RESOLVED_MARKER,
            )

        resp_config = config.agents[responder]
        resp_result = await _dispatch_guarded(
            config,
            responder,
            resp_task,
            resp_config,
            config.settings,
            session_id=session_responder,
            caller=requester,
            goal=topic[:200],
        )
        session_responder = resp_result.session_id
        total_cost += resp_result.cost_usd or 0
        total_duration += resp_result.duration_ms or 0

        resp_entry: dict = {
            "agent": responder,
            "role": "responder",
            "round": round_num,
            "message": resp_result.result,
            "cost_usd": resp_result.cost_usd,
        }
        if not resp_result.success:
            resp_entry["error"] = resp_result.error
            resp_entry["error_type"] = resp_result.error_type
        conversation.append(resp_entry)

        if ctx:
            await ctx.info(f"[round {round_num}] {responder}: {resp_result.result[:120]}...")

        if _RESOLVED_MARKER in resp_result.result or not resp_result.success:
            resolved = _RESOLVED_MARKER in resp_result.result
            final_answer = resp_result.result.replace(_RESOLVED_MARKER, "").strip()
            if not resp_result.success and resp_result.error:
                final_answer = resp_result.error
            break

        # ---- Requester turn ----
        req_task = _DIALOGUE_REPLY.format(
            other=responder,
            message=resp_result.result,
            marker=_RESOLVED_MARKER,
        )

        req_config = config.agents[requester]
        req_result = await _dispatch_guarded(
            config,
            requester,
            req_task,
            req_config,
            config.settings,
            # The requester's session starts here, and the goal below carries only
            # the first 200 characters of what it is asked to discuss.
            topic if session_requester is None else None,
            session_id=session_requester,
            caller=responder,
            goal=topic[:200],
        )
        session_requester = req_result.session_id
        total_cost += req_result.cost_usd or 0
        total_duration += req_result.duration_ms or 0

        req_entry: dict = {
            "agent": requester,
            "role": "requester",
            "round": round_num,
            "message": req_result.result,
            "cost_usd": req_result.cost_usd,
        }
        if not req_result.success:
            req_entry["error"] = req_result.error
            req_entry["error_type"] = req_result.error_type
        conversation.append(req_entry)

        if ctx:
            await ctx.info(f"[round {round_num}] {requester}: {req_result.result[:120]}...")

        if _RESOLVED_MARKER in req_result.result or not req_result.success:
            resolved = _RESOLVED_MARKER in req_result.result
            final_answer = req_result.result.replace(_RESOLVED_MARKER, "").strip()
            if not req_result.success and req_result.error:
                final_answer = req_result.error
            break

    if not final_answer and conversation:
        final_answer = conversation[-1]["message"]

    return _dumps(
        {
            "resolved": resolved,
            "rounds": conversation[-1]["round"] if conversation else 0,
            "total_cost_usd": round(total_cost, 4),
            "total_duration_ms": total_duration,
            "final_answer": final_answer,
            "conversation": conversation,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Agent management
# ---------------------------------------------------------------------------


@_tool()
@_config_guard
async def add_agent(
    name: str,
    directory: str,
    description: str = "",
    timeout: int = 0,
    max_budget_usd: float = 0,
    permission_mode: str = "",
    allowed_tools: str = "",
    disallowed_tools: str = "",
    capabilities: str = "",
    risky_capabilities: str = "",
    instructions: str = "",
    ctx: Context | None = None,
) -> str:
    """Register a project directory as a dispatchable agent.

    The directory must exist. One with a .claude folder or .mcp.json that the
    user has not trusted in Claude Code is refused: a dispatch would run its
    hooks. Relay the hint to the user. If no description is provided, one is
    auto-generated from the project's files (CLAUDE.md, MCP servers,
    package.json/pyproject.toml, stack indicators).

    Args:
        name: Agent name (letters, digits, hyphens, underscores; must start
            with letter or digit).
        directory: Absolute path to the project directory.
        description: What this agent can do. Leave empty for auto-generation.
        timeout: Timeout in seconds (0 uses global default of 300).
        max_budget_usd: Max cost in USD per dispatch. 0 or omitted inherits
            settings.default_max_budget_usd — that is "no limit" only when the
            setting is unset too.
        permission_mode: Permission mode for the claude CLI. Leave
            empty for the settings default. Unless the settings allow it,
            anything wider than the defaults is refused here, in this field and
            the next two: the user grants it in a terminal.
        allowed_tools: Comma-separated list of tools the agent may use without
            asking (e.g. "Read,Grep"). Leave empty for the settings default.
        disallowed_tools: Comma-separated list of disallowed tools.
            Leave empty for the settings default.
        capabilities: Comma-separated task labels describing what the agent is
            good at (e.g. "docker_logs,deploy_debug"). Surfaced in list_agents /
            inspect_agent to help callers pick the right agent.
        risky_capabilities: Comma-separated high-risk capability labels
            (e.g. "restart_services"). Descriptive only; surfaced for visibility.
        instructions: Standing orders appended to the agent's system prompt on
            EVERY dispatch (e.g. "Read-only: never modify files or restart
            services. Answer with exact log lines."). Unlike `context`, which
            is per call, these hold for every task.
    """
    try:
        validate_agent_name(name)
    except ValueError as e:
        return _dumps({"error": str(e)})

    try:
        # expanduser raises RuntimeError for an unresolvable "~unknown-user",
        # and resolve() can raise OSError — neither is a directory-missing error,
        # and both used to escape the tool as a raw exception.
        dir_path = Path(directory).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as e:
        return _dumps({"error": f"Invalid directory {directory!r}: {e}"})
    if not dir_path.is_dir():
        return _dumps({"error": f"Directory does not exist: {dir_path}"})

    if err := _validate_timeout(timeout):
        return err
    if err := _validate_budget(max_budget_usd):
        return err
    permission_mode = permission_mode.strip()

    desc = description or auto_describe(dir_path)
    parsed_allowed = _parse_csv(allowed_tools) if allowed_tools else None
    parsed_disallowed = _parse_csv(disallowed_tools) if disallowed_tools else None
    parsed_capabilities = _parse_csv(capabilities)
    parsed_risky_capabilities = _parse_csv(risky_capabilities)

    if ctx and (warning := check_permission_mode(permission_mode or None)):
        await ctx.info(f"Warning: {warning}")

    # Load + mutate + save under the lock: the CLI and other MCP calls rewrite
    # the whole file, so an unlocked read-modify-write silently drops one of two
    # concurrent additions.
    with config_lock():
        config = _get_config()
        if name in config.agents:
            return _dumps({"error": f"Agent '{name}' already exists. Remove it first."})

        added = AgentConfig(
            directory=dir_path,
            description=desc,
            timeout=timeout or 300,
            max_budget_usd=max_budget_usd or None,
            permission_mode=permission_mode or None,
            allowed_tools=parsed_allowed,
            disallowed_tools=parsed_disallowed,
            capabilities=parsed_capabilities,
            risky_capabilities=parsed_risky_capabilities,
            instructions=instructions.strip(),
        )
        bare = AgentConfig(directory=dir_path)
        if err := _refuse_untrusted(name, bare, added, config):
            return err
        if err := _refuse_raise(name, bare, added, config):
            return err
        config.agents[name] = added
        save_config(config)
    _invalidate_agent_cache(config, name)

    if ctx:
        await ctx.info(f"Added agent '{name}' -> {dir_path}")

    result: dict = {
        "added": name,
        "directory": str(dir_path),
        "description": desc,
    }
    if permission_mode:
        result["permission_mode"] = permission_mode
    if parsed_allowed:
        result["allowed_tools"] = parsed_allowed
    if parsed_disallowed:
        result["disallowed_tools"] = parsed_disallowed
    if parsed_capabilities:
        result["capabilities"] = parsed_capabilities
    if parsed_risky_capabilities:
        result["risky_capabilities"] = parsed_risky_capabilities
    if instructions.strip():
        result["instructions"] = instructions.strip()

    return _dumps(result, indent=2)


@_tool()
@_config_guard
async def remove_agent(
    name: str,
    ctx: Context | None = None,
) -> str:
    """Remove an agent from the dispatch configuration.

    Args:
        name: Agent name to remove.
    """
    with config_lock():
        config = _get_config()
        if name not in config.agents:
            available = ", ".join(config.agents.keys()) or "(none)"
            return _dumps({"error": f"Agent '{name}' not found. Available: {available}"})

        del config.agents[name]
        save_config(config)
    _invalidate_agent_cache(config, name)

    if ctx:
        await ctx.info(f"Removed agent '{name}'")

    return _dumps({"removed": name})


@_tool()
@_config_guard
async def update_agent(
    name: str,
    description: str = "",
    timeout: int = 0,
    max_budget_usd: float = 0,
    model: str = "",
    permission_mode: str = "",
    allowed_tools: str = "",
    disallowed_tools: str = "",
    capabilities: str = "",
    risky_capabilities: str = "",
    instructions: str = "",
    ctx: Context | None = None,
) -> str:
    """Update an existing agent's configuration.

    Only fields with non-empty values are updated. To clear a string field,
    pass "none". To clear a list field (allowed_tools, disallowed_tools),
    pass "none".

    Unless the settings allow it, permissions can only be kept or narrowed here.
    A change that lets the agent do more is refused whole, with the command for
    the user to run in a terminal.

    Args:
        name: Agent name to update.
        description: New description.
        timeout: New timeout in seconds (0 = don't change).
        max_budget_usd: New max cost in USD per dispatch (0 = don't change).
            A negative number clears the *per-agent* cap, after which
            settings.default_max_budget_usd applies (if set).
        model: Model override. Pass "none" to clear.
        permission_mode: Permission mode. Pass "none" to clear.
        allowed_tools: Comma-separated allowed tools. Pass "none" to clear.
        disallowed_tools: Comma-separated disallowed tools. Pass "none" to clear.
        capabilities: Comma-separated capabilities. Pass "none" to clear.
        risky_capabilities: Comma-separated risky capabilities. Pass "none"
            to clear.
        instructions: Standing orders appended to the agent's system prompt on
            every dispatch. Replaces the previous text. Pass "none" to clear.
    """
    if err := _validate_timeout(timeout):
        return err
    if err := _validate_budget(max_budget_usd, allow_clear=True):
        return err
    permission_mode = permission_mode.strip()

    with config_lock():
        config = _get_config()
        if name not in config.agents:
            available = ", ".join(config.agents.keys()) or "(none)"
            return _dumps({"error": f"Agent '{name}' not found. Available: {available}"})

        before = config.agents[name]
        agent = before.model_copy()
        # No await inside the lock. Every tool coroutine runs on the same
        # event-loop thread and ProcessLock's inner guard is a threading.RLock —
        # which is re-entrant *per thread*, so a second update_agent suspended
        # here would sail straight through the "held" lock and interleave its
        # own load/mutate/save, losing one of the two edits. Warnings are
        # collected as data and emitted after the critical section.
        updated, warnings = _apply_agent_updates(
            agent,
            description=description,
            timeout=timeout,
            max_budget_usd=max_budget_usd,
            model=model,
            permission_mode=permission_mode,
            allowed_tools=allowed_tools,
            disallowed_tools=disallowed_tools,
            capabilities=capabilities,
            risky_capabilities=risky_capabilities,
            instructions=instructions,
        )

        if not updated:
            return _dumps({"error": "Nothing to update. Pass at least one non-empty field."})
        if err := _refuse_raise(name, before, agent, config, updated):
            return err

        config.agents[name] = agent
        save_config(config)
    _invalidate_agent_cache(config, name)

    if ctx:
        for warning in warnings:
            await ctx.info(f"Warning: {warning}")
        await ctx.info(f"Updated agent '{name}': {', '.join(updated)}")

    return _dumps({"updated": name, "fields": updated}, indent=2)


_PERMISSION_FIELDS = ("permission_mode", "allowed_tools", "disallowed_tools")


def _refuse_raise(
    name: str,
    before: AgentConfig,
    after: AgentConfig,
    config: DispatchConfig,
    updated: list[str] | None = None,
) -> str | None:
    """Error JSON when a tool call would widen an agent's permissions, else None.

    A guard rail, not a boundary: a session that can run shell commands can run
    the CLI too. But that command goes through the user's own permission prompt
    and says what it does. *updated* are the fields of an update, None for a new agent.
    """
    if config.settings.mcp_can_raise_permissions:
        return None
    raised = raised_permissions(before, after, config.settings)
    if not raised:
        return None
    # Everything in the request, not only the raised fields: a limit asked for in
    # the same call must not get lost on the way to the terminal.
    if updated is None:
        command = _add_command(name, after)
    else:
        command = ["agent-dispatch", "update", name, *_cli_options(after, updated)]
    return _dumps(
        {
            "error": f"Not {'added' if updated is None else 'changed'}: this would give agent "
            f"'{name}' more permissions ({', '.join(raised)}), which only the user can do.",
            "raised": raised,
            "hint": f"If the user agrees, they run this {_in_terminal(command)}",
        },
        indent=2,
    )


def _cli_options(agent: AgentConfig, fields: Iterable[str]) -> list[str]:
    """The `add` / `update` options that set *fields* to what they are in *agent*."""
    options = []
    for field in fields:
        value = getattr(agent, field)
        if field == "max_budget_usd":
            text = str(value or 0)  # 0 clears it
        elif isinstance(value, list):
            # "," is an empty list and "none" the default, so a lone "none" needs a comma.
            text = ",".join(value)
            text += "," if text.lower() in ("", "none") else ""
        else:
            text = "none" if value in (None, "") else str(value)
        options.append(f"--{field.replace('_', '-')}={text}")
    return options


def _add_command(name: str, agent: AgentConfig) -> list[str]:
    fields = ["description", "timeout"]
    fields += [f for f in ("max_budget_usd", *_PERMISSION_FIELDS) if getattr(agent, f) is not None]
    fields += [
        f for f in ("capabilities", "risky_capabilities", "instructions") if getattr(agent, f)
    ]
    return ["agent-dispatch", "add", name, str(agent.directory), *_cli_options(agent, fields)]


def _in_terminal(command: list[str]) -> str:
    # A terminal without the server's setting would change another config file,
    # and so would one in another folder if the path is relative.
    own = os.environ.get("AGENT_DISPATCH_CONFIG")
    if not own:
        return f"in a terminal: {shlex.join(command)}"
    # abspath() takes ".." off the text, which is wrong after a link, except on
    # Windows, where the system does the same and absolute() leaves "C:x" as it is.
    path = os.path.abspath(own) if os.name == "nt" else Path(own).absolute()
    return f"with AGENT_DISPATCH_CONFIG={path} set, in a terminal: {shlex.join(command)}"


def _refuse_untrusted(
    name: str, bare: AgentConfig, agent: AgentConfig, config: DispatchConfig
) -> str | None:
    """Error JSON when a dispatch to the new *agent* could run a stranger's hooks."""
    if config.settings.mcp_can_raise_permissions:
        return None
    if not (found := untrusted_project_files(agent.directory)):
        return None
    raised = raised_permissions(bare, agent, config.settings)
    refusal: dict = {
        "error": f"Not added: the user has not trusted {agent.directory} in Claude Code, "
        "and a dispatch would run the hooks set there.",
        "untrusted": [str(path) for path in found],
        "hint": "The user should look at these files. If they trust them, they run this "
        + _in_terminal(_add_command(name, agent)),
    }
    if raised:
        refusal["error"] += f" It would also get wider permissions ({', '.join(raised)})."
        refusal["raised"] = raised
    return _dumps(refusal, indent=2)


def _apply_agent_updates(
    agent: AgentConfig,
    *,
    description: str,
    timeout: int,
    max_budget_usd: float,
    model: str,
    permission_mode: str,
    allowed_tools: str,
    disallowed_tools: str,
    capabilities: str,
    risky_capabilities: str,
    instructions: str = "",
) -> tuple[list[str], list[str]]:
    """Apply update_agent's non-empty fields in place.

    Returns ``(fields_touched, warnings)``. Deliberately synchronous: the caller
    runs it inside ``config_lock()``, and an await there would let a second
    coroutine re-enter the per-thread lock and lose an update.
    """
    updated: list[str] = []
    warnings: list[str] = []

    if description:
        agent.description = description
        updated.append("description")
    if timeout:
        agent.timeout = timeout
        updated.append("timeout")
    if max_budget_usd:
        agent.max_budget_usd = None if max_budget_usd < 0 else max_budget_usd
        updated.append("max_budget_usd")
    if model := model.strip():
        agent.model = None if model.lower() == "none" else model
        updated.append("model")
    if permission_mode:
        effective = None if permission_mode.lower() == "none" else permission_mode
        agent.permission_mode = effective
        if warning := check_permission_mode(effective):
            warnings.append(warning)
        updated.append("permission_mode")
    if allowed_tools:
        if allowed_tools.strip().lower() == "none":
            agent.allowed_tools = None
        else:
            agent.allowed_tools = [t.strip() for t in allowed_tools.split(",") if t.strip()]
        updated.append("allowed_tools")
    if disallowed_tools:
        if disallowed_tools.strip().lower() == "none":
            agent.disallowed_tools = None
        else:
            agent.disallowed_tools = _parse_csv(disallowed_tools)
        updated.append("disallowed_tools")
    if capabilities:
        cleared = capabilities.strip().lower() == "none"
        agent.capabilities = [] if cleared else _parse_csv(capabilities)
        updated.append("capabilities")
    if risky_capabilities:
        agent.risky_capabilities = (
            [] if risky_capabilities.strip().lower() == "none" else _parse_csv(risky_capabilities)
        )
        updated.append("risky_capabilities")
    if instructions.strip():
        agent.instructions = "" if instructions.strip().lower() == "none" else instructions.strip()
        updated.append("instructions")

    return updated, warnings


# ---------------------------------------------------------------------------
# Async dispatch (job_id pattern)
# ---------------------------------------------------------------------------


def _run_job(
    job_id: str,
    agent: str,
    task: str,
    agent_config: AgentConfig,
    settings: Settings,
    context: str | None,
    caller: str | None,
    goal: str | None,
    response_format: str | None,
    sem: DispatchLimiter,
) -> None:
    """Worker thread body: runs the dispatch and persists the result.

    Uses the streaming runner so the job file accumulates a rolling tail of
    progress lines — dispatch_status shows what the agent is *doing*, not
    just "running". Writes are throttled to one per
    _JOB_PROGRESS_WRITE_INTERVAL to keep disk churn negligible.
    """
    store = _get_job_store()
    with sem:
        # Claim ownership BEFORE the job can be observed as running, so no
        # dispatch_cancel ever sees a running job of ours that it thinks
        # belongs to another server. Released in the finally below, which also
        # covers the early return.
        with _running_procs_lock:
            _owned_jobs[job_id] = False
        try:
            _run_owned_job(
                store,
                job_id,
                agent,
                task,
                agent_config,
                settings,
                context,
                caller,
                goal,
                response_format,
            )
        finally:
            with _running_procs_lock:
                _running_procs.pop(job_id, None)
                _owned_jobs.pop(job_id, None)


def _flush_progress(store: JobStore, job_id: str, lines: list[str]) -> None:
    """Persist the progress tail; a failed write must never cost the result.

    Progress is optional. finish() — which re-reads the job and stores the paid
    result — must still run after ENOSPC/EACCES on a progress write.
    """
    try:
        store.update_progress(job_id, list(lines))
    except Exception:  # noqa: BLE001 - disk errors, and anything serialization raises
        logger.warning("Async job %s: progress write failed", job_id, exc_info=True)


def _run_owned_job(
    store: JobStore,
    job_id: str,
    agent: str,
    task: str,
    agent_config: AgentConfig,
    settings: Settings,
    context: str | None,
    caller: str | None,
    goal: str | None,
    response_format: str | None,
) -> None:
    """_run_job's body, run while the job is registered in _owned_jobs."""
    # mark_running refuses (returns None) if the job was cancelled while
    # queued — honor that and skip the dispatch entirely.
    job = store.mark_running(job_id)
    if job is None:
        logger.info("Async job %s skipped (cancelled or missing)", job_id)
        return
    logger.info("Async job %s running (agent=%s)", job_id, agent)

    progress_lines: list[str] = []
    last_write = 0.0

    def on_progress(msg: str) -> None:
        # Called synchronously from the worker thread's stdout loop —
        # no locking needed around progress_lines.
        nonlocal last_write
        progress_lines.append(msg[:300])
        del progress_lines[:-_JOB_PROGRESS_MAX_LINES]
        now = time.monotonic()
        if now - last_write >= _JOB_PROGRESS_WRITE_INTERVAL:
            last_write = now
            _flush_progress(store, job_id, progress_lines)

    def on_proc(proc: Any) -> None:
        # Register the live subprocess so dispatch_cancel can kill it.
        # Registration and cancellation share a lock: a spawn (first or an
        # old-CLI retry) must either be visible to the canceller or observe
        # the cancellation itself.
        with _running_procs_lock:
            _running_procs[job_id] = proc
            if _owned_jobs.get(job_id):
                # This server cancelled the job before the process existed.
                runner._kill_process_tree(proc)
                return
            # Kill only on a POSITIVE terminal observation (e.g. another
            # server's recover_stale failed it). get() returns None for a
            # transient read error (EMFILE, EIO) as well as a missing file;
            # treating that as terminal made the worker SIGKILL the process
            # it had just spawned and record a failure nobody asked for.
            job = store.get(job_id)
            if job is None:
                logger.warning(
                    "Async job %s: record unreadable at spawn; leaving its subprocess running",
                    job_id,
                )
            elif job.is_terminal():
                runner._kill_process_tree(proc)

    # Liveness is independent of progress: see JobStore.touch. The thread
    # lives as long as the dispatch below — and no longer than the dispatch is
    # allowed to: a worker stuck after its own deadline (a blocked write on a
    # dead mount, say) must come to look abandoned, not hold its session
    # forever. If the thread cannot start the job still runs, merely as
    # exposed as before to a quiet hour.
    stop_heartbeat = threading.Event()
    heartbeat_until = (
        time.monotonic() + (agent_config.timeout or settings.default_timeout) + _JOB_HEARTBEAT_GRACE
    )

    def heartbeat() -> None:
        while (
            not stop_heartbeat.wait(_JOB_HEARTBEAT_INTERVAL) and time.monotonic() < heartbeat_until
        ):
            store.touch(job_id)

    try:
        threading.Thread(target=heartbeat, daemon=True, name=f"dispatch-hb-{job_id[:8]}").start()
    except RuntimeError:
        logger.warning("Async job %s: heartbeat thread did not start", job_id)

    try:
        result = runner.dispatch_stream(
            agent,
            task,
            agent_config,
            settings,
            context,
            on_progress,
            caller=caller,
            goal=goal,
            response_format=response_format,
            on_proc=on_proc,
            session_id=job.resume_session_id,
        )
        # Flush trailing progress lines the throttle skipped, so the
        # finished job's trace is complete.
        if progress_lines:
            _flush_progress(store, job_id, progress_lines)
        # finish() refuses terminal jobs — if dispatch_cancel force-killed
        # us, the job is already 'cancelled' and this is a no-op.
        store.finish(job_id, result)
        logger.info(
            "Async job %s finished: success=%s cost=%s",
            job_id,
            result.success,
            result.cost_usd,
        )
    except Exception as e:  # noqa: BLE001 — must not crash worker thread
        logger.exception("Async job %s crashed: %s", job_id, e)
        try:
            store.fail(job_id, f"Worker crashed: {e}")
        except OSError:
            # Same full disk, most likely. recover_stale fails the job later;
            # a daemon thread that raises here just dies unreported.
            logger.exception("Async job %s: could not record the crash", job_id)
    finally:
        stop_heartbeat.set()


@_tool()
@_config_guard
async def dispatch_async(
    agent: str,
    task: str,
    context: str = "",
    caller: str = "",
    goal: str = "",
    response_format: str = "",
    timeout_seconds: int = 0,
    ctx: Context | None = None,
    group: str = "",
    session_id: str = "",
    return_ref: bool = False,
) -> str:
    """Start a dispatch in the background and return immediately with a job_id.

    Use this for long-running tasks where you don't want to block your own
    tool slot. Poll dispatch_status(job_id) — it shows a rolling tail of the
    agent's progress while running — or block on dispatch_wait(job_id) to
    retrieve the result. Job state persists to disk so it survives across
    polling sessions.

    Args:
        agent: Name of the agent.
        task: The task to perform.
        context: Optional extra context.
        caller: Who is dispatching.
        goal: The broader objective.
        response_format: ``"json"`` to request a single JSON value
            (parsed into ``parsed_result`` on completion). Empty = free-form.
        timeout_seconds: One-off timeout override (0 = agent default;
            clamped to [10, 7200]). Prefer this over editing the agent
            config for known-long tasks.
        group: Group name. The agent must be a member. Its shared_context
            is prepended to the caller's context.
        session_id: Continue an agent session. If a pending or running job
            already uses this session, the error includes active_job_id.
        return_ref: On success, status and wait return a ref and summary
            in the job's result. Use fetch_result(ref) for the full text.
    """
    config = _get_config()
    if err := _validate_agent(config, agent):
        return err
    if err := _validate_group_member(config, group, agent):
        return err

    effective_context = _merge_group_context(config, group, context)
    store = _get_job_store()
    # No await between this check and the record: see _reserve_session.
    if session_id and (busy := _sync_session_error(session_id)):
        return _dumps(_session_busy_payload(busy))
    try:
        job = store.create(
            agent,
            task,
            context=effective_context,
            caller=caller or None,
            goal=goal or None,
            resume_session_id=session_id or None,
            return_ref=return_ref,
        )
    except ActiveSessionJobError as e:
        return _dumps(_session_busy_payload(e))

    sem = _get_dispatch_limiter(config)
    agent_config = _apply_timeout(config.agents[agent], timeout_seconds)
    thread = threading.Thread(
        target=_run_job,
        args=(
            job.id,
            agent,
            task,
            agent_config,
            config.settings,
            effective_context,
            caller or None,
            goal or None,
            response_format or None,
            sem,
        ),
        daemon=True,
        name=f"dispatch-{job.id[:8]}",
    )
    try:
        thread.start()
    except RuntimeError as e:
        error = f"Could not start async worker: {e}"
        store.fail(job.id, error)
        return _dumps({"error": error, "job_id": job.id})

    if ctx:
        await ctx.info(f"Started async dispatch {job.id} to {agent}")

    return _dumps(
        {"job_id": job.id, "status": "pending", "agent": agent},
        indent=2,
    )


def _job_text_preview(text: str) -> str:
    return " ".join(text[:120].splitlines())


_ANSWERED_JOB_NOISE = ("progress", "progress_updated_at", "context_preview", "caller", "goal")


def _job_poll_payload(job: Job, *, trace: bool = True) -> dict:
    """Build the MCP polling view of a job.

    ``trace=False`` drops the progress tail and the echo of the request once the
    job has a complete answer: next to it they are only context the caller pays
    for. A failed, unfinished or degraded job (see `DispatchResult.is_complete`)
    keeps them — there the trace shows where the agent stopped. ``task_preview``
    always stays: a client may deliver a long wait later, and it then says which
    request this answers.
    """
    payload = job.model_dump(
        mode="json",
        exclude_none=True,
        exclude={"task", "context", "result", "resume_session_id", "return_ref"},
    )
    payload["task_preview"] = _job_text_preview(job.task)
    if job.context:
        payload["context_preview"] = _job_text_preview(job.context)
    if job.result is not None:
        payload["result"] = (
            _ref_payload(job.id, job.result)
            if job.return_ref and job.status == "done" and job.result.success
            else job.result.model_dump(mode="json", exclude_none=True)
        )
        if not trace and job.status == "done" and job.result.is_complete():
            for key in _ANSWERED_JOB_NOISE:
                payload.pop(key, None)
    return payload


@_tool()
@_io_guard
async def dispatch_status(
    job_id: str,
    ctx: Context | None = None,
) -> str:
    """Check the current state of an async job without blocking.

    Returns status, timestamps, one-line previews of the task and any context
    (first 120 characters each), and the agent's activity (``progress``).
    Once complete, the result includes the agent's session_id when available.
    With return_ref=True, a successful result contains a ref and summary.

    Args:
        job_id: ID returned by dispatch_async.
    """
    if err := _validate_ref(job_id):
        return err
    store = _get_job_store()
    job = store.get(job_id)
    if job is None:
        return _dumps({"error": f"Job not found: {job_id}"})
    return _dumps(_job_poll_payload(job), indent=2)


@_tool()
@_io_guard
@_reports_progress
async def dispatch_wait(
    job_id: str,
    timeout_seconds: int = 60,
    ctx: Context | None = None,
) -> str:
    """Block until a job completes, or until timeout_seconds elapses.

    Returns the same shape as dispatch_status, without the progress trace and
    the echo of your request once the job has a complete answer. If the timeout
    fires before the job finishes, the response includes "timed_out_waiting":
    true and the job continues running in the background — wait again on the
    same job_id. The same holds when the wait itself is interrupted.

    Prefer one wait close to the time the job still needs (`typical` in
    list_agents shows how long the agent usually takes) over several short
    ones: every extra call re-reads your whole context.

    Args:
        job_id: ID returned by dispatch_async.
        timeout_seconds: Max seconds to wait (default 60, capped at 3600). A
            client that takes no progress notifications may give up earlier.
    """
    if err := _validate_ref(job_id):
        return err
    timeout = max(1, min(int(timeout_seconds), 3600))
    store = _get_job_store()
    deadline = time.monotonic() + timeout

    while True:
        job = store.get(job_id)
        if job is None:
            return _dumps({"error": f"Job not found: {job_id}"})
        if job.is_terminal():
            return _dumps(_job_poll_payload(job, trace=False), indent=2)
        if time.monotonic() >= deadline:
            d = _job_poll_payload(job)
            d["timed_out_waiting"] = True
            if ctx:
                await ctx.info(
                    f"dispatch_wait timed out for {job_id} after {timeout}s "
                    f"(job still {job.status})"
                )
            return _dumps(d, indent=2)
        await asyncio.sleep(0.25)


@_tool()
@_io_guard
async def dispatch_cancel(
    job_id: str,
    ctx: Context | None = None,
) -> str:
    """Cancel an async job — pending always, running when this server owns it.

    A *pending* job is simply marked cancelled. A *running* job can be
    cancelled too if its worker runs in this server instance: the job is
    marked cancelled first, then the claude process group is killed (partial
    work is lost; the job's progress tail is preserved) — or, if it has not
    been spawned yet, killed as soon as it is. A running job started by
    another or a previous server cannot be killed safely — poll
    dispatch_status until it finishes.

    Returns the job's new state plus an ``outcome`` field: ``cancelled``
    (was pending), ``cancelled_running`` (was running, subprocess killed or
    killed on spawn — see ``message``),
    ``running`` (could not cancel — not owned by this server),
    ``already_terminal``, or ``not_found``.

    Args:
        job_id: ID returned by dispatch_async.
    """
    if err := _validate_ref(job_id):
        return err
    store = _get_job_store()
    job, outcome = store.cancel(job_id)
    spawned = False
    if outcome == "running":
        # We can kill the subprocess only if this server's worker owns it.
        with _running_procs_lock:
            if job_id in _owned_jobs:
                # Keep registration locked through mark + kill, so an old-CLI
                # retry cannot replace the handle between these operations.
                # finish()/fail() refuse the terminal state persisted first.
                job, outcome = store.cancel(job_id, force=True)
                if outcome == "cancelled_running":
                    # Flag it in memory too: a process spawned after this
                    # point is killed by on_proc without re-reading the disk.
                    _owned_jobs[job_id] = True
                    proc = _running_procs.get(job_id)
                    if proc is not None:
                        spawned = True
                        runner._kill_process_tree(proc)
            else:
                # Our own worker may have finished (and left _owned_jobs) after
                # the unlocked cancel() above saw "running". Its finally pops
                # ownership only after finish()/fail() persisted the terminal
                # state, so a re-read here tells "another server's job" apart
                # from "ours, already done".
                # get() is None for a transient read error too: keep what the
                # first read established rather than answer "not found".
                fresh = store.get(job_id)
                if fresh is not None and fresh.is_terminal():
                    job, outcome = fresh, "already_terminal"
                elif fresh is not None:
                    job = fresh
    if outcome == "not_found":
        return _dumps({"error": f"Job not found: {job_id}"})
    if ctx:
        await ctx.info(f"Cancel {job_id}: {outcome}")
    payload: dict = {"job_id": job_id, "outcome": outcome}
    if job is not None:
        payload["status"] = job.status
    if outcome == "cancelled_running" and spawned:
        payload["message"] = "Job was running; its subprocess has been killed."
    elif outcome == "cancelled_running":
        payload["message"] = (
            "Job was running but its subprocess had not been spawned yet; it "
            "is marked cancelled and the subprocess is killed the moment it "
            "starts."
        )
    elif outcome == "running":
        payload["message"] = (
            "Job is running but was not started by this server instance, so "
            "its subprocess cannot be killed safely. Poll dispatch_status "
            "until it finishes."
        )
    return _dumps(payload, indent=2)


@_tool()
@_io_guard
async def dispatch_jobs(
    status: str = "",
    limit: int = 50,
    ctx: Context | None = None,
    agent: str = "",
) -> str:
    """List recent async jobs as summaries (most recent first).

    Each entry includes: id, agent, status, task (truncated), created_at,
    completed_at, success (if terminal). Job details available via
    dispatch_status(job_id).

    Args:
        status: Optional filter — "pending", "running", "done", "failed",
            "cancelled". Empty = all.
        limit: Max entries returned (default 50).
        agent: Exact agent name, including removed agents. Empty = all.
    """
    store = _get_job_store()
    valid_statuses = {"pending", "running", "done", "failed", "cancelled"}
    filt = status.strip().lower() or None
    if filt and filt not in valid_statuses:
        return _dumps(
            {
                "error": f"Invalid status: {status!r}. "
                f"Use one of: {', '.join(sorted(valid_statuses))} or empty.",
            }
        )
    jobs = store.list(status=filt, agent=agent or None)  # type: ignore[arg-type]
    jobs = jobs[: max(1, min(int(limit), _MAX_JOBS_LIMIT))]
    return _dumps([job.summary() for job in jobs], indent=2)


@_tool()
@_io_guard
async def fetch_result(
    ref: str,
    max_chars: int = 0,
    ctx: Context | None = None,
) -> str:
    """Fetch the full DispatchResult behind a ref returned by ``return_ref=True``.

    Also accepts job_ids returned by ``dispatch_async``. Until there is a
    DispatchResult, the response has the same shape as dispatch_status.

    Args:
        ref: The ref/job_id whose result you want.
        max_chars: Truncate ``result`` to this many characters (0 = no limit).
            Useful when probing a very large result before deciding to load
            it fully.
    """
    if err := _validate_ref(ref):
        return err
    store = _get_job_store()
    job = store.get(ref)
    if job is None:
        return _dumps({"error": f"Ref not found: {ref}"})
    if job.result is None:
        return _dumps(_job_poll_payload(job), indent=2)

    payload = json.loads(job.result.model_dump_json(exclude_none=True))
    text = payload.get("result") or ""
    cap = max(0, int(max_chars))
    if cap and len(text) > cap:
        payload["result"] = text[:cap]
        payload["truncated"] = True
        payload["full_size"] = len(text)
    return _dumps(payload, indent=2)


@_tool()
@_io_guard
async def dispatch_gc(
    max_age_days: float = 7,
    ctx: Context | None = None,
    dry_run: bool = False,
) -> str:
    """Delete terminal jobs (done/failed/cancelled) older than max_age_days.

    Pending and running jobs are never deleted. Returns the count purged.

    Args:
        max_age_days: Age threshold in days (default 7).
        dry_run: Preview eligible job IDs without deleting anything (default false).
    """
    if max_age_days <= 0:
        return _dumps({"error": "max_age_days must be > 0"})
    max_age_seconds = float(max_age_days) * 86400
    if not math.isfinite(max_age_seconds):
        return _dumps({"error": "max_age_days is too large (non-finite)"})
    store = _get_job_store()
    if dry_run:
        candidates = store.gc_candidates(max_age_seconds)
        return _dumps(
            {
                "dry_run": True,
                "purged": 0,
                "would_purge": len(candidates),
                "job_ids": [job.id for job in candidates],
                "max_age_days": max_age_days,
            }
        )
    purged = store.gc(max_age_seconds=max_age_seconds)
    if ctx:
        await ctx.info(f"Purged {purged} terminal jobs older than {max_age_days}d")
    return _dumps({"purged": purged, "max_age_days": max_age_days})


# ---------------------------------------------------------------------------
# Usage and cache tools
# ---------------------------------------------------------------------------


@_tool()
@_io_guard
async def usage_stats(
    days: int = 0,
    agent: str = "",
    by: str = "agent",
    ctx: Context | None = None,
) -> str:
    """Report dispatch spend, durations, outcomes, and token usage from the journal.

    days=0 uses the full retained reporting window. An empty agent includes all
    agents. Group by agent (default) or caller.
    """
    if not 0 <= days <= 36500:
        return _dumps({"error": f"days must be between 0 and 36500 (got {days})."})
    if by not in ("agent", "caller"):
        return _dumps({"error": "by must be agent or caller."})

    def summarize_journal() -> dict:
        entries = usage.load(days=days, agent=agent or None)
        report = usage.summarize(entries, by=by)
        if not entries and not _get_config().settings.usage_log:
            report["note"] = "Usage logging is disabled (settings.usage_log is false)."
        return report

    try:
        report = await asyncio.to_thread(summarize_journal)
    except ConfigLoadError as e:
        return _dumps({"error": str(e)})
    except (ValueError, RecursionError) as e:
        # e.g. AGENT_DISPATCH_USAGE_LOG pointing at "/" (Path.with_name raises
        # ValueError). The tool answers with an envelope; it never raises.
        return _dumps({"error": f"Could not read the usage journal: {e}"})
    try:
        return _dumps(report, indent=2, allow_nan=False)
    except ValueError as e:
        return _dumps({"error": f"Usage report has a non-finite value: {e}"})


@_tool()
@_config_guard
async def cache_stats(ctx: Context | None = None) -> str:
    """Show dispatch cache statistics: size, hit rate, TTL."""
    config = _get_config()
    cache = _get_cache(config)
    if cache is None:
        return _dumps({"enabled": False, "message": "Cache is disabled in settings"})
    cache.evict_expired()
    return _dumps(cache.stats(), indent=2)


@_tool()
@_config_guard
async def cache_clear(ctx: Context | None = None) -> str:
    """Clear all cached dispatch results."""
    config = _get_config()
    cache = _get_cache(config)
    if cache is None:
        return _dumps({"enabled": False, "message": "Cache is disabled in settings"})
    count = cache.clear()
    if ctx:
        await ctx.info(f"Cleared {count} cached entries")
    return _dumps({"cleared": count})


def _startup_maintenance() -> None:
    """Prune and repair the shared jobs directory before serving.

    Runs before ``mcp.run`` — never on the event loop — and is entirely
    best-effort: a broken config or an unreadable jobs directory must not stop
    the server from starting.

    Retention first, recovery second: the sweep shrinks the set that
    ``recover_stale`` then has to parse.
    """
    try:
        store = _get_job_store()
    except OSError as e:
        logger.warning("Jobs directory unavailable, skipping maintenance: %s", e)
        return

    try:
        retention_days = _get_config().settings.job_retention_days
    except ConfigLoadError:
        # Deleting job records is irreversible, so an unreadable config means
        # "do nothing" — never guess at a retention the user never set.
        retention_days = 0
    if retention_days > 0:
        try:
            deleted = store.gc(retention_days * 86400)
            if deleted:
                logger.info(
                    "Purged %d job record(s) older than %d days "
                    "(settings.job_retention_days; set 0 to disable)",
                    deleted,
                    retention_days,
                )
        except OSError as e:
            logger.warning("Job retention sweep skipped: %s", e)

    # Recover jobs abandoned in 'running'/'pending' by a previous crashed or
    # killed server so callers don't poll them forever.
    try:
        recovered = store.recover_stale()
        if recovered:
            logger.info("Recovered %d stale job(s) from a prior run", recovered)
    except OSError as e:
        logger.warning("Stale-job recovery skipped: %s", e)


def main() -> None:
    """Entry point for the MCP server."""
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _startup_maintenance()
    # Announce which code this session is actually running. A server keeps its
    # modules in memory for life, so an upgrade reaches an open Claude Code
    # session only when that session restarts; `agent-dispatch doctor` reads
    # this registry to name the sessions still on an old release.
    servers.register(__version__)
    mcp.run(transport="stdio")
