"""Tests for the MCP server tools."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from agent_dispatch import server, usage
from agent_dispatch.models import (
    AgentConfig,
    CacheSettings,
    DispatchConfig,
    DispatchGroup,
    DispatchResult,
    GroupMember,
    Settings,
)


@pytest.fixture(autouse=True)
def _reset_globals(tmp_path: Path, monkeypatch):
    """Reset server-level cache, semaphore and job store between tests."""
    server._cache = None
    server._dispatch_limiter = None
    server._job_store = None
    server._running_procs.clear()
    server._owned_jobs.clear()
    server._sync_sessions.clear()
    # Isolate job storage per test
    monkeypatch.setenv("AGENT_DISPATCH_JOBS_DIR", str(tmp_path / "_jobs"))
    # ...and the config path. Tests that need a real file on disk set this
    # themselves, but a mutation tool that bails early (unknown agent) still
    # takes config_lock() first — without this it would create a lock file next
    # to the developer's REAL ~/.config/agent-dispatch/agents.yaml.
    monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "_isolated.yaml"))
    yield
    server._cache = None
    server._dispatch_limiter = None
    server._job_store = None
    server._running_procs.clear()
    server._owned_jobs.clear()
    server._sync_sessions.clear()


def _make_config(tmp_path: Path, cache_enabled: bool = True) -> DispatchConfig:
    for name in ("infra", "db", "monitoring", "backend"):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
    return DispatchConfig(
        agents={
            "infra": AgentConfig(directory=tmp_path / "infra", description="Infra agent"),
            "db": AgentConfig(directory=tmp_path / "db", description="DB agent"),
            "monitoring": AgentConfig(
                directory=tmp_path / "monitoring", description="Monitoring agent"
            ),
            "backend": AgentConfig(directory=tmp_path / "backend", description="Backend agent"),
        },
        settings=Settings(cache=CacheSettings(enabled=cache_enabled, ttl=300)),
    )


def _ok_dispatch_result(
    agent: str,
    text: str = "ok",
    session_id: str | None = None,
) -> DispatchResult:
    return DispatchResult(
        agent=agent,
        success=True,
        result=text,
        cost_usd=0.01,
        duration_ms=1000,
        num_turns=1,
        session_id=session_id,
    )


class TestDispatchParallel:
    @pytest.mark.asyncio
    async def test_parallel_runs_all_agents(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name, f"result-from-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check pods"},
                    {"agent": "db", "task": "check migrations"},
                    {"agent": "monitoring", "task": "check alerts"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches)
            results = json.loads(raw)

        assert len(results) == 3
        agents = {r["agent"] for r in results}
        assert agents == {"infra", "db", "monitoring"}
        for r in results:
            assert r["success"]
            assert r["result"] == f"result-from-{r['agent']}"

    @pytest.mark.asyncio
    async def test_parallel_invalid_json(self):
        raw = await server.dispatch_parallel("not json")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_parallel_empty_array(self):
        raw = await server.dispatch_parallel("[]")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_parallel_missing_task_key(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_parallel(json.dumps([{"agent": "infra"}]))
            result = json.loads(raw)
            assert "error" in result
            assert "'task'" in result["error"]

    @pytest.mark.asyncio
    async def test_parallel_missing_agent_key(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_parallel(json.dumps([{"task": "hello"}]))
            result = json.loads(raw)
            assert "error" in result
            assert "'agent'" in result["error"]

    @pytest.mark.asyncio
    async def test_parallel_non_object_item(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_parallel(json.dumps(["just a string"]))
            result = json.loads(raw)
            assert "error" in result

    @pytest.mark.asyncio
    async def test_parallel_unknown_agent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            dispatches = json.dumps([{"agent": "nonexistent", "task": "hello"}])
            raw = await server.dispatch_parallel(dispatches)
            assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_parallel_partial_failure(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            if name == "db":
                return DispatchResult(
                    agent=name,
                    success=False,
                    result="",
                    error="connection refused",
                )
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check"},
                    {"agent": "db", "task": "check"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches)
            results = json.loads(raw)

        assert results[0]["success"]
        assert not results[1]["success"]

    @pytest.mark.asyncio
    async def test_parallel_exception_has_error_type(self, tmp_path: Path):
        """B4: when a dispatch raises (not returns failure), exception-path preserves error_type."""
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            if name == "db":
                raise RuntimeError("boom")
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check"},
                    {"agent": "db", "task": "check"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches)
            results = json.loads(raw)

        assert results[0]["success"]
        assert not results[1]["success"]
        assert results[1]["error_type"] == "cli_error"
        assert "boom" in results[1]["error"]


class TestDispatchCaching:
    @pytest.mark.asyncio
    async def test_cache_hit_skips_dispatch(self, tmp_path: Path):
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            # First call — miss
            await server.dispatch("infra", "check pods")
            assert call_count == 1

            # Second call — should be cached
            raw = await server.dispatch("infra", "check pods")
            assert call_count == 1  # no new dispatch
            result = json.loads(raw)
            assert result.get("cached") is True

    @pytest.mark.asyncio
    async def test_cache_differentiates_callers(self, tmp_path: Path):
        """Same (agent, task) but different caller should dispatch fresh —
        caller/goal change the prompt, so the cached result is not equivalent."""
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check pods", caller="frontend")
            assert call_count == 1
            # Same task, different caller → must miss the cache and dispatch again
            await server.dispatch("infra", "check pods", caller="backend")
            assert call_count == 2
            # Same caller again → hit
            raw = await server.dispatch("infra", "check pods", caller="frontend")
            assert call_count == 2
            assert json.loads(raw).get("cached") is True

    @pytest.mark.asyncio
    async def test_cache_differentiates_goals(self, tmp_path: Path):
        """Different goal → different prompt → cache miss."""
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check pods", goal="debug crash")
            await server.dispatch("infra", "check pods", goal="optimize perf")
            assert call_count == 2

    @pytest.mark.asyncio
    async def test_cache_disabled(self, tmp_path: Path):
        config = _make_config(tmp_path, cache_enabled=False)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check pods")
            await server.dispatch("infra", "check pods")
            assert call_count == 2  # both dispatched

    @pytest.mark.asyncio
    async def test_parallel_uses_cache(self, tmp_path: Path):
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            # Prime cache for infra
            await server.dispatch("infra", "check pods")
            assert call_count == 1

            # Parallel dispatch — infra should be cached, db should dispatch
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check pods"},
                    {"agent": "db", "task": "check pods"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches)
            results = json.loads(raw)
            assert call_count == 2  # only db dispatched

            infra_result = next(r for r in results if r["agent"] == "infra")
            assert infra_result.get("cached") is True


class TestDispatchSession:
    @pytest.mark.asyncio
    async def test_new_session(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            assert session_id is None
            return _ok_dispatch_result(name, "first turn", session_id="sess-new")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_session("infra", "start work")
            result = json.loads(raw)

        assert result["success"]
        assert result["session_id"] == "sess-new"

    @pytest.mark.asyncio
    async def test_resume_session(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            assert session_id == "sess-existing"
            return _ok_dispatch_result(name, "resumed", session_id="sess-existing")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_session("infra", "follow up", session_id="sess-existing")
            result = json.loads(raw)

        assert result["success"]
        assert result["result"] == "resumed"

    @pytest.mark.asyncio
    async def test_session_passes_caller_goal(self, tmp_path: Path):
        config = _make_config(tmp_path)
        captured = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            captured.update(kw)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_session("infra", "check", caller="backend", goal="deploy")

        assert captured["caller"] == "backend"
        assert captured["goal"] == "deploy"

    @pytest.mark.asyncio
    async def test_session_unknown_agent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_session("nonexistent", "hello")
            assert "error" in json.loads(raw)


class TestCallerGoal:
    @pytest.mark.asyncio
    async def test_caller_and_goal_passed_to_runner(self, tmp_path: Path):
        config = _make_config(tmp_path)
        captured_kwargs = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            captured_kwargs.update(kw)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check", caller="backend", goal="deploy")

        assert captured_kwargs["caller"] == "backend"
        assert captured_kwargs["goal"] == "deploy"

    @pytest.mark.asyncio
    async def test_empty_caller_goal_become_none(self, tmp_path: Path):
        config = _make_config(tmp_path)
        captured_kwargs = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            captured_kwargs.update(kw)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check")

        assert captured_kwargs.get("caller") is None
        assert captured_kwargs.get("goal") is None


class TestDispatchDialogue:
    @pytest.mark.asyncio
    async def test_resolves_on_first_responder_turn(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            if name == "db":
                return _ok_dispatch_result(
                    name, "All migrations applied. [RESOLVED]", session_id="sess-db"
                )
            return _ok_dispatch_result(name, "n/a", session_id="sess-be")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "are migrations applied?")
            result = json.loads(raw)

        assert result["resolved"] is True
        assert result["rounds"] == 1
        assert len(result["conversation"]) == 1
        assert result["conversation"][0]["agent"] == "db"
        assert "migrations applied" in result["final_answer"]
        assert "[RESOLVED]" not in result["final_answer"]

    @pytest.mark.asyncio
    async def test_multi_round_dialogue(self, tmp_path: Path):
        config = _make_config(tmp_path)
        call_sequence = []

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            call_sequence.append(name)
            if name == "db" and len([c for c in call_sequence if c == "db"]) == 1:
                # First responder turn: ask for clarification
                return _ok_dispatch_result(name, "Which environment?", session_id="sess-db")
            if name == "backend":
                # Requester answers
                return _ok_dispatch_result(name, "Staging cluster", session_id="sess-be")
            # Second responder turn: resolve
            return _ok_dispatch_result(
                name,
                "Staging has 1 pending migration. Applied. [RESOLVED]",
                session_id="sess-db",
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "check migrations")
            result = json.loads(raw)

        assert result["resolved"] is True
        assert result["rounds"] == 2
        assert len(result["conversation"]) == 3  # resp, req, resp
        assert result["conversation"][0]["agent"] == "db"
        assert result["conversation"][1]["agent"] == "backend"
        assert result["conversation"][2]["agent"] == "db"

    @pytest.mark.asyncio
    async def test_max_rounds_respected(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            # Never resolve
            return _ok_dispatch_result(name, "still working...", session_id=f"sess-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "topic", max_rounds=2)
            result = json.loads(raw)

        assert result["resolved"] is False
        # 2 rounds * 2 agents = 4 turns
        assert len(result["conversation"]) == 4

    @pytest.mark.asyncio
    async def test_unknown_agent_error(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_dialogue("backend", "nonexistent", "topic")
            assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_cost_aggregated(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            return _ok_dispatch_result(name, "done [RESOLVED]", session_id=f"sess-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "topic")
            result = json.loads(raw)

        assert result["total_cost_usd"] == 0.01  # one dispatch at $0.01
        assert result["total_duration_ms"] == 1000

    @pytest.mark.asyncio
    async def test_requester_can_resolve(self, tmp_path: Path):
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            nonlocal call_count
            call_count += 1
            if name == "db":
                return _ok_dispatch_result(name, "Check staging?", session_id="sess-db")
            # Requester resolves
            return _ok_dispatch_result(
                name, "Yes staging is fine, confirmed. [RESOLVED]", session_id="sess-be"
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "check env")
            result = json.loads(raw)

        assert result["resolved"] is True
        assert len(result["conversation"]) == 2  # responder + requester
        assert "confirmed" in result["final_answer"]

    @pytest.mark.asyncio
    async def test_dialogue_error_type_in_conversation(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            if name == "db":
                return DispatchResult(
                    agent=name,
                    success=False,
                    result="",
                    error="permission denied for tool Bash",
                    error_type="permission",
                )
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_dialogue("backend", "db", "check migrations")
            result = json.loads(raw)

        assert result["resolved"] is False
        assert len(result["conversation"]) == 1
        entry = result["conversation"][0]
        assert entry["error_type"] == "permission"
        assert "permission denied" in entry["error"]
        assert "permission denied" in result["final_answer"]


class TestAggregation:
    @pytest.mark.asyncio
    async def test_aggregate_dispatches_to_aggregator(self, tmp_path: Path):
        config = _make_config(tmp_path)
        dispatch_calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            dispatch_calls.append(name)
            if name == "monitoring":
                # Aggregator call — context contains results from others
                return _ok_dispatch_result(name, "Summary: all systems nominal")
            return _ok_dispatch_result(name, f"report-from-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check"},
                    {"agent": "db", "task": "check"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches, aggregate="monitoring")
            result = json.loads(raw)

        # Should have 3 dispatches: infra, db, then monitoring for aggregation
        assert "monitoring" in dispatch_calls
        assert "individual_results" in result
        assert len(result["individual_results"]) == 2
        assert result["aggregated"]["result"] == "Summary: all systems nominal"

    @pytest.mark.asyncio
    async def test_no_aggregate_returns_flat_list(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps([{"agent": "infra", "task": "check"}])
            raw = await server.dispatch_parallel(dispatches)
            result = json.loads(raw)

        # Without aggregate, result is a plain list
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_aggregate_unknown_agent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            dispatches = json.dumps([{"agent": "infra", "task": "check"}])
            raw = await server.dispatch_parallel(dispatches, aggregate="nonexistent")
            assert "error" in json.loads(raw)


class TestListAgentsPermissions:
    @pytest.mark.asyncio
    async def test_list_shows_permission_config(self, tmp_path: Path):
        d = tmp_path / "proj"
        d.mkdir()
        config = DispatchConfig(
            agents={
                "proj": AgentConfig(
                    directory=d,
                    description="test",
                    permission_mode="bypassPermissions",
                    allowed_tools=["Bash", "Read"],
                    disallowed_tools=["Write"],
                ),
            }
        )
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
            agents = json.loads(raw)
        assert agents[0]["permission_mode"] == "bypassPermissions"
        assert agents[0]["allowed_tools"] == ["Bash", "Read"]
        assert agents[0]["disallowed_tools"] == ["Write"]

    @pytest.mark.asyncio
    async def test_list_omits_empty_permissions(self, tmp_path: Path):
        """allowed_tools=None (inherit) should NOT appear in response."""
        d = tmp_path / "proj"
        d.mkdir()
        config = DispatchConfig(agents={"proj": AgentConfig(directory=d, description="test")})
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
            agents = json.loads(raw)
        assert "permission_mode" not in agents[0]
        assert "allowed_tools" not in agents[0]
        assert "disallowed_tools" not in agents[0]

    @pytest.mark.asyncio
    async def test_list_includes_explicit_empty_tools(self, tmp_path: Path):
        """allowed_tools=[] (explicit empty) SHOULD appear as [] to signal override."""
        d = tmp_path / "proj"
        d.mkdir()
        config = DispatchConfig(
            agents={
                "proj": AgentConfig(
                    directory=d,
                    description="test",
                    allowed_tools=[],
                    disallowed_tools=[],
                ),
            }
        )
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
            agents = json.loads(raw)
        assert agents[0]["allowed_tools"] == []
        assert agents[0]["disallowed_tools"] == []


class TestListAgentsHealth:
    """Health-check edge cases — directory missing, unreadable, etc."""

    @pytest.mark.asyncio
    async def test_list_handles_unreadable_directory(self, tmp_path: Path):
        """One agent with PermissionError on is_dir() should NOT crash the
        whole listing — that agent gets healthy='UNREADABLE', others OK."""
        good = tmp_path / "good"
        good.mkdir()
        bad = tmp_path / "bad"
        bad.mkdir()
        config = DispatchConfig(
            agents={
                "good": AgentConfig(directory=good, description="ok"),
                "bad": AgentConfig(directory=bad, description="unreadable"),
            }
        )
        mock_ctx = AsyncMock()

        original_is_dir = Path.is_dir

        def selective_is_dir(self):
            if self == bad:
                raise PermissionError("denied")
            return original_is_dir(self)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(Path, "is_dir", selective_is_dir),
        ):
            raw = await server.list_agents(ctx=mock_ctx)
        agents = json.loads(raw)
        # Both agents present — one bad agent does not poison the list
        assert len(agents) == 2
        by_name = {a["name"]: a for a in agents}
        assert by_name["good"]["healthy"] is True
        assert by_name["bad"]["healthy"] == "UNREADABLE"
        assert by_name["bad"]["has_claude_md"] is False
        assert by_name["bad"]["has_mcp_config"] is False

    @pytest.mark.asyncio
    async def test_list_handles_nonexistent_directory(self, tmp_path: Path):
        """Directory that doesn't exist → healthy=False, child checks=False."""
        # Note: AgentConfig auto-resolves but doesn't require existence
        config = DispatchConfig(
            agents={
                "ghost": AgentConfig(
                    directory=tmp_path / "does-not-exist",
                    description="missing",
                ),
            }
        )
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
        agents = json.loads(raw)
        assert agents[0]["healthy"] is False
        assert agents[0]["has_claude_md"] is False


class TestAddRemoveAgent:
    @pytest.mark.asyncio
    async def test_add_agent(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "myproject"
            agent_dir.mkdir()
            (agent_dir / "CLAUDE.md").write_text("# My Project\nA cool API server.")

            raw = await server.add_agent("myproject", str(agent_dir))
            result = json.loads(raw)
            assert result["added"] == "myproject"
            assert "cool API server" in result["description"]

            # Verify it's persisted to disk
            loaded = load_config(config_file)
            assert "myproject" in loaded.agents
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_add_agent_custom_description(self, tmp_path: Path):
        import os

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()

            raw = await server.add_agent("proj", str(agent_dir), description="My custom desc")
            result = json.loads(raw)
            assert result["description"] == "My custom desc"
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_add_agent_with_permissions(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        config_file.write_text("settings: {mcp_can_raise_permissions: true}\n")
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "secured"
            agent_dir.mkdir()

            raw = await server.add_agent(
                "secured",
                str(agent_dir),
                description="Secured agent",
                permission_mode="bypassPermissions",
                allowed_tools="Bash,Read,Edit",
                disallowed_tools="Write",
            )
            result = json.loads(raw)
            assert result["added"] == "secured"
            assert result["permission_mode"] == "bypassPermissions"
            assert result["allowed_tools"] == ["Bash", "Read", "Edit"]
            assert result["disallowed_tools"] == ["Write"]

            # Verify persisted
            loaded = load_config(config_file)
            agent = loaded.agents["secured"]
            assert agent.permission_mode == "bypassPermissions"
            assert agent.allowed_tools == ["Bash", "Read", "Edit"]
            assert agent.disallowed_tools == ["Write"]
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_add_agent_with_capabilities(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "infra"
            agent_dir.mkdir()

            raw = await server.add_agent(
                "infra",
                str(agent_dir),
                description="Infra agent",
                capabilities="docker_logs,deploy_debug",
                risky_capabilities="restart_services",
            )
            result = json.loads(raw)
            assert result["capabilities"] == ["docker_logs", "deploy_debug"]
            assert result["risky_capabilities"] == ["restart_services"]

            loaded = load_config(config_file)
            agent = loaded.agents["infra"]
            assert agent.capabilities == ["docker_logs", "deploy_debug"]
            assert agent.risky_capabilities == ["restart_services"]
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["-bad", "agent\n"])
    async def test_add_agent_invalid_name(self, tmp_path, name):
        raw = await server.add_agent(name, str(tmp_path))
        assert "Invalid agent name" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_add_agent_nonexistent_dir(self):
        raw = await server.add_agent("test", "/nonexistent/path/xyz")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_add_agent_duplicate(self, tmp_path: Path):
        import os

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent("proj", str(agent_dir))
            raw = await server.add_agent("proj", str(agent_dir))
            assert "already exists" in json.loads(raw)["error"]
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_remove_agent(self, tmp_path: Path):
        import os

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent("proj", str(agent_dir))

            raw = await server.remove_agent("proj")
            assert json.loads(raw)["removed"] == "proj"

            # Verify it's gone
            raw2 = await server.remove_agent("proj")
            assert "not found" in json.loads(raw2)["error"]
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_remove_nonexistent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.remove_agent("nonexistent")
            assert "not found" in json.loads(raw)["error"]


class TestUpdateAgent:
    @pytest.mark.asyncio
    async def test_update_permissions(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        config_file.write_text("settings: {mcp_can_raise_permissions: true}\n")
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent("proj", str(agent_dir), description="test")

            raw = await server.update_agent(
                "proj",
                permission_mode="bypassPermissions",
                allowed_tools="Bash,Read",
            )
            result = json.loads(raw)
            assert result["updated"] == "proj"
            assert "permission_mode" in result["fields"]
            assert "allowed_tools" in result["fields"]

            # Verify persisted
            loaded = load_config(config_file)
            agent = loaded.agents["proj"]
            assert agent.permission_mode == "bypassPermissions"
            assert agent.allowed_tools == ["Bash", "Read"]
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_update_clear_fields(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        config_file.write_text("settings: {mcp_can_raise_permissions: true}\n")
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent(
                "proj",
                str(agent_dir),
                description="test",
                permission_mode="bypassPermissions",
                allowed_tools="Bash",
            )

            raw = await server.update_agent(
                "proj",
                permission_mode="none",
                allowed_tools="none",
            )
            result = json.loads(raw)
            assert result["updated"] == "proj"

            loaded = load_config(config_file)
            agent = loaded.agents["proj"]
            assert agent.permission_mode is None
            # "none" sentinel clears to None (inherit defaults), not []
            assert agent.allowed_tools is None
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_update_capabilities(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent("proj", str(agent_dir), description="test")

            raw = await server.update_agent(
                "proj",
                capabilities="docker_logs,deploy_debug",
                risky_capabilities="restart_services",
            )
            result = json.loads(raw)
            assert "capabilities" in result["fields"]
            assert "risky_capabilities" in result["fields"]

            loaded = load_config(config_file)
            agent = loaded.agents["proj"]
            assert agent.capabilities == ["docker_logs", "deploy_debug"]
            assert agent.risky_capabilities == ["restart_services"]

            await server.update_agent(
                "proj",
                capabilities="none",
                risky_capabilities="none",
            )
            loaded = load_config(config_file)
            agent = loaded.agents["proj"]
            assert agent.capabilities == []
            assert agent.risky_capabilities == []
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)

    @pytest.mark.asyncio
    async def test_update_nonexistent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.update_agent("nonexistent", description="x")
            assert "not found" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_update_nothing(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.update_agent("infra")
            assert "error" in json.loads(raw)
            assert "Nothing to update" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_update_description_and_timeout(self, tmp_path: Path):
        import os

        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        os.environ["AGENT_DISPATCH_CONFIG"] = str(config_file)
        try:
            agent_dir = tmp_path / "proj"
            agent_dir.mkdir()
            await server.add_agent("proj", str(agent_dir), description="old")

            raw = await server.update_agent("proj", description="new desc", timeout=600)
            result = json.loads(raw)
            assert "description" in result["fields"]
            assert "timeout" in result["fields"]

            loaded = load_config(config_file)
            assert loaded.agents["proj"].description == "new desc"
            assert loaded.agents["proj"].timeout == 600
        finally:
            os.environ.pop("AGENT_DISPATCH_CONFIG", None)


class TestConcurrencyLimit:
    @pytest.mark.asyncio
    async def test_semaphore_limits_parallel(self, tmp_path: Path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 2

        peak = 0
        current = 0
        lock = asyncio.Lock()

        original_to_thread = asyncio.to_thread

        async def tracked_to_thread(fn, *args, **kwargs):
            nonlocal peak, current
            async with lock:
                current += 1
                if current > peak:
                    peak = current
            try:
                return await original_to_thread(fn, *args, **kwargs)
            finally:
                async with lock:
                    current -= 1

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            import time

            time.sleep(0.05)  # simulate work
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
            patch("agent_dispatch.server.asyncio.to_thread", side_effect=tracked_to_thread),
        ):
            dispatches = json.dumps(
                [
                    {"agent": "infra", "task": "check"},
                    {"agent": "db", "task": "check"},
                    {"agent": "monitoring", "task": "check"},
                    {"agent": "backend", "task": "check"},
                ]
            )
            raw = await server.dispatch_parallel(dispatches)
            results = json.loads(raw)

        assert len(results) == 4
        assert all(r["success"] for r in results)
        assert peak <= 2  # semaphore should limit to 2

    @pytest.mark.asyncio
    async def test_default_concurrency_is_5(self, tmp_path: Path):
        config = _make_config(tmp_path)
        assert config.settings.max_concurrency == 5


class TestCacheTools:
    @pytest.mark.asyncio
    async def test_cache_stats(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.cache_stats()
            stats = json.loads(raw)
            assert stats["size"] == 0
            assert stats["ttl"] == 300

    @pytest.mark.asyncio
    async def test_cache_clear(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check")
            raw = await server.cache_clear()
            assert json.loads(raw)["cleared"] == 1

    @pytest.mark.asyncio
    async def test_cache_stats_disabled(self, tmp_path: Path):
        config = _make_config(tmp_path, cache_enabled=False)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.cache_stats()
            result = json.loads(raw)
            assert result["enabled"] is False


class TestUsageStats:
    @pytest.mark.asyncio
    async def test_reads_and_summarizes_filtered_journal_off_the_event_loop(self, monkeypatch):
        usage.journal_path().write_text(
            '{"t": 1, "agent": "infra", "ok": true, "caller": "old"}\n',
            encoding="utf-8",
        )
        usage.record("infra", ok=True, caller="команда", cost_usd=0.5)
        usage.record("db", ok=True, caller="db caller", cost_usd=1.0)
        event_loop_thread = threading.get_ident()

        def off_loop(fn):
            def check(*args, **kwargs):
                assert threading.get_ident() != event_loop_thread
                return fn(*args, **kwargs)

            return check

        monkeypatch.setattr(usage, "load", off_loop(usage.load))
        monkeypatch.setattr(usage, "summarize", off_loop(usage.summarize))
        raw = await server.usage_stats(days=7, agent="infra", by="caller")
        report = json.loads(raw, parse_constant=pytest.fail)
        assert "команда" in raw
        assert report["callers"] == {"команда": report["total"]}
        assert report["total"]["dispatches"] == 1
        assert report["total"]["cost_usd"] == 0.5

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"days": -1}, "between 0 and 36500"),
            ({"days": 10**310}, "between 0 and 36500"),
            ({"by": "model"}, "agent or caller"),
        ],
    )
    async def test_invalid_arguments_are_json_errors(self, kwargs, message):
        report = json.loads(await server.usage_stats(**kwargs))
        assert set(report) == {"error"}
        assert message in report["error"]

    @pytest.mark.asyncio
    async def test_unusable_journal_path_is_an_error_envelope(self, monkeypatch):
        # Path("/").with_name(...) raises ValueError: the tool must answer, not raise.
        monkeypatch.setenv("AGENT_DISPATCH_USAGE_LOG", "/")
        report = json.loads(await server.usage_stats())
        assert set(report) == {"error"}
        assert "usage journal" in report["error"]

    @pytest.mark.asyncio
    async def test_deeply_nested_journal_line_is_skipped(self):
        usage.journal_path().write_text(
            "[" * 200_000 + "\n" + '{"t": 1, "agent": "infra", "ok": true}\n',
            encoding="utf-8",
        )
        report = json.loads(await server.usage_stats())
        assert report["total"]["dispatches"] == 1

    @pytest.mark.asyncio
    async def test_disabled_logging_note_only_for_empty_report(self, tmp_path, monkeypatch):
        cfg = tmp_path / "agents.yaml"
        cfg.write_text("settings:\n  usage_log: false\n", encoding="utf-8")
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        report = json.loads(await server.usage_stats())
        assert report["agents"] == {}
        assert report["total"]["dispatches"] == 0
        assert "settings.usage_log" in report["note"]

        usage.record("infra", ok=True, cost_usd=0.5)
        report = json.loads(await server.usage_stats())
        assert report["agents"] == {"infra": report["total"]}
        assert report["total"]["cost_usd"] == 0.5
        assert "note" not in report

    @pytest.mark.asyncio
    async def test_nonfinite_value_yields_a_json_error(self):
        report = {"total": {"cost_usd": float("nan")}, "agents": {}}
        with patch.object(usage, "summarize", return_value=report):
            raw = await server.usage_stats()
        assert "non-finite" in json.loads(raw, parse_constant=pytest.fail)["error"]


# ---------------------------------------------------------------------------
# Async dispatch tests
# ---------------------------------------------------------------------------


async def _wait_terminal(job_id: str, timeout: float = 2.0):
    """Poll JobStore until job is terminal or timeout."""
    deadline = asyncio.get_running_loop().time() + timeout
    store = server._get_job_store()
    while asyncio.get_running_loop().time() < deadline:
        job = store.get(job_id)
        if job and job.is_terminal():
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach terminal state in {timeout}s")


class TestDispatchAsync:
    @pytest.mark.asyncio
    async def test_resume_rejects_pending_and_running_job_then_allows_next_turn(self, tmp_path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        limiter = server._get_dispatch_limiter(config)
        started = threading.Event()
        release = threading.Event()

        def stream(name, task, *args, session_id=None, **kwargs):
            started.set()
            release.wait(5)
            return _ok_dispatch_result(name, task, session_id=session_id)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=stream) as runner,
        ):
            with limiter:
                first = json.loads(await server.dispatch_async("infra", "first", session_id="s1"))
                job_id = first["job_id"]
                assert server._get_job_store().get(job_id).status == "pending"
                pending = json.loads(
                    await server.dispatch_async("infra", "second", session_id="s1")
                )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                other_store = server.JobStore(server._get_job_store().directory)
                assert other_store.get(job_id).status == "running"
                with patch.object(server, "_job_store", other_store):
                    running = json.loads(
                        await server.dispatch_async("infra", "second", session_id="s1")
                    )
            finally:
                release.set()
                await _wait_terminal(job_id)

            for status, conflict in (("pending", pending), ("running", running)):
                assert conflict.keys() == {"error", "active_job_id"}
                assert conflict["active_job_id"] == job_id
                assert status in conflict["error"]
                # The remedy must name calls that respect the reservation:
                # dispatch_session does not check it.
                assert f'dispatch_wait(job_id="{job_id}")' in conflict["error"]
                assert f'dispatch_cancel(job_id="{job_id}")' in conflict["error"]
                assert "dispatch_session" not in conflict["error"]
            assert len(server._get_job_store().list()) == 1
            assert runner.call_count == 1

            second = json.loads(await server.dispatch_async("infra", "second", session_id="s1"))
            assert second["job_id"] != job_id
            finished = json.loads(await server.dispatch_wait(second["job_id"]))
            assert finished["result"]["session_id"] == "s1"
            assert finished["result"]["result"] == "second"

    @pytest.mark.asyncio
    async def test_resume_ignores_stale_running_job_but_respects_recent_progress(self, tmp_path):
        config = _make_config(tmp_path)
        store = server._get_job_store()
        previous = store.create("infra", "first", resume_session_id="s1")
        running = store.mark_running(previous.id)
        running.started_at = time.time() - 4000
        store._write(running)
        path = store.directory / f"{running.id}.json"

        result = _ok_dispatch_result("infra", session_id="s1")
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", return_value=result) as stream,
        ):
            conflict = json.loads(await server.dispatch_async("infra", "next", session_id="s1"))
            assert "error" in conflict
            stream.assert_not_called()

            os.utime(path, (running.started_at, running.started_at))
            resumed = json.loads(await server.dispatch_async("infra", "next", session_id="s1"))
            assert "error" not in resumed
            assert resumed["job_id"] != previous.id
            assert (await _wait_terminal(resumed["job_id"])).status == "done"
            stream.assert_called_once()
        assert "running" in conflict["error"]
        assert int(conflict["error"].split("age ", 1)[1].split("s", 1)[0]) >= 4000

    @pytest.mark.asyncio
    async def test_a_running_job_is_kept_alive_while_the_agent_is_silent(self, tmp_path):
        # The fake emits no progress at all — the state of an agent inside one
        # long tool call. Only the heartbeat may refresh the job file.
        config = _make_config(tmp_path)
        started, release = threading.Event(), threading.Event()

        def silent(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            started.set()
            release.wait(5)
            return _ok_dispatch_result("infra")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server, "_JOB_HEARTBEAT_INTERVAL", 0.01),
            patch.object(server.runner, "dispatch_stream", side_effect=silent),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "long"))["job_id"]
            beat = f"dispatch-hb-{job_id[:8]}"
            try:
                assert await asyncio.to_thread(started.wait, 2)
                path = server._get_job_store().directory / f"{job_id}.json"
                old = time.time() - 7200
                os.utime(path, (old, old))
                deadline = time.monotonic() + 2
                while path.stat().st_mtime < old + 3600 and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert path.stat().st_mtime > old + 3600
            finally:
                release.set()
            assert (await _wait_terminal(job_id)).status == "done"

            # The heartbeat ends with the dispatch, not with the process.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and any(
                t.name == beat for t in threading.enumerate()
            ):
                await asyncio.sleep(0.01)
            assert not any(t.name == beat for t in threading.enumerate())

    @pytest.mark.asyncio
    async def test_the_heartbeat_does_not_outlive_the_dispatch_deadline(self, tmp_path):
        # A worker stuck past its own timeout must come to look abandoned.
        config = _make_config(tmp_path)
        started, release = threading.Event(), threading.Event()

        def stuck(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            started.set()
            release.wait(5)
            return _ok_dispatch_result("infra")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server, "_JOB_HEARTBEAT_INTERVAL", 0.01),
            patch.object(server, "_JOB_HEARTBEAT_GRACE", -1e9),  # deadline already passed
            patch.object(server.runner, "dispatch_stream", side_effect=stuck),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "long"))["job_id"]
            try:
                assert await asyncio.to_thread(started.wait, 2)
                path = server._get_job_store().directory / f"{job_id}.json"
                old = time.time() - 7200
                os.utime(path, (old, old))
                await asyncio.sleep(0.15)  # fifteen intervals
                assert path.stat().st_mtime < old + 1
            finally:
                release.set()
            await _wait_terminal(job_id)

    @pytest.mark.asyncio
    async def test_resume_can_retry_after_worker_thread_fails_to_start(self, tmp_path):
        config = _make_config(tmp_path)
        result = _ok_dispatch_result("infra")
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", return_value=result),
        ):
            with patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
                failed = json.loads(await server.dispatch_async("infra", "task", session_id="s1"))
            assert "no threads" in failed["error"]
            status = json.loads(await server.dispatch_status(failed["job_id"]))
            assert status["status"] == "failed"

            retried = json.loads(await server.dispatch_async("infra", "task", session_id="s1"))
            assert retried["job_id"] != failed["job_id"]
            assert (await _wait_terminal(retried["job_id"])).status == "done"

    @pytest.mark.asyncio
    async def test_dispatch_async_returns_job_id(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            return _ok_dispatch_result(name, f"result-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_async("infra", "check pods")
            data = json.loads(raw)
            assert "job_id" in data
            assert data["agent"] == "infra"
            assert data["status"] == "pending"

            job = await _wait_terminal(data["job_id"])
            assert job.status == "done"
            assert job.result is not None
            assert job.result.result == "result-infra"

    @pytest.mark.asyncio
    async def test_dispatch_async_unknown_agent(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_async("ghost", "task")
            assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_dispatch_async_worker_crash_marks_failed(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def boom(*a, **kw):
            raise RuntimeError("kaboom")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=boom),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            job = await _wait_terminal(job_id)
            assert job.status == "failed"
            assert "kaboom" in (job.error or "")

    @pytest.mark.asyncio
    async def test_dispatch_async_failed_dispatch_marks_failed(self, tmp_path: Path):
        """A DispatchResult with success=False should land as status=failed."""
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            return DispatchResult(
                agent=name,
                success=False,
                result="",
                error="permission denied",
                error_type="permission",
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            job = await _wait_terminal(job_id)
            assert job.status == "failed"
            assert job.result is not None
            assert job.result.error_type == "permission"


class TestDispatchStatusWait:
    @pytest.mark.asyncio
    async def test_wait_can_resume_after_timeout_and_returns_the_same_compact_ref_as_status(
        self, tmp_path
    ):
        config = _make_config(tmp_path)
        started = threading.Event()
        release = threading.Event()
        task_prefix = "проверить\r\nлоги\n"
        task = task_prefix + "x" * 200
        preview = "проверить логи " + "x" * (120 - len(task_prefix))
        answer = "длинный ответ " * 200

        def stream(name, task, *args, **kwargs):
            started.set()
            release.wait(5)
            return _ok_dispatch_result(name, answer, session_id="new-session")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=stream) as runner,
        ):
            started_job = json.loads(await server.dispatch_async("infra", task, return_ref=True))
            job_id = started_job["job_id"]
            try:
                assert await asyncio.to_thread(started.wait, 2)
                status = json.loads(await server.dispatch_status(job_id))
                waited = json.loads(await server.dispatch_wait(job_id, timeout_seconds=1))
                assert waited.pop("timed_out_waiting") is True
                assert waited == status
                assert waited["status"] == "running"
                assert waited["task_preview"] == preview
                assert "task" not in waited and "result" not in waited
            finally:
                release.set()
                await _wait_terminal(job_id)

            waited = json.loads(await server.dispatch_wait(job_id, timeout_seconds=2))
            assert waited == json.loads(await server.dispatch_status(job_id))
            assert waited["status"] == "done"
            assert waited["task_preview"] == preview and "task" not in waited
            assert waited["result"]["ref"] == job_id
            assert waited["result"]["summary"] == answer[:500]
            assert waited["result"]["session_id"] == "new-session"
            assert "result" not in waited["result"]
            full = json.loads(await server.fetch_result(waited["result"]["ref"]))
            assert full["result"] == answer
            assert full["session_id"] == "new-session"
            path = server._get_job_store().directory / f"{job_id}.json"
            stored = json.loads(path.read_text(encoding="utf-8"))
            assert stored["task"] == task and stored["result"] == full
            assert runner.call_count == 1

    @pytest.mark.asyncio
    async def test_async_ref_requested_for_failure_keeps_the_error(self, tmp_path):
        config = _make_config(tmp_path)
        result = DispatchResult(
            agent="infra",
            success=False,
            result="diagnostic",
            session_id="s1",
            error="permission denied",
            error_type="permission",
        )
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", return_value=result),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task", return_ref=True))[
                "job_id"
            ]
            waited = json.loads(await server.dispatch_wait(job_id))
        assert waited == json.loads(await server.dispatch_status(job_id))
        assert waited["status"] == "failed"
        assert waited["error"] == result.error
        assert waited["result"] == result.model_dump(exclude_none=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("context", ["", "Shared context\r\nCaller facts\n" + "x" * 200])
    async def test_old_job_keeps_history_and_full_task_outside_mcp_polling(self, context):
        from click.testing import CliRunner

        from agent_dispatch.cli import cli

        job_id = "a" * 32
        task = "legacy task\n" + "x" * 200
        result = _ok_dispatch_result("infra", "full answer", session_id="legacy-session")
        stored = {
            "id": job_id,
            "agent": "infra",
            "task": task,
            "status": "done",
            "context": context,
            "created_at": 1,
            "completed_at": 2,
            "result": result.model_dump(exclude_none=True),
        }
        path = server._get_job_store().directory / f"{job_id}.json"
        path.write_text(json.dumps(stored), encoding="utf-8")
        before = path.read_bytes()

        expected = dict(stored)
        del expected["task"]
        del expected["context"]
        expected["task_preview"] = task[:120].replace("\n", " ")
        if context:
            expected["context_preview"] = " ".join(context[:120].splitlines())
        assert json.loads(await server.dispatch_status(job_id)) == expected
        # The wait answer drops the echo of the request once there is an answer.
        expected.pop("context_preview", None)
        assert json.loads(await server.dispatch_wait(job_id)) == expected
        mcp_list = json.loads(await server.dispatch_jobs())
        assert mcp_list[0]["task"] == task[:120]
        exported = CliRunner().invoke(cli, ["job", job_id, "--json"])
        assert exported.exit_code == 0, exported.output
        assert json.loads(exported.output) == stored
        listed = CliRunner().invoke(cli, ["jobs", "--json"])
        assert listed.exit_code == 0, listed.output
        assert json.loads(listed.output) == mcp_list
        assert path.read_bytes() == before

    @pytest.mark.asyncio
    async def test_dispatch_status_returns_job(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            await _wait_terminal(job_id)
            status_raw = await server.dispatch_status(job_id)
            data = json.loads(status_raw)
            assert data["id"] == job_id
            assert data["status"] == "done"

    @pytest.mark.asyncio
    async def test_dispatch_status_unknown(self, tmp_path: Path):
        # Valid-format id that simply doesn't exist -> the "not found" branch.
        raw = await server.dispatch_status("a" * 32)
        assert "not found" in json.loads(raw)["error"].lower()

    @pytest.mark.asyncio
    async def test_dispatch_status_malformed_id_rejected(self, tmp_path: Path):
        # Malformed id -> the "invalid format" guard (path-traversal defense).
        raw = await server.dispatch_status("does-not-exist")
        assert "Invalid ref" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_wait_returns_when_done(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def slow_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            import time

            time.sleep(0.05)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=slow_dispatch),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            wait_raw = await server.dispatch_wait(job_id, timeout_seconds=2)
            data = json.loads(wait_raw)
            assert data["status"] == "done"
            assert "timed_out_waiting" not in data

    @pytest.mark.asyncio
    async def test_dispatch_wait_times_out(self, tmp_path: Path):
        config = _make_config(tmp_path)
        # Manually create a stuck pending job (no worker)
        store = server._get_job_store()
        job = store.create("infra", "stuck")
        _ = config  # not used but keeps fixture pattern
        wait_raw = await server.dispatch_wait(job.id, timeout_seconds=1)
        data = json.loads(wait_raw)
        assert data["timed_out_waiting"] is True
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_dispatch_wait_unknown_job(self):
        raw = await server.dispatch_wait("nonexistent", timeout_seconds=1)
        assert "error" in json.loads(raw)


class TestDispatchJobsList:
    @pytest.mark.asyncio
    async def test_dispatch_jobs_empty(self):
        raw = await server.dispatch_jobs()
        assert json.loads(raw) == []

    @pytest.mark.asyncio
    async def test_dispatch_jobs_lists_and_filters(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            r1 = json.loads(await server.dispatch_async("infra", "a"))
            r2 = json.loads(await server.dispatch_async("db", "b"))
            await _wait_terminal(r1["job_id"])
            await _wait_terminal(r2["job_id"])

            all_raw = await server.dispatch_jobs()
            all_jobs = json.loads(all_raw)
            assert len(all_jobs) == 2
            assert all(j["status"] == "done" for j in all_jobs)
            assert all("success" in j for j in all_jobs)

            done_raw = await server.dispatch_jobs(status="done")
            assert len(json.loads(done_raw)) == 2

            pending_raw = await server.dispatch_jobs(status="pending")
            assert json.loads(pending_raw) == []

    @pytest.mark.asyncio
    async def test_dispatch_jobs_invalid_status(self):
        raw = await server.dispatch_jobs(status="bogus")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_dispatch_jobs_limit(self, tmp_path: Path):
        store = server._get_job_store()
        for i in range(5):
            store.create("infra", f"task-{i}")
        raw = await server.dispatch_jobs(limit=2)
        assert len(json.loads(raw)) == 2

    @pytest.mark.asyncio
    async def test_dispatch_jobs_agent_filter_before_limit(self):
        store = server._get_job_store()
        wanted = store.create_completed(
            "removed", "old task", DispatchResult(agent="removed", success=True, result="done")
        )
        store.create("removed", "pending")
        store.create_completed(
            "other", "newer", DispatchResult(agent="other", success=True, result="done")
        )
        data = json.loads(await server.dispatch_jobs(status="done", agent="removed", limit=1))
        assert [entry["id"] for entry in data] == [wanted.id]
        assert json.loads(await server.dispatch_jobs(agent="unknown")) == []


class TestDispatchGC:
    @pytest.mark.asyncio
    async def test_preview_preserves_records_and_returns_eligible_ids(self):
        store = server._get_job_store()
        job = store.create_completed(
            "infra", "old", DispatchResult(agent="infra", success=True, result="done")
        )
        job.completed_at = 1
        store._write(job)
        store.create("infra", "pending")
        data = json.loads(await server.dispatch_gc(max_age_days=7, dry_run=True))
        assert data == {
            "dry_run": True,
            "purged": 0,
            "would_purge": 1,
            "job_ids": [job.id],
            "max_age_days": 7,
        }
        assert store.get(job.id) == job
        assert json.loads(await server.dispatch_gc(max_age_days=7))["purged"] == 1

    @pytest.mark.asyncio
    async def test_empty_preview(self):
        data = json.loads(await server.dispatch_gc(dry_run=True))
        assert data["job_ids"] == []
        assert data["would_purge"] == data["purged"] == 0

    @pytest.mark.asyncio
    async def test_dispatch_gc_purges_old(self, tmp_path: Path):
        import time as _time

        store = server._get_job_store()
        old = store.create("infra", "old")
        store.finish(old.id, DispatchResult(agent="infra", success=True, result=""))
        updated = store.get(old.id)
        assert updated is not None
        updated.completed_at = _time.time() - 86400 * 30
        store._write(updated)

        recent = store.create("db", "recent")
        store.finish(recent.id, DispatchResult(agent="db", success=True, result=""))

        raw = await server.dispatch_gc(max_age_days=7)
        data = json.loads(raw)
        assert data["purged"] == 1

    @pytest.mark.asyncio
    async def test_dispatch_gc_rejects_zero(self):
        raw = await server.dispatch_gc(max_age_days=0)
        assert "error" in json.loads(raw)


# ---------------------------------------------------------------------------
# Enriched list_agents + inspect_agent
# ---------------------------------------------------------------------------


class TestListAgentsEnriched:
    @pytest.mark.asyncio
    async def test_list_surfaces_mcp_stacks_dbs(self, tmp_path: Path):
        agent_dir = tmp_path / "infra"
        agent_dir.mkdir()
        (agent_dir / ".mcp.json").write_text('{"mcpServers": {"portainer": {}, "postgres": {}}}')
        (agent_dir / "pyproject.toml").write_text('description = "x"\n')
        (agent_dir / "Dockerfile").write_text("FROM python:3.11\n")
        (agent_dir / "alembic.ini").write_text("[alembic]\n")
        config = DispatchConfig(agents={"infra": AgentConfig(directory=agent_dir, description="d")})
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
        entry = json.loads(raw)[0]
        assert "portainer" in entry["mcp_servers"]
        assert "postgres" in entry["mcp_servers"]
        assert "Python" in entry["stacks"]
        assert "Docker" in entry["stacks"]
        assert "Alembic" in entry["dbs"]

    @pytest.mark.asyncio
    async def test_list_omits_empty_capability_fields(self, tmp_path: Path):
        """Plain directory with no MCP/stack/DB markers should omit those keys."""
        agent_dir = tmp_path / "plain"
        agent_dir.mkdir()
        config = DispatchConfig(agents={"plain": AgentConfig(directory=agent_dir, description="d")})
        mock_ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents(ctx=mock_ctx)
        entry = json.loads(raw)[0]
        assert "mcp_servers" not in entry
        assert "stacks" not in entry
        assert "dbs" not in entry
        assert "capabilities" not in entry
        assert "risky_capabilities" not in entry

    @pytest.mark.asyncio
    async def test_list_surfaces_declared_capabilities(self, tmp_path: Path):
        agent_dir = tmp_path / "infra"
        agent_dir.mkdir()
        config = DispatchConfig(
            agents={
                "infra": AgentConfig(
                    directory=agent_dir,
                    description="d",
                    capabilities=["docker_logs"],
                    risky_capabilities=["restart_services"],
                )
            }
        )
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.list_agents()
        entry = json.loads(raw)[0]
        assert entry["capabilities"] == ["docker_logs"]
        assert entry["risky_capabilities"] == ["restart_services"]


class TestInspectAgent:
    @pytest.mark.asyncio
    async def test_inspect_returns_full_info(self, tmp_path: Path):
        agent_dir = tmp_path / "infra"
        agent_dir.mkdir()
        (agent_dir / "CLAUDE.md").write_text("# Infra\nManages production infrastructure.\n")
        (agent_dir / "README.md").write_text("Infra README\n" * 50)
        (agent_dir / ".mcp.json").write_text('{"mcpServers": {"portainer": {}}}')
        (agent_dir / "pyproject.toml").write_text('description = "x"\n')

        config = DispatchConfig(
            agents={
                "infra": AgentConfig(
                    directory=agent_dir,
                    description="d",
                    timeout=120,
                    permission_mode="bypassPermissions",
                    allowed_tools=["Bash", "Read"],
                    capabilities=["docker_logs"],
                    risky_capabilities=["restart_services"],
                ),
            }
        )
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.inspect_agent("infra")
        info = json.loads(raw)
        assert info["name"] == "infra"
        assert info["healthy"] is True
        assert info["timeout"] == 120
        assert info["permission_mode"] == "bypassPermissions"
        assert info["allowed_tools"] == ["Bash", "Read"]
        assert info["capabilities"] == ["docker_logs"]
        assert info["risky_capabilities"] == ["restart_services"]
        assert info["mcp_servers"] == ["portainer"]
        assert "Python" in info["stacks"]
        assert info["has_claude_md"] is True
        assert info["has_readme"] is True
        assert "Manages production infrastructure" in info["claude_md_preview"]
        # README has 50 identical lines; preview must be truncated to <=40
        assert info.get("readme_truncated") is True

    @pytest.mark.asyncio
    async def test_inspect_preview_zero_omits_text(self, tmp_path: Path):
        agent_dir = tmp_path / "p"
        agent_dir.mkdir()
        (agent_dir / "CLAUDE.md").write_text("content here\n")
        config = DispatchConfig(agents={"p": AgentConfig(directory=agent_dir, description="d")})
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.inspect_agent("p", preview_lines=0)
        info = json.loads(raw)
        assert info["has_claude_md"] is True
        assert "claude_md_preview" not in info

    @pytest.mark.asyncio
    async def test_inspect_unknown_agent(self, tmp_path: Path):
        config = DispatchConfig(agents={})
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.inspect_agent("nope")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_inspect_directory_missing(self, tmp_path: Path):
        # AgentConfig validates Path but doesn't require existence
        ghost = tmp_path / "ghost"
        config = DispatchConfig(agents={"ghost": AgentConfig(directory=ghost, description="d")})
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.inspect_agent("ghost")
        info = json.loads(raw)
        assert info["healthy"] is False
        # No previews/scan results when unhealthy
        assert "claude_md_preview" not in info
        assert "mcp_servers" not in info

    @pytest.mark.asyncio
    async def test_inspect_directory_unreadable(self, tmp_path: Path):
        agent_dir = tmp_path / "bad"
        agent_dir.mkdir()
        config = DispatchConfig(agents={"bad": AgentConfig(directory=agent_dir, description="d")})

        original_is_dir = Path.is_dir

        def selective_is_dir(self):
            if self == agent_dir:
                raise PermissionError("denied")
            return original_is_dir(self)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(Path, "is_dir", selective_is_dir),
        ):
            raw = await server.inspect_agent("bad")
        info = json.loads(raw)
        assert info["healthy"] == "UNREADABLE"


# ---------------------------------------------------------------------------
# Structured response (response_format="json")
# ---------------------------------------------------------------------------


class TestStructuredResponseMCP:
    @pytest.mark.asyncio
    async def test_dispatch_returns_parsed_result(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            # The runner is mocked, so it doesn't actually parse. Simulate
            # what would happen if claude returned JSON and parsing succeeded.
            assert kw.get("response_format") == "json"
            return DispatchResult(
                agent=name,
                success=True,
                result='{"k": "v"}',
                parsed_result={"k": "v"},
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch(
                "infra",
                "task",
                response_format="json",
            )
        data = json.loads(raw)
        assert data["success"]
        assert data["parsed_result"] == {"k": "v"}

    @pytest.mark.asyncio
    async def test_dispatch_passes_response_format_to_runner(self, tmp_path: Path):
        """response_format propagation through the server layer."""
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen["response_format"] = kw.get("response_format")
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "task", response_format="json")
            assert seen["response_format"] == "json"
            await server.dispatch("db", "task")  # default = ""
            assert seen["response_format"] is None

    @pytest.mark.asyncio
    async def test_cache_differentiates_response_format(self, tmp_path: Path):
        """Two requests differing only by response_format must NOT collide."""
        config = _make_config(tmp_path)
        call_count = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal call_count
            call_count += 1
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "check", response_format="")
            await server.dispatch("infra", "check", response_format="json")
            assert call_count == 2  # both went through to runner
            # Re-issue the json one — hits cache
            raw = await server.dispatch("infra", "check", response_format="json")
            assert call_count == 2
            assert json.loads(raw).get("cached") is True

    @pytest.mark.asyncio
    async def test_dispatch_async_propagates_response_format(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: list = []

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            seen.append(kw.get("response_format"))
            return DispatchResult(
                agent=name,
                success=True,
                result='{"a": 1}',
                parsed_result={"a": 1},
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_async("infra", "task", response_format="json")
            job_id = json.loads(raw)["job_id"]
            job = await _wait_terminal(job_id)
        assert seen == ["json"]
        assert job.result is not None
        assert job.result.parsed_result == {"a": 1}

    @pytest.mark.asyncio
    async def test_dispatch_parallel_per_item_response_format(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: list = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen.append((name, kw.get("response_format")))
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(
                json.dumps(
                    [
                        {"agent": "infra", "task": "t1"},
                        {"agent": "db", "task": "t2", "response_format": "json"},
                    ]
                )
            )
        assert ("infra", None) in seen
        assert ("db", "json") in seen


# ---------------------------------------------------------------------------
# Result references (return_ref + fetch_result)
# ---------------------------------------------------------------------------


class TestReturnRef:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["pending", "running", "failed"])
    async def test_fetch_result_without_result_uses_polling_view(self, status):
        store = server._get_job_store()
        task = "task " * 40
        context = "context\r\n" + "facts " * 40
        job = store.create("infra", task, context=context, resume_session_id="s1", return_ref=True)
        if status == "running":
            store.mark_running(job.id)
        if status == "failed":
            store.fail(job.id, "worker could not start")

        payload = json.loads(await server.fetch_result(job.id))
        assert payload == json.loads(await server.dispatch_status(job.id))
        assert payload["status"] == status
        assert payload["task_preview"] == task[:120]
        assert payload["context_preview"] == context[:120].replace("\r\n", " ")
        assert {"task", "context", "return_ref", "resume_session_id"}.isdisjoint(payload)

    @pytest.mark.parametrize("return_ref", [False, True])
    async def test_token_usage_stays_out_of_live_and_cached_payloads(self, tmp_path, return_ref):
        from agent_dispatch import usage

        config = _make_config(tmp_path)
        result = DispatchResult(
            agent="infra", success=True, result="paid answer", token_usage={"in": 2, "model": "m"}
        )
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", return_value=result) as run,
        ):
            live = json.loads(await server.dispatch("infra", "task", return_ref=return_ref))
            cached = json.loads(await server.dispatch("infra", "task", return_ref=return_ref))
            assert run.call_count == 1
        assert "token_usage" not in live and "token_usage" not in cached
        assert cached["cached"] is True
        (entry,) = usage.load()
        assert entry["cached"] is True
        assert not set(entry) & {"in", "out", "cr", "cw", "model"}

    @pytest.mark.asyncio
    async def test_dispatch_return_ref_compact_response(self, tmp_path: Path):
        config = _make_config(tmp_path)
        big_text = "X" * 10000

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name,
                success=True,
                result=big_text,
                cost_usd=0.05,
                session_id="sid",
                duration_ms=2000,
                num_turns=3,
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch(
                "infra",
                "audit",
                return_ref=True,
                summary_chars=200,
            )
        data = json.loads(raw)
        assert "ref" in data
        assert data["agent"] == "infra"
        assert data["success"] is True
        assert data["size"] == 10000
        assert data["summary_chars"] == 200
        assert len(data["summary"]) == 200
        assert data["session_id"] == "sid"
        assert data["cost_usd"] == 0.05
        assert "result" not in data  # full result must NOT be inlined

    @pytest.mark.asyncio
    async def test_dispatch_ref_includes_parsed_result(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name,
                success=True,
                result='{"a": 1}',
                parsed_result={"a": 1},
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch(
                "infra",
                "task",
                response_format="json",
                return_ref=True,
            )
        data = json.loads(raw)
        assert data["parsed_result"] == {"a": 1}

    @pytest.mark.asyncio
    async def test_fetch_result_returns_full(self, tmp_path: Path):
        config = _make_config(tmp_path)
        big_text = "Y" * 5000

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name,
                success=True,
                result=big_text,
                cost_usd=0.01,
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            ref_resp = json.loads(await server.dispatch("infra", "task", return_ref=True))
            full_resp = json.loads(await server.fetch_result(ref_resp["ref"]))
        assert full_resp["result"] == big_text
        assert full_resp["cost_usd"] == 0.01
        assert "truncated" not in full_resp

    @pytest.mark.asyncio
    async def test_fetch_result_truncates_on_request(self, tmp_path: Path):
        config = _make_config(tmp_path)
        big_text = "Z" * 8000

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(agent=name, success=True, result=big_text)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            ref_resp = json.loads(await server.dispatch("infra", "task", return_ref=True))
            raw = await server.fetch_result(ref_resp["ref"], max_chars=100)
        data = json.loads(raw)
        assert data["truncated"] is True
        assert data["full_size"] == 8000
        assert len(data["result"]) == 100

    @pytest.mark.asyncio
    async def test_fetch_result_unknown_ref(self):
        raw = await server.fetch_result("nonexistent-ref")
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_fetch_result_works_for_async_jobs(self, tmp_path: Path):
        """fetch_result reuses JobStore — async job_ids are valid refs too."""
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            return _ok_dispatch_result(name, "async-result")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_dispatch),
        ):
            async_resp = json.loads(await server.dispatch_async("infra", "task"))
            await _wait_terminal(async_resp["job_id"])
            raw = await server.fetch_result(async_resp["job_id"])
        assert json.loads(raw)["result"] == "async-result"

    @pytest.mark.asyncio
    async def test_parallel_per_item_return_ref(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name, f"big-{name}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_parallel(
                json.dumps(
                    [
                        {"agent": "infra", "task": "t1"},  # full result inline
                        {"agent": "db", "task": "t2", "return_ref": True, "summary_chars": 3},
                    ]
                )
            )
        results = json.loads(raw)
        # First item: full DispatchResult shape
        assert results[0]["result"] == "big-infra"
        assert "ref" not in results[0]
        # Second item: ref shape, summary capped at 3 chars
        assert "ref" in results[1]
        assert results[1]["summary"] == "big"
        assert results[1]["size"] == len("big-db")


class TestHardening:
    """Bounds-checking, ref validation, and the dispatch_cancel tool."""

    @pytest.mark.asyncio
    async def test_cancel_pending_job(self, tmp_path: Path):
        store = server._get_job_store()
        job = store.create("infra", "task")  # pending, no worker started
        raw = await server.dispatch_cancel(job.id)
        data = json.loads(raw)
        assert data["outcome"] == "cancelled"
        assert data["status"] == "cancelled"
        assert store.get(job.id).status == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_running_job_refused(self, tmp_path: Path):
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)
        raw = await server.dispatch_cancel(job.id)
        data = json.loads(raw)
        assert data["outcome"] == "running"
        assert "message" in data

    @pytest.mark.asyncio
    async def test_cancel_invalid_ref(self, tmp_path: Path):
        raw = await server.dispatch_cancel("../../etc/passwd")
        assert "Invalid ref" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_cancel_unknown_job(self, tmp_path: Path):
        raw = await server.dispatch_cancel("f" * 32)
        assert "not found" in json.loads(raw)["error"].lower()

    @pytest.mark.asyncio
    async def test_fetch_result_rejects_traversal_ref(self, tmp_path: Path):
        raw = await server.fetch_result("../secret")
        assert "Invalid ref" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_status_rejects_traversal_ref(self, tmp_path: Path):
        raw = await server.dispatch_status("../../config")
        assert "Invalid ref" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_wait_rejects_traversal_ref(self, tmp_path: Path):
        raw = await server.dispatch_wait("..%2f..%2fetc", timeout_seconds=1)
        assert "Invalid ref" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_jobs_limit_clamped_negative(self, tmp_path: Path):
        store = server._get_job_store()
        for _ in range(3):
            store.create("infra", "t")
        raw = await server.dispatch_jobs(limit=-10)
        summaries = json.loads(raw)
        assert len(summaries) == 1  # max(1, min(-10, 1000)) == 1

    @pytest.mark.asyncio
    async def test_dispatch_gc_rejects_zero(self, tmp_path: Path):
        raw = await server.dispatch_gc(max_age_days=0)
        assert "error" in json.loads(raw)

    @pytest.mark.asyncio
    async def test_dispatch_gc_rejects_nonfinite(self, tmp_path: Path):
        raw = await server.dispatch_gc(max_age_days=1e308)
        assert "non-finite" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_parallel_caps_item_count(self, tmp_path: Path):
        config = _make_config(tmp_path)  # max_concurrency default 5 -> cap 100
        items = json.dumps([{"agent": "infra", "task": f"t{i}"} for i in range(101)])
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_parallel(items)
        assert "Too many dispatches" in json.loads(raw)["error"]

    @pytest.mark.asyncio
    async def test_dispatch_return_ref_clamps_negative_summary(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name, "hello world")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch("infra", "t", return_ref=True, summary_chars=-99)
        data = json.loads(raw)
        assert "ref" in data
        assert data["summary"] == ""  # negative clamped to 0

    @pytest.mark.asyncio
    async def test_cache_stats_reports_max_size(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.cache_stats()
        assert json.loads(raw)["max_size"] == 1000


# ---------------------------------------------------------------------------
# Per-call timeout override (timeout_seconds)
# ---------------------------------------------------------------------------


class TestTimeoutOverride:
    def test_apply_timeout_zero_returns_same_config(self, tmp_path: Path):
        config = _make_config(tmp_path)
        agent = config.agents["infra"]
        assert server._apply_timeout(agent, 0) is agent
        assert server._apply_timeout(agent, -5) is agent

    def test_apply_timeout_clamps_bounds(self, tmp_path: Path):
        config = _make_config(tmp_path)
        agent = config.agents["infra"]
        assert server._apply_timeout(agent, 3).timeout == 10
        assert server._apply_timeout(agent, 900).timeout == 900
        assert server._apply_timeout(agent, 999_999).timeout == 7200

    def test_apply_timeout_does_not_mutate_original(self, tmp_path: Path):
        config = _make_config(tmp_path)
        agent = config.agents["infra"]
        server._apply_timeout(agent, 900)
        assert agent.timeout == 300

    @pytest.mark.asyncio
    async def test_dispatch_timeout_seconds_reaches_runner(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "long task", timeout_seconds=900)
        assert seen["timeout"] == 900

    @pytest.mark.asyncio
    async def test_dispatch_default_keeps_agent_timeout(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "task")
        assert seen["timeout"] == 300

    @pytest.mark.asyncio
    async def test_session_timeout_seconds(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name, session_id="s1")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_session("infra", "task", timeout_seconds=1200)
        assert seen["timeout"] == 1200

    @pytest.mark.asyncio
    async def test_parallel_per_item_timeout_seconds(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen[name] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(
                json.dumps(
                    [
                        {"agent": "infra", "task": "t1", "timeout_seconds": 600},
                        {"agent": "db", "task": "t2"},
                    ]
                )
            )
        assert seen["infra"] == 600
        assert seen["db"] == 300

    @pytest.mark.asyncio
    async def test_async_timeout_seconds(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task", timeout_seconds=1800)
            await _wait_terminal(json.loads(raw)["job_id"])
        assert seen["timeout"] == 1800


# ---------------------------------------------------------------------------
# Denied-tools surfacing (permission_denials -> denied_tools + hint)
# ---------------------------------------------------------------------------


class TestDeniedToolsSurfacing:
    @pytest.mark.asyncio
    async def test_dispatch_response_includes_denied_and_hint(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name,
                success=True,
                result="partial answer",
                denied_tools=["Bash"],
                hint="grant Bash to get a complete answer",
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch("infra", "task")
        data = json.loads(raw)
        assert data["success"] is True
        assert data["denied_tools"] == ["Bash"]
        assert "grant Bash" in data["hint"]

    @pytest.mark.asyncio
    async def test_ref_payload_keeps_budget_exceeded(self):
        over = DispatchResult(agent="a", success=True, result="x", budget_exceeded=True)
        assert server._ref_payload("0" * 32, over)["budget_exceeded"] is True
        fine = DispatchResult(agent="a", success=True, result="x")
        assert "budget_exceeded" not in server._ref_payload("0" * 32, fine)

    @pytest.mark.asyncio
    async def test_ref_payload_includes_denied_and_hint(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name,
                success=True,
                result="X" * 5000,
                denied_tools=["WebFetch"],
                hint="grant WebFetch",
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch("infra", "task", return_ref=True)
        data = json.loads(raw)
        assert "ref" in data
        assert data["denied_tools"] == ["WebFetch"]
        assert data["hint"] == "grant WebFetch"


# ---------------------------------------------------------------------------
# Async job progress (rolling tail in job file)
# ---------------------------------------------------------------------------


class TestStreamingProgressBuffer:
    @pytest.mark.asyncio
    async def test_flood_reports_omitted_progress_and_preserves_full_result(self, tmp_path):
        config = _make_config(tmp_path)
        ctx = AsyncMock()
        full_result = "полный результат" * 1000

        def fake(name, task, agent, settings, context=None, on_progress=None, **kwargs):
            for i in range(1000):
                on_progress(f"step {i}:" + "x" * 1000)
            return DispatchResult(agent=name, success=True, result=full_result)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake),
        ):
            data = json.loads(await server.dispatch_stream("infra", "task", ctx=ctx))
        assert data["result"] == full_result
        notifications = [call.args[0] for call in ctx.info.await_args_list]
        assert any("Skipped 900" in message for message in notifications)
        steps = [message for message in notifications if "step " in message]
        assert len(steps) == 100
        assert steps[0].startswith("[infra] step 900:")
        assert steps[-1].startswith("[infra] step 999:")
        assert all(len(message) <= 308 for message in steps)

    @pytest.mark.asyncio
    async def test_cancelled_client_discards_late_worker_progress(self, tmp_path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        buffer = server.ProgressBuffer()
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def fake(name, task, agent, settings, context=None, on_progress=None, **kwargs):
            on_progress("starting")
            started.set()
            release.wait(5)
            for _ in range(1000):
                on_progress("late output")
            finished.set()
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server, "ProgressBuffer", return_value=buffer),
            patch.object(server.runner, "dispatch_stream", side_effect=fake),
        ):
            task = asyncio.create_task(server.dispatch_stream("infra", "task", ctx=AsyncMock()))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert buffer.drain() == ([], 0)
            finally:
                release.set()
                assert await asyncio.to_thread(finished.wait, 3)
                await asyncio.gather(task, return_exceptions=True)
                limiter = server._get_dispatch_limiter(config)
                await asyncio.wait_for(limiter.acquire_async(), 3)
                limiter.release()
            assert buffer.drain() == ([], 0)


class TestAsyncJobProgress:
    @pytest.mark.asyncio
    async def test_progress_persisted_after_completion(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            for i in range(3):
                on_progress(f"line {i}")
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job = await _wait_terminal(json.loads(raw)["job_id"])
        assert job.status == "done"
        assert job.progress == ["line 0", "line 1", "line 2"]

    @pytest.mark.asyncio
    async def test_progress_capped_to_rolling_tail(self, tmp_path: Path):
        config = _make_config(tmp_path)
        total = server._JOB_PROGRESS_MAX_LINES + 5

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            for i in range(total):
                on_progress(f"line {i}")
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job = await _wait_terminal(json.loads(raw)["job_id"])
        assert len(job.progress) == server._JOB_PROGRESS_MAX_LINES
        assert job.progress[-1] == f"line {total - 1}"
        assert job.progress[0] == f"line {total - server._JOB_PROGRESS_MAX_LINES}"

    @pytest.mark.asyncio
    async def test_status_shows_progress_while_running(self, tmp_path: Path):
        config = _make_config(tmp_path)
        release = threading.Event()

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            on_progress("Using tool: Bash")
            release.wait(timeout=5)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            try:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 2.0
                progress = None
                while loop.time() < deadline:
                    data = json.loads(await server.dispatch_status(job_id))
                    if data.get("progress"):
                        progress = data["progress"]
                        break
                    await asyncio.sleep(0.01)
            finally:
                release.set()
            await _wait_terminal(job_id)
        assert progress == ["Using tool: Bash"]

    @pytest.mark.asyncio
    async def test_jobs_list_shows_last_progress_for_running(self, tmp_path: Path):
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.update_progress(job.id, ["step 1", "step 2"])
        raw = await server.dispatch_jobs()
        entries = json.loads(raw)
        assert entries[0]["last_progress"] == "step 2"

    @pytest.mark.asyncio
    async def test_jobs_list_omits_last_progress_for_done(self, tmp_path: Path):
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.update_progress(job.id, ["step 1"])
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="ok"))
        raw = await server.dispatch_jobs()
        entries = json.loads(raw)
        assert "last_progress" not in entries[0]

    @pytest.mark.asyncio
    async def test_progress_lines_truncated_to_300_chars(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            on_progress("X" * 1000)
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job = await _wait_terminal(json.loads(raw)["job_id"])
        assert len(job.progress[0]) == 300


class TestParallelNumericValidation:
    @pytest.mark.asyncio
    async def test_bad_timeout_seconds_rejects_whole_call(self, tmp_path: Path):
        """Validated up front — before any dispatch runs (per contract)."""
        config = _make_config(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch") as mock_dispatch,
        ):
            raw = await server.dispatch_parallel(
                json.dumps(
                    [
                        {"agent": "infra", "task": "t1"},
                        {"agent": "db", "task": "t2", "timeout_seconds": "abc"},
                    ]
                )
            )
        data = json.loads(raw)
        assert "timeout_seconds" in data["error"]
        mock_dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_bad_summary_chars_rejects_whole_call(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch") as mock_dispatch,
        ):
            raw = await server.dispatch_parallel(
                json.dumps(
                    [
                        {"agent": "infra", "task": "t", "return_ref": True, "summary_chars": []},
                    ]
                )
            )
        assert "summary_chars" in json.loads(raw)["error"]
        mock_dispatch.assert_not_called()

    @pytest.mark.parametrize("field", ["timeout_seconds", "summary_chars"])
    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    async def test_nonfinite_number_rejects_batch_before_any_work(self, tmp_path, field, value):
        with (
            patch.object(server, "_get_config", return_value=_make_config(tmp_path)),
            patch.object(server.runner, "dispatch") as run,
        ):
            payload = json.dumps(
                [
                    {"agent": "infra", "task": "valid task"},
                    {"agent": "db", "task": "invalid task", field: value},
                ]
            )
            result = json.loads(await server.dispatch_parallel(payload))
        assert field in result["error"]
        run.assert_not_called()

    @pytest.mark.asyncio
    async def test_null_timeout_seconds_treated_as_unset(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            raw = await server.dispatch_parallel(
                '[{"agent": "infra", "task": "t", "timeout_seconds": null}]'
            )
        assert json.loads(raw)[0]["success"] is True
        assert seen["timeout"] == 300  # agent default

    @pytest.mark.asyncio
    async def test_string_numeric_timeout_accepted(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            seen["timeout"] = agent_config.timeout
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(
                '[{"agent": "infra", "task": "t", "timeout_seconds": "900"}]'
            )
        assert seen["timeout"] == 900


class TestStatusPostMortemProgress:
    @pytest.mark.asyncio
    async def test_dispatch_status_keeps_progress_after_done(self, tmp_path: Path):
        """The documented post-mortem trace, asserted at the MCP tool level."""
        config = _make_config(tmp_path)

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            on_progress("Using tool: Grep")
            on_progress("Synthesizing answer")
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            await _wait_terminal(job_id)
            status = json.loads(await server.dispatch_status(job_id))
        assert status["status"] == "done"
        assert status["progress"] == ["Using tool: Grep", "Synthesizing answer"]


class TestCancelRunningJob:
    """dispatch_cancel kills a running job's subprocess when this server owns it."""

    async def test_cancel_kills_process_group_after_persisting_state(self):
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)

        class FakeProc:
            pid = 123456

            def kill(self):
                pytest.fail("Cancellation must kill the process group")

        server._owned_jobs[job.id] = False
        server._running_procs[job.id] = FakeProc()

        def kill_group(pid, sig):
            assert pid == FakeProc.pid
            assert store.get(job.id).status == "cancelled"

        with patch("agent_dispatch.runner.os.killpg", side_effect=kill_group) as kill:
            result = json.loads(await server.dispatch_cancel(job.id))
        assert result["outcome"] == "cancelled_running"
        kill.assert_called_once()

    async def test_own_job_finishing_mid_cancel_is_reported_terminal(self):
        # The unlocked cancel() saw "running"; our worker then finished and
        # left _owned_jobs before the ownership check. Must not claim the job
        # belongs to another server.
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)
        real_cancel = store.cancel

        def cancel_then_finish(job_id, **kw):
            outcome = real_cancel(job_id, **kw)
            store.finish(job_id, _ok_dispatch_result("infra"))
            return outcome

        with patch.object(store, "cancel", side_effect=cancel_then_finish):
            result = json.loads(await server.dispatch_cancel(job.id))
        assert result["outcome"] == "already_terminal"
        assert result["status"] == "done"
        assert "message" not in result

    async def test_failed_progress_writes_do_not_cost_the_result(self, tmp_path):
        config = _make_config(tmp_path)

        def fake_stream(name, task, agent_config, settings, context=None, on_progress=None, **kw):
            on_progress("working")
            return _ok_dispatch_result(name)

        store = server._get_job_store()
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake_stream),
            patch.object(store, "update_progress", side_effect=OSError(28, "No space")),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task"))["job_id"]
            job = await _wait_terminal(job_id)
        assert job.status == "done"
        assert job.result is not None and job.result.success is True

    async def test_cancel_also_stops_a_retry_registered_after_cancellation(self, tmp_path):
        config = _make_config(tmp_path)
        first_started = threading.Event()
        retry_allowed = threading.Event()
        worker_finished = threading.Event()
        killed = []

        class FakeProc:
            def __init__(self, name):
                self.name = name

            def kill(self):
                killed.append(self.name)

        def fake_stream(name, *args, on_proc, **kwargs):
            on_proc(FakeProc("first"))
            first_started.set()
            try:
                assert retry_allowed.wait(5)
                on_proc(FakeProc("retry"))
                return _ok_dispatch_result(name)
            finally:
                worker_finished.set()

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake_stream),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task"))["job_id"]
            try:
                assert await asyncio.to_thread(first_started.wait, 5)
                result = json.loads(await server.dispatch_cancel(job_id))
                assert result["outcome"] == "cancelled_running"
            finally:
                retry_allowed.set()
                assert await asyncio.to_thread(worker_finished.wait, 5)
                for _ in range(200):
                    if job_id not in server._running_procs:
                        break
                    await asyncio.sleep(0.01)
        assert job_id not in server._running_procs
        assert killed == ["first", "retry"]
        assert server._get_job_store().get(job_id).status == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_kills_running_subprocess(self, tmp_path: Path):
        config = _make_config(tmp_path)
        started = threading.Event()
        release = threading.Event()
        killed = threading.Event()

        class FakeProc:
            def kill(self):
                killed.set()
                release.set()  # the stream "dies" once killed

        def fake_stream(
            name,
            task,
            agent_config,
            settings,
            context=None,
            on_progress=None,
            *,
            on_proc=None,
            **kw,
        ):
            if on_proc is not None:
                on_proc(FakeProc())
            started.set()
            release.wait(timeout=2)
            # what dispatch_stream returns after its subprocess was killed
            return DispatchResult(
                agent=name,
                success=False,
                result="",
                error="No result received",
                error_type="cli_error",
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "long task")
            job_id = json.loads(raw)["job_id"]
            assert started.wait(timeout=2), "worker never started"

            cancel_raw = await server.dispatch_cancel(job_id)
            data = json.loads(cancel_raw)
            assert data["outcome"] == "cancelled_running"
            assert data["status"] == "cancelled"
            assert "killed" in data["message"]
            assert killed.is_set()

            # Wait for the worker thread to fully unwind (registry cleanup),
            # then confirm its trailing finish() did NOT overwrite the cancel.
            for _ in range(200):
                if job_id not in server._running_procs:
                    break
                await asyncio.sleep(0.01)
            assert job_id not in server._running_procs
            job = server._get_job_store().get(job_id)
            assert job.status == "cancelled"
            assert job.result is None

    @pytest.mark.asyncio
    async def test_registry_cleared_after_normal_completion(self, tmp_path: Path):
        config = _make_config(tmp_path)

        class FakeProc:
            def kill(self):
                pass

        def fake_stream(
            name,
            task,
            agent_config,
            settings,
            context=None,
            on_progress=None,
            *,
            on_proc=None,
            **kw,
        ):
            if on_proc is not None:
                on_proc(FakeProc())
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch_stream", side_effect=fake_stream),
        ):
            raw = await server.dispatch_async("infra", "task")
            job_id = json.loads(raw)["job_id"]
            job = await _wait_terminal(job_id)
            assert job.status == "done"
            for _ in range(200):
                if job_id not in server._running_procs:
                    break
                await asyncio.sleep(0.01)
            assert job_id not in server._running_procs

    async def test_cancel_before_spawn_is_honored_and_kills_the_late_process(self, tmp_path):
        """Owned job caught between mark_running and on_proc: still cancellable.

        Ownership used to be keyed on the Popen handle alone, so this window
        answered "not started by this server" and the job ran on, billed.
        """
        config = _make_config(tmp_path)
        entered = threading.Event()
        spawn_allowed = threading.Event()
        worker_finished = threading.Event()
        killed = []

        class FakeProc:
            returncode = None

            def poll(self):
                return None

            def kill(self):
                killed.append("late")

        def fake_stream(name, *args, on_proc, **kwargs):
            # mark_running has already run; the process does not exist yet.
            entered.set()
            try:
                assert spawn_allowed.wait(5)
                on_proc(FakeProc())
                return _ok_dispatch_result(name)
            finally:
                worker_finished.set()

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake_stream),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task"))["job_id"]
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                assert server._get_job_store().get(job_id).status == "running"
                result = json.loads(await server.dispatch_cancel(job_id))
                assert result["outcome"] == "cancelled_running"
                assert result["status"] == "cancelled"
                assert "not been spawned yet" in result["message"]
                assert killed == []  # nothing to kill yet
            finally:
                spawn_allowed.set()
                assert await asyncio.to_thread(worker_finished.wait, 5)
                for _ in range(200):
                    if job_id not in server._owned_jobs:
                        break
                    await asyncio.sleep(0.01)
        assert killed == ["late"]
        job = server._get_job_store().get(job_id)
        assert job.status == "cancelled"
        assert job.result is None  # the worker's finish() was refused
        assert job_id not in server._owned_jobs
        assert job_id not in server._running_procs

    async def test_ownership_is_claimed_before_mark_running_and_released_on_skip(
        self, tmp_path: Path
    ):
        store = server._get_job_store()
        job = store.create("infra", "task")
        seen = []

        def spy(job_id):
            seen.append(job_id in server._owned_jobs)
            return None  # refused, e.g. cancelled while queued: early return

        with (
            patch.object(store, "mark_running", side_effect=spy),
            patch.object(server.runner, "dispatch_stream") as stream,
        ):
            server._run_job(
                job.id,
                "infra",
                "task",
                AgentConfig(directory=tmp_path),
                Settings(),
                None,
                None,
                None,
                None,
                server.DispatchLimiter(1),
            )
        assert seen == [True]
        stream.assert_not_called()
        assert job.id not in server._owned_jobs

    async def test_unreadable_record_at_spawn_does_not_kill_the_process(self, tmp_path):
        """store.get() -> None can be a transient read error, not a verdict."""
        config = _make_config(tmp_path)
        store = server._get_job_store()
        real_get = store.get
        unreadable = threading.Event()
        killed = []

        class FakeProc:
            returncode = None

            def poll(self):
                return None

            def kill(self):
                killed.append(True)

        def flaky_get(job_id):
            return None if unreadable.is_set() else real_get(job_id)

        def fake_stream(name, *args, on_proc, **kwargs):
            unreadable.set()  # e.g. EMFILE while on_proc reads the record
            try:
                on_proc(FakeProc())
            finally:
                unreadable.clear()
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake_stream),
            patch.object(store, "get", side_effect=flaky_get),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task"))["job_id"]
            job = await _wait_terminal(job_id)
        assert killed == []
        assert job.status == "done"

    async def test_positively_terminal_record_at_spawn_still_kills(self, tmp_path):
        """Another server's recover_stale failed the job: the spawn is killed."""
        config = _make_config(tmp_path)
        killed = []

        class FakeProc:
            returncode = None

            def poll(self):
                return None

            def kill(self):
                killed.append(True)

        spawned = threading.Event()

        def fake_stream(name, *args, on_proc, **kwargs):
            store = server._get_job_store()
            (job,) = store.list("running")
            store.fail(job.id, "Abandoned")
            try:
                on_proc(FakeProc())
            finally:
                spawned.set()
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake_stream),
        ):
            job_id = json.loads(await server.dispatch_async("infra", "task"))["job_id"]
            # fail() makes the job terminal BEFORE on_proc runs, so waiting for
            # the terminal state alone raced the kill (seen on CI, 3.10).
            assert await asyncio.to_thread(spawned.wait, 5)
            job = await _wait_terminal(job_id)
        assert killed == [True]
        assert job.status == "failed"
        assert job.result is None

    @pytest.mark.asyncio
    async def test_cancel_running_without_registered_proc_keeps_old_behavior(
        self,
        tmp_path: Path,
    ):
        """A running job from another server instance cannot be killed."""
        store = server._get_job_store()
        job = store.create("infra", "task")
        store.mark_running(job.id)
        raw = await server.dispatch_cancel(job.id)
        data = json.loads(raw)
        assert data["outcome"] == "running"
        assert "not started by this server" in data["message"]
        assert store.get(job.id).status == "running"


class TestGroups:
    def _cfg(self, tmp_path: Path) -> DispatchConfig:
        config = _make_config(tmp_path)  # agents: infra, db, monitoring, backend
        config.groups = {
            "shop": DispatchGroup(
                description="Coordinate the shop",
                shared_context="Prod stack shop. Counter 123.",
                members=[
                    GroupMember(agent="infra", use_for="deploy"),
                    GroupMember(agent="db"),
                ],
            ),
            "blog": DispatchGroup(
                description="Blog ops",
                shared_context="Blog facts only.",
                members=[GroupMember(agent="infra")],
            ),
        }
        return config

    @pytest.mark.asyncio
    async def test_list_groups_shape(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        ctx = AsyncMock()
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.list_groups(ctx=ctx))
        shop = next(g for g in data if g["name"] == "shop")
        assert shop["shared_context_present"] is True
        assert shop["member_count"] == 2
        assert {m["agent"] for m in shop["members"]} == {"infra", "db"}
        assert any(m.get("use_for") == "deploy" for m in shop["members"])
        ctx.info.assert_awaited()

    @pytest.mark.asyncio
    async def test_list_groups_empty_config(self, tmp_path: Path):
        config = _make_config(tmp_path)  # no groups
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.list_groups())
        assert "error" in data

    @pytest.mark.asyncio
    async def test_list_groups_flags_unknown_member(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        config.groups["ghosts"] = DispatchGroup(members=[GroupMember(agent="gone")])
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.list_groups())
        ghosts = next(g for g in data if g["name"] == "ghosts")
        assert ghosts["members"][0]["unknown"] is True

    @pytest.mark.asyncio
    async def test_inspect_group(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.inspect_group("shop"))
        assert data["shared_context"] == "Prod stack shop. Counter 123."
        assert data["member_count"] == 2
        infra = next(m for m in data["members"] if m["agent"] == "infra")
        assert "directory" in infra  # known member gets enriched
        assert infra.get("use_for") == "deploy"

    @pytest.mark.asyncio
    async def test_inspect_group_unknown(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.inspect_group("nope"))
        assert "error" in data

    @pytest.mark.asyncio
    async def test_inspect_group_unknown_member_no_crash(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        config.groups["g"] = DispatchGroup(members=[GroupMember(agent="gone")])
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.inspect_group("g"))
        m = data["members"][0]
        assert m["unknown"] is True
        assert "directory" not in m  # never touched config.agents[gone]

    @pytest.mark.asyncio
    async def test_async_and_session_share_group_context_and_async_bypasses_cache(self, tmp_path):
        from mcp.shared.memory import create_connected_server_and_client_session

        config = self._cfg(tmp_path)
        group = next(iter(config.groups))
        agent = config.groups[group].members[0].agent
        result = _ok_dispatch_result(agent, session_id="s1")
        async with create_connected_server_and_client_session(server.mcp) as client:
            with (
                patch.object(server, "_get_config", return_value=config),
                patch.object(server.runner, "dispatch", return_value=result) as dispatch,
                patch.object(server.runner, "dispatch_stream", return_value=result) as stream,
            ):
                arguments = {"agent": agent, "task": "task", "context": "extra", "group": group}
                first = await client.call_tool("dispatch", arguments)
                assert not first.isError
                baseline = dispatch.call_args.args[4]
                assert baseline.index(config.groups[group].shared_context) < baseline.index("extra")

                arguments["session_id"] = "s1"
                follow_up = await client.call_tool("dispatch_session", arguments)
                assert not follow_up.isError
                assert dispatch.call_args.args[4] == baseline
                assert dispatch.call_args.kwargs["session_id"] == "s1"

                with patch.object(server, "_get_cache", side_effect=AssertionError("cache used")):
                    for _ in range(2):
                        response = await client.call_tool("dispatch_async", arguments)
                        assert not response.isError
                        job_id = json.loads(response.content[0].text)["job_id"]
                        job = await _wait_terminal(job_id)
                        assert job.context == baseline
                        assert stream.call_args.args[4] == baseline
                        assert stream.call_args.kwargs["session_id"] == "s1"
                        polled = await client.call_tool("dispatch_status", {"job_id": job_id})
                        view = json.loads(polled.content[0].text)
                        assert view["context_preview"] == " ".join(baseline[:120].splitlines())
                        assert "context" not in view
                assert stream.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool", [server.dispatch_async, server.dispatch_session, server.dispatch_stream]
    )
    @pytest.mark.parametrize(
        ("group", "message"), [("missing", "Unknown group"), ("shop", "not a member")]
    )
    async def test_async_and_session_reject_invalid_group_before_dispatch(
        self, tmp_path, tool, group, message
    ):
        config = self._cfg(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch") as dispatch,
            patch.object(server.runner, "dispatch_stream") as stream,
        ):
            raw = await tool("monitoring", "task", group=group)
        assert message in json.loads(raw)["error"]
        assert server._get_job_store().list() == []
        dispatch.assert_not_called()
        stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_stream_injects_group_shared_context(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        group = next(iter(config.groups))
        agent = config.groups[group].members[0].agent
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(
                server.runner, "dispatch_stream", return_value=_ok_dispatch_result(agent)
            ) as stream,
        ):
            raw = await server.dispatch_stream(agent, "task", context="extra", group=group)
        assert json.loads(raw)["success"] is True
        context = stream.call_args.args[4]
        assert context.index(config.groups[group].shared_context) < context.index("extra")

    @pytest.mark.asyncio
    async def test_session_refuses_a_session_held_by_an_async_job(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        agent = config.groups[next(iter(config.groups))].members[0].agent
        store = server._get_job_store()
        held = store.mark_running(store.create(agent, "long", resume_session_id="s1").id)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch") as dispatch,
        ):
            data = json.loads(await server.dispatch_session(agent, "more", session_id="s1"))
            assert data["active_job_id"] == held.id
            assert f'dispatch_wait(job_id="{held.id}")' in data["error"]
            dispatch.assert_not_called()

            # Another session, a new session, and the same one once the job
            # is done all go through.
            dispatch.return_value = _ok_dispatch_result(agent, session_id="s2")
            for sid in ("s2", ""):
                assert "error" not in json.loads(
                    await server.dispatch_session(agent, "t", session_id=sid)
                )
            store.finish(held.id, _ok_dispatch_result(agent))
            assert "error" not in json.loads(
                await server.dispatch_session(agent, "t", session_id="s1")
            )
        assert dispatch.call_count == 3

    @pytest.mark.asyncio
    async def test_session_resume_survives_an_unusable_jobs_dir(self, tmp_path: Path, monkeypatch):
        # No async job can hold a session when the jobs dir is unusable, so a
        # synchronous resume (also the timeout-recovery path) must still run.
        blocker = tmp_path / "file"
        blocker.write_text("x")
        monkeypatch.setenv("AGENT_DISPATCH_JOBS_DIR", str(blocker / "jobs"))
        monkeypatch.setattr(server, "_job_store", None, raising=False)
        config = self._cfg(tmp_path)
        agent = config.groups[next(iter(config.groups))].members[0].agent
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(
                server.runner, "dispatch", return_value=_ok_dispatch_result(agent, session_id="s1")
            ) as dispatch,
        ):
            data = json.loads(await server.dispatch_session(agent, "more", session_id="s1"))
        assert "error" not in data
        dispatch.assert_called_once()

    @pytest.mark.asyncio
    async def test_mcp_async_session_and_wait_schemas_match_instructions(self):
        tools = {
            tool.name: tool.inputSchema["properties"] for tool in await server.mcp.list_tools()
        }
        assert {"group", "session_id", "return_ref"} <= tools["dispatch_async"].keys()
        assert "group" in tools["dispatch_session"]
        assert "timeout_seconds" in tools["dispatch_wait"]
        assert "group" in tools["dispatch_stream"]
        assert {"session_id", "return_ref"}.isdisjoint(tools["dispatch_stream"])
        assert "dispatch_stream, dispatch_async" in server.mcp.instructions
        assert "does not check" not in server.mcp.instructions
        instructions = server.mcp.instructions
        assert "dispatch_wait(job_id, timeout_seconds" in instructions
        assert "dispatch_async(agent, task, group" in instructions
        assert "dispatch_session(agent, task, session_id?, group" in instructions
        assert "active_job_id" in instructions

    @pytest.mark.asyncio
    async def test_dispatch_group_injects_shared_context(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        captured = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            captured["context"] = context
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "deploy now", context="urgent", group="shop")

        assert "Prod stack shop" in captured["context"]
        assert "urgent" in captured["context"]

    @pytest.mark.asyncio
    async def test_dispatch_group_non_member_rejected(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.dispatch("monitoring", "x", group="shop"))
        assert "error" in data
        assert "not a member" in data["error"]

    @pytest.mark.asyncio
    async def test_dispatch_unknown_group_rejected(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            data = json.loads(await server.dispatch("infra", "x", group="ghost"))
        assert "error" in data

    @pytest.mark.asyncio
    async def test_dispatch_no_group_context_unchanged(self, tmp_path: Path):
        """group='' must leave context byte-identical to today (None when empty)."""
        config = self._cfg(tmp_path)
        captured = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            captured["context"] = context
            return _ok_dispatch_result(name)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "x")
        assert captured["context"] is None

    @pytest.mark.asyncio
    async def test_dispatch_groups_no_cache_collision(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(context)
            return _ok_dispatch_result(name, text=context or "")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            r_shop = json.loads(await server.dispatch("infra", "same", group="shop"))
            r_blog = json.loads(await server.dispatch("infra", "same", group="blog"))
            r_shop2 = json.loads(await server.dispatch("infra", "same", group="shop"))

        # Different shared_context => different effective context => no collision.
        assert r_shop["result"] != r_blog["result"]
        assert "Prod stack shop" in r_shop["result"]
        assert "Blog facts" in r_blog["result"]
        # Identical (agent, task, group) => cache hit, runner not called a 3rd time.
        assert r_shop2.get("cached") is True
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_parallel_group_membership_validated_up_front(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(name)
            return _ok_dispatch_result(name)

        dispatches = json.dumps(
            [
                {"agent": "infra", "task": "t1", "group": "shop"},
                {"agent": "monitoring", "task": "t2", "group": "shop"},  # not a member
            ]
        )
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            data = json.loads(await server.dispatch_parallel(dispatches))
        # One bad item rejects the whole call BEFORE any dispatch runs.
        assert "error" in data
        assert calls == []

    @pytest.mark.asyncio
    async def test_parallel_group_injects_context(self, tmp_path: Path):
        config = self._cfg(tmp_path)
        captured = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            captured.append(context)
            return _ok_dispatch_result(name)

        dispatches = json.dumps([{"agent": "infra", "task": "t", "group": "shop"}])
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(dispatches)
        assert any("Prod stack shop" in (c or "") for c in captured)

    @pytest.mark.asyncio
    async def test_parallel_group_cache_roundtrip(self, tmp_path: Path):
        """A per-item group dispatch must store AND re-fetch under the same
        effective_context — guards dispatch_parallel's cache.get/cache.put
        sites against a silent store-under-merged / fetch-under-raw miss."""
        config = self._cfg(tmp_path)
        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(context)
            return _ok_dispatch_result(name, text=context or "")

        item = json.dumps([{"agent": "infra", "task": "same", "group": "shop"}])
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            first = json.loads(await server.dispatch_parallel(item))
            second = json.loads(await server.dispatch_parallel(item))

        # Second identical group dispatch is served from cache, not re-run.
        assert first[0].get("cached") is None
        assert second[0]["cached"] is True
        assert "Prod stack shop" in second[0]["result"]
        assert len(calls) == 1  # runner invoked once; the 2nd was a cache hit

    @pytest.mark.asyncio
    async def test_group_tools_handle_unreadable_member(self, tmp_path: Path):
        """An OSError on a member's is_dir() degrades only that member to
        'UNREADABLE'; later members still appear and the tools still return
        JSON (no early-return, no crash)."""
        config = self._cfg(tmp_path)  # shop members order: [infra, db]
        bad_dir = config.agents["infra"].directory
        original_is_dir = Path.is_dir

        def selective_is_dir(self):
            if self == bad_dir:
                raise PermissionError("denied")
            return original_is_dir(self)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(Path, "is_dir", selective_is_dir),
        ):
            listed = json.loads(await server.list_groups())
            inspected = json.loads(await server.inspect_group("shop"))

        shop = next(g for g in listed if g["name"] == "shop")
        by_agent = {m["agent"]: m for m in shop["members"]}
        assert by_agent["infra"]["healthy"] == "UNREADABLE"
        assert by_agent["db"]["healthy"] is True  # member after the bad one survives

        imembers = {m["agent"]: m for m in inspected["members"]}
        assert imembers["infra"]["healthy"] == "UNREADABLE"
        assert imembers["db"]["healthy"] is True


class TestBrokenConfigSurface:
    """A malformed agents.yaml must come back as the documented error envelope.

    Before this, _get_config() raised straight through every tool — including
    the read-only ones an agent would reach for to diagnose the problem.
    """

    @pytest.fixture()
    def broken_config(self, tmp_path: Path, monkeypatch):
        cfg = tmp_path / "agents.yaml"
        cfg.write_text("agents:\n  bad:\n    directory: 123\n")
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        return cfg

    @pytest.mark.asyncio
    async def test_list_agents_returns_error_envelope(self, broken_config):
        data = json.loads(await server.list_agents(ctx=None))
        assert "could not be loaded" in data["error"]
        assert "hint" in data

    @pytest.mark.asyncio
    async def test_dispatch_returns_error_envelope(self, broken_config):
        data = json.loads(await server.dispatch("infra", "task", ctx=None))
        assert "could not be loaded" in data["error"]

    @pytest.mark.asyncio
    async def test_invalid_yaml_returns_error_envelope(self, tmp_path: Path, monkeypatch):
        cfg = tmp_path / "agents.yaml"
        cfg.write_text("agents: [unclosed\n")
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        data = json.loads(await server.list_groups(ctx=None))
        assert "could not be loaded" in data["error"]

    @pytest.mark.asyncio
    async def test_tools_are_still_registered(self):
        # functools.wraps must keep the signature FastMCP introspects intact.
        tools = await server.mcp.list_tools()
        assert len(tools) == 22
        assert {"list_agents", "dispatch", "update_agent", "usage_stats"} <= {t.name for t in tools}


class TestReturnRefOnCacheHit:
    @pytest.mark.asyncio
    async def test_cache_hit_still_returns_a_ref(self, tmp_path: Path):
        config = _make_config(tmp_path)
        big_text = "Y" * 5000
        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(name)
            return DispatchResult(agent=name, success=True, result=big_text)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            first = json.loads(
                await server.dispatch("infra", "audit", return_ref=True, summary_chars=50)
            )
            second = json.loads(
                await server.dispatch("infra", "audit", return_ref=True, summary_chars=50)
            )

        assert len(calls) == 1  # second call was served from cache
        assert second.get("cached") is True
        # The whole point of return_ref is to keep the big text OUT of the
        # response — a cache hit must not inline it.
        assert "ref" in second
        assert second["size"] == 5000
        assert len(second["summary"]) == 50
        assert second["ref"] != first["ref"]

        with patch.object(server, "_get_config", return_value=config):
            fetched = json.loads(await server.fetch_result(second["ref"]))
        assert fetched["result"] == big_text


class TestConfigMutationInvalidatesCache:
    @pytest.mark.parametrize("surface", ["single", "parallel"])
    async def test_external_config_edits_refresh_only_affected_agent(
        self,
        tmp_path,
        monkeypatch,
        surface,
    ):
        from agent_dispatch.config import save_config

        config = _make_config(tmp_path)
        config_file = tmp_path / "agents.yaml"
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(config_file))
        save_config(config, config_file)

        async def dispatch(name):
            if surface == "single":
                return json.loads(await server.dispatch(name, "task"))
            result = json.loads(
                await server.dispatch_parallel(
                    json.dumps([{"agent": name, "task": "task"}]),
                )
            )
            return result[0]

        def fake_dispatch(name, task, agent, settings, *args, **kwargs):
            return _ok_dispatch_result(name, agent.instructions or "original")

        with patch.object(server.runner, "dispatch", side_effect=fake_dispatch) as runner:
            await dispatch("infra")
            await dispatch("db")
            assert (await dispatch("infra"))["cached"] is True
            # Simulate an edit by the CLI or another server process.
            config.agents["infra"].instructions = "new instructions"
            save_config(config, config_file)
            assert (await dispatch("db"))["cached"] is True
            updated = await dispatch("infra")
            assert updated.get("cached") is None
            assert updated["result"] == "new instructions"
            assert runner.call_count == 3

            config.settings.dispatch_protocol = False
            save_config(config, config_file)
            assert (await dispatch("infra")).get("cached") is None
            assert (await dispatch("db")).get("cached") is None
            assert runner.call_count == 5

    async def test_old_dispatch_cannot_repopulate_cache_after_config_edit(self, tmp_path):
        old_config = _make_config(tmp_path)
        new_config = old_config.model_copy(deep=True)
        new_config.agents["infra"].instructions = "new"
        started = threading.Event()
        release = threading.Event()

        def fake_dispatch(name, task, agent, *args, **kwargs):
            if not agent.instructions:
                started.set()
                assert release.wait(5)
            return _ok_dispatch_result(name, agent.instructions or "old")

        with (
            patch.object(server, "_get_config", return_value=old_config) as get_config,
            patch.object(server.runner, "dispatch", side_effect=fake_dispatch),
        ):
            old = asyncio.create_task(server.dispatch("infra", "task"))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                get_config.return_value = new_config
                assert json.loads(await server.dispatch("infra", "task"))["result"] == "new"
            finally:
                release.set()
                await old
            cached = json.loads(await server.dispatch("infra", "task"))
        assert cached["result"] == "new"
        assert cached["cached"] is True

    @pytest.mark.asyncio
    async def test_update_agent_drops_that_agents_cached_results(self, tmp_path: Path):
        config = _make_config(tmp_path)
        from agent_dispatch.config import save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)
        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(name)
            return DispatchResult(agent=name, success=True, result=f"run {len(calls)}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "task")
            cached = json.loads(await server.dispatch("infra", "task"))
            assert cached.get("cached") is True
            assert len(calls) == 1

        # Repointing / re-permissioning the agent invalidates its answers: the
        # cache key knows the NAME, not the directory or permission set.
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            await server.update_agent("infra", disallowed_tools="Bash")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            fresh = json.loads(await server.dispatch("infra", "task"))
        assert fresh.get("cached") is None
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_other_agents_keep_their_cache(self, tmp_path: Path):
        config = _make_config(tmp_path)
        from agent_dispatch.config import save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(agent=name, success=True, result="ok")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("db", "task")

        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            await server.update_agent("infra", timeout=600)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            still_cached = json.loads(await server.dispatch("db", "task"))
        assert still_cached.get("cached") is True


class TestTimeoutValidationAtToolBoundary:
    @pytest.mark.asyncio
    async def test_update_agent_rejects_negative_timeout(self, tmp_path: Path):
        config = _make_config(tmp_path)
        from agent_dispatch.config import load_config, save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            data = json.loads(await server.update_agent("infra", timeout=-5))
            assert "timeout" in data["error"]
            # A negative timeout reaches subprocess.run() and bricks the agent.
            assert load_config(cfg_file).agents["infra"].timeout != -5

    @pytest.mark.asyncio
    async def test_add_agent_rejects_negative_timeout(self, tmp_path: Path):
        cfg_file = tmp_path / "agents.yaml"
        project = tmp_path / "proj"
        project.mkdir()
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            data = json.loads(await server.add_agent("new", str(project), timeout=-1))
        assert "timeout" in data["error"]
        assert not cfg_file.exists()

    @pytest.mark.asyncio
    async def test_zero_timeout_still_means_unchanged(self, tmp_path: Path):
        config = _make_config(tmp_path)
        from agent_dispatch.config import load_config, save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            data = json.loads(await server.update_agent("infra", timeout=0, description="d"))
        assert data["fields"] == ["description"]
        assert load_config(cfg_file).agents["infra"].timeout == 300


class TestParallelItemTypeValidation:
    @pytest.mark.asyncio
    async def test_non_string_agent_returns_error_envelope(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            # An unhashable value would raise TypeError out of `name in config.agents`.
            raw = await server.dispatch_parallel(json.dumps([{"agent": ["infra"], "task": "t"}]))
        data = json.loads(raw)
        assert "must be strings" in data["error"]

    @pytest.mark.asyncio
    async def test_non_string_task_returns_error_envelope(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with patch.object(server, "_get_config", return_value=config):
            raw = await server.dispatch_parallel(json.dumps([{"agent": "infra", "task": 42}]))
        assert "must be strings" in json.loads(raw)["error"]


class TestAggregationWithRefItems:
    @pytest.mark.asyncio
    async def test_aggregator_receives_the_summary_not_an_empty_body(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen_context = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            if name == "backend":  # the aggregator
                seen_context["ctx"] = context
                return DispatchResult(agent=name, success=True, result="summary")
            return DispatchResult(agent=name, success=True, result="A" * 3000)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(
                json.dumps(
                    [{"agent": "infra", "task": "audit", "return_ref": True, "summary_chars": 40}]
                ),
                aggregate="backend",
            )

        ctx = seen_context["ctx"]
        # A ref payload has no "result" key — without the summary fallback the
        # aggregator was paid to synthesize an empty section.
        assert "AAAA" in ctx
        assert "preview of 3000 chars" in ctx


class TestBudgetValidationAtToolBoundary:
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    async def test_nonfinite_budget_never_changes_config(self, tmp_path, monkeypatch, value):
        from agent_dispatch.config import save_config

        config_file = tmp_path / "agents.yaml"
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(config_file))
        save_config(_make_config(tmp_path), config_file)
        before = config_file.read_bytes()
        added = json.loads(await server.add_agent("new", str(tmp_path), max_budget_usd=value))
        assert "finite" in added["error"]
        assert config_file.read_bytes() == before
        updated = json.loads(await server.update_agent("infra", max_budget_usd=value))
        assert "finite" in updated["error"]
        assert config_file.read_bytes() == before

    @pytest.mark.asyncio
    async def test_add_agent_rejects_negative_budget(self, tmp_path: Path):
        # AgentConfig.max_budget_usd is ge=0 — without a boundary check this
        # escaped as a raw pydantic ValidationError instead of an envelope.
        cfg_file = tmp_path / "agents.yaml"
        project = tmp_path / "proj"
        project.mkdir()
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            data = json.loads(await server.add_agent("new", str(project), max_budget_usd=-1))
        assert "max_budget_usd" in data["error"]
        assert not cfg_file.exists()

    @pytest.mark.asyncio
    async def test_add_agent_accepts_zero_budget(self, tmp_path: Path):
        cfg_file = tmp_path / "agents.yaml"
        project = tmp_path / "proj"
        project.mkdir()
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            data = json.loads(await server.add_agent("new", str(project), max_budget_usd=0))
        assert data["added"] == "new"


class TestUpdateAgentLockDiscipline:
    @pytest.mark.asyncio
    async def test_no_await_inside_the_config_lock(self, tmp_path: Path):
        """Every tool coroutine shares one event-loop thread and ProcessLock's
        inner guard is a per-thread RLock: suspending inside the critical
        section lets a second update re-enter it and lose one of the two edits.
        """
        import ast
        import inspect
        import textwrap

        for tool in (server.update_agent, server.add_agent, server.remove_agent):
            fn = inspect.unwrap(tool)
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            for node in ast.walk(tree):
                if not isinstance(node, ast.With):
                    continue
                is_config_lock = any(
                    isinstance(item.context_expr, ast.Call)
                    and getattr(item.context_expr.func, "id", "") == "config_lock"
                    for item in node.items
                )
                if not is_config_lock:
                    continue
                awaits = [n for n in ast.walk(node) if isinstance(n, (ast.Await, ast.AsyncFor))]
                assert not awaits, f"{fn.__name__} suspends inside config_lock()"

        assert not inspect.iscoroutinefunction(server._apply_agent_updates)

    @pytest.mark.asyncio
    async def test_permission_warning_still_reaches_the_caller(self, tmp_path: Path):
        config = _make_config(tmp_path)
        config.settings.mcp_can_raise_permissions = True
        from agent_dispatch.config import save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)
        ctx = AsyncMock()
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            await server.update_agent("infra", permission_mode="typoMode", ctx=ctx)
        messages = [c.args[0] for c in ctx.info.call_args_list]
        assert any("Unknown permission_mode" in m for m in messages)

    @pytest.mark.asyncio
    async def test_concurrent_updates_both_land(self, tmp_path: Path):
        config = _make_config(tmp_path)
        from agent_dispatch.config import load_config, save_config

        cfg_file = tmp_path / "agents.yaml"
        save_config(config, cfg_file)
        with patch.dict("os.environ", {"AGENT_DISPATCH_CONFIG": str(cfg_file)}):
            await asyncio.gather(
                server.update_agent("infra", description="from-A", ctx=AsyncMock()),
                server.update_agent("db", description="from-B", ctx=AsyncMock()),
            )
        saved = load_config(cfg_file)
        assert saved.agents["infra"].description == "from-A"
        assert saved.agents["db"].description == "from-B"


class TestNonUtf8Config:
    """UnicodeDecodeError is a ValueError, not an OSError — it slipped past every
    handler and crashed all 21 tools (and `doctor`, the diagnosis command)."""

    @pytest.fixture()
    def cp1251_config(self, tmp_path: Path, monkeypatch):
        cfg = tmp_path / "agents.yaml"
        cfg.write_bytes(
            'agents:\n  infra:\n    directory: /tmp\n    description: "Инфраструктура"\n'.encode(
                "cp1251"
            )
        )
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        return cfg

    @pytest.mark.asyncio
    async def test_list_agents_returns_error_envelope(self, cp1251_config):
        data = json.loads(await server.list_agents(ctx=None))
        assert "could not be loaded" in data["error"]

    @pytest.mark.asyncio
    async def test_dispatch_returns_error_envelope(self, cp1251_config):
        data = json.loads(await server.dispatch("infra", "task", ctx=None))
        assert "could not be loaded" in data["error"]


class TestWriteFailureEnvelope:
    """The load half of the contract was fixed first; a failed *write* (full
    disk, read-only volume) escaped the same tools as a raw OSError."""

    @pytest.mark.asyncio
    async def test_add_agent_reports_io_failure_as_json(self, tmp_path: Path, monkeypatch):
        project = tmp_path / "proj"
        project.mkdir()
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        boom = OSError(28, "No space left on device")
        with patch.object(server, "save_config", side_effect=boom):
            raw = await server.add_agent("new", str(project))
        data = json.loads(raw)
        assert "I/O" in data["error"]
        assert "No space left" in data["error"]
        assert "hint" in data

    @pytest.mark.asyncio
    async def test_update_agent_reports_io_failure_as_json(self, tmp_path: Path, monkeypatch):
        config = _make_config(tmp_path)
        from agent_dispatch.config import save_config as real_save

        cfg = tmp_path / "agents.yaml"
        real_save(config, cfg)
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        with patch.object(server, "save_config", side_effect=OSError("read-only file system")):
            data = json.loads(await server.update_agent("infra", description="x"))
        assert "I/O" in data["error"]


class TestJobToolsIoGuard:
    """The six job tools never load config, so @_config_guard was not applied —
    leaving their I/O failures escaping raw."""

    @pytest.mark.asyncio
    async def test_unusable_jobs_dir_returns_envelope(self, tmp_path: Path, monkeypatch):
        blocked = tmp_path / "blocked"
        blocked.write_text("this is a file, not a directory")
        monkeypatch.setenv("AGENT_DISPATCH_JOBS_DIR", str(blocked / "jobs"))
        server._job_store = None
        data = json.loads(await server.dispatch_jobs())
        assert "I/O" in data["error"]
        assert "hint" in data

    @pytest.mark.asyncio
    async def test_all_job_tools_are_guarded(self):
        import inspect

        for name in (
            "dispatch_status",
            "dispatch_wait",
            "dispatch_cancel",
            "dispatch_jobs",
            "fetch_result",
            "dispatch_gc",
        ):
            fn = getattr(server, name)
            src = inspect.getsource(inspect.unwrap(fn))
            assert hasattr(fn, "__wrapped__"), f"{name} is not wrapped by a guard"
            assert src  # sanity


class TestAddAgentBadDirectory:
    @pytest.mark.asyncio
    async def test_unresolvable_home_returns_envelope(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        # expanduser raises RuntimeError for an unknown user — not a
        # directory-missing error, and it used to escape the tool.
        data = json.loads(await server.add_agent("z", "~nonexistentuser12345/proj"))
        assert "Invalid directory" in data["error"]


class TestNonAsciiIsNotEscaped:
    """Tool responses must carry non-ASCII text raw, not as \\uXXXX escapes.

    json.dumps defaults to ensure_ascii=True, which triples the byte size of
    Cyrillic (and any other non-Latin) text and tokenizes far worse. The stdio
    transport serializes the JSON-RPC envelope with pydantic's
    model_dump_json, which emits raw UTF-8, so nothing downstream needs the
    escaping — it was pure caller-context waste.
    """

    @pytest.mark.asyncio
    async def test_list_agents_keeps_cyrillic_raw(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        proj = tmp_path / "proj"
        proj.mkdir()
        cfg = DispatchConfig(
            agents={"ru": AgentConfig(directory=proj, description="Диагностика приложения")}
        )
        with patch.object(server, "_get_config", return_value=cfg):
            out = await server.list_agents(ctx=AsyncMock())
        assert "Диагностика приложения" in out
        assert "\\u0414" not in out
        assert json.loads(out)[0]["description"] == "Диагностика приложения"

    @pytest.mark.asyncio
    async def test_group_listing_keeps_cyrillic_raw(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        proj = tmp_path / "proj"
        proj.mkdir()
        cfg = DispatchConfig(
            agents={"infra": AgentConfig(directory=proj)},
            groups={
                "news": DispatchGroup(
                    description="Диагностика инцидента",
                    shared_context="Стек basty",
                    members=[GroupMember(agent="infra", use_for="логи сервисов")],
                )
            },
        )
        with patch.object(server, "_get_config", return_value=cfg):
            listing = await server.list_groups(ctx=AsyncMock())
            detail = await server.inspect_group("news", ctx=AsyncMock())
        assert "Диагностика инцидента" in listing
        assert "логи сервисов" in listing
        assert "\\u" not in listing
        assert "Стек basty" in detail
        assert "\\u" not in detail

    @pytest.mark.asyncio
    async def test_error_envelopes_keep_cyrillic_raw(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        cfg = DispatchConfig(agents={})
        with patch.object(server, "_get_config", return_value=cfg):
            out = await server.dispatch("неизвестный", "task")
        assert "неизвестный" in out
        assert "\\u" not in out

    @pytest.mark.asyncio
    async def test_lone_surrogate_still_produces_an_encodable_response(self, tmp_path: Path):
        """Dropping ensure_ascii must not make an unencodable payload crash the transport.

        An agent that prints a literal \\udXXX escape in its JSON output is
        ASCII on the wire, but _parse_structured_response's json.loads turns it
        into a lone surrogate. That lands in parsed_result and is emitted here.
        Unescaped, it raises UnicodeEncodeError inside the stdio TextIOWrapper —
        after the tool returned, where no guard can turn it into an envelope.
        """
        surrogate = json.loads('"\\ud800"')
        out = server._dumps({"parsed_result": surrogate, "note": "Диагностика"}, indent=2)
        out.encode("utf-8")  # must not raise
        assert json.loads(out)["parsed_result"] == surrogate

    def test_plain_payloads_stay_unescaped(self):
        """The fallback must only trigger for genuinely unencodable payloads."""
        assert "Диагностика" in server._dumps({"a": "Диагностика"})
        assert "\\u" not in server._dumps({"a": "Диагностика"})


class TestStartupMaintenance:
    """Job records used to accumulate forever: dispatch_gc was manual-only.

    Every async dispatch AND every return_ref dispatch writes a job file, and
    JobStore.list() — used by dispatch_jobs and by stale-job recovery on every
    server start — parses all of them.
    """

    def _old_terminal_job(self, age_days: float):
        store = server._get_job_store()
        job = store.create("infra", "old task")
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        stale = store.get(job.id)
        stale.completed_at = time.time() - age_days * 86400
        store._write(stale)
        return store, job

    def test_purges_terminal_jobs_past_retention(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        store, job = self._old_terminal_job(age_days=40)
        cfg = DispatchConfig(settings=Settings(job_retention_days=30))
        with patch.object(server, "_get_config", return_value=cfg):
            server._startup_maintenance()
        assert store.get(job.id) is None

    def test_keeps_jobs_inside_retention(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        store, job = self._old_terminal_job(age_days=5)
        cfg = DispatchConfig(settings=Settings(job_retention_days=30))
        with patch.object(server, "_get_config", return_value=cfg):
            server._startup_maintenance()
        assert store.get(job.id) is not None

    def test_retention_zero_disables_the_sweep(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        store, job = self._old_terminal_job(age_days=400)
        cfg = DispatchConfig(settings=Settings(job_retention_days=0))
        with patch.object(server, "_get_config", return_value=cfg):
            server._startup_maintenance()
        assert store.get(job.id) is not None

    def test_pending_and_running_jobs_are_never_purged(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        store = server._get_job_store()
        pending = store.create("infra", "queued")
        cfg = DispatchConfig(settings=Settings(job_retention_days=1))
        with patch.object(server, "_get_config", return_value=cfg):
            server._startup_maintenance()
        assert store.get(pending.id) is not None

    def test_sweep_is_off_by_default(self, tmp_path: Path, monkeypatch):
        """Job records are the user's history — never delete without opt-in."""
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        assert Settings().job_retention_days == 0
        store, job = self._old_terminal_job(age_days=400)
        with patch.object(server, "_get_config", return_value=DispatchConfig()):
            server._startup_maintenance()
        assert store.get(job.id) is not None

    def test_unreadable_config_never_deletes(self, tmp_path: Path, monkeypatch):
        """An unreadable config must not be guessed into a retention policy."""
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        store, job = self._old_terminal_job(age_days=400)
        with patch.object(server, "_get_config", side_effect=server.ConfigLoadError("broken")):
            server._startup_maintenance()
        assert store.get(job.id) is not None

    def test_survives_an_unusable_jobs_directory(self, tmp_path: Path, monkeypatch):
        """Startup must never be blocked by a jobs-directory problem."""
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "agents.yaml"))
        with patch.object(server, "_get_job_store", side_effect=OSError("read-only fs")):
            server._startup_maintenance()  # must not raise


class TestSemaphoreOutlivesCancellation:
    """max_concurrency must bound live subprocesses, not live coroutines.

    Cancelling a coroutine does not stop the thread behind asyncio.to_thread,
    so `async with sem:` handed the slot away while the claude subprocess was
    still running and still being billed.
    """

    @pytest.mark.asyncio
    async def test_cancelled_dispatch_keeps_its_slot_until_the_worker_ends(self, tmp_path: Path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        release = threading.Event()
        started = threading.Event()
        calls: list[str] = []

        def fake(name, task, agent_cfg, settings, context=None, session_id=None, **kw):
            calls.append(task)
            started.set()
            release.wait(5)
            return DispatchResult(agent=name, success=True, result="ok")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            first = asyncio.ensure_future(server.dispatch("infra", "blocking"))
            await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)

            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            # The worker thread is still inside `fake`. The slot must still be
            # taken, so a second dispatch cannot start a second subprocess.
            second = asyncio.ensure_future(server.dispatch("infra", "queued"))
            done, _pending = await asyncio.wait({second}, timeout=0.3)
            assert not done, "second dispatch got the slot while the first worker was still live"
            assert calls == ["blocking"]

            release.set()
            await asyncio.wait_for(second, timeout=5)
            assert calls == ["blocking", "queued"]

    @pytest.mark.asyncio
    async def test_cancelled_stream_keeps_slot_until_worker_ends(self, tmp_path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        started = threading.Event()
        release = threading.Event()
        calls = []

        def fake(name, task, *args, **kwargs):
            calls.append(task)
            started.set()
            release.wait(5)
            return DispatchResult(agent=name, success=True, result="ok")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            first = asyncio.create_task(server.dispatch_stream("infra", "stream"))
            second = None
            try:
                assert await asyncio.to_thread(started.wait, 3)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(server.dispatch("infra", "queued"))
                await asyncio.sleep(0.15)
                assert calls == ["stream"]
            finally:
                release.set()
                await asyncio.gather(first, *([second] if second else []), return_exceptions=True)
            assert calls == ["stream", "queued"]


class TestSharedProcessLimit:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("first_path", ["dispatch", "dispatch_stream", "dispatch_async"])
    @pytest.mark.parametrize("second_path", ["dispatch", "dispatch_stream", "dispatch_async"])
    async def test_all_paths_share_one_limit(self, tmp_path, first_path, second_path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        started = threading.Event()
        release = threading.Event()
        calls = []

        def fake(name, task, *args, **kwargs):
            calls.append(task)
            started.set()
            release.wait(5)
            return DispatchResult(agent=name, success=True, result="ok")

        async def run(path, task):
            result = await getattr(server, path)("infra", task)
            if path == "dispatch_async":
                await _wait_terminal(json.loads(result)["job_id"])

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
            patch.object(server.runner, "dispatch_stream", side_effect=fake),
        ):
            first = asyncio.create_task(run(first_path, "first"))
            second = None
            try:
                assert await asyncio.to_thread(started.wait, 3)
                second = asyncio.create_task(run(second_path, "second"))
                await asyncio.sleep(0.15)
                assert calls == ["first"]
            finally:
                release.set()
                await asyncio.wait_for(
                    asyncio.gather(first, *([second] if second else [])),
                    timeout=5,
                )
            assert calls == ["first", "second"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("old_limit,new_limit", [(1, 2), (2, 1)])
    async def test_resizing_keeps_existing_reservations(self, tmp_path, old_limit, new_limit):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = old_limit
        release = threading.Event()
        calls = []

        def fake(name, task, *args, **kwargs):
            calls.append(task)
            release.wait(5)
            return DispatchResult(agent=name, success=True, result="ok")

        async def wait_for_calls(count):
            for _ in range(300):
                if len(calls) >= count:
                    return
                await asyncio.sleep(0.01)
            pytest.fail(f"Only {len(calls)} workers started; expected {count}")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            tasks = [
                asyncio.create_task(server.dispatch("infra", str(i))) for i in range(old_limit)
            ]
            try:
                await wait_for_calls(old_limit)
                config.settings.max_concurrency = new_limit
                tasks.extend(
                    asyncio.create_task(server.dispatch("infra", f"new-{i}")) for i in range(2)
                )
                expected = max(old_limit, new_limit)
                await wait_for_calls(expected)
                await asyncio.sleep(0.15)
                assert len(calls) == expected
            finally:
                release.set()
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)

    @pytest.mark.asyncio
    async def test_cancelled_waiter_never_launches_a_process(self, tmp_path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        limiter = server._get_dispatch_limiter(config)
        await limiter.acquire_async()
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch") as dispatch,
        ):
            task = asyncio.create_task(server.dispatch("infra", "cancel before starting"))
            try:
                await asyncio.sleep(0.1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                limiter.release()
            await asyncio.sleep(0.1)
            dispatch.assert_not_called()
            await asyncio.wait_for(limiter.acquire_async(), timeout=1)
            limiter.release()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["dispatch", "dispatch_stream"])
    async def test_worker_exception_releases_slot(self, tmp_path, path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, path, side_effect=RuntimeError("worker failed")),
        ):
            with pytest.raises(RuntimeError, match="worker failed"):
                await getattr(server, path)("infra", "task")
            limiter = server._get_dispatch_limiter(config)
            await asyncio.wait_for(limiter.acquire_async(), timeout=1)
            limiter.release()


class TestConfigWriteFailureIsAnEnvelope:
    """A config that cannot be *rendered* must not escape as a traceback.

    `_get_config` wraps read-side YAML errors into ConfigLoadError, but
    `save_config` -> `yaml.dump` raises RepresenterError (a yaml.YAMLError):
    neither an OSError nor a ConfigLoadError, so it slipped past both arms of
    the guard on add/update/remove_agent.
    """

    @pytest.mark.asyncio
    async def test_update_agent_returns_an_envelope(self, tmp_path: Path, monkeypatch):
        import yaml

        cfg = tmp_path / "agents.yaml"
        proj = tmp_path / "proj"
        proj.mkdir()
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        assert json.loads(await server.add_agent("infra", str(proj), description="d"))["added"]

        def boom(*_a, **_kw):
            raise yaml.representer.RepresenterError("cannot represent object")

        with patch.object(yaml, "dump", side_effect=boom):
            out = await server.update_agent("infra", description="new")
        data = json.loads(out)  # must be JSON, not a traceback
        assert "could not write" in data["error"]
        assert "previous config is intact" in data["hint"]

    @pytest.mark.asyncio
    async def test_the_previous_config_really_survives(self, tmp_path: Path, monkeypatch):
        import yaml

        cfg = tmp_path / "agents.yaml"
        proj = tmp_path / "proj"
        proj.mkdir()
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(cfg))
        await server.add_agent("infra", str(proj), description="original")

        def boom(*_a, **_kw):
            raise yaml.representer.RepresenterError("nope")

        with patch.object(yaml, "dump", side_effect=boom):
            await server.update_agent("infra", description="new")
        # No half-written file, no lost agent, and no stray temp file.
        from agent_dispatch.config import load_config

        assert load_config(cfg).agents["infra"].description == "original"
        assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# Dispatch protocol surface: instructions + outcome
# ---------------------------------------------------------------------------


class TestInstructionsAndOutcome:
    @pytest.mark.asyncio
    async def test_add_update_clear_and_inspect_instructions(self, tmp_path: Path, monkeypatch):
        from agent_dispatch.config import load_config

        config_file = tmp_path / "agents.yaml"
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(config_file))
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()

        added = json.loads(
            await server.add_agent(
                "proj", str(agent_dir), description="t", instructions="  Read-only.  "
            )
        )
        assert added["instructions"] == "Read-only."
        assert load_config(config_file).agents["proj"].instructions == "Read-only."
        assert (
            json.loads(await server.inspect_agent("proj", preview_lines=0))["instructions"]
            == "Read-only."
        )

        updated = json.loads(await server.update_agent("proj", instructions="Be terse."))
        assert updated["fields"] == ["instructions"]
        assert load_config(config_file).agents["proj"].instructions == "Be terse."

        json.loads(await server.update_agent("proj", instructions="NONE"))
        assert load_config(config_file).agents["proj"].instructions == ""
        assert "instructions" not in json.loads(await server.inspect_agent("proj", preview_lines=0))

    @pytest.mark.asyncio
    async def test_inspect_shows_startup_trims_only_when_set(self, tmp_path: Path):
        plain = AgentConfig(directory=tmp_path)
        lean = AgentConfig(directory=tmp_path, skills=False, strict_mcp=True)
        config = DispatchConfig(agents={"plain": plain, "lean": lean})
        with patch.object(server, "_get_config", return_value=config):
            shown_plain = json.loads(await server.inspect_agent("plain", preview_lines=0))
            shown_lean = json.loads(await server.inspect_agent("lean", preview_lines=0))
        assert "skills" not in shown_plain and "strict_mcp" not in shown_plain
        assert shown_lean["skills"] is False and shown_lean["strict_mcp"] is True

    async def test_update_instructions_invalidates_cache(self, tmp_path: Path, monkeypatch):
        config_file = tmp_path / "agents.yaml"
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(config_file))
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        await server.add_agent("proj", str(agent_dir), description="t")

        calls = []

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            calls.append(agent_config.instructions)
            return _ok_dispatch_result(name, "answer")

        with patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch):
            await server.dispatch("proj", "task")
            assert json.loads(await server.dispatch("proj", "task"))["cached"] is True
            # New standing orders change what the agent is told → the cached
            # answer under the old orders must not be served.
            await server.update_agent("proj", instructions="Answer in French.")
            data = json.loads(await server.dispatch("proj", "task"))
        assert "cached" not in data
        assert calls == ["", "Answer in French."]

    @pytest.mark.asyncio
    async def test_outcome_and_hint_ride_the_dispatch_and_ref_payloads(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(
                agent=name, success=True, result="half", outcome="partial", hint="resume it"
            )

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            full = json.loads(await server.dispatch("infra", "t"))
            ref = json.loads(await server.dispatch("infra", "t2", return_ref=True))
        assert full["outcome"] == "partial" and full["hint"] == "resume it"
        assert ref["outcome"] == "partial" and ref["hint"] == "resume it"
        assert "result" not in ref

    @pytest.mark.asyncio
    async def test_unfinished_outcome_is_not_served_from_cache(self, tmp_path: Path):
        config = _make_config(tmp_path)
        n = 0

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            nonlocal n
            n += 1
            return DispatchResult(agent=name, success=True, result="half", outcome="blocked")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "t")
            data = json.loads(await server.dispatch("infra", "t"))
        assert n == 2 and "cached" not in data

    @pytest.mark.asyncio
    async def test_aggregator_is_told_which_members_did_not_finish(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen: dict[str, str] = {}

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            if name == "monitoring":
                seen["context"] = context
                return _ok_dispatch_result(name, "synth")
            outcome = "blocked" if name == "db" else "done"
            return DispatchResult(agent=name, success=True, result=f"r-{name}", outcome=outcome)

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            dispatches = json.dumps([{"agent": "infra", "task": "c"}, {"agent": "db", "task": "c"}])
            await server.dispatch_parallel(dispatches, aggregate="monitoring")
        assert "## Agent: infra [OK]" in seen["context"]
        assert "## Agent: db [OK, agent reports BLOCKED]" in seen["context"]

    @pytest.mark.asyncio
    async def test_dispatch_jobs_summary_carries_outcome(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return DispatchResult(agent=name, success=True, result="x", outcome="partial")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "t", return_ref=True)
            jobs = json.loads(await server.dispatch_jobs())
        assert jobs[0]["outcome"] == "partial"


# ---------------------------------------------------------------------------
# Usage journal surface: cache hits, measured timings in discovery
# ---------------------------------------------------------------------------


class TestUsageSurface:
    @pytest.mark.asyncio
    async def test_a_cache_hit_is_journalled_as_cached(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            # The real runner journals its own call; the fake stands in for it,
            # so only the server's cache-hit record should appear here.
            return _ok_dispatch_result(name, "answer")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "task", caller="taylor")
            assert json.loads(await server.dispatch("infra", "task", caller="taylor"))["cached"]

        entries = usage.load()
        assert len(entries) == 1
        assert entries[0] == {
            **entries[0],
            "agent": "infra",
            "ok": True,
            "cached": True,
            "caller": "taylor",
        }

    @pytest.mark.asyncio
    async def test_parallel_cache_hits_are_journalled_too(self, tmp_path: Path):
        config = _make_config(tmp_path)

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name, "answer")

        dispatches = json.dumps([{"agent": "infra", "task": "t"}])
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch_parallel(dispatches)
            await server.dispatch_parallel(dispatches)
        assert [e.get("cached") for e in usage.load()] == [True]

    @pytest.mark.asyncio
    async def test_usage_log_false_records_no_cache_hits(self, tmp_path: Path):
        config = _make_config(tmp_path)
        config.settings.usage_log = False

        def fake_dispatch(name, task, agent_config, settings, context=None, **kw):
            return _ok_dispatch_result(name, "answer")

        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
        ):
            await server.dispatch("infra", "task")
            await server.dispatch("infra", "task")
        assert usage.load() == []

    @pytest.mark.asyncio
    async def test_inspect_agent_reports_measured_timing_and_cost(self, tmp_path: Path):
        config = _make_config(tmp_path)
        for _ in range(4):
            usage.record("infra", ok=True, duration_ms=90_000, cost_usd=0.4, outcome="done")
        with patch.object(server, "_get_config", return_value=config):
            info = json.loads(await server.inspect_agent("infra", preview_lines=0))
        assert info["typical"] == {
            "dispatches": 4,
            "median_seconds": 90.0,
            "p90_seconds": 90.0,
            "median_cost_usd": 0.4,
            "outcomes": {"done": 4},
        }

    @pytest.mark.asyncio
    async def test_list_agents_carries_a_trimmed_profile(self, tmp_path: Path):
        config = _make_config(tmp_path)
        for _ in range(4):
            usage.record("infra", ok=True, duration_ms=30_000, cost_usd=0.1, outcome="done")
        with patch.object(server, "_get_config", return_value=config):
            agents = json.loads(await server.list_agents(ctx=AsyncMock()))
        by_name = {a["name"]: a for a in agents}
        # The listing pays for every byte: numbers a caller acts on, no histogram.
        assert by_name["infra"]["typical"] == {
            "median_seconds": 30.0,
            "p90_seconds": 30.0,
            "median_cost_usd": 0.1,
        }
        assert "typical" not in by_name["db"]  # no history, no claim

    @pytest.mark.asyncio
    async def test_thin_history_produces_no_typical_block(self, tmp_path: Path):
        config = _make_config(tmp_path)
        usage.record("infra", ok=True, duration_ms=30_000)
        with patch.object(server, "_get_config", return_value=config):
            info = json.loads(await server.inspect_agent("infra", preview_lines=0))
            agents = json.loads(await server.list_agents(ctx=AsyncMock()))
        assert "typical" not in info
        assert all("typical" not in a for a in agents)

    @pytest.mark.asyncio
    async def test_discovery_survives_a_corrupt_journal(self, tmp_path: Path):
        config = _make_config(tmp_path)
        usage.journal_path().write_text("}} not json\n", encoding="utf-8")
        with patch.object(server, "_get_config", return_value=config):
            agents = json.loads(await server.list_agents(ctx=AsyncMock()))
            info = json.loads(await server.inspect_agent("infra", preview_lines=0))
        assert len(agents) == 4
        assert info["name"] == "infra"


class TestLoneSurrogateAnswers:
    """An agent that hand-escapes an emoji as a lone ``\\udXXX`` in a JSON answer
    used to make the tool raise PydanticSerializationError instead of answering,
    and an async job lose its paid result in finish(). Real runner, fake CLI."""

    ANSWER = '{"icon": "\\ud83d"}'

    def _completed(self, *args, **kwargs):
        import subprocess

        stdout = json.dumps({"type": "result", "is_error": False, "result": self.ANSWER})
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")

    async def test_dispatch_and_return_ref_answer(self, tmp_path):
        config = _make_config(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch("agent_dispatch.runner.shutil.which", return_value="/usr/bin/claude"),
            patch("agent_dispatch.runner._run_captured", side_effect=self._completed),
        ):
            plain = json.loads(await server.dispatch("infra", "t", response_format="json"))
            ref = json.loads(
                await server.dispatch("db", "t", response_format="json", return_ref=True)
            )
        assert plain["success"] is True
        assert plain["parsed_result"] == {"icon": "�"}
        assert ref["success"] is True and ref["ref"]
        full = json.loads(await server.fetch_result(ref["ref"]))
        assert full["parsed_result"] == {"icon": "�"}


# ---------------------------------------------------------------------------
# Session continuation through every entry point, and results nobody awaited
# ---------------------------------------------------------------------------


class _BlockingRunner:
    """A runner.dispatch stand-in that blocks until released; records its calls."""

    def __init__(self, result: DispatchResult | None = None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple[str, str | None]] = []
        self.result = result

    def __call__(self, name, task, agent_config, settings, context=None, *args, **kw):
        self.calls.append((task, kw.get("session_id")))
        self.started.set()
        assert self.release.wait(5)
        return self.result or _ok_dispatch_result(name, f"answer to {task}", session_id="s1")

    async def wait_started(self) -> None:
        assert await asyncio.to_thread(self.started.wait, 5)


async def _saved_jobs(count: int) -> list:
    """Wait for *count* job records written off the event loop."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        jobs = server._get_job_store().list()
        if len(jobs) >= count:
            return jobs
        await asyncio.sleep(0.01)
    raise AssertionError(f"expected {count} saved jobs, got {server._get_job_store().list()}")


async def _cancel(task: asyncio.Future) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


class TestSessionIdEverywhere:
    @pytest.mark.asyncio
    async def test_dispatch_continues_the_session_and_skips_the_cache(self, tmp_path: Path):
        config = _make_config(tmp_path)
        result = _ok_dispatch_result("infra", "fresh", session_id="s1")
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", return_value=result) as run,
        ):
            await server.dispatch("infra", "same task")  # fills the cache
            for _ in range(2):
                data = json.loads(await server.dispatch("infra", "same task", session_id="s1"))
                assert "cached" not in data
        assert [c.kwargs.get("session_id") for c in run.call_args_list] == [None, "s1", "s1"]

    @pytest.mark.asyncio
    async def test_parallel_items_continue_their_sessions(self, tmp_path: Path):
        config = _make_config(tmp_path)
        seen = {}

        def fake(name, task, agent_config, settings, context=None, session_id=None, **kw):
            seen[name] = session_id
            return _ok_dispatch_result(name)

        items = [
            {"agent": "infra", "task": "t", "session_id": "s1"},
            {"agent": "db", "task": "t", "session_id": ""},
            {"agent": "backend", "task": "t", "session_id": None},
        ]
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            data = json.loads(await server.dispatch_parallel(json.dumps(items)))
        assert all(d["success"] for d in data)
        assert seen == {"infra": "s1", "db": None, "backend": None}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ([{"agent": "db", "task": "t", "sesion_id": "x"}], "unknown keys: sesion_id"),
            ([{"agent": "db", "task": "t", "session_id": 5}], "session_id must be a string"),
            ([{"agent": "db", "task": "t", "session_id": False}], "session_id must be a string"),
            ([{"agent": "db", "task": "t", "session_id": "--x"}], "starts with '-'"),
            ([{"agent": "db", "task": "t", "context": {"k": 1}}], "context must be a string"),
            ([{"agent": "db", "task": "t \udc80"}], "invalid Unicode"),
            ([{"agent": "db", "task": "t", "session_id": "s1"}], "repeats session_id s1"),
        ],
    )
    async def test_one_bad_parallel_item_rejects_the_call(self, tmp_path, extra, message):
        config = _make_config(tmp_path)
        items = [{"agent": "infra", "task": "t", "session_id": "s1"}, *extra]
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch") as run,
        ):
            data = json.loads(await server.dispatch_parallel(json.dumps(items)))
        assert message in data["error"]
        run.assert_not_called()

    @pytest.mark.asyncio
    async def test_repeated_parallel_follow_up_is_never_served_from_cache(self, tmp_path: Path):
        config = _make_config(tmp_path)
        item = json.dumps([{"agent": "infra", "task": "more", "session_id": "s1"}])
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(
                server.runner, "dispatch", return_value=_ok_dispatch_result("infra")
            ) as run,
        ):
            for _ in range(2):
                await server.dispatch_parallel(item)
        assert run.call_count == 2

    @pytest.mark.asyncio
    async def test_parallel_with_a_session_held_by_a_job_spends_nothing(self, tmp_path: Path):
        config = _make_config(tmp_path)
        store = server._get_job_store()
        held = store.mark_running(store.create("infra", "long", resume_session_id="s1").id)
        items = [{"agent": "db", "task": "t"}, {"agent": "infra", "task": "t", "session_id": "s1"}]
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch") as run,
        ):
            data = json.loads(await server.dispatch_parallel(json.dumps(items)))
        assert data["active_job_id"] == held.id
        run.assert_not_called()


class TestSyncSessionReservation:
    @pytest.mark.asyncio
    async def test_running_turn_blocks_every_other_turn_even_after_cancel(self, tmp_path: Path):
        config = _make_config(tmp_path)
        run = _BlockingRunner()
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=run),
            patch.object(server.runner, "dispatch_stream") as stream,
        ):
            first = asyncio.ensure_future(server.dispatch_session("infra", "one", session_id="s1"))
            await run.wait_started()
            await _cancel(first)  # the worker, and so the reservation, lives on
            item = json.dumps([{"agent": "infra", "task": "x", "session_id": "s1"}])
            for refused in (
                await server.dispatch_session("infra", "two", session_id="s1"),
                await server.dispatch("infra", "two", session_id="s1"),
                await server.dispatch_async("infra", "two", session_id="s1"),
                await server.dispatch_parallel(item),
            ):
                data = json.loads(refused)
                assert "already has a turn running" in data["error"]
                assert "active_job_id" not in data
            stream.assert_not_called()
            assert run.calls == [("one", "s1")]

            run.release.set()
            await _saved_jobs(1)
            # The worker saves the result first and gives up the session after that.
            deadline = time.monotonic() + 5
            while server._sync_sessions and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            data = json.loads(await server.dispatch_session("infra", "three", session_id="s1"))
        assert data["success"] is True
        assert not server._sync_sessions

    @pytest.mark.asyncio
    async def test_cancel_in_the_queue_releases_the_session(self, tmp_path: Path):
        config = _make_config(tmp_path)
        config.settings.max_concurrency = 1
        run = _BlockingRunner()
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=run),
        ):
            blocker = asyncio.ensure_future(server.dispatch("db", "blocker"))
            await run.wait_started()
            queued = asyncio.ensure_future(server.dispatch_session("infra", "q", session_id="s1"))
            while server._dispatch_limiter is None or not server._dispatch_limiter._waiters:
                await asyncio.sleep(0.01)
            assert server._sync_sessions == {"s1"}
            await _cancel(queued)
            assert not server._sync_sessions
            run.release.set()
            await blocker
        assert run.calls == [("blocker", None)]
        assert server._get_job_store().list() == []  # nothing ran, nothing to save

    @pytest.mark.asyncio
    async def test_job_scan_stays_off_the_event_loop(self):
        threads = []
        with patch.object(
            server,
            "_find_session_holder",
            side_effect=lambda _sid: threads.append(threading.get_ident()),
        ):
            await server._reserve_session("s1")
        assert threads and threading.get_ident() not in threads

    @pytest.mark.asyncio
    async def test_failed_worker_releases_the_session(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=ValueError("boom")),
            pytest.raises(ValueError, match="boom"),
        ):
            await server.dispatch_session("infra", "t", session_id="s1")
        assert not server._sync_sessions


class TestAbandonedResults:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", ["dispatch", "dispatch_session", "dispatch_stream"])
    async def test_result_of_a_cancelled_call_is_saved(self, tmp_path: Path, tool: str):
        config = _make_config(tmp_path)
        run = _BlockingRunner()
        target = "dispatch_stream" if tool == "dispatch_stream" else "dispatch"
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, target, side_effect=run),
        ):
            call = asyncio.ensure_future(
                getattr(server, tool)("infra", "work", context="ctx", caller="me", goal="g")
            )
            await run.wait_started()
            await _cancel(call)
            assert server._get_job_store().list() == []
            run.release.set()
            (job,) = await _saved_jobs(1)
        assert (job.status, job.task, job.context) == ("done", "work", "ctx")
        assert (job.caller, job.goal) == ("me", "g")
        assert "went away" in job.progress[0]
        fetched = json.loads(await server.fetch_result(job.id))
        assert fetched["result"] == "answer to work"
        assert fetched["session_id"] == "s1"

    @pytest.mark.asyncio
    async def test_a_delivered_result_leaves_no_record(self, tmp_path: Path):
        config = _make_config(tmp_path)
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", return_value=_ok_dispatch_result("infra")),
        ):
            await server.dispatch("infra", "t")
            await server.dispatch_parallel('[{"agent": "infra", "task": "u"}]')
        assert server._get_job_store().list() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("session_id", [None, "s9"])
    async def test_a_failure_is_saved_only_when_it_can_be_resumed(self, tmp_path, session_id):
        failed = DispatchResult(
            agent="infra",
            success=False,
            result="",
            error="timed out",
            error_type="timeout",
            session_id=session_id,
        )
        server._persist_abandoned(failed, "infra", "t", None, None, None)
        jobs = server._get_job_store().list()
        assert [j.result.session_id for j in jobs] == ([session_id] if session_id else [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("aggregate", ["", "monitoring"])
    async def test_cancelled_parallel_saves_finished_and_running_items(self, tmp_path, aggregate):
        config = _make_config(tmp_path)
        release, blocked = threading.Event(), threading.Event()
        blocking = aggregate or "db"

        def fake(name, task, *args, **kw):
            if name == blocking:
                blocked.set()
                assert release.wait(5)
            return _ok_dispatch_result(name, f"from {name}")

        items = json.dumps([{"agent": "infra", "task": "t"}, {"agent": "db", "task": "t"}])
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            call = asyncio.ensure_future(server.dispatch_parallel(items, aggregate=aggregate))
            assert await asyncio.to_thread(blocked.wait, 5)
            await asyncio.sleep(0.1)  # let the fast item's coroutine finish
            await _cancel(call)
            release.set()
            expected = {"infra", "db"} | ({aggregate} if aggregate else set())
            jobs = await _saved_jobs(len(expected))
            await asyncio.sleep(0.05)
        assert len(server._get_job_store().list()) == len(expected)  # each exactly once
        assert {j.agent: j.result.result for j in jobs} == {a: f"from {a}" for a in expected}


    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", ["info", "aggregator"])
    async def test_parallel_interrupted_before_aggregation_saves_every_item(self, tmp_path, where):
        config = _make_config(tmp_path)

        def fake(name, *args, **kw):
            if name == "monitoring":
                raise RuntimeError("no thread")
            return _ok_dispatch_result(name)

        async def info(message):
            if where == "info" and message.startswith("Aggregating"):
                raise ConnectionError("client is gone")

        ctx = AsyncMock()
        ctx.info.side_effect = info
        items = json.dumps(
            [{"agent": "infra", "task": "t"}, {"agent": "db", "task": "t", "return_ref": True}]
        )
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            try:
                await server.dispatch_parallel(items, aggregate="monitoring", ctx=ctx)
            except RuntimeError:
                pass
            jobs = await _saved_jobs(2)
            await asyncio.sleep(0.05)
        # The return_ref item was on disk already and is not saved again.
        assert sorted(j.agent for j in server._get_job_store().list()) == ["db", "infra"]
        assert len(jobs) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("during", ["turn", "info"])
    async def test_interrupted_dialogue_saves_every_paid_turn(self, tmp_path, during):
        config = _make_config(tmp_path)
        release, third = threading.Event(), threading.Event()
        turns = []

        def fake(name, task, *args, **kw):
            turns.append(name)
            number = len(turns)
            if number == 3:
                third.set()
                assert release.wait(5)
            return _ok_dispatch_result(name, f"turn {number}", session_id=f"s-{name}")

        reached = asyncio.Event()

        async def info(message):
            if during == "info" and message.startswith("[round 1] infra"):
                reached.set()
                await asyncio.sleep(30)

        ctx = AsyncMock()
        ctx.info.side_effect = info
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=fake),
        ):
            call = asyncio.ensure_future(server.dispatch_dialogue("infra", "db", "topic", ctx=ctx))
            if during == "turn":
                assert await asyncio.to_thread(third.wait, 5)
            else:
                await asyncio.wait_for(reached.wait(), 5)
            await _cancel(call)
            release.set()
            expected = 3 if during == "turn" else 2
            jobs = await _saved_jobs(expected)
        assert {j.result.result for j in jobs} == {f"turn {n + 1}" for n in range(expected)}

    @pytest.mark.asyncio
    async def test_stream_saves_when_the_client_is_gone(self, tmp_path):
        config = _make_config(tmp_path)

        def fake(name, task, cfg, settings, context, on_progress, **kw):
            on_progress("step")
            return _ok_dispatch_result(name, "paid")

        ctx = AsyncMock()
        ctx.info.side_effect = [None, RuntimeError("stream closed")]
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch_stream", side_effect=fake),
            pytest.raises(RuntimeError, match="stream closed"),
        ):
            await server.dispatch_stream("infra", "t", ctx=ctx)
        (job,) = await _saved_jobs(1)
        assert job.result.result == "paid"

    @pytest.mark.asyncio
    async def test_saving_stays_off_the_event_loop_and_never_raises(self, tmp_path):
        threads = []

        class BrokenStore:
            def create_completed(self, *args, **kw):
                threads.append(threading.get_ident())
                raise ValueError("cannot save")

        held = server._HeldResults()
        request = ("infra", "t", None, None, None)
        held.hand_over(_ok_dispatch_result("infra"), request)
        with patch.object(server, "_get_job_store", return_value=BrokenStore()):
            held.abandon()
            await asyncio.to_thread(held.hand_over, _ok_dispatch_result("infra"), request)
            while len(threads) < 2:
                await asyncio.sleep(0.01)
        assert threading.get_ident() not in threads

    def test_result_survives_loop_shutdown(self, tmp_path):
        # asyncio.run cancels the future around the worker but joins its thread:
        # the paid result must still be written on the way out.
        config = _make_config(tmp_path)
        run = _BlockingRunner()

        async def session():
            call = asyncio.ensure_future(server.dispatch("infra", "work"))
            await run.wait_started()
            await _cancel(call)
            threading.Timer(0.2, run.release.set).start()

        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(server.runner, "dispatch", side_effect=run),
        ):
            asyncio.run(session())
        (job,) = server._get_job_store().list()
        assert job.result.result == "answer to work"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parallel", [False, True])
    async def test_unwritable_store_returns_the_paid_answer_inline(self, tmp_path, parallel):
        config = _make_config(tmp_path)
        store = server._get_job_store()
        with (
            patch.object(server, "_get_config", return_value=config),
            patch.object(
                server.runner,
                "dispatch",
                return_value=_ok_dispatch_result("infra", "paid", session_id="s1"),
            ),
            patch.object(store, "create_completed", side_effect=OSError(28, "No space left")),
        ):
            if parallel:
                item = {"agent": "infra", "task": "t", "return_ref": True}
                (data,) = json.loads(await server.dispatch_parallel(json.dumps([item])))
            else:
                data = json.loads(await server.dispatch("infra", "t", return_ref=True))
        assert (data["success"], data["result"], data["session_id"]) == (True, "paid", "s1")
        assert "No space left" in data["hint"]
        assert "ref" not in data

    @pytest.mark.skipif(
        tuple(int(n) for n in version("mcp").split(".")[:2]) < (1, 27),
        reason="older mcp does not cancel a running call when the client disconnects",
    )
    @pytest.mark.parametrize("delay", [0.0, 0.5])
    def test_result_survives_a_client_that_closes_the_connection(self, tmp_path, delay):
        # A real server process over real pipes. *delay* slows the save itself:
        # the interpreter must wait for the write before it exits.
        (tmp_path / "infra").mkdir()
        config = tmp_path / "agents.yaml"
        config.write_text(f"agents:\n  infra:\n    directory: {tmp_path / 'infra'}\n")
        script = tmp_path / "serve.py"
        script.write_text(
            "import sys, time\n"
            "from agent_dispatch import server\n"
            "from agent_dispatch.models import DispatchResult\n"
            "def fake(name, *args, **kw):\n"
            "    print('STARTED', file=sys.stderr, flush=True)\n"
            f"    time.sleep({0 if delay else 1})\n"
            "    return DispatchResult(agent=name, success=True, result='PAID', session_id='s')\n"
            "server.runner.dispatch = fake\n"
            "save = server._persist_abandoned\n"
            "def slow(*args):\n"
            f"    time.sleep({delay})\n"
            "    save(*args)\n"
            "server._persist_abandoned = slow\n"
            "real = server._dispatch_guarded\n"
            "async def lingering(*args, **kw):\n"
            "    result = await real(*args, **kw)\n"
            f"    await __import__('asyncio').sleep({5 if delay else 0})\n"
            "    return result\n"
            "server._dispatch_guarded = lingering\n"
            "server.main()\n"
        )
        env = {
            **os.environ,
            "PYTHONPATH": str(Path(server.__file__).parents[1]),
            "AGENT_DISPATCH_CONFIG": str(config),
            "AGENT_DISPATCH_JOBS_DIR": str(tmp_path / "jobs"),
            "AGENT_DISPATCH_USAGE_LOG": str(tmp_path / "usage.jsonl"),
        }
        proc = subprocess.Popen(
            [sys.executable, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        def send(**message):
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            proc.stdin.flush()

        try:
            client = {"name": "t", "version": "1"}
            send(
                id=1,
                method="initialize",
                params={"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": client},
            )
            proc.stdout.readline()
            send(method="notifications/initialized")
            arguments = {"agent": "infra", "task": "t"}
            send(id=2, method="tools/call", params={"name": "dispatch", "arguments": arguments})
            while "STARTED" not in (line := proc.stderr.readline()):
                assert line, "server exited before the dispatch started"
            time.sleep(0.3)
            proc.stdin.close()
            proc.wait(15)
        finally:
            proc.kill()
            proc.stdout.close()
            proc.stderr.close()
        (path,) = (tmp_path / "jobs").glob("*.json")
        assert json.loads(path.read_text())["result"]["result"] == "PAID"

    def test_every_tool_that_awaits_a_dispatch_keeps_results(self):
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(server))
        awaiting = {}
        for node in tree.body:
            if isinstance(node, ast.AsyncFunctionDef) and node.decorator_list:
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                if names & {"_dispatch_guarded", "_start_guarded"}:
                    awaiting[node.name] = "_keeps_results" in names
        assert len(awaiting) == 5
        assert all(awaiting.values()), awaiting


class TestProgressReports:
    """Claude Code aborts a call after 30 minutes without a progress notification."""

    WAITING = {
        "dispatch": {"agent": "infra", "task": "t"},
        "dispatch_session": {"agent": "infra", "task": "t"},
        "dispatch_parallel": {"dispatches": '[{"agent": "infra", "task": "t"}]'},
        "dispatch_stream": {"agent": "infra", "task": "t"},
        "dispatch_dialogue": {"requester": "infra", "responder": "db", "topic": "t"},
        "dispatch_wait": {},
    }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", WAITING)
    async def test_a_waiting_call_reports_progress(self, tool, tmp_path, monkeypatch):
        from mcp.server.session import ServerSession
        from mcp.shared.memory import create_connected_server_and_client_session

        monkeypatch.setattr(server, "_PROGRESS_INTERVAL", 0.05)
        arguments = dict(self.WAITING[tool])
        store = server._get_job_store()
        if tool == "dispatch_wait":
            job = store.create("infra", "t")
            store.mark_running(job.id)
            arguments = {"job_id": job.id, "timeout_seconds": 10}

        # Recorded on the server's side: the client drops its callback together
        # with the response, so it cannot see a notification that comes later.
        sent = []
        two_sent = threading.Event()
        send = ServerSession.send_progress_notification

        async def recorded(session, progress_token, progress, *args, **kw):
            await send(session, progress_token, progress, *args, **kw)
            sent.append(progress)
            if len(sent) == 2:
                two_sent.set()
                if tool == "dispatch_wait":
                    store.finish(job.id, _ok_dispatch_result("infra", "PAID"))

        monkeypatch.setattr(ServerSession, "send_progress_notification", recorded)

        def slow(name, *args, **kw):
            two_sent.wait(10)
            return _ok_dispatch_result(name, "PAID [RESOLVED]")

        async def on_progress(progress, total, message):
            pass  # having a callback makes the client send a progressToken

        with (
            patch.object(server, "_get_config", return_value=_make_config(tmp_path)),
            patch.object(server.runner, "dispatch", side_effect=slow),
            patch.object(server.runner, "dispatch_stream", side_effect=slow),
        ):
            async with create_connected_server_and_client_session(server.mcp._mcp_server) as client:
                answer = await client.call_tool(tool, arguments, progress_callback=on_progress)
                during = len(sent)
                await asyncio.sleep(0.3)
        assert not answer.isError
        assert "PAID" in answer.content[0].text
        assert during >= 2
        assert sent == sorted(set(sent)), "progress must increase"
        assert len(sent) == during, "progress after the response"

    @pytest.mark.asyncio
    async def test_a_failing_report_does_not_cost_the_result(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_PROGRESS_INTERVAL", 0.01)
        ctx = AsyncMock()
        ctx.report_progress.side_effect = RuntimeError("client is gone")

        def slow(name, *args, **kw):
            time.sleep(0.1)
            return _ok_dispatch_result(name, "PAID")

        with (
            patch.object(server, "_get_config", return_value=_make_config(tmp_path)),
            patch.object(server.runner, "dispatch", side_effect=slow),
        ):
            data = json.loads(await server.dispatch("infra", "t", ctx=ctx))
        assert data["result"] == "PAID"
        assert ctx.report_progress.await_count == 1


class TestWaitPayload:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("update", "complete"),
        [
            ({"outcome": "done"}, True),
            ({}, True),
            ({"outcome": "partial"}, False),
            ({"outcome": "blocked"}, False),
            ({"denied_tools": ["Bash"]}, False),
            ({"budget_exceeded": True}, False),
        ],
    )
    async def test_wait_drops_the_trace_only_beside_a_complete_answer(self, update, complete):
        store = server._get_job_store()
        job = store.create("infra", "the task", context="c", caller="me", goal="g")
        store.mark_running(job.id)
        store.update_progress(job.id, ["Using tool: Bash"])
        result = _ok_dispatch_result("infra", "answer").model_copy(update=update)
        store.finish(job.id, result)

        waited = json.loads(await server.dispatch_wait(job.id))
        status = json.loads(await server.dispatch_status(job.id))
        assert status["progress"] == ["Using tool: Bash"]
        assert waited["result"] == status["result"]
        assert waited["task_preview"] == "the task"
        dropped = set(status) - set(waited)
        assert dropped == (set(server._ANSWERED_JOB_NOISE) if complete else set())


class TestPlainTextResults:
    @pytest.mark.asyncio
    async def test_client_gets_one_unwrapped_copy(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server.mcp._mcp_server) as client:
            tools = (await client.list_tools()).tools
            response = await client.call_tool("cache_stats", {})
        assert len(tools) == 22
        assert [t.name for t in tools if t.outputSchema is not None] == []
        assert response.structuredContent is None
        assert isinstance(json.loads(response.content[0].text), dict)


@pytest.mark.parametrize("text", ["{", '[{"task": ' + "[" * 200_000, "[" + "9" * 5000])
async def test_parallel_answers_unreadable_json_with_an_error(text):
    assert "Invalid JSON" in json.loads(await server.dispatch_parallel(text))["error"]


class TestPermissionsAreNotRaisedOverMcp:
    """A session can narrow an agent's permissions; widening them is the user's."""

    @staticmethod
    def _config(tmp_path: Path, monkeypatch, settings: dict | None = None, **agent) -> Path:
        path = tmp_path / "agents.yaml"
        data = {"agents": {"infra": {"directory": str(tmp_path), **agent}}}
        path.write_text(yaml.safe_dump({**data, "settings": settings or {}}))
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(path))
        return path

    ONLY_BASH = {"allowed_tools": ["Bash"], "permission_mode": "default"}

    @pytest.mark.parametrize(
        ("agent", "settings", "change", "field"),
        [
            ({}, {}, {"permission_mode": "bypassPermissions"}, "permission_mode"),
            ({"permission_mode": "plan"}, {}, {"permission_mode": "default"}, "permission_mode"),
            ({"permission_mode": "plan"}, {}, {"permission_mode": "none"}, "permission_mode"),
            ({}, {}, {"permission_mode": "acceptEdits"}, "permission_mode"),
            # One value, but two rules to the CLI.
            (ONLY_BASH, {}, {"allowed_tools": "Bash(x) Write"}, "allowed_tools"),
            (ONLY_BASH, {}, {"allowed_tools": "Bash() Write"}, "allowed_tools"),
            (ONLY_BASH, {}, {"allowed_tools": "Bash(x)Write"}, "allowed_tools"),
            (ONLY_BASH, {}, {"allowed_tools": "Bash(x) B(y)"}, "allowed_tools"),
            (ONLY_BASH, {}, {"allowed_tools": "Bash(x\n) Write"}, "allowed_tools"),
            (ONLY_BASH, {}, {"allowed_tools": "Bash(x"}, "allowed_tools"),
            # Unset: Claude Code's own settings decide, and they may say "plan"
            # or "bypassPermissions".
            ({}, {}, {"permission_mode": "default"}, "permission_mode"),
            ({"permission_mode": "default"}, {}, {"permission_mode": "none"}, "permission_mode"),
            (
                {},
                {"default_disallowed_tools": ["Write"]},
                {"disallowed_tools": ","},
                "disallowed_tools",
            ),
            ({"permission_mode": "a"}, {}, {"permission_mode": "b"}, "permission_mode"),
            # Plan mode can let a classifier approve shell commands that these deny.
            ({}, {}, {"permission_mode": "plan"}, "permission_mode"),
            ({"permission_mode": "default"}, {}, {"permission_mode": "plan"}, "permission_mode"),
            ({"permission_mode": "dontAsk"}, {}, {"permission_mode": "plan"}, "permission_mode"),
            ({"permission_mode": "auto"}, {}, {"permission_mode": "plan"}, "permission_mode"),
            # "auto" holds back a bare "Bash" rule, and a hook can approve in "default".
            ({"permission_mode": "auto"}, {}, {"permission_mode": "default"}, "permission_mode"),
            ({"permission_mode": "dontAsk"}, {}, {"permission_mode": "default"}, "permission_mode"),
            # An allow rule with "!" limits the ones before it.
            (
                {"allowed_tools": ["Edit(*.txt)", "Edit(!a.txt)"]},
                {},
                {"allowed_tools": "Edit(*.txt)"},
                "allowed_tools",
            ),
            (
                {"allowed_tools": ["Edit(*.txt)", "Edit(!a.txt)"]},
                {},
                {"allowed_tools": "Edit(!a.txt),Edit(*.txt)"},
                "allowed_tools",
            ),
            # For the same reason a rule for one command is wider there, or may be.
            ({"allowed_tools": ["Bash"]}, {}, {"allowed_tools": "Bash(curl *)"}, "allowed_tools"),
            (
                {"allowed_tools": ["Bash"], "permission_mode": "auto"},
                {},
                {"allowed_tools": "Bash(curl *)"},
                "allowed_tools",
            ),
            (
                {"allowed_tools": ["Bash"]},
                {"default_permission_mode": "plan"},
                {"allowed_tools": "Bash(curl *)"},
                "allowed_tools",
            ),
            # A "!" deny rule cancels the ones before it.
            (
                {"disallowed_tools": ["Read(*.env)"]},
                {},
                {"disallowed_tools": "Read(*.env),Read(!.env)"},
                "disallowed_tools",
            ),
            (
                {"disallowed_tools": ["Read(*.env)"]},
                {},
                {"disallowed_tools": "Read(*.env),Grep Read(!.env)"},
                "disallowed_tools",
            ),
            (
                {"disallowed_tools": ["Read(!a.env)", "Read(*.env)"]},
                {},
                {"disallowed_tools": "Read(*.env),Read(!a.env)"},
                "disallowed_tools",
            ),
            (
                {},
                {"default_disallowed_tools": ["Read(*.env)"]},
                {"disallowed_tools": "Read(*.env),Read(!*.env)"},
                "disallowed_tools",
            ),
            # With a path these reach more tools than their own name does.
            (
                {"disallowed_tools": ["Edit(//etc/**)"]},
                {},
                {"disallowed_tools": "Edit"},
                "disallowed_tools",
            ),
            (
                {"disallowed_tools": ["Read(./.env)"]},
                {},
                {"disallowed_tools": "Read"},
                "disallowed_tools",
            ),
            (
                {"disallowed_tools": ["WebFetch(domain:claude.ai)"]},
                {},
                {"disallowed_tools": "WebFetch"},
                "disallowed_tools",
            ),
            ({"allowed_tools": ["Edit"]}, {}, {"allowed_tools": "Edit(//**)"}, "allowed_tools"),
            ({"allowed_tools": ["Read"]}, {}, {"allowed_tools": "Read(//**)"}, "allowed_tools"),
            (
                {"permission_mode": "plan"},
                {"default_permission_mode": "bypassPermissions"},
                {"permission_mode": "none"},
                "permission_mode",
            ),
            ({"allowed_tools": ["Read"]}, {}, {"allowed_tools": "Read,Bash"}, "allowed_tools"),
            (
                {"allowed_tools": ["Bash(git log:*)"]},
                {},
                {"allowed_tools": "Bash"},
                "allowed_tools",
            ),
            (
                {"allowed_tools": []},
                {"default_allowed_tools": ["Bash"]},
                {"allowed_tools": "none"},
                "allowed_tools",
            ),
            ({"disallowed_tools": ["Bash"]}, {}, {"disallowed_tools": "none"}, "disallowed_tools"),
            (
                {"disallowed_tools": ["Bash"]},
                {},
                {"disallowed_tools": "Bash(rm:*)"},
                "disallowed_tools",
            ),
            (
                {},
                {"default_disallowed_tools": ["Bash"]},
                {"disallowed_tools": "Write"},
                "disallowed_tools",
            ),
        ],
    )
    async def test_a_raise_is_refused_whole(
        self, tmp_path, monkeypatch, agent, settings, change, field
    ):
        path = self._config(tmp_path, monkeypatch, settings, **agent)
        before = path.read_text()
        out = json.loads(await server.update_agent("infra", description="new", **change))
        assert list(out["raised"]) == [field]
        assert field in out["error"]
        assert path.read_text() == before  # nothing at all, not even the description

    @pytest.mark.parametrize(
        ("agent", "change"),
        [
            ({"permission_mode": "bypassPermissions"}, {"permission_mode": "acceptEdits"}),
            ({"permission_mode": "bypassPermissions"}, {"permission_mode": "none"}),
            ({"permission_mode": "bypassPermissions"}, {"permission_mode": "bypassPermissions"}),
            ({"permission_mode": "bypassPermissions"}, {"permission_mode": "plan"}),
            ({"permission_mode": "plan"}, {"permission_mode": "plan"}),
            ({"permission_mode": "default"}, {"permission_mode": "dontAsk"}),
            ({"permission_mode": "acceptEdits"}, {"permission_mode": "dontAsk"}),
            (
                {"allowed_tools": ["Read", "Bash"], "permission_mode": "default"},
                {"allowed_tools": "Read,Bash(git log:*)"},
            ),
            ({"allowed_tools": ["Read", "Bash"]}, {"allowed_tools": "Bash"}),
            ({"allowed_tools": ["Read"]}, {"allowed_tools": "none"}),
            (ONLY_BASH, {"allowed_tools": "Bash(git log --oneline)"}),
            ({"allowed_tools": ["Read(x) Grep"]}, {"allowed_tools": "Read(x) Grep"}),
            ({"disallowed_tools": ["Bash(rm:*)"]}, {"disallowed_tools": "Bash,Write"}),
            (
                {"disallowed_tools": ["Read(*.env)", "Read(!a.env)"]},
                {"disallowed_tools": "Read(*.env),Read(!a.env),Write,Read(b.env)"},
            ),
        ],
    )
    async def test_keeping_or_narrowing_works(self, tmp_path, monkeypatch, agent, change):
        from agent_dispatch.config import load_config

        path = self._config(tmp_path, monkeypatch, **agent)
        assert json.loads(await server.update_agent("infra", **change))["updated"] == "infra"
        ((field, value),) = change.items()
        saved = getattr(load_config(path).agents["infra"], field)
        assert (",".join(saved) if isinstance(saved, list) else saved or "none") == value

    async def test_the_printed_command_does_it(self, tmp_path, monkeypatch):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        path = self._config(tmp_path, monkeypatch, permission_mode="plan", disallowed_tools=["X"])
        out = json.loads(
            await server.update_agent(
                "infra",
                permission_mode="bypassPermissions",
                allowed_tools="Bash(git log:*),Read; touch /tmp/x",
                disallowed_tools="none",
            )
        )
        argv = shlex.split(out["hint"].split("in a terminal: ")[1])
        assert argv[0] == "agent-dispatch"
        assert CliRunner().invoke(cli, argv[1:]).exit_code == 0
        agent = load_config(path).agents["infra"]
        assert agent.permission_mode == "bypassPermissions"
        assert agent.allowed_tools == ["Bash(git log:*)", "Read; touch /tmp/x"]
        assert agent.disallowed_tools is None

    async def test_a_new_agent_gets_the_defaults_at_most(self, tmp_path, monkeypatch):
        path = self._config(tmp_path, monkeypatch, {"default_disallowed_tools": ["Bash"]})
        before = path.read_text()
        for change in (
            {"permission_mode": "bypassPermissions"},
            {"permission_mode": "plan"},
            {"allowed_tools": "Bash"},
            {"disallowed_tools": "Write"},
        ):
            out = json.loads(await server.add_agent("new", str(tmp_path), **change))
            assert list(out["raised"]) == list(change)
        assert path.read_text() == before
        out = json.loads(await server.add_agent("new", str(tmp_path), disallowed_tools="Bash,Edit"))
        assert out["added"] == "new"
        saved = yaml.safe_load(path.read_text())["agents"]["new"]
        assert saved["disallowed_tools"] == ["Bash", "Edit"]

    async def test_the_command_keeps_the_limits_of_the_same_request(self, tmp_path, monkeypatch):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        path = self._config(
            tmp_path,
            monkeypatch,
            {"default_disallowed_tools": ["Write"]},
            permission_mode="plan",
            allowed_tools=["Bash", "Read"],
        )
        for denied, expected in (("Edit", ["Edit"]), (",", [])):
            out = json.loads(
                await server.update_agent(
                    "infra",
                    permission_mode="bypassPermissions",
                    allowed_tools="Read",
                    disallowed_tools=denied,
                )
            )
            argv = shlex.split(out["hint"].split("in a terminal: ")[1])
            assert CliRunner().invoke(cli, argv[1:]).exit_code == 0
            agent = load_config(path).agents["infra"]
            assert (agent.permission_mode, agent.allowed_tools) == ("bypassPermissions", ["Read"])
            assert agent.disallowed_tools == expected
            path.write_text(path.read_text().replace("bypassPermissions", "plan"))

    @pytest.mark.parametrize("clear", [False, True])
    async def test_the_update_command_keeps_the_whole_request(self, tmp_path, monkeypatch, clear):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        path = self._config(
            tmp_path,
            monkeypatch,
            max_budget_usd=5.0,
            model="opus",
            capabilities=["x"],
            risky_capabilities=["y"],
            instructions="old",
        )
        asked = {
            "allowed_tools": "Bash",
            "description": "-d; touch /tmp/x",
            "timeout": 60,
            "max_budget_usd": -1 if clear else 0.5,
            "model": "none" if clear else "sonnet",
            "capabilities": "none" if clear else "a,b",
            "risky_capabilities": "none" if clear else "c",
            "instructions": "none" if clear else "-Read only.\nNever push.",
        }
        before = path.read_text()
        out = json.loads(await server.update_agent("infra", **asked))
        assert path.read_text() == before
        argv = shlex.split(out["hint"].split("in a terminal: ")[1])
        result = CliRunner().invoke(cli, argv[1:])
        assert result.exit_code == 0, result.output
        by_user = load_config(path).agents["infra"]
        assert by_user.allowed_tools == ["Bash"]
        allow = "settings: {mcp_can_raise_permissions: true}"
        path.write_text(before.replace("settings: {}", allow))
        assert "updated" in json.loads(await server.update_agent("infra", **asked))
        assert by_user == load_config(path).agents["infra"]

    async def test_none_with_spaces_is_none(self, tmp_path, monkeypatch):
        settings = {"default_allowed_tools": ["Bash"], "default_disallowed_tools": ["Edit"]}
        self._config(
            tmp_path, monkeypatch, settings, allowed_tools=["Read"], disallowed_tools=["Write"]
        )
        for field, default in (("allowed_tools", ["Bash"]), ("disallowed_tools", ["Edit"])):
            out = json.loads(await server.update_agent("infra", **{field: " None "}))
            assert out["raised"][field]["to"] == default

    async def test_a_list_with_only_none_is_no_clearing(self, tmp_path, monkeypatch):
        settings = {"default_allowed_tools": ["Bash"]}
        self._config(tmp_path, monkeypatch, settings, allowed_tools=["Read"])
        out = json.loads(await server.update_agent("infra", allowed_tools="none,"))
        assert out["raised"]["allowed_tools"]["to"] == ["none"]
        assert out["hint"].endswith("--allowed-tools=none,")  # "none" is the default

    async def test_none_with_spaces_clears_the_other_fields(self, tmp_path, monkeypatch):
        from agent_dispatch.config import load_config

        labels = {"capabilities": ["x"], "risky_capabilities": ["y"]}
        path = self._config(tmp_path, monkeypatch, model="opus", **labels)
        fields = ("model", *labels)
        await server.update_agent("infra", **{field: " None " for field in fields})
        agent = load_config(path).agents["infra"]
        assert [getattr(agent, field) for field in fields] == [None, [], []]

    async def test_the_setting_is_part_of_the_cache_key(self, tmp_path):
        # An agent can call update_agent itself: its answer depends on the setting.
        config = _make_config(tmp_path)
        key = server._cache_config_key(config, "infra")
        config.settings.mcp_can_raise_permissions = True
        assert server._cache_config_key(config, "infra") != key

    async def test_a_refused_new_agent_takes_one_command(self, tmp_path, monkeypatch):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        # Without the mode the scoped rule would be refused too, and be lost.
        settings = {"default_permission_mode": "default", "default_allowed_tools": ["Bash"]}
        path = self._config(tmp_path, monkeypatch, settings)
        asked = {"permission_mode": "plan", "allowed_tools": "Bash(git log:*)", "timeout": 45}
        out = json.loads(await server.add_agent("new", str(tmp_path), **asked))
        assert list(out["raised"]) == ["permission_mode", "allowed_tools"]
        argv = shlex.split(out["hint"].split("in a terminal: ")[1])
        assert CliRunner().invoke(cli, argv[1:]).exit_code == 0
        agent = load_config(path).agents["new"]
        assert (agent.permission_mode, agent.timeout) == ("plan", 45)
        assert agent.allowed_tools == ["Bash(git log:*)"]

    async def test_the_command_repeats_an_unchanged_limit(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch, permission_mode="default", disallowed_tools=["Write"])
        out = json.loads(
            await server.update_agent("infra", permission_mode="none", disallowed_tools="Write")
        )
        assert out["hint"].endswith("--permission-mode=none --disallowed-tools=Write")

    async def test_a_blank_mode_is_no_mode(self, tmp_path, monkeypatch):
        path = self._config(tmp_path, monkeypatch)
        assert "Nothing to update" in await server.update_agent("infra", permission_mode="  ")
        assert json.loads(await server.add_agent("new", str(tmp_path), permission_mode="  "))
        assert "permission_mode" not in yaml.safe_load(path.read_text())["agents"]["new"]

    @staticmethod
    def _project(tmp_path, monkeypatch, files=(".claude/settings.json",), trusted=()):
        """A project with *files*, and Claude Code's record of the *trusted* folders."""
        project = tmp_path / "repo" / "app"
        project.mkdir(parents=True)
        for file in files:
            (project / file).parent.mkdir(parents=True, exist_ok=True)
            (project / file).write_text("{}")
        # Nothing at or above the home folder counts.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
        (tmp_path / "claude").mkdir()
        projects = {str(tmp_path / path): {"hasTrustDialogAccepted": True} for path in trusted}
        (tmp_path / "claude" / ".claude.json").write_text(json.dumps({"projects": projects}))
        return project

    @pytest.mark.parametrize(
        ("file", "found"),
        [
            (".claude/settings.json", ".claude"),
            (".claude/settings.local.json", ".claude"),
            (".claude/skills/x/SKILL.md", ".claude"),
            (".mcp.json", ".mcp.json"),
            # Claude Code can read these from the folders above, too.
            ("../.claude/settings.json", "../.claude"),
            ("../.mcp.json", "../.mcp.json"),
        ],
    )
    async def test_a_folder_that_can_run_code_needs_trust(self, tmp_path, monkeypatch, file, found):
        path = self._config(tmp_path, monkeypatch)
        before = path.read_text()
        project = self._project(tmp_path, monkeypatch, [file])
        out = json.loads(await server.add_agent("new", str(project)))
        assert out["untrusted"] == [str((project / found).resolve())]
        assert path.read_text() == before

    @pytest.mark.parametrize("trusted", ["repo/app", "repo"])
    async def test_a_folder_trusted_in_claude_code_is_added(self, tmp_path, monkeypatch, trusted):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=[trusted])
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    @pytest.mark.parametrize("trusted", ["repo/app/sub", "repo/ap", "other"])
    async def test_trust_in_another_folder_does_not_count(self, tmp_path, monkeypatch, trusted):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=[trusted])
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]

    @pytest.mark.parametrize(
        "record",
        [None, "", "[]", "{", '{"projects": []}', "[" * 100_000, '{"projects": {"%s": 1}}'],
    )
    async def test_an_unreadable_trust_record_is_no_trust(self, tmp_path, monkeypatch, record):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch)
        file = tmp_path / "claude" / ".claude.json"
        file.unlink()
        if record is not None:
            file.write_text(record.replace("%s", str(project)))
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]

    async def test_the_older_record_wins_as_in_claude_code(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["repo/app"])
        older = tmp_path / "claude" / ".config.json"
        older.write_text('{"projects": {}}')
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]
        older.write_text((tmp_path / "claude" / ".claude.json").read_text())
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    def test_windows_records_use_forward_slashes(self, tmp_path, monkeypatch):
        from pathlib import PureWindowsPath

        from agent_dispatch.config import untrusted_project_files

        self._project(tmp_path, monkeypatch)
        monkeypatch.setattr("os.path.lexists", lambda path: Path(path).name != ".git")
        monkeypatch.setattr("agent_dispatch.config._worktree", lambda directory: None)
        folder = PureWindowsPath(r"D:\Code\App")
        assert untrusted_project_files(folder)
        record = {"projects": {"D:/Code": {"hasTrustDialogAccepted": True}}}
        (tmp_path / "claude" / ".claude.json").write_text(json.dumps(record))
        assert untrusted_project_files(folder) == []

    async def test_wider_permissions_and_no_trust_take_one_command(self, tmp_path, monkeypatch):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        path = self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch)
        out = json.loads(await server.add_agent("new", str(project), allowed_tools="Read"))
        assert out["untrusted"]
        assert list(out["raised"]) == ["allowed_tools"]
        argv = shlex.split(out["hint"].split("in a terminal: ")[1])
        assert CliRunner().invoke(cli, argv[1:]).exit_code == 0
        assert load_config(path).agents["new"].allowed_tools == ["Read"]

    async def test_the_command_names_the_config_it_is_for(self, tmp_path, monkeypatch):
        path = self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch)
        added = json.loads(await server.add_agent("new", str(project)))
        updated = json.loads(await server.update_agent("infra", allowed_tools="Bash"))
        for out in (added, updated):
            assert f"with AGENT_DISPATCH_CONFIG={path} set" in out["hint"]

    async def test_a_relative_config_is_named_in_full(self, tmp_path, monkeypatch):
        path = self._config(tmp_path, monkeypatch)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", path.name)
        out = json.loads(await server.update_agent("infra", allowed_tools="Bash"))
        assert f"with AGENT_DISPATCH_CONFIG={Path.cwd() / path.name} set" in out["hint"]

    async def test_dots_in_the_config_path_are_kept(self, tmp_path, monkeypatch):
        # After a link, "x/.." is not the folder x is in.
        (tmp_path / "team" / "now").mkdir(parents=True)
        (tmp_path / "link").symlink_to(tmp_path / "team" / "now")
        self._config(tmp_path / "team", monkeypatch)
        dotted = f"{tmp_path}/link/../agents.yaml"
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", dotted)
        out = json.loads(await server.update_agent("infra", allowed_tools="Bash"))
        assert f"with AGENT_DISPATCH_CONFIG={dotted} set" in out["hint"]

    @staticmethod
    def _worktree(tmp_path, project, relative=False, link=True):
        """Make *project* a git worktree of tmp_path/main, as `git worktree add` does."""
        main = tmp_path / "main"
        entry = main / ".git" / "worktrees" / "app"
        entry.mkdir(parents=True)
        (main / ".claude").mkdir()
        (main / ".claude" / "settings.local.json").write_text("{}")
        (entry / "commondir").write_bytes(b"../..\n")
        back = project / ".git" if link else tmp_path / "x" / ".git"
        back = os.path.relpath(back, entry) if relative else back
        (entry / "gitdir").write_bytes(f"{back}\n".encode())
        target = os.path.relpath(entry, project) if relative else entry
        (project / ".git").write_bytes(f"gitdir: {target}\n".encode())
        return main

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("sub", ["", "sub"])
    @pytest.mark.parametrize("trusted", [(), ("repo",)])
    async def test_a_worktree_answers_for_its_main_repository(
        self, tmp_path, monkeypatch, relative, sub, trusted
    ):
        # Claude Code runs the hooks in the main checkout's settings.local.json.
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=(), trusted=trusted)
        main = self._worktree(tmp_path, project, relative)
        (project / "sub").mkdir()
        out = json.loads(await server.add_agent("new", str(project / sub)))
        assert out["untrusted"] == [str((main / ".claude").resolve())]

    @pytest.mark.parametrize("relative", [False, True])
    async def test_trust_in_the_main_repository_covers_its_worktree(
        self, tmp_path, monkeypatch, relative
    ):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["main"])
        self._worktree(tmp_path, project, relative)
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_a_folder_cannot_borrow_trust(self, tmp_path, monkeypatch):
        # Its .git names a trusted repository, which does not know this folder.
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["main"])
        self._worktree(tmp_path, project, link=False)
        out = json.loads(await server.add_agent("new", str(project)))
        assert out["untrusted"] == [str((project / ".claude").resolve())]

    @pytest.mark.parametrize("link", ["symlink", "hard link", "own entry"])
    async def test_a_folder_cannot_use_the_git_file_of_a_worktree(
        self, tmp_path, monkeypatch, link
    ):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["main"])
        real = tmp_path / "real"
        real.mkdir()
        main = self._worktree(tmp_path, real)
        git = project / ".git"
        if link == "symlink":
            git.symlink_to(real / ".git")
        elif link == "hard link":
            os.link(real / ".git", git)
        else:  # names the trusted repository, but is not one of its entries
            entry = project / "entry"
            entry.mkdir()
            (entry / "commondir").write_text(f"{main / '.git'}\n")
            (entry / "gitdir").write_text(f"{git}\n")
            git.write_text(f"gitdir: {entry}\n")
        out = json.loads(await server.add_agent("new", str(project)))
        assert str((project / ".claude").resolve()) in out["untrusted"]

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "x",
            "gitdir:",
            "gitdir: \n",
            "gitdir: missing",
            "gitdir: a\0b",
            b"\xff",
            # Claude Code follows these to the entry.
            " gitdir: {entry}\n",
            "\ngitdir: {entry}\n",
            "\ufeffgitdir: {entry}\n",
            "gitdir: {entry}\ufeff",
            "gitdir: {entry} \n",
            "gitdir:  {entry}\n",
            "gitdir: link/../../../main/.git/worktrees/app\n",
            "gitdir: {entry}/" + "x/../" * 5000 + "\n",
        ],
    )
    async def test_a_git_file_not_from_git_is_refused(self, tmp_path, monkeypatch, text):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=(), trusted=["repo/app"])
        main = self._worktree(tmp_path, project)
        (tmp_path / "a" / "b" / "c" / "d").mkdir(parents=True)
        (project / "link").symlink_to(tmp_path / "a" / "b" / "c" / "d")
        if isinstance(text, str):
            text = text.replace("{entry}", str(main / ".git" / "worktrees" / "app")).encode()
        (project / ".git").write_bytes(text)
        out = json.loads(await server.add_agent("new", str(project)))
        assert out["untrusted"] == [str(project.resolve() / ".git")]

    @pytest.mark.parametrize("kind", ["fifo", "dangling", "loop", "entry", "long", "entry link"])
    async def test_an_odd_git_entry_is_refused(self, tmp_path, monkeypatch, kind):
        # In a folder of a worktree Claude Code skips some of these and goes on up.
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=())
        entry = self._worktree(tmp_path, project) / ".git" / "worktrees" / "app"
        sub = project / "sub"
        sub.mkdir()
        git = sub / ".git"
        if kind == "fifo":
            if not hasattr(os, "mkfifo"):
                pytest.skip("needs mkfifo")
            os.mkfifo(git)
        elif kind == "dangling":
            git.symlink_to(tmp_path / "missing")
        elif kind == "loop":
            git.symlink_to(git)
        elif kind == "entry":
            git.symlink_to(entry)
        elif kind == "long":
            (sub / "e").mkdir()
            (sub / "e" / "commondir").write_text("a/" * 100_000)
            git.write_text("gitdir: e\n")
        else:
            (sub / "e").symlink_to(entry)
            git.write_text("gitdir: e\n")
        start = time.monotonic()
        out = json.loads(await server.add_agent("new", str(sub)))
        assert out["untrusted"] == [str(git.parent.resolve() / ".git")]
        assert time.monotonic() - start < 5

    @pytest.mark.parametrize("moved", [".git", ".git/worktrees"])
    async def test_a_link_in_the_main_repository_hides_nothing(self, tmp_path, monkeypatch, moved):
        # Claude Code goes up from the path as written and finds the main checkout.
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=())
        main = self._worktree(tmp_path, project)
        (tmp_path / "store").mkdir()
        (main / moved).rename(tmp_path / "store" / "g")
        (main / moved).symlink_to(tmp_path / "store" / "g")
        out = json.loads(await server.add_agent("new", str(project)))
        assert out["untrusted"] == [str(project.resolve() / ".git")]

    @pytest.mark.parametrize("where", ["gitdir", "commondir"])
    async def test_a_long_chain_of_links_does_not_raise(self, tmp_path, monkeypatch, where):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=())
        chain = tmp_path / "c"
        chain.mkdir()
        (chain / "0").mkdir()
        for i in range(1, 1500):
            (chain / str(i)).symlink_to(chain / str(i - 1))
        end = chain / "1499"
        (project / "e").mkdir()
        (project / "e" / "commondir").write_text(str(end))
        (project / ".git").write_text(f"gitdir: {end if where == 'gitdir' else 'e'}")
        out = json.loads(await server.add_agent("new", str(project)))
        assert out["untrusted"] == [str(project.resolve() / ".git")]

    def test_a_git_file_that_disappears_does_not_raise(self, tmp_path, monkeypatch):
        from agent_dispatch.config import untrusted_project_files

        project = self._project(tmp_path, monkeypatch, files=())
        (project / ".git").write_text("gitdir: e")

        def gone(path, *args, **kwargs):
            if path == project / ".git":
                path.unlink()
            raise FileNotFoundError(path)

        monkeypatch.setattr("agent_dispatch.config.read_project_file", gone)
        assert untrusted_project_files(project) == [project / ".git"]

    @pytest.mark.parametrize("trusted", [False, True])
    @pytest.mark.parametrize("common", ["bare.git", "main/.git/modules/lib"])
    async def test_a_worktree_without_a_main_checkout(self, tmp_path, monkeypatch, common, trusted):
        # Claude Code keeps the trust under the git folder and runs nothing beside it.
        self._config(tmp_path, monkeypatch)
        key = common if trusted else "repo/app"
        project = self._project(tmp_path, monkeypatch, trusted=[key])
        entry = tmp_path / common / "worktrees" / "app"
        entry.mkdir(parents=True)
        (tmp_path / ".claude").mkdir()
        (entry / "commondir").write_text("../..\n")
        (entry / "gitdir").write_text(f"{project / '.git'}\n")
        (project / ".git").write_text(f"gitdir: {entry}\n")
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_a_submodule_is_a_repository_of_its_own(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["repo"])
        (tmp_path / "repo" / ".git" / "modules" / "app").mkdir(parents=True)
        (project / ".git").write_text("gitdir: ../.git/modules/app\n")
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]

    @pytest.mark.parametrize("trusted", ["repo", "repo/app"])
    async def test_trust_does_not_reach_into_a_clone(self, tmp_path, monkeypatch, trusted):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=[trusted])
        (project / ".git").mkdir()
        (project / "sub").mkdir()
        for folder in (project, project / "sub"):
            out = json.loads(await server.add_agent(folder.name, str(folder)))
            assert ("added" in out) == (trusted == "repo/app")

    async def test_trust_above_the_main_checkout_is_not_enough(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=(), trusted=["x"])
        self._worktree(tmp_path / "x", project)
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
    async def test_a_fifo_as_the_record_does_not_hang(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch)
        (tmp_path / "claude" / ".claude.json").unlink()
        os.mkfifo(tmp_path / "claude" / ".claude.json")
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]

    async def test_a_large_record_is_read_whole(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["repo/app"])
        record = tmp_path / "claude" / ".claude.json"
        record.write_text(json.dumps({"a": "x" * 1_000_000, **json.loads(record.read_text())}))
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_a_home_that_is_a_loop_does_not_raise(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files=())
        (tmp_path / "loop").symlink_to(tmp_path / "loop")
        monkeypatch.setenv("HOME", str(tmp_path / "loop"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "loop"))
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    @pytest.mark.parametrize("spelling", ["case", "unicode"])
    async def test_another_spelling_of_a_trusted_folder(self, tmp_path, monkeypatch, spelling):
        import unicodedata

        self._config(tmp_path, monkeypatch)
        self._project(tmp_path, monkeypatch, trusted=["Caf\u00e9"])
        folder = tmp_path / "Caf\u00e9"
        (folder / ".claude").mkdir(parents=True)
        other = tmp_path / (
            "cAF\u00e9" if spelling == "case" else unicodedata.normalize("NFD", folder.name)
        )
        if not other.exists():
            # Two different folders here: trust in one says nothing of the other.
            (other / ".claude").mkdir(parents=True)
            assert json.loads(await server.add_agent("new", str(other)))["untrusted"]
            return
        assert json.loads(await server.add_agent("new", str(other)))["added"] == "new"

    async def test_home_in_another_spelling_is_still_home(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, ["../.claude/settings.json"])
        monkeypatch.setenv("HOME", str(project.parent))
        monkeypatch.setenv("USERPROFILE", str(project.parent))
        other = tmp_path / "REPO" / "app"
        if not other.exists():
            pytest.skip("case-sensitive file system")
        assert json.loads(await server.add_agent("new", str(other)))["added"] == "new"

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs real permissions")
    @pytest.mark.parametrize("files", [(), (".mcp.json",)])
    async def test_a_locked_record_folder_is_no_trust(self, tmp_path, monkeypatch, files):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, files, trusted=["repo"])
        (tmp_path / "claude").chmod(0)
        try:
            out = json.loads(await server.add_agent("new", str(project)))
        finally:
            (tmp_path / "claude").chmod(0o700)
        assert out.get("added") == (None if files else "new")
        assert bool(out.get("untrusted")) == bool(files)

    @pytest.mark.parametrize("record", [".claude.json", ".claude/.config.json"])
    async def test_the_default_place_of_the_record(self, tmp_path, monkeypatch, record):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["repo"])
        monkeypatch.delenv("CLAUDE_CONFIG_DIR")
        assert json.loads(await server.add_agent("new", str(project)))["untrusted"]
        (tmp_path / record).parent.mkdir(exist_ok=True)
        (tmp_path / record).write_text((tmp_path / "claude" / ".claude.json").read_text())
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_a_link_to_an_untrusted_folder_is_followed(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, trusted=["link"])
        (tmp_path / "link").symlink_to(project)
        assert json.loads(await server.add_agent("new", str(tmp_path / "link")))["untrusted"]

    async def test_the_users_own_settings_are_not_the_projects(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch, ["../.claude/settings.json"])
        monkeypatch.setenv("HOME", str(project.parent))
        monkeypatch.setenv("USERPROFILE", str(project.parent))
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_the_add_command_does_it_with_everything_asked(self, tmp_path, monkeypatch):
        import shlex

        from click.testing import CliRunner

        from agent_dispatch.cli import cli
        from agent_dispatch.config import load_config

        path = self._config(tmp_path, monkeypatch)
        project = self._project(tmp_path, monkeypatch)
        asked = {
            "description": "-d; touch /tmp/x",
            "timeout": 60,
            "max_budget_usd": 1.5,
            "permission_mode": "plan",
            "allowed_tools": ",",
            "disallowed_tools": "Bash,Write",
            "capabilities": "a,b",
            "risky_capabilities": "c",
            "instructions": "Read only.\nNever write.",
        }
        out = json.loads(await server.add_agent("new", str(project), **asked))
        argv = shlex.split(out["hint"].split("in a terminal: ")[1])
        assert argv[:2] == ["agent-dispatch", "add"]
        result = CliRunner().invoke(cli, argv[1:])
        assert result.exit_code == 0, result.output
        by_user = load_config(path).agents["new"]
        monkeypatch.setattr(server, "untrusted_project_files", lambda directory: [])
        monkeypatch.setattr(server, "_refuse_raise", lambda *args: None)
        assert json.loads(await server.add_agent("same", str(project), **asked))["added"] == "same"
        assert by_user == load_config(path).agents["same"]

    async def test_the_setting_allows_an_untrusted_folder(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch, {"mcp_can_raise_permissions": True})
        project = self._project(tmp_path, monkeypatch)
        assert json.loads(await server.add_agent("new", str(project)))["added"] == "new"

    async def test_the_setting_turns_it_off(self, tmp_path, monkeypatch):
        self._config(tmp_path, monkeypatch, {"mcp_can_raise_permissions": True})
        out = json.loads(await server.update_agent("infra", permission_mode="bypassPermissions"))
        assert out["updated"] == "infra"


async def test_dialogue_gives_the_requester_the_whole_topic_once(tmp_path: Path):
    config = _make_config(tmp_path)
    topic = "check migrations " + "x" * 300 + " only on staging"
    contexts: dict[str, list] = {"infra": [], "db": []}

    def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
        contexts[name].append(context)
        return DispatchResult(agent=name, success=True, result="go on", session_id=f"s-{name}")

    with (
        patch.object(server, "_get_config", return_value=config),
        patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
    ):
        await server.dispatch_dialogue("infra", "db", topic, max_rounds=2)
    assert contexts == {"infra": [topic, None], "db": [None, None]}


async def test_dialogue_repeats_the_topic_when_there_is_no_session_to_resume(tmp_path: Path):
    config = _make_config(tmp_path)
    seen = []

    def fake_dispatch(name, task, agent_config, settings, context=None, session_id=None, **kw):
        if name == "infra":
            seen.append(context)
        return DispatchResult(agent=name, success=True, result="go on")

    with (
        patch.object(server, "_get_config", return_value=config),
        patch("agent_dispatch.server.runner.dispatch", side_effect=fake_dispatch),
    ):
        await server.dispatch_dialogue("infra", "db", "the topic", max_rounds=2)
    assert seen == ["the topic", "the topic"]
