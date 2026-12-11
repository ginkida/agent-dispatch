"""Tests for the JobStore persistence layer."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agent_dispatch.jobs import ActiveSessionJobError, Job, JobStore, is_valid_job_id
from agent_dispatch.models import DispatchResult


@pytest.fixture()
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs")


def _abandon(store: JobStore, job_id: str, seconds_ago: float) -> None:
    """Age a job file's mtime, as an abandoned job's really would be.

    ``recover_stale`` treats a *running* job whose file was written recently as
    still alive, because a live worker rewrites it on every progress flush.
    Backdating only ``started_at`` in the model therefore describes a state
    production never produces (a file written now that claims to have started
    an hour ago) — tests must age the file too.
    """
    path = store.directory / f"{job_id}.json"
    old = time.time() - seconds_ago
    os.utime(path, (old, old))


class TestJobStoreCreateGet:
    def test_create_persists_pending_job(self, store: JobStore):
        job = store.create("infra", "check pods")
        assert job.id
        assert len(job.id) == 32  # uuid4 hex
        assert job.agent == "infra"
        assert job.task == "check pods"
        assert job.status == "pending"
        assert job.created_at > 0
        assert job.started_at is None
        assert job.completed_at is None

        path = store.directory / f"{job.id}.json"
        assert path.exists()

    def test_get_returns_persisted_job(self, store: JobStore):
        job = store.create("db", "list tables", context="prod", caller="api", goal="audit")
        reread = store.get(job.id)
        assert reread is not None
        assert reread.id == job.id
        assert reread.context == "prod"
        assert reread.caller == "api"
        assert reread.goal == "audit"

    def test_get_missing_returns_none(self, store: JobStore):
        assert store.get("nonexistent") is None

    def test_get_handles_corrupt_file(self, store: JobStore):
        (store.directory / "broken.json").write_text("{not valid json")
        assert store.get("broken") is None


class TestDamagedJobRecords:
    @pytest.mark.parametrize(
        "operation", ["mark_running", "update_progress", "cancel", "fail", "finish"]
    )
    def test_mismatched_identity_cannot_overwrite_another_job(self, store, operation):
        target = store.create("infra", "real task")
        damaged = store.create("db", "damaged task")
        path = store.directory / f"{damaged.id}.json"
        payload = damaged.model_dump()
        payload["id"] = target.id
        path.write_text(json.dumps(payload), encoding="utf-8")
        original = path.read_bytes()

        if operation == "fail":
            assert store.fail(damaged.id, "failure") is None
        elif operation == "finish":
            result = DispatchResult(agent="db", success=True, result="done")
            assert store.finish(damaged.id, result) is None
        elif operation == "cancel":
            assert store.cancel(damaged.id) == (None, "not_found")
        elif operation == "update_progress":
            assert store.update_progress(damaged.id, ["redirected"]) is None
        else:
            assert store.mark_running(damaged.id) is None

        assert store.get(target.id) == target
        assert store.get(damaged.id) is None
        assert store.list() == [target]
        assert path.read_bytes() == original

    def test_recovery_ignores_copied_record_with_stale_timestamp(self, store):
        live = store.create("infra", "still queued")
        payload = live.model_dump()
        payload["created_at"] = time.time() - 86400 * 30
        path = store.directory / f"{'a' * 32}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert store.recover_stale() == 0
        assert store.get(live.id) == live
        assert path.exists()

    def test_gc_preserves_records_with_mismatched_identity(self, store):
        # The damaged record must claim the id of a job that REALLY exists: gc
        # deletes by the record's id, so a foreign id pointing at no file makes
        # the unlink fail harmlessly and this test would pass with the identity
        # check gone. Pointing it at a live running job is the actual hazard —
        # a terminal-looking copy would get the live job's file deleted.
        live = store.create("infra", "still running")
        assert store.mark_running(live.id) is not None
        damaged = store.create("db", "damaged")
        payload = damaged.model_dump()
        payload.update(id=live.id, status="done", completed_at=1)
        path = store.directory / f"{damaged.id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert store.gc(0) == 0
        assert path.exists()
        assert (store.directory / f"{live.id}.json").exists()
        reread = store.get(live.id)
        assert reread is not None and reread.status == "running"

    @pytest.mark.parametrize(
        "field", ["created_at", "started_at", "completed_at", "progress_updated_at"]
    )
    @pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "invalid"])
    def test_invalid_timestamps_are_skipped_and_preserved(self, store, field, value):
        job = store.create("infra", "damaged")
        payload = job.model_dump()
        payload[field] = value
        path = store.directory / f"{job.id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        original = path.read_bytes()

        assert store.get(job.id) is None
        assert store.list() == []
        assert store.recover_stale() == 0
        assert store.gc(0) == 0
        assert path.read_bytes() == original

    def test_newline_id_is_rejected_without_reading_a_file(self, store):
        job_id = "a" * 32 + "\n"
        path = store.directory / f"{job_id}.json"
        path.write_text(Job(id=job_id, agent="infra", task="task").model_dump_json())
        assert not is_valid_job_id(job_id)
        assert store.get(job_id) is None
        assert store.list() == []


class TestJobStoreLifecycle:
    @pytest.mark.parametrize("completed", [False, True])
    def test_token_usage_is_not_persisted(self, store: JobStore, completed):
        result = DispatchResult(
            agent="infra", success=True, result="paid answer", token_usage={"in": 2, "model": "m"}
        )
        if completed:
            job = store.create_completed("infra", "task", result)
        else:
            job = store.create("infra", "task")
            store.finish(job.id, result)
        assert "token_usage" not in (store.directory / f"{job.id}.json").read_text()
        assert store.get(job.id).result.token_usage is None

    def test_mark_running_sets_timestamp(self, store: JobStore):
        job = store.create("infra", "task")
        before = time.time()
        updated = store.mark_running(job.id)
        assert updated is not None
        assert updated.status == "running"
        assert updated.started_at is not None
        assert updated.started_at >= before

    def test_finish_success(self, store: JobStore):
        job = store.create("infra", "task")
        result = DispatchResult(agent="infra", success=True, result="done", cost_usd=0.05)
        updated = store.finish(job.id, result)
        assert updated is not None
        assert updated.status == "done"
        assert updated.completed_at is not None
        assert updated.result is not None
        assert updated.result.success is True
        assert updated.result.cost_usd == 0.05
        assert updated.error is None

    def test_finish_failure_captures_error(self, store: JobStore):
        job = store.create("infra", "task")
        result = DispatchResult(
            agent="infra", success=False, result="", error="oops", error_type="cli_error"
        )
        updated = store.finish(job.id, result)
        assert updated is not None
        assert updated.status == "failed"
        assert updated.error == "oops"

    def test_fail_without_result(self, store: JobStore):
        job = store.create("infra", "task")
        updated = store.fail(job.id, "worker crashed")
        assert updated is not None
        assert updated.status == "failed"
        assert updated.error == "worker crashed"
        assert updated.result is None

    def test_mark_running_unknown_returns_none(self, store: JobStore):
        assert store.mark_running("nope") is None

    def test_finish_unknown_returns_none(self, store: JobStore):
        result = DispatchResult(agent="x", success=True, result="")
        assert store.finish("nope", result) is None


class TestJobProgress:
    def test_update_progress_on_running_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        before = time.time()
        updated = store.update_progress(job.id, ["Using tool: Bash", "Reading logs..."])
        assert updated is not None
        assert updated.progress == ["Using tool: Bash", "Reading logs..."]
        assert updated.progress_updated_at is not None
        assert updated.progress_updated_at >= before
        # Persisted, not just in-memory
        reread = store.get(job.id)
        assert reread.progress == ["Using tool: Bash", "Reading logs..."]

    def test_update_progress_replaces_tail(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.update_progress(job.id, ["a", "b"])
        store.update_progress(job.id, ["b", "c"])
        assert store.get(job.id).progress == ["b", "c"]

    def test_update_progress_refuses_terminal_job(self, store: JobStore):
        """A worker's trailing write must not resurrect a finished job."""
        job = store.create("infra", "task")
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        assert store.update_progress(job.id, ["late line"]) is None
        assert store.get(job.id).progress is None

    def test_update_progress_unknown_returns_none(self, store: JobStore):
        assert store.update_progress("nope", ["x"]) is None

    def test_progress_survives_finish(self, store: JobStore):
        """finish() re-reads from disk, so the last progress tail is kept."""
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.update_progress(job.id, ["step 1", "step 2"])
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        reread = store.get(job.id)
        assert reread.status == "done"
        assert reread.progress == ["step 1", "step 2"]


class TestJobStoreList:
    def test_list_empty(self, store: JobStore):
        assert store.list() == []

    def test_list_returns_all_sorted_recent_first(self, store: JobStore):
        a = store.create("infra", "first")
        time.sleep(0.005)
        b = store.create("db", "second")
        time.sleep(0.005)
        c = store.create("backend", "third")
        jobs = store.list()
        assert [j.id for j in jobs] == [c.id, b.id, a.id]

    def test_list_filters_by_status(self, store: JobStore):
        a = store.create("infra", "a")
        b = store.create("db", "b")
        store.create("backend", "c")
        store.mark_running(a.id)
        store.finish(b.id, DispatchResult(agent="db", success=True, result="done"))

        running = store.list(status="running")
        assert [j.id for j in running] == [a.id]
        done = store.list(status="done")
        assert [j.id for j in done] == [b.id]
        pending = store.list(status="pending")
        assert len(pending) == 1
        assert pending[0].agent == "backend"

    def test_list_skips_corrupt_files(self, store: JobStore):
        store.create("infra", "good")
        (store.directory / "broken.json").write_text("not json")
        jobs = store.list()
        assert len(jobs) == 1


class TestJobStoreGC:
    def test_preview_matches_deletion_without_changing_records(self, store):
        old = store.create_completed(
            "infra", "old", DispatchResult(agent="infra", success=True, result="done")
        )
        old.completed_at = time.time() - 86400 * 30
        store._write(old)
        store.create_completed(
            "infra", "recent", DispatchResult(agent="infra", success=True, result="done")
        )
        pending = store.create("infra", "pending")
        pending.created_at = 1
        store._write(pending)
        running = store.create("infra", "running")
        store.mark_running(running.id)
        before = {p.name: p.read_bytes() for p in store.directory.glob("*.json")}

        assert [j.id for j in store.gc_candidates(86400 * 7)] == [old.id]
        assert {p.name: p.read_bytes() for p in store.directory.glob("*.json")} == before
        assert store.gc(86400 * 7) == 1
        assert {j.id for j in store.list()} == {name[:-5] for name in before} - {old.id}

    def test_gc_removes_terminal_jobs_past_threshold(self, store: JobStore):
        old = store.create("infra", "old")
        result = DispatchResult(agent="infra", success=True, result="done")
        finished = store.finish(old.id, result)
        assert finished is not None
        # Backdate completion to long ago
        finished.completed_at = time.time() - 86400 * 30  # 30 days
        store._write(finished)

        recent = store.create("db", "recent")
        store.finish(recent.id, DispatchResult(agent="db", success=True, result="done"))

        purged = store.gc(max_age_seconds=86400 * 7)  # 7 days
        assert purged == 1
        assert store.get(old.id) is None
        assert store.get(recent.id) is not None

    def test_gc_never_removes_pending_or_running(self, store: JobStore):
        pending = store.create("infra", "pending")
        # Backdate created_at far in the past
        pending.created_at = time.time() - 86400 * 365
        store._write(pending)

        running = store.create("db", "running")
        store.mark_running(running.id)
        updated = store.get(running.id)
        assert updated is not None
        updated.started_at = time.time() - 86400 * 365
        store._write(updated)

        purged = store.gc(max_age_seconds=86400)
        assert purged == 0
        assert store.get(pending.id) is not None
        assert store.get(running.id) is not None

    def test_gc_returns_zero_when_empty(self, store: JobStore):
        assert store.gc(max_age_seconds=1) == 0


class TestJobModel:
    def test_summary_omits_large_payloads_but_preserves_recovery_signals(self):
        job = Job(
            id="a" * 32,
            agent="infra",
            task="x" * 1000,
            context="private context",
            status="failed",
            created_at=1,
            started_at=2,
            completed_at=3,
            error="denied",
            result=DispatchResult(
                agent="infra",
                success=False,
                result="y" * 10000,
                error="denied",
                error_type="permission",
                cost_usd=0,
                outcome="blocked",
            ),
        )
        assert job.summary() == {
            "id": job.id,
            "agent": "infra",
            "status": "failed",
            "task": "x" * 120,
            "created_at": 1,
            "started_at": 2,
            "completed_at": 3,
            "success": False,
            "cost_usd": 0,
            "outcome": "blocked",
            "error_type": "permission",
        }

    def test_summary_keeps_only_latest_running_progress(self):
        job = Job(id="a" * 32, agent="infra", task="task", status="running", progress=["a", "b"])
        assert job.summary()["last_progress"] == "b"
        job.status = "done"
        assert "last_progress" not in job.summary()

    def test_is_terminal(self):
        for s in ("done", "failed", "cancelled"):
            assert Job(id="x", agent="a", task="t", status=s).is_terminal()
        for s in ("pending", "running"):
            assert not Job(id="x", agent="a", task="t", status=s).is_terminal()


class TestJobIdValidation:
    def test_valid_uuid_hex_accepted(self):
        assert is_valid_job_id("a" * 32)
        assert is_valid_job_id("0123456789abcdef0123456789abcdef")

    def test_real_create_id_is_valid(self, store: JobStore):
        job = store.create("infra", "t")
        assert is_valid_job_id(job.id)
        assert len(job.id) == 32

    def test_invalid_ids_rejected(self):
        for bad in (
            "",
            "short",
            "../secret",
            "../../etc/passwd",
            "ABCDEF0123456789abcdef0123456789",  # uppercase
            "g" * 32,  # non-hex
            "a" * 31,  # too short
            "a" * 33,  # too long
            "0123456789abcdef0123456789abcde/",
        ):
            assert not is_valid_job_id(bad), bad

    def test_get_rejects_traversal_outside_dir(self, store: JobStore, tmp_path: Path):
        """A crafted ref must not read a Job-shaped file outside the jobs dir."""
        # Plant a valid Job JSON one level above the jobs directory.
        secret = store.directory.parent / "secret_target.json"
        planted = Job(id="a" * 32, agent="leak", task="SENSITIVE")
        secret.write_text(planted.model_dump_json(), encoding="utf-8")

        # The traversal ref that, naively joined, would resolve to `secret`.
        assert store.get("../secret_target") is None
        assert store.get("../../etc/passwd") is None

    def test_path_raises_on_invalid_id(self, store: JobStore):
        with pytest.raises(ValueError, match="Invalid job_id"):
            store._path("../escape")


class TestAtomicWrites:
    """Temp files are per-write so concurrent writers can't corrupt a job file."""

    def test_temp_name_is_unique_per_write(self, store: JobStore, monkeypatch):
        job = store.create("infra", "task")
        seen: list[str] = []
        real_replace = os.replace

        def spy(src, dst):
            seen.append(Path(src).name)
            real_replace(src, dst)

        monkeypatch.setattr("agent_dispatch.jobs.os.replace", spy)
        store.mark_running(job.id)
        store.update_progress(job.id, ["a"])
        assert len(seen) == 2
        assert seen[0] != seen[1], "shared temp name — a cross-process write could interleave"
        assert all(name.startswith(job.id) and name.endswith(".tmp") for name in seen)

    def test_no_temp_files_left_behind(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="ok"))
        assert list(store.directory.glob("*.tmp")) == []

    def test_failed_write_cleans_up_temp(self, store: JobStore, monkeypatch):
        job = store.create("infra", "task")

        def boom(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("agent_dispatch.jobs.os.replace", boom)
        with pytest.raises(OSError, match="disk full"):
            store.mark_running(job.id)
        assert list(store.directory.glob("*.tmp")) == []
        # The previously published record is untouched
        assert store.get(job.id).status == "pending"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
class TestJobFilePermissions:
    def test_job_file_is_owner_only(self, store: JobStore):
        job = store.create("infra", "task with maybe SECRET")
        path = store.directory / f"{job.id}.json"
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == 0o600, oct(mode)

    def test_jobs_dir_is_owner_only(self, store: JobStore):
        mode = stat.S_IMODE(store.directory.stat().st_mode)
        assert mode == 0o700, oct(mode)
        assert not (store.directory.stat().st_mode & stat.S_IROTH)


class TestJobCancel:
    def test_cancel_pending_marks_cancelled(self, store: JobStore):
        job = store.create("infra", "task")
        result, outcome = store.cancel(job.id)
        assert outcome == "cancelled"
        assert result is not None
        assert result.status == "cancelled"
        assert result.completed_at is not None
        # Persisted
        assert store.get(job.id).status == "cancelled"

    def test_cancel_running_is_refused(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        result, outcome = store.cancel(job.id)
        assert outcome == "running"
        assert result is not None
        assert result.status == "running"  # untouched

    def test_cancel_terminal_is_noop(self, store: JobStore):
        job = store.create("infra", "task")
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        result, outcome = store.cancel(job.id)
        assert outcome == "already_terminal"
        assert result.status == "done"

    def test_cancel_missing_returns_not_found(self, store: JobStore):
        result, outcome = store.cancel("f" * 32)
        assert result is None
        assert outcome == "not_found"

    def test_mark_running_refuses_cancelled_job(self, store: JobStore):
        """The cancel/run race is closed: a cancelled job never starts."""
        job = store.create("infra", "task")
        store.cancel(job.id)
        assert store.mark_running(job.id) is None
        assert store.get(job.id).status == "cancelled"

    def test_mark_running_refuses_completed_job(self, store: JobStore):
        job = store.create("agent", "task")
        store.finish(job.id, DispatchResult(agent="agent", success=True, result="done"))

        assert store.mark_running(job.id) is None
        assert store.get(job.id).status == "done"

    def test_mark_running_refuses_failed_job(self, store: JobStore):
        job = store.create("agent", "task")
        store.fail(job.id, "boom")

        assert store.mark_running(job.id) is None
        assert store.get(job.id).status == "failed"


class TestRecoverStale:
    def test_recovers_old_running_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        # Backdate started_at well past the threshold.
        updated = store.get(job.id)
        updated.started_at = time.time() - 7200
        store._write(updated)
        _abandon(store, job.id, 7200)

        recovered = store.recover_stale(stale_threshold_seconds=3600)
        assert recovered == 1
        after = store.get(job.id)
        assert after.status == "failed"
        assert "Abandoned" in (after.error or "")

    def test_long_running_job_with_a_live_worker_is_left_alone(self, store: JobStore):
        """A dispatch may legitimately run past the threshold (timeouts go to 7200s).

        Its worker keeps rewriting the job file with progress, so the file is
        fresh even though started_at is old. Recovering it would mark a live,
        already-billed dispatch 'failed' — and finish() then refuses the real
        result. Only the *file's* age proves abandonment.
        """
        job = store.create("infra", "long build")
        store.mark_running(job.id)
        updated = store.get(job.id)
        updated.started_at = time.time() - 7200
        store._write(updated)  # rewritten now, as a progress flush would

        assert store.recover_stale(stale_threshold_seconds=3600) == 0
        assert store.get(job.id).status == "running"

    def test_leaves_recent_running_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        recovered = store.recover_stale(stale_threshold_seconds=3600)
        assert recovered == 0
        assert store.get(job.id).status == "running"

    def test_ignores_terminal_jobs(self, store: JobStore):
        job = store.create("infra", "task")
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        assert store.recover_stale(stale_threshold_seconds=0) == 0

    def test_planted_malformed_id_file_not_counted(self, store: JobStore):
        """A hand-planted running file with a bad id must not crash or be counted."""
        planted = Job(
            id="../evil", agent="x", task="t", status="running", started_at=time.time() - 7200
        )
        (store.directory / "planted.json").write_text(planted.model_dump_json(), encoding="utf-8")
        # Does not raise; the malformed id can't be transitioned, so it's not counted.
        assert store.recover_stale(stale_threshold_seconds=3600) == 0


class TestCreateCompleted:
    def test_create_completed_success(self, store: JobStore):
        result = DispatchResult(
            agent="infra",
            success=True,
            result="ok-text",
            cost_usd=0.03,
        )
        job = store.create_completed("infra", "task", result, caller="api")
        assert job.status == "done"
        assert job.completed_at is not None
        assert job.started_at is not None
        assert job.result is not None
        assert job.result.cost_usd == 0.03
        assert job.caller == "api"
        # Persisted
        reread = store.get(job.id)
        assert reread is not None
        assert reread.status == "done"

    def test_create_completed_failure(self, store: JobStore):
        result = DispatchResult(
            agent="infra",
            success=False,
            result="",
            error="boom",
            error_type="cli_error",
        )
        job = store.create_completed("infra", "task", result)
        assert job.status == "failed"
        assert job.error == "boom"


class TestForceCancel:
    def test_force_cancels_running_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        result, outcome = store.cancel(job.id, force=True)
        assert outcome == "cancelled_running"
        assert result.status == "cancelled"
        assert result.completed_at is not None
        assert "killed" in result.error
        assert store.get(job.id).status == "cancelled"

    def test_force_on_pending_is_plain_cancel(self, store: JobStore):
        job = store.create("infra", "task")
        result, outcome = store.cancel(job.id, force=True)
        assert outcome == "cancelled"
        assert result.status == "cancelled"

    def test_force_on_terminal_is_noop(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="done"))
        result, outcome = store.cancel(job.id, force=True)
        assert outcome == "already_terminal"
        assert result.status == "done"


class TestTerminalProtection:
    """finish/fail must not overwrite a terminal job (cancel race)."""

    def test_finish_refuses_cancelled_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.cancel(job.id, force=True)
        out = store.finish(
            job.id,
            DispatchResult(agent="infra", success=True, result="late"),
        )
        assert out is None
        reread = store.get(job.id)
        assert reread.status == "cancelled"
        assert reread.result is None  # the late result was discarded

    def test_fail_refuses_cancelled_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.cancel(job.id, force=True)
        assert store.fail(job.id, "late crash") is None
        reread = store.get(job.id)
        assert reread.status == "cancelled"
        assert "killed" in reread.error  # cancel's error survives

    def test_finish_refuses_done_job(self, store: JobStore):
        job = store.create("infra", "task")
        store.mark_running(job.id)
        store.finish(job.id, DispatchResult(agent="infra", success=True, result="first"))
        out = store.finish(
            job.id,
            DispatchResult(agent="infra", success=False, result="second"),
        )
        assert out is None
        assert store.get(job.id).result.result == "first"

    def test_fail_still_works_on_running(self, store: JobStore):
        # recover_stale depends on fail() accepting running jobs
        job = store.create("infra", "task")
        store.mark_running(job.id)
        assert store.fail(job.id, "stale") is not None
        assert store.get(job.id).status == "failed"


class TestDefaultJobsDir:
    def test_env_override(self, monkeypatch, tmp_path: Path):
        from agent_dispatch.jobs import default_jobs_dir

        monkeypatch.setenv("AGENT_DISPATCH_JOBS_DIR", str(tmp_path / "custom"))
        assert default_jobs_dir() == tmp_path / "custom"

    def test_defaults_next_to_config(self, monkeypatch, tmp_path: Path):
        from agent_dispatch.jobs import default_jobs_dir

        monkeypatch.delenv("AGENT_DISPATCH_JOBS_DIR", raising=False)
        monkeypatch.setenv("AGENT_DISPATCH_CONFIG", str(tmp_path / "cfg" / "agents.yaml"))
        assert default_jobs_dir() == tmp_path / "cfg" / "jobs"


class TestRecoverStalePending:
    """A job whose worker never started must not stay pending forever.

    gc() only deletes terminal jobs, so a stuck pending job is both an eternal
    poll target for dispatch_wait and permanent disk growth.
    """

    def test_stale_pending_is_failed(self, tmp_path: Path):
        store = JobStore(tmp_path / "jobs")
        job = store.create("infra", "task")
        # Pretend it was queued days ago and the server died. Pending uses a
        # much longer threshold than running: the jobs directory is shared by
        # every `agent-dispatch serve`, so a merely hours-old pending job may
        # still be queued in another live server.
        stale = store.get(job.id)
        stale.created_at = time.time() - 3600 * 24 * 2
        store._write(stale)

        assert store.recover_stale(3600) == 1
        recovered = store.get(job.id)
        assert recovered.status == "failed"
        assert "pending" in recovered.error
        assert recovered.is_terminal()  # so gc() can reclaim it

    def test_fresh_pending_is_left_alone(self, tmp_path: Path):
        store = JobStore(tmp_path / "jobs")
        job = store.create("infra", "task")
        assert store.recover_stale(3600) == 0
        assert store.get(job.id).status == "pending"

    def test_pending_queued_in_another_live_server_is_left_alone(self, tmp_path: Path):
        """Two hours queued is normal behind a saturated job semaphore."""
        store = JobStore(tmp_path / "jobs")
        job = store.create("infra", "task")
        queued = store.get(job.id)
        queued.created_at = time.time() - 7200
        store._write(queued)
        assert store.recover_stale(3600) == 0
        assert store.get(job.id).status == "pending"

    def test_running_and_pending_are_both_recovered(self, tmp_path: Path):
        store = JobStore(tmp_path / "jobs")
        old = time.time() - 7200
        pending = store.create("infra", "queued")
        p = store.get(pending.id)
        p.created_at = time.time() - 3600 * 24 * 2
        store._write(p)

        running = store.create("infra", "in flight")
        store.mark_running(running.id)
        r = store.get(running.id)
        r.started_at = old
        store._write(r)
        _abandon(store, running.id, 7200)

        assert store.recover_stale(3600) == 2
        assert store.get(pending.id).status == "failed"
        assert store.get(running.id).status == "failed"

    def test_recovered_pending_is_then_collectable(self, tmp_path: Path):
        store = JobStore(tmp_path / "jobs")
        job = store.create("infra", "task")
        stale = store.get(job.id)
        stale.created_at = time.time() - 3600 * 24 * 2
        store._write(stale)
        store.recover_stale(3600)
        assert store.gc(max_age_seconds=0) == 1
        assert store.get(job.id) is None


class TestSessionReservation:
    """One active job per resumed session — and what may release that hold."""

    def _quiet_running(self, store: JobStore, seconds: float) -> Job:
        job = store.mark_running(store.create("infra", "t", resume_session_id="s1").id)
        job.started_at = time.time() - seconds
        store._write(job)
        _abandon(store, job.id, seconds)
        return job

    def test_a_heartbeat_keeps_a_quiet_running_job_alive(self, store: JobStore):
        # Two hours inside one tool call: no progress write, so only the
        # heartbeat says the worker is still there.
        job = self._quiet_running(store, 7200)
        assert store._running_is_stale(job, time.time(), 3600)

        store.touch(job.id)

        with pytest.raises(ActiveSessionJobError):
            store.create("infra", "next", resume_session_id="s1")
        assert store.recover_stale() == 0
        # ...so the paid result still lands when the worker returns.
        done = store.finish(job.id, DispatchResult(agent="infra", success=True, result="ok"))
        assert done is not None and done.status == "done"

    def test_without_a_heartbeat_the_same_job_is_released(self, store: JobStore):
        job = self._quiet_running(store, 7200)
        assert store.create("infra", "next", resume_session_id="s1").id != job.id

    def test_touch_never_raises(self, store: JobStore):
        store.touch("../../etc/passwd")
        store.touch("0" * 32)

    @pytest.mark.parametrize(("hours", "blocked"), [(5, True), (25, False)])
    def test_a_pending_job_holds_the_session_only_up_to_the_sweep_bound(
        self, store: JobStore, hours: int, blocked: bool
    ):
        # recover_stale applies this bound only when a server starts; the
        # reservation check must not depend on that happening.
        job = store.create("infra", "queued", resume_session_id="s1")
        job.created_at = time.time() - hours * 3600
        store._write(job)

        if blocked:
            with pytest.raises(ActiveSessionJobError) as exc:
                store.create("infra", "next", resume_session_id="s1")
            assert f'dispatch_cancel(job_id="{job.id}")' in str(exc.value)
        else:
            assert store.create("infra", "next", resume_session_id="s1").status == "pending"
            # Released means failed, not skipped: a worker that reaches the
            # old job later must not resume the session beside its successor.
            assert store.get(job.id).status == "failed"
            assert store.mark_running(job.id) is None

    def test_an_expired_job_that_cannot_be_retired_still_holds_the_session(self, store: JobStore):
        # fail() returns None for an unreadable record as well as a terminal
        # one. Replacing the job anyway would leave both runnable.
        job = store.create("infra", "queued", resume_session_id="s1")
        job.created_at = time.time() - 25 * 3600
        store._write(job)
        store.fail = lambda *a, **kw: None  # type: ignore[method-assign]

        with pytest.raises(ActiveSessionJobError):
            store.create("infra", "next", resume_session_id="s1")
        assert [j.id for j in store.list()] == [job.id]
        assert store.get(job.id).status == "pending"

    def test_active_for_session_mirrors_create_without_side_effects(self, store: JobStore):
        assert store.active_for_session("") is None
        assert store.active_for_session("s1") is None
        job = store.create("infra", "queued", resume_session_id="s1")
        found = store.active_for_session("s1")
        assert found is not None and found[0].id == job.id and found[1] >= 0
        assert store.active_for_session("s2") is None

        # Past the sweep bound create() may replace the job (after failing
        # it), but the read-only check can retire nothing — so it still
        # reports the job, and leaves it untouched.
        job.created_at = time.time() - 25 * 3600
        store._write(job)
        found = store.active_for_session("s1")
        assert found is not None and found[0].id == job.id
        assert store.get(job.id).status == "pending"
        store.cancel(job.id)

        fresh = store.create("infra", "next", resume_session_id="s1")
        store.finish(fresh.id, DispatchResult(agent="infra", success=True, result="ok"))
        assert store.active_for_session("s1") is None

    def test_the_check_and_the_write_are_one_critical_section(self, store: JobStore):
        # Every submitter arrives before any record exists. If the scan ran
        # outside the lock they would all see an empty directory and all
        # publish; the slow write keeps that window wide open.
        real_write = store._write

        def slow_write(job: Job) -> None:
            time.sleep(0.02)
            real_write(job)

        store._write = slow_write  # type: ignore[method-assign]
        barrier = threading.Barrier(8)
        outcomes: list[str] = []

        def submit() -> None:
            barrier.wait(5)
            try:
                store.create("infra", "t", resume_session_id="s1")
                outcomes.append("created")
            except ActiveSessionJobError:
                outcomes.append("refused")

        threads = [threading.Thread(target=submit) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert sorted(outcomes) == ["created"] + ["refused"] * 7


class TestJobStoreLocking:
    def test_lock_file_is_not_listed_as_a_job(self, tmp_path: Path):
        store = JobStore(tmp_path / "jobs")
        store.create("infra", "task")
        with store._lock:
            pass
        assert (tmp_path / "jobs" / ".jobs.lock").exists()
        assert len(store.list()) == 1  # the .lock file is not a *.json job


class TestRealClaudeGuard:
    """conftest's ``_prevent_real_claude`` — lives here because the job worker is
    the case it exists for: ``_run_job`` runs on a daemon thread and catches only
    ``Exception``, so the guard's ``Failed`` (a BaseException) killed the thread
    and the test that forgot to mock ``dispatch_stream`` still passed."""

    @pytest.mark.parametrize(
        ("args", "kwargs"),
        [
            (["claude", "-p", "x"], {}),
            ("claude", {}),
            (b"claude", {}),
            (Path("/usr/local/bin/claude"), {}),
            ([b"/opt/bin/claude", b"-p"], {}),
            ((Path("claude"), "-p"), {}),
            ([sys.executable, "-c", "pass"], {"executable": "claude"}),
            ("claude -p 'x'", {"shell": True}),
        ],
        ids=["list", "str", "bytes", "pathlike", "bytes-argv", "tuple", "executable", "shell"],
    )
    def test_trips_on_every_argument_shape(self, _prevent_real_claude, args, kwargs):
        with pytest.raises(pytest.fail.Exception):
            subprocess.Popen(args, **kwargs)
        assert len(_prevent_real_claude) == 1
        _prevent_real_claude.clear()  # tripped on purpose; don't fail at teardown

    def test_other_programs_and_bad_arguments_pass_through(self, _prevent_real_claude):
        subprocess.run([sys.executable, "-c", "pass"], check=True)
        # Popen's own error for an argument shape it rejects, not the guard's.
        with pytest.raises(Exception):  # noqa: B017,PT011 - whatever Popen raises
            subprocess.Popen([])
        assert _prevent_real_claude == []

    def test_records_a_spawn_from_a_background_thread(self, _prevent_real_claude):
        caught: list[BaseException] = []

        def worker():
            try:
                subprocess.Popen(["claude", "-p", "x"])
            except BaseException as e:  # noqa: BLE001 - what the guard raised
                caught.append(e)

        t = threading.Thread(target=worker)
        t.start()
        t.join(5)
        assert len(caught) == 1 and isinstance(caught[0], pytest.fail.Exception)
        assert len(_prevent_real_claude) == 1
        _prevent_real_claude.clear()

    @pytest.mark.parametrize("swallow", [True, False], ids=["swallowed", "thread-dies"])
    def test_a_thread_spawn_fails_the_test_at_teardown(self, pytester, swallow):
        # Run the REAL conftest in an inner session: a passing test body whose
        # background thread tripped the guard must still come out failed —
        # both when the thread swallows the BaseException (gather with
        # return_exceptions) and when it dies of it (_run_job's `except Exception`).
        pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text())
        handler = "except BaseException:" if swallow else "finally:"
        pytester.makepyfile(
            "import subprocess, threading\n"
            "\n"
            "def test_forgot_to_mock():\n"
            "    def worker():\n"
            "        try:\n"
            "            subprocess.Popen(['claude', '-p', 'x'])\n"
            f"        {handler}\n"
            "            pass\n"
            "    t = threading.Thread(target=worker)\n"
            "    t.start()\n"
            "    t.join(5)\n"
        )
        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:asyncio")
        assert result.ret != 0
        result.stdout.fnmatch_lines(["*Real claude CLI spawned 1 time(s)*"])
