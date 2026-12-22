"""Async dispatch jobs: persistent job state on disk.

Each job is stored as a JSON file at `<jobs_dir>/<job_id>.json`.  Workers
update the file as the job transitions through pending -> running -> done
or failed.  Atomic writes via os.replace() so partial files never appear.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .config import ProcessLock
from .models import DispatchResult

logger = logging.getLogger(__name__)

JobStatus = Literal["pending", "running", "done", "failed", "cancelled"]
_TERMINAL_STATUSES: frozenset[str] = frozenset({"done", "failed", "cancelled"})
_STALE_RUNNING_SECONDS = 3600

# Job IDs are uuid4().hex — 32 lowercase hex chars. Anything else (notably
# values containing "/" or "..") is rejected so a caller-supplied ref/job_id
# can never escape the jobs directory via path traversal.
_JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def default_jobs_dir() -> Path:
    """Jobs directory: $AGENT_DISPATCH_JOBS_DIR override or <config dir>/jobs."""
    override = os.environ.get("AGENT_DISPATCH_JOBS_DIR")
    if override:
        return Path(override)
    from .config import config_path

    return config_path().parent / "jobs"


def is_valid_job_id(job_id: str) -> bool:
    """Return True if *job_id* is a well-formed uuid4 hex string."""
    return isinstance(job_id, str) and bool(_JOB_ID_RE.fullmatch(job_id))


def _chmod_quiet(path: Path, mode: int) -> None:
    """Best-effort chmod. Silently ignores platforms/filesystems without it."""
    try:
        os.chmod(path, mode)
    except OSError as e:  # pragma: no cover - platform dependent
        logger.debug("chmod %s to %o failed: %s", path, mode, e)


class Job(BaseModel):
    """Persistent record of an async dispatch."""

    id: str
    agent: str
    task: str
    context: str | None = None
    caller: str | None = None
    goal: str | None = None
    status: JobStatus = "pending"
    created_at: float = Field(default_factory=time.time, allow_inf_nan=False)
    started_at: float | None = Field(default=None, allow_inf_nan=False)
    completed_at: float | None = Field(default=None, allow_inf_nan=False)
    result: DispatchResult | None = None
    error: str | None = None
    # Rolling tail of progress lines (assistant text / tool-use events) from
    # the worker's streaming dispatch. None until the first event arrives.
    # Kept after completion as a post-mortem trace of what the agent did.
    progress: list[str] | None = None
    progress_updated_at: float | None = Field(default=None, allow_inf_nan=False)
    resume_session_id: str | None = None
    return_ref: bool | None = None

    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_STATUSES

    def summary(self) -> dict:
        """Compact discovery record shared by CLI and MCP job listings."""
        entry: dict = {
            "id": self.id,
            "agent": self.agent,
            "status": self.status,
            "task": self.task[:120],
            "created_at": self.created_at,
        }
        if self.started_at is not None:
            entry["started_at"] = self.started_at
        if self.completed_at is not None:
            entry["completed_at"] = self.completed_at
        if self.result is not None:
            entry["success"] = self.result.success
            if self.result.cost_usd is not None:
                entry["cost_usd"] = self.result.cost_usd
            if self.result.outcome:
                entry["outcome"] = self.result.outcome
        if self.status == "running" and self.progress:
            entry["last_progress"] = self.progress[-1]
        if self.error:
            entry["error_type"] = (
                self.result.error_type if self.result and self.result.error_type else "cli_error"
            )
        return entry


class SessionBusyError(Exception):
    """Another turn of the requested session is in flight.

    Two concurrent ``--resume`` runs of one session corrupt each other's
    transcript, so the second one is refused. ``job_id`` names the async job
    holding the session, or is None when a synchronous dispatch holds it.
    """

    job_id: str | None = None


class ActiveSessionJobError(SessionBusyError):
    """A pending or running job already reserved the requested session."""

    def __init__(self, job: Job, age: float):
        self.job_id = job.id
        # Name only calls that wait out the reservation: suggesting
        # dispatch_session here once sent callers into two concurrent --resume
        # runs of one session. dispatch_cancel is the way out when the
        # job's worker is gone (a pending job is not swept for a day). The
        # text does not say "retry": a caller re-sending a request whose first
        # response was lost should collect that job's result, not run it twice.
        super().__init__(
            f"Session already has an active job {job.id} ({job.status}, age {age:.0f}s). "
            f'Before sending this session another turn, wait for it with dispatch_wait(job_id="'
            f'{job.id}") or cancel it with dispatch_cancel(job_id="{job.id}") — a running job '
            "can only be cancelled by the server that started it."
        )


class JobStore:
    """Thread-safe persistent store of dispatch jobs."""

    def __init__(self, directory: Path):
        self.directory = Path(directory).expanduser()
        # Owner-only (0o700): job files hold full task/context/result payloads
        # that may contain secrets — keep them off other local users' radar.
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        _chmod_quiet(self.directory, 0o700)
        # Cross-process: the CLI (cancel/gc) and the MCP server mutate the same
        # job files, and every mutation is a read-modify-write. A thread-only
        # lock would let the CLI's cancel be silently overwritten by the
        # server's finish(). ".lock" is not "*.json", so list()/gc() skip it.
        self._lock = ProcessLock(self.directory / ".jobs.lock")

    def _path(self, job_id: str) -> Path:
        # Defense-in-depth: validate before building any path so a crafted
        # job_id ("../../etc/foo") can never resolve outside self.directory.
        if not is_valid_job_id(job_id):
            raise ValueError(f"Invalid job_id: {job_id!r}")
        return self.directory / f"{job_id}.json"

    def _write(self, job: Job) -> None:
        path = self._path(job.id)
        # Unique temp name per write: `self._lock` only serializes writers inside
        # one process, but the CLI (cancel/gc) and the MCP server touch the same
        # files. A shared `<id>.tmp` could be written by both at once and the
        # rename would publish interleaved, unparseable JSON.
        tmp = path.with_name(f"{job.id}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(job.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
            _chmod_quiet(tmp, 0o600)  # owner-only before it becomes visible
            os.replace(tmp, path)
        except OSError:
            # Don't leave a half-written temp file behind on a failed write.
            try:
                tmp.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best effort
                logger.debug("Failed to clean up temp file %s", tmp)
            raise

    def create(
        self,
        agent: str,
        task: str,
        *,
        context: str | None = None,
        caller: str | None = None,
        goal: str | None = None,
        resume_session_id: str | None = None,
        return_ref: bool = False,
    ) -> Job:
        """Create a new pending job, persist it, return it."""
        job = Job(
            id=uuid.uuid4().hex,
            agent=agent,
            task=task,
            context=context,
            caller=caller,
            goal=goal,
            resume_session_id=resume_session_id or None,
            return_ref=return_ref or None,
        )
        with self._lock:
            # Both the check and publication must hold the same lock across servers.
            if job.resume_session_id:
                now = time.time()
                active, expired = self._scan_session(job.resume_session_id, now)
                if active is not None:
                    raise ActiveSessionJobError(*active)
                for old in expired:
                    age = now - old.created_at
                    retired = self.fail(
                        old.id,
                        f"Abandoned in 'pending' for {age:.0f}s — "
                        f"job {job.id} took over its session.",
                    )
                    # fail() also returns None when it could not READ the
                    # record. Publishing the replacement then would leave the
                    # old job runnable beside it, so only a job positively
                    # seen terminal gives up the session.
                    if retired is None:
                        current = self.get(old.id)
                        if current is None or not current.is_terminal():
                            raise ActiveSessionJobError(old, age)
            self._write(job)
        return job

    def _scan_session(
        self, session_id: str, now: float
    ) -> tuple[tuple[Job, float] | None, list[Job]]:
        """Find the job holding *session_id*: ``((job, age) | None, expired)``.

        ``expired`` lists pending jobs past the sweep bound; they do not hold
        the session, but only ``create`` may retire them (under the lock it
        publishes with). Callers must hold ``self._lock``.
        """
        expired: list[Job] = []
        for path in self.directory.glob("*.json"):
            existing = self._read(path)
            if (
                existing is None
                or existing.is_terminal()
                or existing.resume_session_id != session_id
            ):
                continue
            if existing.status == "running" and self._running_is_stale(
                existing, now, _STALE_RUNNING_SECONDS
            ):
                continue
            # Same bound recover_stale uses, applied here because recovery only
            # runs when some server starts: without it a job whose worker died
            # in the queue held the session for as long as no server restarted.
            # create() fails it rather than skipping it — a skipped one stays
            # runnable, and a worker that does reach it later would resume the
            # session alongside its replacement.
            if existing.status == "pending" and (
                now - existing.created_at > _STALE_RUNNING_SECONDS * self._PENDING_STALE_MULTIPLIER
            ):
                expired.append(existing)
                continue
            return (existing, now - (existing.started_at or existing.created_at)), expired
        return None, expired

    def active_for_session(self, session_id: str) -> tuple[Job, float] | None:
        """The pending/running job holding *session_id* and its age, or None.

        Read-only twin of the check in ``create``, for synchronous turns
        (``dispatch_session``) that must not run ``--resume`` beside an async
        job. It reserves nothing: a job created right after this returns None
        can still overlap — the guard catches the common mistake (resuming a
        session whose job is visibly active), not every interleaving.

        A pending job past the sweep bound still counts here: ``create``
        replaces one only after failing it, and this check cannot fail
        anything, so skipping it would let its worker — if it is alive after
        all — resume the session beside this turn. The error names
        ``dispatch_cancel``, which releases it.
        """
        if not session_id:
            return None
        now = time.time()
        with self._lock:
            active, expired = self._scan_session(session_id, now)
        if active is None and expired:
            active = (expired[0], now - expired[0].created_at)
        return active

    def create_completed(
        self,
        agent: str,
        task: str,
        result: DispatchResult,
        *,
        context: str | None = None,
        caller: str | None = None,
        goal: str | None = None,
        note: str | None = None,
    ) -> Job:
        """Persist a synchronous dispatch result as an already-finished job.

        Used by ``return_ref`` mode so callers can fetch the full result later
        via ``fetch_result(ref)`` without keeping the text in their context,
        and for a result whose caller went away before it arrived (*note* says
        so, as the record's only progress line).
        """
        now = time.time()
        job = Job(
            progress=[note] if note else None,
            id=uuid.uuid4().hex,
            agent=agent,
            task=task,
            context=context,
            caller=caller,
            goal=goal,
            status="done" if result.success else "failed",
            started_at=now,
            completed_at=now,
            result=result,
            error=result.error if not result.success else None,
        )
        with self._lock:
            self._write(job)
        return job

    def get(self, job_id: str) -> Job | None:
        """Read a job by id. Returns None if not found, invalid, or unreadable."""
        if not is_valid_job_id(job_id):
            # Malformed/hostile id (e.g. path traversal attempt) — treat as
            # "not found" without touching the filesystem.
            logger.debug("Rejecting malformed job_id: %r", job_id)
            return None
        return self._read(self._path(job_id))

    def _read(self, path: Path) -> Job | None:
        """Read a record only if its identity matches its filename.

        Every consumer, including recovery and deletion, uses this boundary so
        a copied or damaged record cannot redirect a mutation to another job.
        Unreadable records stay on disk for manual inspection.
        """
        if not is_valid_job_id(path.stem):
            return None
        try:
            job = Job.model_validate_json(path.read_text(encoding="utf-8"))
            if job.id != path.stem:
                logger.warning("Job identity does not match filename: %s", path)
                return None
            return job
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            logger.warning("Failed to read job %s: %s", path.stem, e)
            return None

    def list(self, status: JobStatus | None = None, *, agent: str | None = None) -> list[Job]:
        """List jobs by status and/or exact agent name, sorted by created_at desc."""
        jobs: list[Job] = []
        for path in self.directory.glob("*.json"):
            job = self._read(path)
            if job is None:
                continue
            if (status is None or job.status == status) and (agent is None or job.agent == agent):
                jobs.append(job)
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def mark_running(self, job_id: str) -> Job | None:
        """Mark a pending job as running.

        Returns the updated job, or None unless the job exists and is still
        pending. Refusing every non-pending state prevents a duplicate worker
        from resurrecting a completed/failed/cancelled job. It also closes the
        race with ``cancel()``: both take ``self._lock``, so whichever wins,
        the worker either sees ``cancelled`` (and skips) or sets ``running``
        first (and cancel then refuses).
        """
        with self._lock:
            job = self.get(job_id)
            if job is None:
                return None
            if job.status != "pending":
                return None
            job.status = "running"
            job.started_at = time.time()
            self._write(job)
            return job

    def update_progress(self, job_id: str, lines: list[str]) -> Job | None:
        """Replace a running job's progress tail. No-op for terminal jobs.

        Returns the updated job, or None if missing/terminal (a worker's
        trailing progress write can race a concurrent cancel/finish — refusing
        to touch terminal jobs keeps their final state authoritative).
        """
        with self._lock:
            job = self.get(job_id)
            if job is None or job.is_terminal():
                return None
            job.progress = lines
            job.progress_updated_at = time.time()
            self._write(job)
            return job

    def cancel(self, job_id: str, *, force: bool = False) -> tuple[Job | None, str]:
        """Attempt to cancel a job.

        By default only *pending* jobs can be cancelled — a running job's
        subprocess is already in flight and is left to finish. With
        ``force=True`` a *running* job is marked cancelled too: the caller
        promises to kill its subprocess right after this returns (mark-first
        ordering — ``finish``/``fail`` refuse terminal jobs, so the worker's
        trailing write cannot overwrite the cancellation).

        Returns ``(job, outcome)`` where outcome is one of: ``cancelled``
        (was pending), ``cancelled_running`` (was running, force-cancelled),
        ``running`` (in flight, untouched — force not requested), or
        ``already_terminal`` / ``not_found``.
        """
        with self._lock:
            job = self.get(job_id)
            if job is None:
                return None, "not_found"
            if job.is_terminal():
                return job, "already_terminal"
            if job.status == "running":
                if not force:
                    return job, "running"
                job.status = "cancelled"
                job.completed_at = time.time()
                job.error = "Cancelled while running — subprocess killed"
                self._write(job)
                return job, "cancelled_running"
            # pending -> cancelled
            job.status = "cancelled"
            job.completed_at = time.time()
            job.error = "Cancelled before execution"
            self._write(job)
            return job, "cancelled"

    # A pending job may legitimately be queued behind the job semaphore in a
    # DIFFERENT, still-running server (the jobs directory is shared by every
    # `agent-dispatch serve` process). Recovering one would silently drop work
    # that was about to run — mark_running refuses a non-pending job, so its
    # worker just skips it. We cannot prove ownership, so use a threshold no
    # real queue wait reaches instead of the running-job one.
    _PENDING_STALE_MULTIPLIER = 24

    def _touched_after(self, job_id: str, cutoff: float) -> bool:
        """True if the job file's mtime is newer than *cutoff* (someone is live).

        Best-effort: an unreadable or vanished file reports False so recovery
        falls back to the timestamp check rather than skipping silently.
        """
        try:
            return self._path(job_id).stat().st_mtime > cutoff
        except (OSError, ValueError):  # pragma: no cover - racing unlink
            return False

    def touch(self, job_id: str) -> None:
        """Heartbeat: bump the job file's mtime without rewriting the record.

        The mtime is the liveness signal `_running_is_stale` reads. Progress
        writes alone are not one: an agent inside a single long tool call (a
        nested dispatch can take two hours) emits nothing, and after an hour
        of that silence the job looked abandoned — a second job could resume
        the same session, and another server's startup recovery failed the
        job, after which finish() refused the paid result. No lock: utime is
        one syscall, and landing on a file that a concurrent write is about to
        replace is harmless (the replacement carries a fresh mtime itself).
        """
        try:
            os.utime(self._path(job_id))
        except (OSError, ValueError):
            logger.debug("Could not touch job %s", job_id)

    def _running_is_stale(self, job: Job, now: float, threshold: float) -> bool:
        # A recent write or heartbeat (see touch) protects long-running jobs
        # whose start time is already beyond the recovery threshold.
        age = now - (job.started_at or job.created_at)
        return age > threshold and not self._touched_after(job.id, now - threshold)

    def recover_stale(self, stale_threshold_seconds: float = _STALE_RUNNING_SECONDS) -> int:
        """Mark jobs abandoned in 'running' or 'pending' beyond the threshold as failed.

        Async workers are daemon threads — if the server dies mid-dispatch the
        job file is left in ``running`` forever, and a job killed while still
        queued on the job semaphore is left in ``pending`` forever. Neither is
        ever cleaned up otherwise: ``gc`` only deletes *terminal* jobs, so a
        stuck job is both an eternal poll target and permanent disk growth.
        Call this on startup to flip such orphans to ``failed``. Returns the
        count recovered.

        ``pending`` jobs use a much longer threshold (see
        ``_PENDING_STALE_MULTIPLIER``) because they may belong to another live
        server sharing this directory. Even then nothing is executed twice:
        ``mark_running`` refuses a non-pending job, so that worker skips it.
        """
        now = time.time()
        pending_threshold = stale_threshold_seconds * self._PENDING_STALE_MULTIPLIER
        recovered = 0
        stale: list[tuple[Job, float, str]] = []
        with self._lock:
            # ONE scan, not one per status. list() reads and json-parses every
            # file in the directory (~85ms for 300 jobs), and this runs at the
            # start of every `serve` process — of which there is one per open
            # Claude Code session, routinely 14+.
            for job in self.list():
                if job.status == "running":
                    if not self._running_is_stale(job, now, stale_threshold_seconds):
                        continue
                    age = now - (job.started_at or job.created_at)
                elif job.status == "pending":
                    age = now - job.created_at
                    if age <= pending_threshold:
                        continue
                else:
                    continue
                stale.append((job, age, job.status))
            for job, age, state in stale:
                # Count only jobs we actually transitioned (fail() returns
                # None for a missing/malformed id, e.g. a planted file).
                if (
                    self.fail(
                        job.id,
                        f"Abandoned in {state!r} for {age:.0f}s — likely a "
                        "server restart. Re-dispatch if still needed.",
                    )
                    is not None
                ):
                    recovered += 1
        return recovered

    def finish(
        self,
        job_id: str,
        result: DispatchResult,
    ) -> Job | None:
        """Mark job as done/failed based on result.success. Persist the result.

        Refuses already-terminal jobs (returns None): a force-cancel can land
        while the worker is still unwinding, and the worker's trailing
        ``finish`` must not overwrite ``cancelled``.
        """
        with self._lock:
            job = self.get(job_id)
            if job is None or job.is_terminal():
                return None
            job.status = "done" if result.success else "failed"
            job.completed_at = time.time()
            job.result = result
            if not result.success:
                job.error = result.error
            self._write(job)
            return job

    def fail(self, job_id: str, error: str) -> Job | None:
        """Mark job as failed with an error message (no DispatchResult).

        Refuses already-terminal jobs (returns None) — same race as
        ``finish``: a crashed worker's error must not overwrite a cancel.
        """
        with self._lock:
            job = self.get(job_id)
            if job is None or job.is_terminal():
                return None
            job.status = "failed"
            job.completed_at = time.time()
            job.error = error
            self._write(job)
            return job

    def gc_candidates(self, max_age_seconds: float) -> list[Job]:
        """Preview eligible records, newest first, without changing job files.

        This is a snapshot, not a reservation: deletion rechecks eligibility
        under the store lock when it runs.
        """
        cutoff = time.time() - max_age_seconds
        return [
            job
            for job in self.list()
            if job.is_terminal()
            and (job.completed_at if job.completed_at is not None else job.created_at) < cutoff
        ]

    def gc(self, max_age_seconds: float) -> int:
        """Delete terminal jobs whose completed_at is older than max_age_seconds.

        Pending/running jobs are never deleted (they may still be active).
        Returns the count of deleted jobs.
        """
        deleted = 0
        with self._lock:
            for job in self.gc_candidates(max_age_seconds):
                try:
                    self._path(job.id).unlink()
                    deleted += 1
                except OSError as e:
                    logger.warning("Failed to gc job %s: %s", job.id, e)
        return deleted
