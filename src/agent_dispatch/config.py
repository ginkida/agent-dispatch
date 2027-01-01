"""Configuration loading and saving."""

from __future__ import annotations

import codecs
import contextlib
import json
import logging
import os
import stat
import threading
import time
import unicodedata
import uuid
from collections.abc import Iterator
from pathlib import Path

import yaml
from pydantic import ValidationError

from .models import DispatchConfig

try:  # pragma: no cover - platform dependent
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None  # type: ignore[assignment]

# Parse with libyaml when PyYAML was built against it. Every MCP tool call
# reloads agents.yaml from scratch (deliberately — that is how a new agent is
# picked up without a restart), so this parse is on the hot path of all 21
# tools. On a real 38 KB config the pure-Python SafeLoader takes ~9.8 ms and
# CSafeLoader ~0.6 ms: a 16x saving repeated on every single call, and it runs
# on the event-loop thread where it blocks every other tool. The fallback is
# mandatory — a PyYAML installed from source without libyaml headers has no
# C extension. Same semantics either way: both are the *safe* loader.
try:  # pragma: no cover - depends on how PyYAML was built
    from yaml import CSafeLoader as _YamlLoader
except ImportError:  # pragma: no cover - pure-Python PyYAML
    from yaml import SafeLoader as _YamlLoader  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.home() / ".config" / "agent-dispatch"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "agents.yaml"


def config_path() -> Path:
    """Return config path, respecting AGENT_DISPATCH_CONFIG env var."""
    return Path(os.environ.get("AGENT_DISPATCH_CONFIG", str(DEFAULT_CONFIG_PATH)))


_LOCK_TIMEOUT_SECONDS = 10.0
_LOCK_POLL_SECONDS = 0.02


def _acquire_lock(lock_path: Path) -> int | None:
    """Take an exclusive advisory lock, or return None if that's not possible."""
    if fcntl is None:  # pragma: no cover - Windows
        return None
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as e:  # pragma: no cover - unwritable dir; caller still proceeds
        logger.debug("Could not open lock file %s: %s", lock_path, e)
        return None
    # Bounded, non-blocking retry rather than a plain blocking LOCK_EX: the MCP
    # server takes this lock on its event-loop thread, so one wedged holder
    # (a stopped CLI process, a stale NFS lock) would freeze every tool in the
    # server indefinitely. After the deadline we proceed unlocked — a possible
    # lost update is a far smaller failure than a permanent freeze — and say so.
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                logger.warning(
                    "Could not acquire %s within %ss — proceeding without it; "
                    "a concurrent edit could be lost.",
                    lock_path,
                    _LOCK_TIMEOUT_SECONDS,
                )
                os.close(fd)
                return None
            time.sleep(_LOCK_POLL_SECONDS)


def _release_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)  # type: ignore[union-attr]
    except OSError as e:  # pragma: no cover - best effort
        logger.debug("Could not unlock fd %s: %s", fd, e)
    finally:
        os.close(fd)


class ProcessLock:
    """Re-entrant lock that serializes a read-modify-write across threads *and* processes.

    ``agents.yaml`` and the job files are edited by two independent programs —
    the MCP server and the ``agent-dispatch`` CLI — and every mutation is a
    load / mutate / save-whole-file cycle. A ``threading.RLock`` only orders
    writers inside one process, so without this the later writer silently
    discards the earlier one's change (add two agents concurrently and one
    disappears). Uses ``flock`` on *path*; where flock is unavailable (Windows,
    exotic filesystems) it degrades to thread-only locking rather than failing
    the operation, exactly like ``_chmod_quiet``.

    Re-entrant on purpose: ``JobStore.recover_stale`` holds the lock while
    calling ``fail()``, and a second ``flock`` on a fresh descriptor in the same
    process would block forever.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._thread_lock = threading.RLock()
        self._fd: int | None = None
        self._depth = 0

    def __enter__(self) -> ProcessLock:
        self._thread_lock.acquire()
        if self._depth == 0:
            self._fd = _acquire_lock(self._path)
        self._depth += 1
        return self

    def __exit__(self, *_exc: object) -> None:
        self._depth -= 1
        if self._depth == 0:
            _release_lock(self._fd)
            self._fd = None
        self._thread_lock.release()


_config_locks: dict[str, ProcessLock] = {}
_config_locks_guard = threading.Lock()


def config_lock() -> ProcessLock:
    """Lock guarding the active config file — wrap load+mutate+save in it.

    One instance per config path: two ``ProcessLock`` objects for the same file
    inside one process would each take their own descriptor and deadlock if
    nested, so the instance is memoized.
    """
    key = str(config_path())
    with _config_locks_guard:
        lock = _config_locks.get(key)
        if lock is None:
            if len(_config_locks) > 32:  # tests churn through temp config paths
                _config_locks.clear()
            lock = ProcessLock(Path(f"{key}.lock"))
            _config_locks[key] = lock
        return lock


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """One-shot advisory lock on ``<path>.lock`` (non-re-entrant helper)."""
    fd = _acquire_lock(Path(f"{path}.lock"))
    try:
        yield
    finally:
        _release_lock(fd)


# Everything load_config() can raise for a config a human can plausibly produce.
# Listed once because three surfaces handle it independently (server._get_config,
# cli._load_or_exit, cli.doctor) and they must not drift: UnicodeDecodeError, in
# particular, is a ValueError — NOT an OSError — so a file saved in cp1251 or
# UTF-16 used to escape every one of them as a raw traceback.
CONFIG_LOAD_ERRORS = (ValidationError, yaml.YAMLError, UnicodeDecodeError, OSError)

# The *write* half, and deliberately not a copy of the read half. `save_config`
# can fail two ways with two different remediations: OSError (full disk,
# read-only volume — handled separately, and the atomic rename means the old
# file survives), or a rendering failure. `yaml.dump` raises RepresenterError —
# a `yaml.YAMLError`, so neither an OSError nor a ValueError — for any value it
# cannot represent. That is unreachable today because save_config only ever
# feeds it `model_dump(mode="json")` output, i.e. JSON-native types. It becomes
# reachable the moment a field lands whose JSON dump is not one of those, and it
# would then escape *both* server guards and the CLI's `_save_or_exit` as a raw
# traceback — the exact "an exception type escapes the handler meant to catch
# it" class this codebase has been bitten by twice. Declared once, next to its
# read-side twin, so the two surfaces that handle it cannot drift.
CONFIG_SAVE_ERRORS = (yaml.YAMLError,)


def load_config(path: Path | None = None) -> DispatchConfig:
    """Load config from YAML file. Returns empty config if file missing."""
    p = path or config_path()
    if not p.exists():
        return DispatchConfig()
    # yaml.load with the safe loader == yaml.safe_load; _YamlLoader is the C
    # one when available (see its definition for why this is worth doing).
    raw = yaml.load(p.read_text(encoding="utf-8"), Loader=_YamlLoader)  # noqa: S506
    if raw is None:
        return DispatchConfig()
    return DispatchConfig.model_validate(raw)


def _chmod_quiet(path: Path, mode: int) -> None:
    """Best-effort chmod. Silently ignores platforms/filesystems without it."""
    try:
        os.chmod(path, mode)
    except OSError as e:  # pragma: no cover - platform dependent
        logger.debug("chmod %s to %o failed: %s", path, mode, e)


def write_private(path: Path, text: str) -> None:
    """Create *path* (it must not exist) readable by its owner from the start.

    ``write_text`` + chmod leaves the content readable for a moment under the
    usual umask, and the directory does not always hide it: a symlinked
    agents.yaml has its temp file next to the link's target.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(fd, "w", encoding="utf-8") as file:
        _chmod_quiet(path, 0o600)  # an odd umask may have taken the owner's own access
        file.write(text)


_MAX_PROJECT_FILE_BYTES = 256 * 1024
# Claude Code's own record of every project; a cut one would not parse.
_MAX_TRUST_RECORD_BYTES = 64 * 1024 * 1024
_MAX_GIT_PATH_CHARS = 1024
_MAX_MCP_SERVERS = 50
_MAX_NAME_CHARS = 100
_MAX_DESCRIPTION_PART_CHARS = 500


def read_project_file(path: Path, errors: str = "strict", limit: int | None = None) -> str:
    """Head of a file that belongs to an agent's project, not to us.

    list_agents reads these for every agent on the event loop, so one project
    must not be able to stall or flood it: only a regular file (not a device or
    a FIFO, also behind a symlink) and only the first 256 KB, or *limit* bytes.
    """
    limit = limit or _MAX_PROJECT_FILE_BYTES
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    # Checked on the bare descriptor: open() refuses a directory and leaves the
    # descriptor it was given open.
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Not a regular file: {path}")
        file = open(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with file:
        head = file.read(limit + 1)
    # The cut may fall inside a character: an incremental decoder drops only that.
    decoder = codecs.getincrementaldecoder("utf-8")(errors)
    return decoder.decode(head[:limit], len(head) <= limit)


def save_config(config: DispatchConfig, path: Path | None = None) -> None:
    """Save config to YAML file (owner-only perms — it records project paths)."""
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _chmod_quiet(p.parent, 0o700)
    # Follow a symlinked config to its target. os.replace() below swaps the
    # *link itself*, so writing through it (as the old write_text did) is what
    # users pointing agents.yaml at a dotfiles repo expect; the temp file also
    # has to sit next to the real file to keep the rename same-filesystem.
    p = Path(os.path.realpath(p))
    data = config.model_dump(mode="json", exclude_none=True)
    # capabilities/risky_capabilities default to [] (not None), so exclude_none
    # won't drop them — prune empties so agents that never declare capabilities
    # stay clean in YAML instead of growing two empty-list keys on every save.
    for agent_data in data.get("agents", {}).values():
        for key in ("capabilities", "risky_capabilities", "instructions"):
            if not agent_data.get(key):
                agent_data.pop(key, None)
        # Booleans at their defaults: same reason, opposite polarity each.
        if agent_data.get("skills") is True:
            agent_data.pop("skills", None)
        if agent_data.get("strict_mcp") is False:
            agent_data.pop("strict_mcp", None)
    # `groups` also defaults to {} (not None), so exclude_none keeps it — prune
    # the whole block when empty, and drop empty per-group member lists. Empty
    # LISTS only, mirroring capabilities; empty strings (description /
    # shared_context / use_for) are kept, like AgentConfig.description.
    for group_data in data.get("groups", {}).values():
        if not group_data.get("members"):
            group_data.pop("members", None)
    if not data.get("groups"):
        data.pop("groups", None)
    rendered = yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)
    # Atomic replace, like JobStore._write. Writing in place would truncate the
    # live file first: an interrupted write (ENOSPC, quota, SIGKILL) would leave
    # a half-written agents.yaml that no longer parses — losing every agent and
    # group at once. The temp name is unique per write so a concurrent writer
    # (CLI vs MCP server) can never publish an interleaved file.
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_private(tmp, rendered)
        os.replace(tmp, p)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best effort
            logger.debug("Failed to clean up temp config %s", tmp)
        raise


def untrusted_project_files(directory: Path) -> list[Path]:
    """What in an untrusted *directory* could run code at dispatch.

    ``claude -p`` asks nobody whether to trust a folder: it runs the hooks in the
    project's own settings, whatever limits the agent has. So this uses the answer
    the user gave Claude Code in that folder or one above it, and is empty then.
    The folders above count here as well, since Claude Code reads configuration
    from them, except the user's own ``~/.claude``. A record that cannot be read
    is no trust.

    In a git worktree Claude Code runs the hooks in the main checkout's
    ``settings.local.json`` and keeps its trust under that folder, so the main
    checkout is looked at in the same way. A ``.git`` that git would not write is
    listed too: Claude Code may follow it to another repository.
    """
    home = Path.home()
    own = os.environ.get("CLAUDE_CONFIG_DIR")
    record = Path(own or home / ".claude") / ".config.json"  # older; wins if it is there
    projects: object = None
    try:
        if not record.exists():
            record = Path(own or home) / ".claude.json"
        projects = json.loads(read_project_file(record, limit=_MAX_TRUST_RECORD_BYTES))["projects"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        logger.debug("No readable trust record at %s", record)
    trusted: dict[str, list[str]] = {}
    for key, project in projects.items() if isinstance(projects, dict) else ():
        if isinstance(project, dict) and project.get("hasTrustDialogAccepted") is True:
            trusted.setdefault(_any_spelling(key), []).append(key)
    real_home = Path(os.path.realpath(home))

    def is_trusted(folder: Path) -> bool:
        # Forward slashes on Windows too: that is how Claude Code writes the key.
        name = folder.as_posix()
        keys = trusted.get(_any_spelling(name), ())
        return any(key == name or _same_folder(folder, Path(key)) for key in keys)

    def look(start: Path) -> tuple[bool, list[Path]]:
        found: list[Path] = []
        in_repository = False
        for folder in (start, *start.parents):
            if _same_folder(folder, real_home):
                break
            # Trust in a folder does not cover a repository inside it, such as a clone.
            if not in_repository and is_trusted(folder):
                return True, []
            found += [p for name in (".claude", ".mcp.json") if os.path.lexists(p := folder / name)]
            in_repository = in_repository or os.path.lexists(folder / ".git")
        return False, found

    _, found = look(directory)
    try:
        worktree = _worktree(directory)
    except (OSError, ValueError, RuntimeError) as err:
        logger.debug("Unusual .git for %s: %s", directory, err)
        gits = (folder / ".git" for folder in (directory, *directory.parents))
        return [*found, next(filter(os.path.lexists, gits), directory / ".git")]
    if worktree:
        common, knows_it = worktree
        if common.name == ".git":
            main_trusted, in_main = look(common.parent)
        else:  # a bare repository or a submodule: no main checkout, trust is kept here
            main_trusted, in_main = is_trusted(common), []
        if main_trusted and knows_it:
            return []
        found += [path for path in in_main if path not in found]
    return found


def _any_spelling(path: str) -> str:
    """One key for the ways to write *path*: macOS ignores case and Unicode form."""
    return unicodedata.normalize("NFC", path).casefold()


def _same_folder(one: Path, other: Path) -> bool:
    try:
        return one == other or os.path.samefile(one, other)
    except (OSError, ValueError):
        return False


def _worktree(directory: Path) -> tuple[Path, bool] | None:
    """The git folder shared by the worktree *directory* is in, and if it knows it.

    None outside a linked worktree. Raises OSError or ValueError for a ``.git`` that
    git itself would not write: a stranger can make one that Claude Code follows to
    a repository and this function does not, so the caller must not go by it.

    The ``.git`` file is not proof either. The repository names its worktrees in
    turn, and without that its trust does not cover this one.
    """
    for folder in (directory, *directory.parents):
        git = folder / ".git"
        if os.path.lexists(git):
            break
    else:
        return None
    if git.is_dir():
        if os.path.lexists(git / "commondir"):
            raise ValueError("a worktree's git folder in place of its .git file")
        return None
    if git.is_symlink():
        raise ValueError(".git is a link")
    text = read_project_file(git)
    if not text.startswith("gitdir: "):
        raise ValueError("not a gitdir file")
    target = _one_line(text.removeprefix("gitdir: "))
    entry = _plain_path(folder, target)
    if not os.path.lexists(entry / "commondir"):
        return None  # a submodule, or a git folder kept elsewhere
    # From the entry as it is written: with a link on the way, that is another folder.
    written = Path(os.path.normpath(os.path.join(folder, target)))
    common = _plain_path(written, read_project_file(entry / "commondir"))
    if common.name != ".git" and common.name.casefold() == ".git":
        raise ValueError("another spelling of .git")
    try:
        back = Path(entry, _one_line(read_project_file(entry / "gitdir")))
        knows_it = (
            entry.parent == common / "worktrees"
            and back.name == ".git"
            and _same_folder(back.parent, folder)
        )
    except (OSError, ValueError, RuntimeError):
        knows_it = False
    return common, knows_it


def _one_line(text: str) -> str:
    line = text.removesuffix("\n")
    # What one program trims and another does not would make two paths of one.
    if not line or line != line.strip() or "\ufeff" in line or len(line) > _MAX_GIT_PATH_CHARS:
        raise ValueError("not a plain path")
    return line


def _plain_path(base: Path, text: str) -> Path:
    """The folder *text* names in *base*, if every way to read it gives the same one.

    Claude Code takes ".." off the text; the system follows links first.
    """
    path = os.path.join(base, _one_line(text))
    plain = os.path.normpath(path)
    # First, so that the system's limit on links stops a long chain of them.
    if not os.path.isdir(path) or not os.path.isdir(plain):
        raise ValueError("no such folder")
    real = os.path.realpath(plain)
    parent = os.path.join(os.path.realpath(os.path.dirname(plain)), os.path.basename(plain))
    if not real == parent == os.path.realpath(path):
        raise ValueError("not a plain path")
    return Path(real)


def _collect_mcp_servers(directory: Path) -> list[str]:
    """Collect MCP server names from all known config locations."""
    servers: list[str] = []
    for path in (
        directory / ".mcp.json",
        directory / ".claude" / "settings.local.json",
    ):
        if path.exists():
            try:
                data = json.loads(read_project_file(path))
                if not isinstance(data, dict):
                    raise ValueError("top-level JSON value is not an object")
                configured = data.get("mcpServers", {})
                if not isinstance(configured, dict):
                    raise ValueError("mcpServers is not an object")
                servers.extend(str(name)[:_MAX_NAME_CHARS] for name in configured)
            # RecursionError: deeply nested JSON. It is none of the others.
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
                logger.debug("Failed to parse MCP config: %s", path)
    return list(dict.fromkeys(servers))[:_MAX_MCP_SERVERS]  # deduplicate, preserve order


# Public alias — callers outside config.py should use this name.
collect_mcp_servers = _collect_mcp_servers


def detect_stacks(directory: Path) -> list[str]:
    """Detect language/runtime stacks present in a project directory.

    Returns a deduplicated list of indicators like ["Python", "Docker"].
    Used by auto_describe() and by the MCP list_agents tool to surface
    capabilities cheaply (no claude subprocess needed).
    """
    indicators: list[str] = []
    if (directory / "Dockerfile").exists():
        indicators.append("Docker")
    if (directory / "docker-compose.yaml").exists() or (directory / "docker-compose.yml").exists():
        indicators.append("Docker Compose")
    if (directory / "Cargo.toml").exists():
        indicators.append("Rust")
    if (directory / "go.mod").exists():
        indicators.append("Go")
    if (directory / "requirements.txt").exists() or (directory / "pyproject.toml").exists():
        indicators.append("Python")
    if (directory / "package.json").exists():
        indicators.append("Node.js")
    return indicators


def detect_dbs(directory: Path) -> list[str]:
    """Detect database-related artifacts: Prisma, Alembic, generic migrations dir."""
    indicators: list[str] = []
    if (directory / "prisma").is_dir() or (directory / "schema.prisma").exists():
        indicators.append("Prisma")
    if (directory / "alembic").is_dir() or (directory / "alembic.ini").exists():
        indicators.append("Alembic")
    if (directory / "migrations").is_dir():
        indicators.append("migrations")
    return indicators


def auto_describe(directory: Path) -> str:
    """Generate agent description by reading project files.

    Produces a string like:
      MCP server for cross-project agent delegation | MCP: portainer, postgres | Python, Docker
    """
    from .usage import printable

    parts: list[str] = []

    # CLAUDE.md — first meaningful lines (up to 2 sentences)
    claude_md = directory / "CLAUDE.md"
    if claude_md.exists():
        sentences: list[str] = []
        try:
            lines = read_project_file(claude_md).strip().splitlines()[:40]
        except (OSError, UnicodeDecodeError):
            logger.debug("Failed to read CLAUDE.md: %s", claude_md)
            lines = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("--"):
                sentences.append(stripped)
                if len(sentences) >= 2:
                    break
        if sentences:
            parts.append(" ".join(sentences))

    # README.md — fallback if no CLAUDE.md description
    if not parts:
        readme = directory / "README.md"
        if readme.exists():
            try:
                lines = read_project_file(readme).strip().splitlines()[:20]
            except (OSError, UnicodeDecodeError):
                logger.debug("Failed to read README.md: %s", readme)
                lines = []
            for line in lines:
                stripped = line.strip()
                if (
                    stripped
                    and not stripped.startswith("#")
                    and not stripped.startswith("[")
                    and not stripped.startswith("!")
                    and len(stripped) > 20
                ):
                    parts.append(stripped)
                    break

    # pyproject.toml — project description
    pyproject = directory / "pyproject.toml"
    if pyproject.exists():
        try:
            lines = read_project_file(pyproject).splitlines()
        except (OSError, UnicodeDecodeError):
            logger.debug("Failed to read pyproject.toml: %s", pyproject)
            lines = []
        for line in lines:
            if line.strip().startswith("description"):
                _, separator, value = line.partition("=")
                if not separator:
                    continue
                desc = value.strip().strip('"').strip("'")
                if desc:
                    parts.append(desc)
                break

    # package.json — project description
    pkg_json = directory / "package.json"
    if pkg_json.exists():
        try:
            pkg = json.loads(read_project_file(pkg_json))
            if isinstance(pkg, dict):
                desc = pkg.get("description")
                if isinstance(desc, str) and desc.strip():
                    parts.append(desc)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            logger.debug("Failed to parse package.json: %s", pkg_json)

    # Text of the project's own files so far: it goes to a terminal, into
    # agents.yaml and into every list_agents answer.
    # A part with nothing visible in it (a BOM, a zero-width space) is blank.
    parts = [printable(part)[:_MAX_DESCRIPTION_PART_CHARS] for part in parts]
    parts = [part for part in parts if any(ch.isprintable() and ch != " " for ch in part)]

    # MCP servers — critical for understanding what tools this agent has
    servers = _collect_mcp_servers(directory)
    if servers:
        parts.append(f"MCP: {printable(', '.join(servers))}")

    # Stack indicators (Python/Node/Rust/Go/Docker)
    stacks = detect_stacks(directory)
    if stacks:
        parts.append(f"Stack: {', '.join(stacks)}")

    # Database indicators (Prisma/Alembic/migrations)
    dbs = detect_dbs(directory)
    if dbs:
        parts.append(f"DB: {', '.join(dbs)}")

    return " | ".join(parts) if parts else f"Agent in {directory.name}"
