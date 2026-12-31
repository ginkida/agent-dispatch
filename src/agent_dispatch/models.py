"""Data models for agent-dispatch."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

_AGENT_NAME_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$"

KNOWN_PERMISSION_MODES = frozenset(
    {
        "default",
        "plan",
        "bypassPermissions",
    }
)


def check_permission_mode(mode: str | None) -> str | None:
    """Return a warning message if mode is unknown, else None."""
    if not mode:
        return None
    trimmed = mode.strip()
    if not trimmed:
        return None
    if trimmed not in KNOWN_PERMISSION_MODES:
        known = ", ".join(sorted(KNOWN_PERMISSION_MODES))
        return f"Unknown permission_mode: {trimmed!r}. Known values: {known}"
    return None


# How much a mode lets an agent do unasked, as the least and the most it may be.
# Unset is the full range: no flag is passed, and Claude Code then takes the mode
# from the user's or the project's own settings. An unknown mode is anything
# short of a bypass. "plan" blocks file edits, but where auto mode is available a
# classifier approves shell commands in it, which "default" denies under -p. "auto"
# has that classifier too, and holds back a bare "Bash" rule that the others apply.
_MODE_RANGE = {
    None: (0, 3),
    "plan": (0, 2),
    "auto": (0, 2),
    "dontAsk": (0, 1),
    "default": (1, 1),
    "bypassPermissions": (3, 3),
}
_UNKNOWN_MODE_RANGE = (1, 2)

# Tools whose name alone includes every rule "Name(...)". Not so for the rest:
# "Edit(path)" also covers Write and NotebookEdit, "Read(path)" Grep and Glob, and
# "WebFetch(domain:...)" the Artifact tool, while the bare name is that one tool.
_NAME_INCLUDES_RULES = frozenset({"Agent", "Bash", "PowerShell", "Skill"})
# The modes in which that is so for allowed tools. In "auto" and "plan" a bare "Bash"
# leaves each command to the classifier, while "Bash(curl *)" skips it.
_BARE_RULES_APPLY = frozenset({"default", "acceptEdits", "dontAsk", "bypassPermissions"})


def raised_permissions(
    before: AgentConfig, after: AgentConfig, settings: Settings
) -> dict[str, dict[str, object]]:
    """The permission fields in which *after* may do more than *before*.

    Compared as the runner applies them, with the settings defaults filled in, so
    clearing a field that falls back to a wider default counts too. What cannot
    be compared for certain counts as a raise.
    """

    def mode(agent: AgentConfig) -> str | None:
        return (agent.permission_mode or settings.default_permission_mode or "").strip() or None

    def tools(own: list[str] | None, default: list[str]) -> list[str]:
        return default if own is None else own

    def covered(tool: str, by: list[str]) -> bool:
        # "Bash" includes "Bash(git log:*)". It must be one rule and nothing else:
        # the CLI splits a value at spaces, so "Read(x) Bash" grants Bash as well.
        rule = re.fullmatch(r"(\w+)\([^()\r\n]*\)", tool)
        return tool in by or (
            rule is not None and rule[1] in _NAME_INCLUDES_RULES and rule[1] in by
        )

    def denied_still(old: list[str], new: list[str]) -> bool:
        # "Read(!x)" takes x out of the deny rules before it. So with a "!" the
        # order counts, and only rules without one may follow the old list.
        if any("!" in tool for tool in new):
            added = new[len(old) :]
            return new[: len(old)] == old and not any("!" in tool for tool in added)
        return all(covered(tool, new) for tool in old)

    raised: dict[str, dict[str, object]] = {}
    old_mode, new_mode = mode(before), mode(after)
    least_before = _MODE_RANGE.get(old_mode, _UNKNOWN_MODE_RANGE)[0]
    most_after = _MODE_RANGE.get(new_mode, _UNKNOWN_MODE_RANGE)[1]
    if new_mode != old_mode and most_after > least_before:
        raised["permission_mode"] = {"from": old_mode, "to": new_mode}

    old = tools(before.allowed_tools, settings.default_allowed_tools)
    new = tools(after.allowed_tools, settings.default_allowed_tools)
    bare_applies = new_mode in _BARE_RULES_APPLY
    # A "!" rule limits the allow rules before it as well: without it they reach further.
    unlimited = any("!" in tool for tool in old) and new not in (old, [])
    if unlimited or not all(covered(tool, old) if bare_applies else tool in old for tool in new):
        raised["allowed_tools"] = {"from": old, "to": new}

    old = tools(before.disallowed_tools, settings.default_disallowed_tools)
    new = tools(after.disallowed_tools, settings.default_disallowed_tools)
    if not denied_still(old, new):
        raised["disallowed_tools"] = {"from": old, "to": new}
    return raised


class AgentConfig(BaseModel):
    """Configuration for a single agent.

    `allowed_tools` / `disallowed_tools` use `None` to mean
    "inherit from settings.default_*" and `[]` to mean "explicitly empty
    (override defaults to no tools)".
    """

    directory: Path
    description: str = ""
    # 0 keeps its historical meaning "inherit settings.default_timeout" (see
    # runner: `agent.timeout or settings.default_timeout`). Negative values are
    # rejected: a negative process deadline expires immediately and bricks
    # the agent with a nonsense error.
    timeout: int = Field(default=300, ge=0)
    max_budget_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    model: str | None = None
    permission_mode: str | None = None
    allowed_tools: list[str] | None = None
    disallowed_tools: list[str] | None = None
    capabilities: list[str] = Field(default_factory=list)
    risky_capabilities: list[str] = Field(default_factory=list)
    # Standing orders for this agent whenever it is dispatched ("read-only SQL
    # only", "never restart a stack unless the task says so"). Appended to the
    # claude system prompt via --append-system-prompt, after the dispatch
    # protocol — so they hold across every task, unlike `context`, which is
    # per call. Empty = nothing appended. Pruned from YAML when empty.
    instructions: str = ""
    # Startup-context trims. Every dispatch with a new task re-writes the whole
    # per-session preamble to the prompt cache (measured on claude 2.1.322:
    # ~32k tokens, most of a short run's cost), so what the agent does not need
    # is paid for on every call. Both default to "unchanged behaviour" and are
    # pruned from YAML at their defaults.
    #   skills=False     -> --disable-slash-commands: no skill/command listing
    #                       (user-level skills included). ~27% of the preamble.
    #   strict_mcp=True  -> --strict-mcp-config: only the agent directory's own
    #                       .mcp.json is loaded; user-scope servers and
    #                       connectors (agent-dispatch itself among them, so no
    #                       nested dispatch) are not. ~11%.
    skills: bool = True
    strict_mcp: bool = False

    @field_validator("directory", mode="before")
    @classmethod
    def expand_home(cls, v: str | Path) -> Path:
        # Reject non-path input as a ValueError, not whatever Path() raises:
        # pydantic wraps ValueError into a ValidationError (which the CLI and the
        # MCP server both turn into an actionable message), but lets a TypeError
        # escape as a raw traceback from every command.
        if not isinstance(v, (str, Path)):
            raise ValueError(f"directory must be a path string, got {type(v).__name__}")
        try:
            return Path(v).expanduser().resolve()
        except (OSError, RuntimeError) as e:  # e.g. unresolvable "~unknown-user"
            raise ValueError(f"invalid directory {v!r}: {e}") from e


class CacheSettings(BaseModel):
    """Cache configuration."""

    enabled: bool = True
    ttl: int = Field(default=300, ge=0)  # seconds; 0 effectively disables
    max_size: int = Field(default=1000, ge=1)  # entries before oldest-first eviction

    @field_validator("ttl", mode="after")
    @classmethod
    def warn_zero_ttl(cls, v: int) -> int:
        # ttl=0 is valid (entries expire immediately) but likely a mistake.
        # Let it through — cache.put() will store, cache.get() will evict.
        return v


class Settings(BaseModel):
    """Global settings for agent-dispatch."""

    # ge=1, not ge=0: this is the value an agent falls back to, so 0 would make
    # every dispatch time out instantly with no way to override it per agent.
    default_timeout: int = Field(default=300, ge=1)
    default_max_budget_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    default_permission_mode: str | None = None
    default_allowed_tools: list[str] = Field(default_factory=list)
    default_disallowed_tools: list[str] = Field(default_factory=list)
    max_dispatch_depth: int = Field(default=3, ge=1)
    max_concurrency: int = Field(default=5, ge=1)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    # Opt-in retention sweep: when > 0, terminal jobs older than this many days
    # are deleted at server start. Every async dispatch AND every return_ref
    # dispatch writes a job file that nothing removes on its own — dispatch_gc
    # has to be called by hand — so the directory only ever grows, and
    # JobStore.list() (dispatch_jobs, stale-job recovery) parses every file in
    # it. Defaults to 0 (**off**) on purpose: job records are the user's own
    # history of past dispatches, and deleting them is not reversible, so it
    # must be an explicit choice rather than something a version bump starts
    # doing to an existing install.
    job_retention_days: int = Field(default=0, ge=0)
    # Send every dispatched agent the dispatch protocol as an appended system
    # prompt: it is running non-interactively, nobody will answer a question,
    # its time/spend budget, lead with the outcome, end with a STATUS line
    # (parsed into DispatchResult.outcome). Off = raw `claude -p` behaviour,
    # for CLIs that predate --append-system-prompt or for A/B comparison.
    dispatch_protocol: bool = True
    # Append one line per dispatch to <config dir>/usage.jsonl: agent, ok,
    # cost, duration, turns, outcome, error type, caller. It is what makes
    # "which agent burns money / how long does this one actually take"
    # answerable (CLI `stats`, the timing block in inspect_agent, the
    # timeout hint's suggested value). Owner-only, rotated at ~2 MB, and
    # written with a single atomic append so concurrent servers can share it.
    usage_log: bool = True
    # Let the MCP tools widen an agent's permissions. Off by default: what a
    # session reads (a web page, an email) can talk it into calling update_agent,
    # and that call looks harmless. From a terminal it is always possible.
    mcp_can_raise_permissions: bool = False


def validate_agent_name(name: str) -> str:
    """Validate agent name: alphanumeric, hyphens, underscores, no leading special chars."""
    import re

    if not re.fullmatch(_AGENT_NAME_PATTERN, name):
        raise ValueError(
            f"Invalid agent name: {name!r}. "
            "Use only letters, digits, hyphens, and underscores. "
            "Must start with a letter or digit."
        )
    return name


class GroupMember(BaseModel):
    """One member of a dispatch group: a reference to an existing agent.

    `agent` is the name of an agent in `DispatchConfig.agents`. `use_for` is a
    short, group-contextual hint ("dispatch me when...") that helps the
    orchestrating LLM route within the group. It is descriptive only — never
    passed to the `claude` CLI.
    """

    agent: str
    use_for: str = ""

    @field_validator("agent")
    @classmethod
    def _valid_agent(cls, v: str) -> str:
        return validate_agent_name(v)


class DispatchGroup(BaseModel):
    """A named, descriptive group of agents for coordinated cross-project work.

    A group is a *layer*, not an execution engine: there is no router and no
    state machine — the orchestrating LLM coordinates using the normal dispatch
    tools. The two text fields target two different audiences:

    - `description` is ORCHESTRATOR-facing (how to coordinate the group, who to
      call for what). It is surfaced by list_groups/inspect_group but is NEVER
      injected into a member's prompt.
    - `shared_context` is MEMBER-facing FACTS (stack names, counter ids,
      conventions) that hold regardless of which member reads them. It is
      auto-injected into dispatches made with `group=`.

    `members` reference agents by name. Membership is many-to-many: a shared
    gateway agent (e.g. infra, analytics) can belong to several groups.
    """

    description: str = ""
    shared_context: str = ""
    members: list[GroupMember] = Field(default_factory=list)


class DispatchConfig(BaseModel):
    """Top-level config: agents + groups + settings."""

    agents: dict[str, AgentConfig] = Field(default_factory=dict)
    groups: dict[str, DispatchGroup] = Field(default_factory=dict)
    settings: Settings = Field(default_factory=Settings)

    @model_validator(mode="after")
    def _validate_group_names(self) -> DispatchConfig:
        # Validate only the group KEYS (cheap, keeps prompt-label construction
        # provably safe regardless of how the YAML was hand-authored).
        # Deliberately does NOT check that each member's agent exists — gateway
        # agents are shared and a hard cross-ref check would make removing one
        # brick config load (every CLI command + MCP call dies in load_config).
        # Dangling refs are flagged at read time (list_groups/inspect_group) and
        # blocked at CLI mutation time instead.
        for name in self.groups:
            validate_agent_name(name)
        return self

    def unknown_group_members(self, group: DispatchGroup) -> list[str]:
        """Member agent names in `group` that aren't in `self.agents` (sorted, deduped)."""
        return sorted({m.agent for m in group.members if m.agent not in self.agents})


class DispatchResult(BaseModel):
    """Result of a dispatch call."""

    agent: str
    success: bool
    result: str
    session_id: str | None = None
    cost_usd: float | None = None
    duration_ms: int | None = None
    num_turns: int | None = None
    # Journal-only telemetry: never inflate tool responses or persisted jobs.
    token_usage: dict[str, Any] | None = Field(default=None, exclude=True)
    error: str | None = None
    error_type: str | None = None  # e.g. permission, timeout, usage_limit, cli_error
    # Set when response_format="json" was requested AND the agent's result
    # parsed cleanly. None means: not requested, or requested but unparseable.
    parsed_result: Any | None = None
    # Tools the claude CLI refused to run (from `permission_denials` in its
    # JSON output). Non-empty even on success=True — the agent may have
    # completed with an incomplete answer because a tool was blocked.
    denied_tools: list[str] | None = None
    # Actionable guidance for a degraded result or account usage limit.
    hint: str | None = None
    # True when cost_usd exceeded the agent's max_budget_usd (or the settings
    # default). Post-hoc only — the money is already spent, the dispatch is
    # NOT failed for it. None means: no budget configured, or within budget.
    budget_exceeded: bool | None = None
    # The agent's own verdict on its work, from the trailing `STATUS:` line the
    # dispatch protocol asks for: "done", "partial" or "blocked". None when the
    # agent did not report one (protocol off, JSON mode, or it just didn't).
    # Descriptive: never flips `success`. partial/blocked are not cached.
    outcome: str | None = None

    def is_complete(self) -> bool:
        """True for an answer nothing is known to be missing from.

        The one definition of "successful but degraded", shared by the cache
        (which must not replay such an answer) and the job polling view.
        """
        return (
            self.success
            and not self.denied_tools
            and not self.budget_exceeded
            and self.outcome not in ("partial", "blocked")
        )

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _finite_cost(cls, value: object) -> float | None:
        # Optional accounting metadata must not discard an already-paid result.
        # Reuse the disk-number boundary when reading stored job records too.
        from .usage import as_float

        number = as_float(value, default=math.nan)
        return number if math.isfinite(number) else None

    @field_validator("duration_ms", "num_turns", mode="before")
    @classmethod
    def _plain_count(cls, value: object) -> int | None:
        # Same rule as _finite_cost: these come straight from the CLI's JSON, and
        # a strict `int` field turned 1234.5, "n/a" or "inf" into a ValidationError
        # (a ValueError) that escaped runner.dispatch, the journal wrapper and the
        # MCP guard — losing a billed answer over a telemetry field.
        # bool first: float(True) == 1.0 would pass as "one turn".
        if value is None or isinstance(value, bool):
            return None
        from .usage import as_float

        number = as_float(value, default=math.nan)
        if not math.isfinite(number) or number < 0:
            return None
        return int(number)
