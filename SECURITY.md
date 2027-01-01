# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, please report it via [GitHub Security Advisories](https://github.com/ginkida/agent-dispatch/security/advisories/new).

**Do not** open a public issue for security vulnerabilities.

## Supported Versions

| Version | Supported |
|---------|-----------|
| latest release | Yes |
| anything older | No — upgrade first |

## Threat Model

`agent-dispatch` runs `claude -p` subprocesses in configured directories on
behalf of a calling Claude Code agent. The MCP caller and the agent
configurations are part of the same trust domain as the user running the
server — this is a developer tool, not a multi-tenant service. With that in
mind, the security-relevant areas are:

### Subprocess execution
- Processes are started from an **argument list** (never `shell=True`), so
  there is no shell injection.
- The task, context, goal and group facts go to the agent through **stdin**,
  never the command line: they cannot be parsed as a flag and do not show up in
  the process list. Versions before 0.20.2 passed them as an argument, and a
  task starting with `-` was read by the `claude` CLI as an option.
- The dispatch protocol and an agent's `instructions` are still passed with
  `--append-system-prompt`, so other users of the same machine can see them in
  the process list. Keep secrets out of `instructions`.
- **Argument injection is guarded.** Structured fields placed next to a CLI
  flag (`session_id` → `--resume`, `model` → `--model`, `permission_mode`,
  and tool names) are rejected if they start with `-`, which the `claude`
  CLI would otherwise parse as a *separate* flag. See
  `runner._reject_flaglike` / `runner.ArgInjectionError`.

### Permission escalation (`bypassPermissions`)
- Setting `permission_mode: bypassPermissions` (or a permissive
  `default_permission_mode`) disables Claude Code's permission prompts for
  that agent — it can use any tool without confirmation. Only enable it for
  agents whose project directories you trust. Prefer `allowed_tools` /
  `disallowed_tools` for least privilege.
- The MCP tools `add_agent` and `update_agent` cannot widen permissions (since
  0.21.0, unless `mcp_can_raise_permissions` is set): text that a session has
  read could talk it into the call. This is a guard rail, not a boundary. A
  session that may run shell commands can run the CLI or edit `agents.yaml`,
  subject to its own permission prompts. A session can also remove an agent and
  add it again, which leaves it with the defaults from `settings`, so put the
  limits you want for new agents in `default_disallowed_tools`. An agent with
  its own `disallowed_tools` does not inherit that list: repeat them there.
- A dispatch runs the hooks in the settings of the agent's folder, whatever the
  agent's own limits are. So `add_agent` refuses a
  folder with a `.claude` directory or `.mcp.json` unless you have trusted it in
  Claude Code. Trust in a folder above it counts, but not for a git repository
  inside that folder. For a git worktree it looks at the main checkout as well,
  whose local settings apply there. It looks only when the agent is added: files
  that appear later run too. `agent-dispatch add` does not check, so look at the
  folder first.
- A dispatched agent running with broad permissions can, in principle, start
  its own `claude`/dispatch chain. Recursion depth (`AGENT_DISPATCH_DEPTH`,
  bounded by `max_dispatch_depth`) is **best-effort**: it crosses the process
  boundary via an environment variable, so a deliberately hostile agent that
  clears its environment can reset the counter. It protects against accidental
  A→B→A loops, not against an adversarial agent.

### On-disk state
- Async/`return_ref` job records persist to
  `~/.config/agent-dispatch/jobs/<job_id>.json` (override with
  `AGENT_DISPATCH_JOBS_DIR`). They contain the full task, context, and result,
  which may include sensitive output. Files are written `0o600` and the
  directory `0o700` (owner-only). Call `dispatch_gc()` periodically to purge
  old results.
- `agents.yaml` is written `0o600`. It records project paths and permission
  settings.
- `job_id`s are unauthenticated 32-char hex UUIDs — anyone who can call the
  MCP tools and knows a `job_id` can read its result. Don't relay `job_id`s
  over untrusted channels. Caller-supplied `job_id`/`ref` values are validated
  (`^[0-9a-f]{32}$`) before any filesystem access, blocking path traversal.

### Environment & directories
- The dispatched subprocess inherits the **full parent environment**
  (`os.environ.copy()`) — necessary for `claude` to find its credentials.
  Keep secrets you don't want dispatched agents to see out of the shell that
  launches the server.
- Agent directories are resolved to absolute paths via `Path.resolve()` and
  must exist at registration time.

### Cost
- `max_budget_usd` (per agent or as a default) caps spend per dispatch.

## Reproducibility & CI

Third-party GitHub Actions are pinned to commit SHAs, and the build tools to
versions and hashes (`.github/release-tools/requirements.txt`); workflows run with
least-privilege `permissions`. The job that can publish does not run the build. Releases publish to PyPI via OIDC Trusted
Publishing (no long-lived tokens).
