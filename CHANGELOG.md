# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.2] - 2027-01-01

### Security
- `update_agent` and `add_agent` took these for a narrower limit, and refuse them now:
  - a deny rule with `!`, such as `Read(!.env)`, which cancels the deny rules
    before it. Rules without `!` can still be added after the existing list.
  - `Edit` in place of `Edit(path)`, and the same for `Read` and `WebFetch`. With a
    path the rule covers other tools too, such as `Write`. This holds for
    `allowed_tools` as well: `Edit(path)` is not narrower than `Edit`.
  - `Bash(curl *)` in place of an allowed `Bash`, unless the agent's mode is
    `default`, `acceptEdits`, `dontAsk` or `bypassPermissions`. In auto and plan mode
    a classifier reviews the commands of a bare `Bash`, but not those of such a rule.
  - `permission_mode: plan` for an agent in another mode or in none. Where auto mode
    is available, the classifier can approve shell commands in plan mode. Only
    `bypassPermissions` can still be changed to `plan`.
  - `default` in place of `auto` or `dontAsk`.
  - an `allowed_tools` list without its `!` rule, or with that rule moved.
- `add_agent` checks the main checkout of a git worktree too: Claude Code runs the
  hooks in its `.claude/settings.local.json`. A `.git` file or link that git itself
  would not write is refused.
- In `add_agent`, trust in a folder no longer covers a git repository inside it, such
  as a clone or a submodule. Claude Code asks about those separately.

### Fixed
- `add_agent` accepts a trusted folder when it is a worktree of a trusted repository,
  or when its path is written in another letter case or Unicode form.
- `add_agent` works when Claude Code's own folder cannot be read. That counts as no trust.
- `update_agent` accepts `dontAsk` in place of `default` or `acceptEdits`.
- The command in a refusal of `update_agent` has everything the call asked for. It
  left out the budget, timeout, model, description, labels and instructions.
- A refused `add_agent` gives one `agent-dispatch add` command for the whole request.
  Before, the hint said to repeat the call without the refused fields first.
- That command names a relative `AGENT_DISPATCH_CONFIG` by its full path.
- `" none "` with spaces clears a field in `update_agent`, as in the CLI.

## [0.21.1] - 2027-01-01

### Security
- `update_agent` and `add_agent` took a value such as `Read(x) Bash` for a narrower
  `Read`, but the `claude` CLI reads two rules in it and grants `Bash`. Only a
  single rule counts as narrower now.
- `add_agent` refuses a folder with a `.claude` directory or `.mcp.json`, there or
  above it, that you have not trusted in Claude Code. A dispatch runs the hooks of
  such a folder even with `permission_mode: plan`. The answer has the command for
  you to run. `agent-dispatch add` in a terminal works as before, and so does
  `mcp_can_raise_permissions: true`.

## [0.21.0] - 2026-12-31

### Changed
- **`add_agent` and `update_agent` no longer widen permissions.** A call that
  would let an agent do more (`permission_mode`, `allowed_tools`,
  `disallowed_tools`) is refused with the `agent-dispatch update` command for
  the user to run. Something a session has read could talk it into such a call.
  Set `mcp_can_raise_permissions: true` to keep the old behavior.
- Hints about denied tools in a dispatch result name those tools in that command
  and no longer suggest `bypassPermissions`.

### Fixed
- `dispatch_dialogue`: the requester saw only the first 200 characters of the
  topic. It now gets all of it in its first turn.
- `agent-dispatch job <id>` cut an error at 300 characters, in the middle of the
  command it suggests. It now shows 2000 and says when there is more.

### Security
- Releases are built with pinned, hash-checked tools, in a job that has no right
  to publish.

## [0.20.2] - 2026-12-31

### Security
- The task text could be read by the `claude` CLI as a command-line option. `-p`
  takes no value, so a task that started with `-` and came without `caller`,
  `goal` or `context` was an option: a crafted one ran a shell command whatever
  the agent's `permission_mode` and tool lists. The prompt now goes to the
  agent's stdin. It no longer appears in the process list either.
- `caller` is reduced to one short line in the system prompt, so it cannot add
  sections such as "Standing instructions".
- CLI commands no longer print escape sequences that come from agents, callers
  or project files.
- `agents.yaml` and job files are created readable by their owner only, instead
  of being restricted a moment later.

### Fixed
- A task that starts with a dash, such as a Markdown list, failed with "unknown
  option". In a terminal, put `--` before such a task:
  `agent-dispatch test <agent> -- "- first item"`.
- One project's `.mcp.json` could break or stall `list_agents` for every agent:
  deeply nested JSON raised, a device file was read forever, and a huge server
  name was returned whole. Project files are now read up to 256 KB.
- An absurdly nested JSON answer lost the paid result. The raw text is kept and
  `parsed_result` stays empty when it is nested deeper than 64 levels.

## [0.20.1] - 2026-12-31

About 1% of real calls never got an answer: a starting agent took them from the
server's input.

### Added
- Every tool that waits (`dispatch`, `dispatch_session`, `dispatch_parallel`,
  `dispatch_stream`, `dispatch_dialogue`, `dispatch_wait`) sends a progress
  notification once a minute to a client that asks for progress, as Claude Code
  does. It aborts a call after 30 minutes without one, and the log messages of
  `dispatch_stream` do not count, so a dispatch allowed to run for two hours
  could not be awaited.

### Fixed
- A dispatched agent no longer inherits the server's stdin, which is the
  client's request channel. `claude -p` reads stdin at startup and sometimes took
  the next request: the server never saw that call, the session waited 30 minutes
  for the client to give up, and the agent that took it hung until its timeout.
  Every other dispatch also waited 3 seconds at startup for input that never came.

## [0.20.0] - 2026-12-22

The nothing-lost round, from an audit of real use: 30 days of the usage journal
and about 1,400 real calls to these tools.

### Added
- `dispatch(session_id=...)` and a per-item `session_id` in `dispatch_parallel`
  continue an agent session, as `dispatch_session` does. Callers were already
  passing it: it was silently ignored, and the follow-up ran in a fresh session
  that knew nothing, with `success: true`.
- A synchronous dispatch that the client aborts or cancels saves its result as a
  finished job, as do finished dialogue turns and parallel items of an
  interrupted call. The agent kept running and was billed, but the answer and its
  `session_id` were dropped. Find it with `dispatch_jobs`, read it with
  `fetch_result`.

### Changed
- Tools return plain text only. FastMCP also sent `structuredContent` with the
  same JSON escaped a second time, and Claude Code showed the model that copy.
  A client that reads `structuredContent.result` must read the text content.
- Requires `mcp>=1.27`: earlier releases do not cancel a running call when the
  client disconnects, so its result could not be saved.
- `dispatch_parallel` rejects unknown item keys and non-string `context`,
  `caller`, `goal` and `response_format` before anything runs.
- `dispatch_wait` leaves out the progress trace and the echo of the request once
  the job has a complete answer. `dispatch_status` is unchanged.
- The dispatch protocol asks for the reason on the `STATUS:` line itself, so the
  journal's `why` no longer falls back to an unrelated last sentence.
- The instructions say what resuming a session costs after an hour.

### Fixed
- `return_ref=True` with an unwritable jobs directory lost the paid answer. It is
  now returned inline, with a `hint`.
- Two turns of one session could run at once when the first was synchronous,
  typically a retry of an aborted call. The second one is now refused.
- `stats`: `resumable?` no longer counts dispatches that started before the
  session had finished, and no longer reads as a possible saving.

## [0.19.0] - 2026-12-11

The sharp-edges round: `dispatch_stream` joins groups, `dispatch_session` no
longer resumes a session an async job holds, and the usage journal answers why
work stopped and how often a session could have been resumed — over MCP too.

### Added
- `dispatch_stream(group=...)`: the same membership check and shared-context
  injection as the other dispatch tools. It was the only one without it.
- MCP `usage_stats` exposes journal totals with day and agent filters. CLI
  `stats --by caller` and MCP `usage_stats(by="caller")` group usage by caller,
  including a `(none)` group for dispatches without one.
- The usage journal records short reasons for partial and blocked dispatches.
  `agent-dispatch stats` shows each agent's three most frequent reasons in text
  and JSON when available.
- `agent-dispatch stats` counts fresh dispatches within one hour of a session
  for the same agent and caller and reports their spend. This is an upper bound
  on opportunities to resume because different topics also count.

### Fixed
- `dispatch_session` refuses a `session_id` held by a pending or running
  `dispatch_async` job, with the same `error` + `active_job_id` payload as
  `dispatch_async`. Before, it ran a second `--resume` of the session beside
  the job. The check is read-only (`JobStore.active_for_session`, sharing the
  scan with `create`) and reserves nothing. Unlike `create`, it cannot retire a
  pending job past the sweep bound, so such a job still blocks the session
  until `dispatch_cancel` releases it.
- A result whose last line was a long run of whitespace stalled the whole
  server: the STATUS-line regex backtracked quadratically (64k spaces held the
  GIL for ~25 s, so moving the work off the event loop did not help); a
  `STATUS:` followed by such a run took 47 s. The regex now uses one character
  class per gap, which is linear, and the line is stripped before matching.
- `stats --json` printed a mislabelled "non-finite value" error and exited 1
  when a hand-edited journal record decoded to a lone surrogate; it now emits
  escaped, valid JSON. MCP `usage_stats` returns an error envelope instead of
  raising when the journal path is unusable, and a deeply nested journal line
  is skipped like any other unreadable one.

## [0.18.0] - 2026-11-20

The background-continuation round: an async job can now continue a session,
join a group and hand back a reference instead of the full text, and polling a
job no longer returns the whole task and context on every call.

### Added
- `dispatch_async(session_id=...)` continues an existing agent session in the
  background (the streaming runner now passes `--resume`, with the same
  per-call cost accounting as `dispatch_session`). A session holds at most one
  pending or running job: a second `dispatch_async` for it returns `error` plus
  `active_job_id`, and the error names the `dispatch_wait` / `dispatch_cancel`
  calls for that job. The check and the new record are published under the
  cross-process job lock. A running job whose start time and last file update
  are both over an hour old no longer holds the session; a pending job older
  than a day is failed and replaced (the bounds startup recovery already uses).
  Limit: `dispatch_session` does not check this reservation — do not use it on
  a session whose async job is still active.
- `group=` on `dispatch_async` and `dispatch_session`: membership is validated
  before anything runs, and the group's `shared_context` goes before the
  caller's context — the same string in the job record and in the prompt.
- `dispatch_async(return_ref=True)`: a successful job's `result` in
  `dispatch_status` / `dispatch_wait` is `{ref, summary, session_id, ...}`
  instead of the full text; `fetch_result(ref)` reads it. Failed jobs keep their
  error and result inline.
- A `usage_limit` failure also carries its advice in `hint` (it stays in
  `error` too), so a caller can act on it without parsing the error text.

### Changed
- **Polling payload shape.** `dispatch_status`, `dispatch_wait` and
  `fetch_result` on a job without a result return `task_preview` and
  `context_preview` (first 120 characters, one line) instead of the full `task`
  and `context`. The job file and `agent-dispatch job <id> --json` keep the
  complete text. A caller that read `task` / `context` from these tools must
  switch to the previews or to the CLI.
- The usage-limit hint names the limit Claude reported — a model
  ("Fable limit") or a period ("weekly limit") — and its reset time. It no
  longer claims the limit is account-wide: a model limit is not.

### Fixed
- Model and period limits (`You've hit your Fable limit`, `Weekly limit
  reached`, `5-hour limit reached ∙ resets 3pm`) were reported as `cli_error`;
  they are `usage_limit` now. A period phrase counts only in the shapes Claude
  prints (`… limit reached`, `… limit · resets …`, `… session limit resets …`),
  so another service's `daily limit of 5000 requests reached` or `Daily Limit
  Exceeded`, or `Permission denied while changing the daily limit`, is not
  mistaken for it.
- A worker thread that cannot start fails its job instead of leaving it
  `pending`.
- A running job whose agent stayed silent for over an hour — one long tool
  call, such as a nested dispatch — looked abandoned: the next server to start
  marked it failed, and the worker's result, already paid for, was then
  refused. The worker now touches its job file once a minute, so liveness no
  longer depends on the agent emitting progress.
- A task, context or group `shared_context` containing a NUL character raised
  out of `dispatch` / `dispatch_session` / `dispatch_stream` instead of
  returning a `cli_error` result.

## [0.17.0] - 2026-11-10

The cost round, driven by measurements on the live CLI rather than by reading
code: what a dispatch pays for before the agent does anything, and what the
journal was getting wrong about resumed sessions.

### Added
- Per-agent startup-context trims, both opt-in: `agent-dispatch update <name>
  --no-skills` (sends `--disable-slash-commands`) and `--strict-mcp` (sends
  `--strict-mcp-config` with the agent directory's own `.mcp.json`). A dispatch
  with a new task re-writes the whole session preamble to the prompt cache —
  about 32k tokens on claude 2.1.322 — and these cut the cold-start cost by 27%
  and 11% (43% together) in a live measurement. `describe` and `inspect_agent`
  show them when set; `doctor` checks that the installed CLI knows the flags.
  Restart running sessions before enabling them: a server on an older release
  drops keys it does not know the next time it saves the config.
- Usage journal records input, output, cache-read and cache-write tokens plus
  the highest-cost model reported by the CLI, including failed and budget-stopped
  runs. `agent-dispatch stats` shows token totals, cache percentages and each
  agent's most frequent model; `--json` includes counts and measurement coverage.
  Token metadata stays out of tool responses, job files and discovery profiles.

### Fixed
- A resumed session's cost was counted again on every `dispatch_session`.
  Since claude 2.1.277 `total_cost_usd` covers the whole session on `--resume`;
  the result and the journal now carry the call's own cost (the difference from
  the session's last journaled total), so `stats` no longer overstates spend and
  a cheap follow-up no longer raises `budget_exceeded` on the session's history.
  Sessions the journal has not seen, and runs with `usage_log: false`, keep the
  reported figure.
- `return_ref` payloads dropped `budget_exceeded`.

## [0.16.0] - 2026-09-30

The process-control round. One concurrency limit now covers every dispatch
path and serves callers in arrival order; ordinary dispatch runs on the same
bounded two-reader design as streaming; and a round of adversarial review
aimed at pipes, process groups and cancellation closed the cases where a
finished run waited out its whole timeout, a detached descendant hung a
dispatch forever, or a paid result was thrown away over optional metadata.
Scripts get machine-readable `doctor`, `jobs` and `job` output.

### Added
- CI verifies clean wheel installation on Python 3.10 and 3.13, distribution
  metadata, and a real MCP stdio connection. `scripts/check_install.py` checks
  CLI/MCP interoperability and full-result export with isolated temporary data.
- `doctor --json` emits a versioned diagnostic report with checks, severity,
  counts, and remediation details. `--strict` makes warnings fail the command,
  for installation checks in scripts.
- `agent-dispatch jobs --json` exports compact summaries; `job <id> --json`
  exports the full record, including untruncated results and session metadata.
- Filter job history by exact agent name with `jobs --agent NAME` or
  `dispatch_jobs(agent="NAME")`, including history for removed agents.
- Preview history cleanup with `agent-dispatch gc --dry-run` and
  `dispatch_gc(dry_run=True)`. Both use the same eligibility rules as deletion.

### Fixed
- Non-finite budgets are rejected before CLI/MCP mutations and during YAML
  loading. Invalid numeric fields in parallel dispatch return an error before
  any task starts, including values that overflow integer conversion.
- Ordinary dispatch now kills the process group on timeout, stopping descendants
  that could continue work after the call failed. Pipe reads are concurrent and
  cleanup is bounded even when a descendant detaches from the group.
- A complete CLI result from ordinary dispatch survives a cleanup timeout,
  preserving the paid answer, cost, session and error classification. Partial
  output still returns a resumable timeout.
- Running-job cancellation kills the process group, including descendants
  holding output pipes open. A compatibility retry racing cancellation is
  stopped too; the cancelled state is persisted before any kill.
- Streaming ignores malformed progress events without losing the final paid
  result. Failed process registration cleans up the child and its pipes.
- Cache keys include the agent configuration and dispatch defaults. Edits from
  the CLI, another server, or YAML cannot reuse an old answer, and workers
  finishing under an older configuration cannot overwrite current answers.
- The process-tree timeout regression test synchronizes subprocess setup before
  its one-second deadline, avoiding startup-related failures on busy machines.
- Non-finite and overflowing numeric metadata no longer poison usage reports
  or crash server diagnostics. Invalid optional result costs are omitted while
  preserving the dispatch output; journal records omit non-finite costs.
- Doctor's server counts and version drift now use one registry snapshot,
  avoiding inconsistent totals when servers start or exit during a check.
- Two diagnostic tests now mock Claude discovery; a shared test guard rejects
  accidental launches of the real Claude CLI.
- Streaming progress uses a bounded tail instead of an unlimited queue.
  Slow clients receive an explicit omitted-message count; disconnected clients
  stop retaining progress. Full dispatch results remain intact.
- All dispatch paths now share `max_concurrency` within a server process.
  Mixing ordinary and background jobs no longer allows twice the configured
  number of subprocesses. Changing the limit preserves occupied slots.
- Cancelling a streaming tool call keeps its concurrency reservation until the
  worker finishes, just like an ordinary dispatch.
- Damaged job records cannot redirect status updates or stale recovery to a
  different job: all reads verify the internal ID against the filename.
- Invalid and non-finite job timestamps are rejected at the read boundary.
  Unreadable records are preserved, including during history cleanup.
- Job IDs with trailing newlines are rejected before file access.
- Agent and group name validation rejects trailing newlines instead of accepting
  a partial regular-expression match.
- Ordinary dispatch completes when the CLI exits and its stdout closes, instead
  of waiting for stderr. A stdio MCP server that inherited stderr no longer
  turns a finished run into a full-timeout wait, and a real CLI error (for
  example a usage limit) is no longer reported as a timeout.
- Streaming dispatch and running-job cancellation are bounded even when a
  descendant leaves the process group while holding stdout; the concurrency
  slot is released.
- A process group is never signalled after its leader was reaped, so a recycled
  PID cannot direct the kill at an unrelated process group.
- The shared concurrency limit serves waiters in arrival order. Background jobs
  queued later can no longer starve an ordinary, streaming or parallel call.
- Cancelling an owned job between its start and its process spawn now cancels
  it instead of reporting it as belonging to another server. A job record that
  cannot be read at spawn no longer makes the worker kill its own process.
- Malformed `duration_ms`, `num_turns` or `session_id` in CLI output no longer
  discard the paid result; a bad session id falls back to the generated one.
- Usage reports ignore implausible journal values, so totals cannot overflow;
  `stats --json` never prints `Infinity`.
- `doctor` survives non-UTF-8 `claude mcp list` output and an unreadable config
  directory (JSON is still emitted). Its old-CLI warning accounts for
  `dispatch_protocol` and per-agent instructions, so applying its remedy clears
  it under `--strict`.
- `gc`, `gc --dry-run` and `cancel` report job-storage errors instead of
  printing a traceback.
- The test guard against launching the real Claude CLI now fails the test even
  when the launch happens in a background worker thread.
- A failing progress callback (for example a full disk while an async job
  writes its progress) no longer kills the run or discards its paid result and
  session. If the reader threads cannot be started, the spawned process is
  killed instead of running unsupervised.
- `dispatch_cancel` reports `already_terminal` when this server's own job
  finishes during the cancel, instead of claiming another server owns it.
- A lone surrogate escape in an agent's answer (typically a hand-escaped emoji
  in a `response_format="json"` reply) no longer makes `dispatch`,
  `dispatch_session`, `dispatch_stream` or `return_ref` raise instead of
  answering, and no longer costs an async job its paid result. It is replaced
  with U+FFFD where the CLI output is parsed.

## [0.15.1] - 2026-09-09

Three defects in 0.15.0's own new code, found by re-auditing it the way this
project audits everything else — the fix is the most likely place for the next
bug, and a new file is a new place for an old one.

### Fixed
- **A corrupt number in the journal or the server registry crashed the command
  you run to diagnose it.** `float("abc")` raises **ValueError**, which is
  neither a `json.JSONDecodeError` nor an `OSError`, so one hand-edited or
  torn-written character made `agent-dispatch stats --days 7` and
  `agent-dispatch doctor` end in a traceback instead of skipping the record.
  This is the same escape route as the `UnicodeDecodeError`-is-a-`ValueError`
  round in 0.12.1. All three sites now coerce through one shared
  `usage.as_float`: an undatable record falls outside the window, a registry
  entry with a mangled timestamp sorts last.
- **`stats --json` printed prose instead of JSON when the journal was empty** —
  which is precisely the state of a fresh install, and therefore the first
  thing a script piping it would hit. It now always emits the report object.
- Doc drift: `AGENTS.md` carried a stale test count.


## [0.15.0] - 2026-09-09

The measurement round. 0.14.0 told a dispatched agent how to behave; this one
records what actually happened. Four live dispatches through the new protocol
came back **5/5 with a STATUS line and 0/5 ending in a clarifying question**,
covering every branch of the protocol. The case it was built for: an ambiguous
task ("how many users signed up in 30 days?", no project named) where the agent
stated its assumption, counted across every database, and returned `done`
rather than asking. A tool-less agent returned `blocked`. And under a
deliberately tight 45s budget an agent scoped the work down, delivered what it
had, listed three specific gaps ("31 mirrors, not 32 — I did not check which";
"HEAD only"; "mirrors may be stale") and returned `partial` with a resume hint —
a result the cache then refuses to store, so the retry runs fresh.

### Added
- **Usage journal + `agent-dispatch stats`.** Every dispatch appends one line to
  `usage.jsonl` — agent, ok, cost, duration, turns, outcome, error type, caller;
  cache hits too, flagged `cached`. `stats [--days N --agent X --json]` turns it
  into spend, median/p90 durations, outcome and failure counts per agent. Until
  now `cost_usd` and `duration_ms` were returned once and discarded, so "which
  agent burns money" had no answer and the only timing knowledge in the system
  was hand-written prose in agent descriptions. Recording is one `O_APPEND`
  write capped under `PIPE_BUF`, so the CLI and all running servers share one
  file with no lock; it rotates at ~2 MB keeping two generations; a failure to
  write it can never fail a dispatch. Off with `settings.usage_log: false`.
- **`typical` in `list_agents` and `inspect_agent`** — measured median/p90
  seconds and median cost from that agent's own recent runs, so a caller can
  size `timeout_seconds` from data instead of from a description. Absent below
  three recorded dispatches: no data beats a "typical" derived from two runs.
  Costs ~115 bytes per agent (3.6% of a discovery payload).
- **`error_type: "usage_limit"`** for the Claude *account's* rate/session limit,
  observed live during this round's evaluation (`You've hit your session limit ·
  resets 6pm`) — it used to land in the generic `cli_error` bucket. The hint
  names the reset time and says the limit is account-wide, so dispatching a
  different agent is not a workaround, and nothing was billed.
- **`doctor` now names the sessions running stale code.** Each server registers
  `<config dir>/servers/<pid>.json` and holds an advisory lock on it for life;
  `doctor` reports live servers by version and prints the pid and age of every
  one still on an older release. A Python process holds its modules for life, so
  an upgrade reaches an open Claude Code session only when it restarts — on this
  machine 18 servers were running previous code with no way to tell which.
  Liveness is the lock, not the PID: a recycled PID cannot fake a live server
  and a SIGKILLed one cannot linger.

### Changed
- **A timeout error now suggests a number, not a doubling.** With enough history
  the message names the value that would have covered this agent's real p90
  (padded 50%). Doubling the current timeout was wrong in both directions.

### Fixed
- Discovery no longer pays for the journal on the event loop: profiles are
  memoized on the journal's (path, size, mtime) and read a narrower tail than
  the report. Measured on a full 2 MB journal, `list_agents` went from
  **24.8 ms to 3.3 ms cold and ~0.01 ms warm** — the 512 KB version would have
  been 33x the config parse that 0.13.0 exists to have eliminated.


## [0.14.0] - 2026-09-08

The delegation round: what a dispatched agent is *told*, and what it tells
back. Until now `claude -p` was launched with the task and nothing else — it
did not know it was being driven by another agent, that nobody would answer a
question, how long it had, or how to report an unfinished job. The failure
mode was concrete and billed: an ambiguous task ended in *"Could you clarify
which service you mean?"*, `success: true`, cached for the whole TTL.

### Added
- **The dispatch protocol.** Every dispatch now appends a short system prompt
  (`--append-system-prompt`, never mixed into the task text) telling the agent
  that it is non-interactive and dispatched by `caller`, that it must state
  assumptions instead of asking, that a denied tool is something to report and
  work around rather than stop on, what its time budget (and spend cap) is, to
  lead with the outcome — which is what makes a `return_ref` summary, the
  *head* of the text, worth reading — and to end with one line:
  `STATUS: done | partial | blocked`. Passed on `--resume` too. Verified live
  against claude 2.1.263 (`agent-dispatch test <agent> --stream`).
- **`DispatchResult.outcome`** — that trailing line, lifted out of `result`
  into a field: `done`, `partial` or `blocked`, or absent when the agent did
  not report one. It never flips `success`. `partial`/`blocked` come with a
  `hint` carrying the exact `dispatch_session(..., session_id=...)` call to
  continue, ride the `return_ref` payload and `dispatch_jobs` summaries, are
  shown by `agent-dispatch test` / `job <id>`, are labelled for the
  `dispatch_parallel` aggregator so a blocked member is not synthesized as a
  finished one — and are **not cached**: whatever the agent was missing is not
  in the cache key, so a retry after fixing it must run fresh.
- **Per-agent `instructions`** — standing orders appended after the protocol
  on every dispatch ("read-only SQL only", "never restart a stack unless the
  task says so"). `add_agent`/`update_agent` (`"none"` clears), CLI `add` /
  `update --instructions` (`none` clears), shown by `inspect_agent` and
  `describe`, pruned from YAML when empty. Changing them invalidates the
  agent's cache entries like any other config change.
- **`settings.dispatch_protocol`** (default `true`) — set to `false` for a raw
  `claude -p` (a CLI that predates `--append-system-prompt`, or an A/B). The
  protocol and the instructions share one flag, so instructions still go
  through when set. `doctor` now probes `claude --help` for the flag and warns
  with the exact remediation when it is missing.

### Changed
- In `response_format="json"` mode the protocol omits the "lead with the
  outcome" and STATUS bullets — the JSON footer governs the reply shape. A
  STATUS line that arrives anyway is still stripped before parsing, so
  `parsed_result` survives it.
- `dispatch` and `dispatch_stream` build their success result through one
  `_build_success_result`, the twin of `_build_error_result`.


## [0.13.0] - 2026-08-13

An efficiency round, measured against a real 38 KB config (4 agents, 6 groups),
a 294-record jobs directory and 14 concurrently running servers — not against
synthetic fixtures. Findings came from a five-axis audit (caller context,
latency/IO, spend, CPU, concurrency) whose every claim was re-measured
adversarially before implementation; most were confirmed as real but too small
to matter next to a 10–120 s subprocess and were deliberately left alone.

### Changed
- **Tool responses no longer escape non-ASCII, cutting discovery payloads
  roughly in half.** `json.dumps` defaults to `ensure_ascii=True`, so every
  Cyrillic character left as a `\uXXXX` escape — 6 bytes for what UTF-8 stores
  in 2, and a far worse token sequence. One `list_groups()` carried **8520**
  such escapes: 59 KB where 25 KB was enough. Measured over a full discovery
  pass (`list_agents` + `list_groups` + `inspect_group` + `inspect_agent`):
  104 KB → 51 KB, about **13 000 tokens saved per pass**, on every call, in
  every session. Nothing is lost: the stdio transport serializes the JSON-RPC
  envelope with pydantic's `model_dump_json`, which already emits raw UTF-8 —
  which is also why the `dispatch` family never had this problem while every
  `json.dumps` tool did. All 57 call sites now go through one `_dumps` helper
  so the two agree. `_dumps` probes encodability and falls back to the escaped
  form for the one payload that needs it — a **lone surrogate**, which an agent
  produces by printing a literal `\udXXX` escape in its JSON output (`json.loads`
  manufactures it from perfectly ASCII input, so the subprocess-level
  `errors="replace"` cannot help). Unescaped it would raise `UnicodeEncodeError`
  inside the stdio transport *after* the tool returned — past every guard.
  The saving is proportional to how much non-ASCII your config and results
  carry: on an all-ASCII setup it is exactly zero.
- **`agents.yaml` parses ~13x faster.** The config is re-read on every single
  tool call (deliberately — that is how a new agent is picked up without a
  restart), so the parse sits on the hot path of all 21 tools *and* runs on the
  event-loop thread, where it blocks every other tool. Switching to libyaml's
  `CSafeLoader` takes the real config from **9.80 ms to 0.76 ms** per call.
  Falls back to the pure-Python safe loader when PyYAML was built without
  libyaml; both are the *safe* loader, so a config still cannot construct
  arbitrary objects.

### Added
- **`settings.job_retention_days`** — when > 0, terminal job records older than
  N days are deleted at server start. Every async dispatch and every
  `return_ref` dispatch leaves a job file that nothing removed on its own, so
  the directory grew forever while `dispatch_jobs` and stale-job recovery
  parsed every file in it. **Defaults to `0` (off)**: those records are the
  user's own dispatch history and deleting them is irreversible, so it is an
  explicit opt-in rather than something a version bump starts doing to an
  existing install. An unreadable config is treated as `0`, never guessed.

### Fixed
- **`max_concurrency` bounds live subprocesses again, not live coroutines.**
  `async with sem:` released the slot when the *coroutine* unwound, but
  cancelling a coroutine does not stop the thread behind `asyncio.to_thread` —
  so an interrupted turn or a closed session handed the slot to the next
  dispatch while the `claude` subprocess kept running and kept being billed. N
  cancellations meant up to N extra concurrent subprocesses, and each abandoned
  worker also held a thread out of the default executor (`min(32, cpu_count+4)`,
  which `to_thread` needs for *every* dispatch) for the rest of its timeout —
  up to 7200s. The slot is now tied to the worker's real lifetime via
  `_dispatch_guarded`; cancellation still reaches the caller immediately.
- **A legitimately long dispatch is no longer flipped to `failed` by an
  unrelated server starting up.** `recover_stale` judged abandonment from
  `started_at` alone, but a dispatch may legitimately run up to the 7200s
  timeout ceiling — so any of the (routinely 14+) other servers booting would
  mark a live 2-hour job `failed`, after which `finish()` refuses the real,
  already-paid-for result. A *running* job whose file was modified within the
  threshold is now left alone: a live worker rewrites it on every progress
  flush, so only the file's own age proves abandonment. This can only ever skip
  a recovery — a genuinely abandoned job is picked up on a later start.
- **A config that cannot be *rendered* now returns an error envelope instead of
  a traceback.** `_get_config` wraps read-side YAML failures into
  `ConfigLoadError`, but `save_config` → `yaml.dump` raises `RepresenterError` —
  a `yaml.YAMLError`, so neither an `OSError` nor a `ConfigLoadError`. It
  therefore slipped past *both* arms of the MCP guard on
  `add_agent`/`update_agent`/`remove_agent` **and** past the CLI's
  `_save_or_exit`. Unreachable today (only JSON-native types are ever dumped)
  and closed now because it is the same "an exception type escapes the handler
  meant to catch it" class that produced the 0.12.0 and 0.12.1 rounds. The set
  is declared once as `config.CONFIG_SAVE_ERRORS`, next to its read-side twin,
  so the two surfaces cannot drift.
- **Stale-job recovery scans the jobs directory once instead of twice.** It
  called `list()` per status, and `list()` reads and parses every file in the
  directory (~85 ms at 294 records) — at the start of every server process.

## [0.12.1] - 2026-07-30

Two holes in 0.12.0's own "tools always return a clean error" fix.

### Fixed
- **A non-UTF-8 `agents.yaml` no longer crashes every surface.** `UnicodeDecodeError`
  is a `ValueError`, not an `OSError`, so a config saved as cp1251/UTF-16 slipped
  past all three handlers added in 0.12.0 and raised a bare traceback out of every
  MCP tool, `agent-dispatch list` — and `doctor`, the command you run *because*
  the config is broken. The set of load errors is now declared once
  (`config.CONFIG_LOAD_ERRORS`) and shared by all three, and `doctor` reports the
  encoding (and an unreadable file) as a normal FAIL with a fix. The shared set
  lives in `config.CONFIG_LOAD_ERRORS`; the CLI still branches per type because
  each one deserves a different remediation line.
- **An undecodable byte from the `claude` CLI no longer kills a paid-for
  dispatch.** `text=True` decodes strictly, so one invalid byte on stdout raised
  `UnicodeDecodeError` — a `ValueError`, caught by nothing in the runner — out of
  `dispatch`, `dispatch_stream`, the MCP tools and `agent-dispatch test`. Both
  spawn sites now decode with `errors="replace"`, so a mangled byte becomes
  U+FFFD instead of discarding the run. (Present since the initial commit.)
- **`dispatch` classifies spawn failures like `dispatch_stream` already did.**
  A directory that passes `is_dir()` but cannot be entered — or that vanishes
  between the check and the spawn — made `subprocess.run` raise straight through
  the `except subprocess.TimeoutExpired`. It now returns `not_found` /
  `permission` / `cli_error` like the streaming path.
- **The six job tools got the I/O envelope too.** `dispatch_status`, `_wait`,
  `_cancel`, `_jobs`, `fetch_result` and `dispatch_gc` never load config, so they
  carried no guard — an unwritable or misconfigured jobs directory raised out of
  them. The guard is now split (`_io_guard` / `_config_guard`) and both halves
  are applied where each is needed.
- **`add_agent` reports an unresolvable path** (`~unknown-user`) as an error
  envelope instead of raising `RuntimeError`.
- **A failed config *write* is reported, not raised.** The same contract had the
  other half missing: a full disk or a read-only volume made `save_config`
  raise OSError straight out of `add_agent`/`update_agent`/`remove_agent` and out
  of the matching CLI commands. Both surfaces now report it — the CLI adds that
  the previous config is intact, which the atomic write guarantees.

### Changed
- Docs corrected against the code: stale-job recovery now documents the
  `pending` sweep and its 24h threshold; the config-lock guarantee is stated as
  best-effort (it proceeds unlocked after 10s rather than freezing the server);
  `add_agent(timeout=0)` documents that it stores the literal 300, not
  `settings.default_timeout`.

## [0.12.0] - 2026-07-29

Reliability pass over the streaming path, config durability, and the tool
boundary — found by an exhaustive audit of every module.

### Fixed
- **`mcp` is capped below 2.0.** The dependency was declared as
  `mcp[cli]>=1.2.0` with no upper bound, and `mcp` 2.0 removed
  `mcp.server.fastmcp` (FastMCP became `mcp.server.mcpserver.MCPServer`). Any
  fresh install therefore resolved 2.x and died with
  `ModuleNotFoundError: No module named 'mcp.server.fastmcp'` the moment
  `agent-dispatch serve` started — i.e. **0.11.0 was broken for new installs**.
  Pinned to `>=1.2.0,<2` (verified against 1.29.0); the cap lifts when
  `server.py` is ported to the 2.x API.
- **A timeout now actually bounds a streaming dispatch.** The timer killed only
  the direct `claude` process. Any grandchild that inherited its stdout — a
  backgrounded dev server, a `run_in_background` Bash call, a watcher — kept
  that pipe from reaching EOF, so the read loop stayed parked for the
  grandchild's entire lifetime: the deadline was ignored, the concurrency slot
  stayed held, and `dispatch_cancel` could not free it. The child is now spawned
  in its own process group and the timeout kills the whole tree (measured on a
  reproduction: 20.4s → 3.0s for a 3s timeout).
- **Streaming no longer deadlocks on a chatty agent.** `dispatch_stream` opened
  `stderr` as a pipe but only read it *after* the stdout loop finished. Once the
  child wrote more than one pipe buffer (~64 KiB) of stderr — node deprecation
  warnings, MCP server startup noise, a tool dumping a stack trace — it blocked
  in `write(2)`, never emitted its result line, and the dispatch burned its
  entire timeout before coming back as a bogus `error_type: "timeout"`. stderr
  is now drained concurrently by a daemon reader. This affected the
  `dispatch_stream` tool, `agent-dispatch test --stream`, **and every async job**
  (the worker dispatches through the streaming runner). The pipe is never closed
  while that reader is still blocked on it — a stdio MCP server inherits the
  child's `stderr` and can outlive it, and `close()` waits on the reader's buffer
  lock *without a timeout*, which would hang the dispatch outright.
- **A completed streaming result is no longer thrown away.** `dispatch_stream`
  checked the timeout flag before the received result, so an agent that
  answered — and was billed — but whose process lingered past the deadline came
  back as a failed timeout. The result now wins; when the process had to be
  killed after answering, that is reported as a `hint`, not a failure.
- **`dispatch(return_ref=True)` now honors `return_ref` on a cache hit.** It
  returned the full cached result text inline instead of a compact ref —
  exactly the context blow-up the caller asked to avoid. (`dispatch_parallel`
  already handled this correctly.)
- **`agents.yaml` is written atomically.** `save_config` truncated the live file
  and rewrote it in place, so an interrupted write (disk full, quota, SIGKILL)
  left a half-written config that no longer parses — losing every agent and
  group at once. It now writes a temp file and renames, like `JobStore`.
- **Concurrent config edits no longer lose each other.** Every mutation is a
  load / mutate / save-whole-file cycle, and the CLI and the MCP server edit the
  same file: two overlapping writers each saved their own stale snapshot, so one
  agent silently disappeared. All mutation sites now hold a cross-process
  advisory lock (`flock`, degrading to thread-only where unavailable). The same
  lock now guards job-file transitions, so a CLI `cancel` can no longer be
  overwritten by the server's `finish`. The lock is taken with a bounded wait
  (10s) rather than a blocking `flock`, because the MCP server acquires it on
  its event-loop thread — one wedged holder would otherwise freeze every tool;
  no mutation suspends while holding it (the in-process guard is re-entrant per
  *thread*, so an `await` inside the critical section would let a second
  coroutine walk straight through it).
- **A symlinked `agents.yaml` keeps its symlink.** The atomic rename would have
  replaced the link itself, silently orphaning the real file in a dotfiles repo;
  the link is resolved before the swap.
- **A malformed `agents.yaml` no longer crashes every MCP tool.** A YAML syntax
  error or a schema violation escaped as a raw protocol-level exception with no
  remediation — including from the read-only tools an agent would use to
  diagnose it. Tools now return the documented `{"error": ..., "hint": ...}`
  envelope. A non-path `directory:` value raised a bare `TypeError` out of the
  field validator (breaking the CLI too); it is now a normal validation error.
- **Stale results are no longer served after an agent's config changes.** The
  cache key contains the agent *name*, not its directory, permission set or
  model — so the documented remove-and-re-add flow kept serving the previous
  project's answers for the rest of the TTL. `add_agent` / `update_agent` /
  `remove_agent` now invalidate that agent's cached results.
- **Successful-but-degraded results are no longer cached.** A dispatch that
  answered with `denied_tools` (or over budget) was cached for the full TTL,
  which made the documented "grant access, then re-dispatch" recovery a no-op.
- **`agent-dispatch gc --days 0` (or negative) no longer silently purges every
  terminal job** — including `return_ref` results a caller was about to fetch.
  It is rejected, matching the `dispatch_gc` MCP tool; use the new `--all` flag
  to purge everything on purpose.
- **The budget hints now name a flag that exists.** Both the runner's
  `error_type: "budget"` hint and `agent-dispatch test` told the user to run
  `agent-dispatch update <name> --max-budget-usd`, but the option was
  `--max-budget`, so the copy-pasted command failed. `--max-budget-usd` is now
  an accepted alias on `add` and `update`.
- **A negative timeout can no longer brick an agent.** `-5` was written straight
  to `agents.yaml`, reached `subprocess.run(timeout=-5)`, and made every
  dispatch fail instantly with a nonsensical "timed out after -5s". Rejected now
  at the model, the MCP tool, and the CLI; negative budgets likewise, on both
  `add` and `update` (they put a token starting with `-` on the `claude` command
  line, and pydantic does not validate on assignment — the boundary checks are
  what actually guard the mutation paths).
- **Jobs stuck in `pending` are recovered.** `recover_stale` only swept
  `running`, and `gc` only deletes terminal jobs — so a job whose worker never
  started (server killed while it was queued) stayed pending forever: an eternal
  poll target and permanent disk growth. Pending uses a far longer threshold
  (24×) than running: the jobs directory is shared by every `agent-dispatch
  serve`, and an hours-old pending job may still be queued in another live
  server.
- **`dispatch` survives an unexpected CLI payload.** A non-object JSON body, or
  a `result` field that is not a string, raised out of the runner instead of
  returning a `DispatchResult`. Exit code 0 with no output at all is now a
  failure rather than a cached empty success.
- **`dispatch_parallel` returns an error envelope for a non-string `agent` or
  `task`** instead of raising `TypeError`, and the aggregator now receives a
  `return_ref` item's summary (labelled as a preview) instead of an empty body.
- The prompt is no longer scanned when locating flags: a task whose text is
  exactly `--output-format` or `--session-id` rewrote the prompt instead of the
  flag. The cache also hands back a copy, so a caller mutating a result cannot
  corrupt the entry for everyone else.

### Added
- `agent-dispatch gc --all` — purge every terminal job regardless of age.
- `--max-budget-usd` as an alias for `--max-budget` on `add` and `update`.
- `DispatchCache.invalidate_agent(name)` and `config.ProcessLock` /
  `config.config_lock()`.
- 66 tests (561 total), including real-subprocess regression tests for the
  stderr deadlock, the inherited-pipe hang and the process-tree timeout — a
  mocked `Popen` structurally cannot reproduce any of them.

## [0.11.0] - 2026-07-27

The spend cap was already real — now the result says so.

### Added
- **`error_type: "budget"`.** The `claude` CLI enforces the `--max-budget-usd`
  value agent-dispatch has always passed: when the cap is reached it ends the
  session and reports the failure with no `result` text. That payload used to
  surface as the useless `"reported an error with no details"` fallback with
  `error_type: "cli_error"`. It is now classified as `budget`, carries the
  CLI's own reason (`Reached maximum budget ($X)`), sets
  `budget_exceeded: true`, and spells out the recovery — raise the cap, pick a
  cheaper model, or resume the partial session via the returned `session_id`.
  `agent-dispatch test` prints a matching diagnosis.

### Fixed
- **Error details are no longer dropped.** CLI-level failures (budget
  exhausted, max turns, execution errors) put their reason in `errors` /
  `subtype` rather than `result`. Both `dispatch` and `dispatch_stream` now
  read those fields when `result` is empty, so the error text names the actual
  problem. Values are capped (5 entries × 300 chars) like every other field
  read back from the subprocess.
- **Job files can no longer be corrupted by a concurrent writer.** `JobStore`
  wrote through a fixed `<id>.tmp` path; the in-process lock does not cover
  the CLI (`cancel` / `gc`) and the MCP server writing the same job at the
  same time, and the rename could publish interleaved JSON. Each write now
  uses a unique temp name and cleans it up if the write fails.

### Changed
- The `is_error` handling in `dispatch` and `dispatch_stream` is now one
  shared `_build_error_result()` with an explicit precedence: budget stop >
  denied tools > text classification.
- Documentation corrected throughout: `max_budget_usd` is enforced per
  dispatch by the CLI, with the `budget_exceeded` flag as the secondary
  post-hoc signal for a run that overshot without being stopped. Previous
  releases described it as post-hoc only.

## [0.10.0] - 2026-07-14

`doctor` learns to check groups; three correctness fixes found in review.

### Added
- **`agent-dispatch doctor` diagnoses group health.** A new "Groups" section
  reports each group's member count, flags dangling members (agents removed
  from config but still referenced) as a failure, and empty groups as a
  warning — each with a concrete remediation command.

### Fixed
- `auto_describe()`: an empty `"description"` field in `package.json` (a
  common `npm init` placeholder) was no longer being filtered out, producing
  malformed generated descriptions like `" | Stack: Node.js"`. Empty/blank
  descriptions are ignored again.
- `doctor`'s group remediation hints pointed at `group update --members`,
  a flag that doesn't exist (`group update` only edits `description` /
  `shared_context`; membership is set via `group add --member`). Hints now
  point at the working `group remove` + `group add --member` recreation path.
- `JobStore.mark_running()` now refuses to start any job that isn't
  `pending` (previously only refused `cancelled`), closing a race where a
  stale/duplicate worker could resurrect an already-finished or failed job.

### Changed
- Consolidated the "unknown group member" check — previously duplicated
  across five call sites in `cli.py` and `server.py` — into a single
  `DispatchConfig.unknown_group_members()` helper.

## [0.9.0] - 2026-06-30

Coordinate a group of related projects from one session.

### Added
- **Project groups.** A new `groups` mapping in the config bundles related
  agents — code repos plus capability gateways like infra (Portainer) or
  analytics (browser / Yandex Metrica) — into a cross-project working set.
  Each group has an orchestrator-facing `description` (how to coordinate, never
  sent to members) and a member-facing `shared_context` of facts (stack names,
  ids, conventions). Members reference agents by name; membership is
  many-to-many (a shared gateway can belong to several groups). A group is a
  *descriptive layer*, not an execution engine — there is no router; the
  orchestrating LLM coordinates with the existing dispatch tools.
- **`list_groups()` / `inspect_group(name)` MCP tools** — cheap, no-subprocess
  readouts of groups, their briefs, and members (dangling member refs are
  flagged, never crash). For a deep dive on a member, use `inspect_agent`.
- **`group=` on `dispatch` and per-item in `dispatch_parallel`** — when set,
  the agent must be a member of the group and the group's `shared_context` is
  auto-prepended to the call's `context`. Folded into the context string, so
  the cache key disambiguates groups automatically and `group=""` is byte-for-
  byte identical to a plain dispatch. Parallel validates membership up front
  (one bad item rejects the whole call before any subprocess runs).
- **`agent-dispatch group` CLI** — `add` / `list` / `inspect` / `update` /
  `remove` for managing groups, mirroring the agent commands.

### Changed
- `save_config` prunes an empty `groups` block and empty member lists so
  group-less configs stay clean in YAML (same idiom as capabilities).

## [0.8.0] - 2026-06-17

Let agents declare what they are good at, so callers can pick the right one.

### Added
- **Declared capabilities.** `AgentConfig` gains `capabilities` and
  `risky_capabilities` — short snake_case labels describing what an agent is
  for (e.g. `docker_logs`, `restart_services`). They are descriptive metadata
  only (never passed to the `claude` CLI): settable via `add_agent` /
  `update_agent` (MCP) and `add` / `update` (CLI, `--capabilities` /
  `--risky-capabilities`, `none` clears), and surfaced in `list_agents` /
  `inspect_agent` so the calling agent can choose a target at a glance.
  `risky_capabilities` flags higher-risk abilities for extra scrutiny.

### Changed
- `save_config` no longer writes empty `capabilities` / `risky_capabilities`
  keys for agents that don't declare them, keeping `agents.yaml` clean.

### Note
- A keyword-scoring router (`recommend_agent` / `dispatch_auto` MCP tools and
  `recommend` / `auto` CLI commands) was prototyped during this cycle and then
  removed before release: a deterministic keyword scorer adds little over the
  calling LLM's own judgment when there are only a handful of agents, and the
  capability labels above cover the "what is this agent for" need without the
  extra surface area or the risk of auto-dispatching to a wrong guess.

## [0.7.0] - 2026-06-10

Job control release: running jobs become cancellable, the budget field stops
being decorative, and async jobs get a CLI.

### Added
- **Cancel running jobs.** `dispatch_cancel(job_id)` now kills a *running*
  job's `claude` subprocess when the job was started by the same server
  instance (in-memory process registry — no PID files, no risk of killing an
  unrelated process after a restart). The job is marked `cancelled` *before*
  the kill, and `JobStore.finish`/`fail` now refuse already-terminal jobs, so
  the worker's trailing write can't resurrect it. New outcome:
  `cancelled_running`. Jobs from a previous server run still report
  `running` (cannot be killed safely).
- **Budget visibility (post-hoc).** `max_budget_usd` was stored and displayed
  but never checked. A dispatch whose `cost_usd` exceeds the agent's
  `max_budget_usd` (or `settings.default_max_budget_usd`) now returns
  `budget_exceeded: true` plus a `hint`. The dispatch is *not* failed — the
  `claude` CLI has no spend cap, so by the time the cost is known the money is
  spent; the flag makes runaway agents visible instead of silent.
- **CLI for async jobs.** New commands: `agent-dispatch jobs [--status
  --limit]` (list), `agent-dispatch job <id>` (detail with progress tail and
  result preview), `agent-dispatch cancel <id>` (pending jobs; running jobs
  belong to the MCP server process), `agent-dispatch gc [--days]` (purge old
  terminal jobs).
- **PyPI discoverability:** expanded package keywords (5 → 12).

### Changed
- `runner.dispatch_stream` accepts an `on_proc` callback (receives the Popen
  handle right after spawn) — used by the async worker to register the
  process for cancellation.
- `JobStore.cancel` accepts `force=True` to cancel running jobs (callers must
  kill the subprocess themselves); `finish`/`fail` return `None` for terminal
  jobs instead of overwriting them.

## [0.6.0] - 2026-06-04

Reliability release: timeouts stop being fatal, permission-blocked "successes"
become visible, async jobs show live progress.

### Fixed
- **`dispatch_stream` was broken on current claude CLIs** — they reject
  `--print --output-format stream-json` without `--verbose` ("requires
  --verbose"), so every stream dispatch (and CLI `test --stream`) failed
  immediately. The runner now passes `--verbose`. Caught by live verification
  against the real CLI before this release; without it the async-worker
  switch to streaming (below) would have broken all `dispatch_async` jobs.

### Added
- **Per-call timeout override.** `dispatch`, `dispatch_session`,
  `dispatch_stream`, and `dispatch_async` accept `timeout_seconds` (0 = agent
  default, clamped to 10–7200); `dispatch_parallel` accepts it per item. Use
  it for known-long tasks instead of editing the agent config. CLI:
  `agent-dispatch test <name> --timeout N`.
- **Resumable timeouts.** Fresh dispatches pre-assign a session UUID via
  `--session-id`, so a timed-out dispatch still returns a `session_id` — the
  partial transcript survives the kill. The timeout error now spells out the
  recovery options: resume via `dispatch_session(..., session_id=...)`, retry
  with `timeout_seconds`, or go async.
- **Denied-tools visibility.** The claude CLI's `permission_denials` output is
  parsed into `DispatchResult.denied_tools`. A dispatch that "succeeds" while
  tools were blocked (the agent answers "I need permission for X") now carries
  `denied_tools` + a `hint` that the result may be incomplete and how to grant
  access. On `is_error` results, non-empty denials force
  `error_type="permission"` even when the error text has no permission
  keywords. CLI `test` prints the hint as a yellow note.
- **Async job progress.** Async workers now run with streaming: the job file
  keeps a rolling tail (last 20 lines, throttled to ~1 write/sec) of assistant
  text and tool-use events. `dispatch_status` returns it as `progress` while
  running (kept afterwards as a post-mortem trace); `dispatch_jobs` shows
  `last_progress` for running jobs. New `JobStore.update_progress` (refuses
  terminal jobs, so a trailing write can't resurrect a finished job).

### Changed
- Timeout error messages are actionable (mention `timeout_seconds`,
  `dispatch_async`, `agent-dispatch update --timeout`, and the resumable
  session) instead of just "increase timeout in agents.yaml".
- Plain-text fallback successes now carry the generated `session_id`; the
  stream "no result line" fallback does too (a crash mid-stream stays
  resumable).
- **Old-CLI self-healing**: if the installed claude CLI predates
  `--session-id`, dispatch detects the "unknown option" rejection and retries
  once without the flag (logged warning; timed-out dispatches lose
  resumability) instead of failing every dispatch.
- `dispatch_parallel` validates per-item `timeout_seconds` / `summary_chars`
  numerically **up front** — a bad value rejects the whole call before any
  dispatch runs, consistent with the structural validation contract.
- `denied_tools` parsing is bounded (10 entries, 100 chars per name) — the
  field comes from the dispatched subprocess's output, which is untrusted;
  unbounded lists could inflate job files and `return_ref` payloads.

## [0.5.0] - 2026-06-01

Security-hardening release. A multi-agent audit of the codebase surfaced
several issues; the confirmed ones are fixed here, plus job cancellation,
cache bounding, and stale-job recovery.

### Security
- **Path traversal in async jobs (fixed).** `dispatch_status`, `dispatch_wait`,
  and `fetch_result` accept a caller-supplied `job_id`/`ref` that flowed
  straight into `JobStore`'s file-path construction. A crafted value such as
  `../../secret` could read any Job-shaped `.json` file outside the jobs
  directory. Job ids are now validated against `^[0-9a-f]{32}$` at the tool
  boundary (`_validate_ref`), in `JobStore.get`, and in `JobStore._path`
  (defense in depth). Malformed ids are rejected without touching the
  filesystem. New helper `jobs.is_valid_job_id`.
- **Argument/flag injection via structured CLI fields (fixed).** A
  `session_id` (caller-controlled in `dispatch_session`) — or a misconfigured
  `model`, `permission_mode`, or tool name — that started with `-` was placed
  in the argument position after a flag (e.g. `--resume <session_id>`) and the
  `claude` CLI parsed it as a *new* flag, allowing options like
  `--permission-mode bypassPermissions` to be smuggled in. `_build_command`
  now rejects any such value via `_reject_flaglike` (raising
  `runner.ArgInjectionError`); `dispatch`/`dispatch_stream` surface it as a
  clean failed result, never spawning a subprocess.
- **Tightened file permissions.** Job files are written `0o600` and the jobs
  directory is created `0o700` (they hold full task/context/result payloads
  that may contain secrets). `save_config` now writes `agents.yaml` `0o600`
  and its parent directory `0o700`. All `chmod`s are best-effort (skipped on
  platforms without POSIX modes).

### Added
- `dispatch_cancel(job_id)` MCP tool — cancel a *pending* async job before it
  starts. Running jobs are left to finish (their subprocess can't be safely
  interrupted); the tool reports an `outcome` of `cancelled`, `running`,
  `already_terminal`, or `not_found`. Makes the previously-unreachable
  `cancelled` job status real. Backed by `JobStore.cancel`, and the
  cancel/start race is closed by `mark_running` refusing a cancelled job.
- Cache size bound — `CacheSettings.max_size` (default 1000) caps the
  in-memory dispatch cache, evicting the oldest entry first (FIFO by insertion
  time; read access does not refresh, since the timestamp also drives TTL),
  preventing unbounded memory growth from many unique requests. `cache_stats`
  now reports `max_size` and `evictions`.
- Stale-job recovery — on startup the server marks jobs abandoned in
  `running` (older than 1h, e.g. from a crashed prior run) as `failed` so
  callers don't poll them forever (`JobStore.recover_stale`).

### Changed
- Input bounds hardened across MCP tools: `dispatch_jobs(limit)` clamped to
  `[1, 1000]`; `dispatch_gc(max_age_days)` rejects non-finite values;
  `summary_chars` (in `dispatch` and per-item `dispatch_parallel`) clamped to
  `[0, 100000]`; `dispatch_parallel` rejects more than
  `max(100, max_concurrency * 20)` items to bound subprocess fan-out.
- Async job worker now logs lifecycle transitions (running / finished) with
  the job id for easier production debugging.
- Type hints filled in (`_ref_payload`, `_run_job`, `_run_one`).
- Lint surface expanded — ruff now enforces bugbear (`B`), bandit security
  (`S`), import order (`I`), and pyupgrade (`UP`) in addition to the defaults,
  with documented ignores for the trusted `claude` subprocess calls.
- `SECURITY.md` rewritten: accurate supported-versions table and an expanded
  threat model (bypassPermissions, on-disk job files, env inheritance,
  best-effort recursion depth, argument-injection mitigation).

## [0.4.0] - 2026-05-15

### Added
- Result references — `dispatch(..., return_ref=True)` and per-item in
  `dispatch_parallel` now return a compact `{ref, agent, success, size,
  summary, summary_chars, cost_usd, ...}` payload instead of the full
  result text. The full DispatchResult is persisted to disk (reusing the
  async JobStore) and can be loaded on demand via the new
  `fetch_result(ref, max_chars=0)` MCP tool. Saves caller context when
  the result is large; the JSON parsed_result (small by nature) is still
  inlined alongside the ref. fetch_result also works on any
  `dispatch_async` job_id — the storage is shared.
- `JobStore.create_completed(...)` — persists an already-finished
  DispatchResult as a Job in terminal state. Used by ref mode; future
  iterations can use it for result archival.
- Structured JSON response support — `dispatch`, `dispatch_session`,
  `dispatch_async`, `dispatch_stream`, and per-item in `dispatch_parallel`
  now accept `response_format="json"`. When set, the runner appends a clear
  "respond with a single JSON value, no prose, no fences" footer to the
  prompt and attempts to parse the agent's response (tolerating ```json
  fences). The parsed value lands in a new `DispatchResult.parsed_result`
  field — `None` when not requested or unparseable (soft mode: parse
  failure does NOT mark the dispatch as failed). Cache key now includes
  `response_format` so JSON and text requests for the same task don't
  collide.
- `list_agents` MCP tool now surfaces `mcp_servers`, `stacks`, and `dbs`
  per agent (when present) — the same structured data `auto_describe`
  already collects from `.mcp.json`, `Dockerfile`, `pyproject.toml`,
  `package.json`, `Cargo.toml`, `go.mod`, `prisma/`, `alembic.ini`, etc.
  Calling agents no longer need to dispatch a probe just to learn what
  tools the target has.
- New `inspect_agent(name, preview_lines=40)` MCP tool — cheap detailed
  lookup without a `claude` subprocess. Returns the agent's full config
  fields (timeout, model, budget, permission_mode, tool lists), detected
  MCP/stacks/DBs, plus short previews of `CLAUDE.md` and `README.md` so
  the caller can confirm capabilities before spending a real dispatch.
- `config.collect_mcp_servers()`, `config.detect_stacks()`, and
  `config.detect_dbs()` are now public helpers (the previous private
  `_collect_mcp_servers` remains as an alias for compatibility).
- Async dispatch with a `job_id` pattern — five new MCP tools let calling
  agents fire-and-forget long-running tasks without blocking their own tool
  slot:
  - `dispatch_async(agent, task, ...)` — start a dispatch in the background,
    returns `{job_id, status: "pending", agent}` immediately.
  - `dispatch_status(job_id)` — read the current state of a job without
    blocking (pending / running / done / failed) including the
    `DispatchResult` once complete.
  - `dispatch_wait(job_id, timeout_seconds=60)` — block until terminal or
    until the timeout fires (capped at 3600s). Returns the same shape as
    `dispatch_status` plus `timed_out_waiting: true` on timeout — the job
    keeps running and the caller can poll/wait again.
  - `dispatch_jobs(status?, limit=50)` — list recent jobs as summaries,
    optionally filtered by status (most recent first).
  - `dispatch_gc(max_age_days=7)` — purge terminal jobs older than the
    threshold. Pending and running jobs are never touched.
- Job state persists to disk as one JSON file per job under
  `~/.config/agent-dispatch/jobs/` (override via `AGENT_DISPATCH_JOBS_DIR`).
  Atomic writes via `os.replace()` so partial files never appear, and jobs
  survive across server restarts (existing terminal jobs remain queryable,
  in-flight jobs are abandoned on restart — to be addressed in a future
  iteration with PID tracking).

## [0.3.0] - 2026-05-08

### Added
- `agent-dispatch doctor` CLI command — diagnoses installation issues:
  checks `claude` CLI on PATH, `agent-dispatch` on PATH, config validity,
  MCP registration with Claude Code, and per-agent directory health.
  Exits non-zero if any blocking issue is found.
- `agent-dispatch describe <name>` CLI command — show one agent's full
  configuration: directory, description, timeout, model, budget, permission
  mode, tri-state tool fields (`(inherit defaults)` vs `(none — explicit
  override)` vs explicit list), and which project files would be inherited.
- `--stream` flag for `agent-dispatch test` — surfaces live progress
  (assistant text + tool use) while the agent works, useful for long
  tasks where you'd otherwise see nothing until completion.

### Fixed
- `list_agents` MCP tool no longer crashes the entire response when one
  agent's directory is unreadable (`PermissionError`, network FS hiccup,
  etc.). The bad agent now reports `healthy: "UNREADABLE"` and the rest
  of the listing succeeds — matching the documented response shape.
- Dispatch cache key now includes `caller` and `goal`. Previously two
  requests with the same `(agent, task, context)` but different framing
  (e.g. `caller="frontend"` vs `caller="backend"`) would collide and the
  second request would receive the cached response from the first — even
  though the structured prompt sent to Claude is materially different.

## [0.2.2] - 2026-04-17

### Fixed
- `agent-dispatch list` now distinguishes `allowed_tools: None` (inherit
  from settings defaults) from `allowed_tools: []` (explicitly no tools).
  Previously both were rendered identically.

## [0.2.1] - 2026-04-17

### Fixed
- 13 bugs across the runner, server, CLI, config, and models:
  - Runner: defensive coercion in `_classify_error` for non-string inputs;
    fallback messages when `is_error=True` produces empty `result`;
    correct error_type classification on plain-text stdout fallbacks;
    orphan subprocess cleanup on stream exit paths.
  - Server: up-front validation in `dispatch_parallel` (rejects bad items
    before any dispatch runs); `dispatch_dialogue` surfaces per-turn errors;
    `cache_stats` evicts expired entries before reporting.
  - CLI: friendly error messages on malformed YAML / invalid schema;
    `list` handles `OSError` from unreachable directories;
    sentinel patterns for `update` to clear fields (`"none"` / `""`).
  - Config: deduplication when collecting MCP servers from multiple paths.
  - Models: tighter validation bounds (`ge=0`, `ge=1`).

## [0.2.0] - 2026-04-16

### Added
- Error classification — `DispatchResult.error_type` now reports
  `permission`, `timeout`, `recursion`, `not_found`, or `cli_error`.
  Permission errors include an actionable hint with suggested fixes.
- Permission management — agents and global settings support
  `permission_mode`, `allowed_tools`, and `disallowed_tools`. Tool lists
  use tri-state semantics: `None` inherits from defaults, `[]` overrides
  to "no tools", a list specifies the allowed/disallowed set.
- `update_agent` MCP tool — modify an existing agent's configuration
  without remove + re-add. CLI parity via `agent-dispatch update`.
- CLI tests for `init` and `test` commands.

## [0.1.0] - 2026-04-10

### Added
- Initial release.
- 11 MCP tools: `list_agents`, `add_agent`, `remove_agent`, `dispatch`,
  `dispatch_session`, `dispatch_parallel` (with optional aggregation),
  `dispatch_stream`, `dispatch_dialogue`, `cache_stats`, `cache_clear`.
- CLI: `init`, `add`, `remove`, `list`, `test`, `serve`.
- Recursion protection via `AGENT_DISPATCH_DEPTH` env var.
- In-memory TTL cache (thread-safe).
- Concurrency control via `asyncio.Semaphore` (default: 5 parallel
  `claude -p` processes).
- Auto-description from `CLAUDE.md`, `README.md`, `pyproject.toml`,
  `package.json`, `.mcp.json`, and stack/DB indicators.
- PyPI publishing via Trusted Publisher (OIDC).
- CI matrix on Python 3.10, 3.11, 3.12, 3.13.
- Dependabot for `pip` + `github-actions`, GitHub Actions pinned to
  commit SHAs for supply-chain integrity.

[Unreleased]: https://github.com/ginkida/agent-dispatch/compare/v0.21.2...HEAD
[0.21.2]: https://github.com/ginkida/agent-dispatch/compare/v0.21.1...v0.21.2
[0.21.1]: https://github.com/ginkida/agent-dispatch/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/ginkida/agent-dispatch/compare/v0.20.2...v0.21.0
[0.20.2]: https://github.com/ginkida/agent-dispatch/compare/v0.20.1...v0.20.2
[0.20.1]: https://github.com/ginkida/agent-dispatch/compare/v0.20.0...v0.20.1
[0.20.0]: https://github.com/ginkida/agent-dispatch/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/ginkida/agent-dispatch/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/ginkida/agent-dispatch/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/ginkida/agent-dispatch/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/ginkida/agent-dispatch/compare/v0.15.1...v0.16.0
[0.15.1]: https://github.com/ginkida/agent-dispatch/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/ginkida/agent-dispatch/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/ginkida/agent-dispatch/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/ginkida/agent-dispatch/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/ginkida/agent-dispatch/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/ginkida/agent-dispatch/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/ginkida/agent-dispatch/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/ginkida/agent-dispatch/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/ginkida/agent-dispatch/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/ginkida/agent-dispatch/compare/v0.6.0...v0.8.0
[0.6.0]: https://github.com/ginkida/agent-dispatch/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ginkida/agent-dispatch/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ginkida/agent-dispatch/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ginkida/agent-dispatch/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/ginkida/agent-dispatch/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ginkida/agent-dispatch/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ginkida/agent-dispatch/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ginkida/agent-dispatch/releases/tag/v0.1.0
