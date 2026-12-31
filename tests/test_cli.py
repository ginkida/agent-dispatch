"""Tests for the CLI commands."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from agent_dispatch.cli import cli
from agent_dispatch.config import load_config
from agent_dispatch.models import DispatchResult


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path: Path):
    """Point config at a temp file so tests don't touch the real config."""
    config_file = tmp_path / "agents.yaml"
    with patch.dict(
        os.environ,
        {
            "AGENT_DISPATCH_CONFIG": str(config_file),
            "AGENT_DISPATCH_JOBS_DIR": str(tmp_path / "jobs"),
        },
    ):
        yield config_file


runner = CliRunner()


class TestAdd:
    def test_name_with_trailing_newline_is_rejected_without_config_write(
        self,
        tmp_path,
        _isolated_config,
    ):
        result = runner.invoke(cli, ["add", "agent\n", str(tmp_path), "-d", "Test"])
        assert result.exit_code == 1
        assert "Invalid agent name" in result.output
        assert not _isolated_config.exists()

    def test_add_basic(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test agent"])
        assert result.exit_code == 0
        assert "Added agent" in result.output

    def test_add_with_permissions(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--permission-mode",
                "bypassPermissions",
                "--allowed-tools",
                "Bash,Read",
            ],
        )
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].permission_mode == "bypassPermissions"
        assert config.agents["proj"].allowed_tools == ["Bash", "Read"]

    def test_add_with_max_budget(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--max-budget",
                "1.5",
            ],
        )
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].max_budget_usd == 1.5

    def test_add_with_capabilities(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--capabilities",
                "docker_logs,deploy_debug",
                "--risky-capabilities",
                "restart_services",
            ],
        )
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].capabilities == ["docker_logs", "deploy_debug"]
        assert config.agents["proj"].risky_capabilities == ["restart_services"]

    def test_add_invalid_name(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(cli, ["add", "-bad", str(agent_dir)])
        assert result.exit_code != 0

    def test_add_duplicate(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        assert result.exit_code != 0
        assert "already exists" in result.output

    def test_add_auto_describe(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        (agent_dir / "CLAUDE.md").write_text("# Proj\nA cool project for testing.")
        result = runner.invoke(cli, ["add", "proj", str(agent_dir)])
        assert result.exit_code == 0
        assert "Auto-generated description" in result.output

    def test_add_unknown_permission_mode_warns(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--permission-mode",
                "typoMode",
            ],
        )
        assert result.exit_code == 0
        assert "Warning" in result.output
        assert "Unknown" in result.output


class TestRemove:
    def test_remove(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["remove", "proj"])
        assert result.exit_code == 0
        assert "Removed" in result.output

    def test_remove_nonexistent(self):
        result = runner.invoke(cli, ["remove", "nonexistent"])
        assert result.exit_code != 0
        assert "not found" in result.output


class TestList:
    def test_list_empty(self):
        result = runner.invoke(cli, ["list"])
        assert result.exit_code == 0
        assert "No agents configured" in result.output

    def test_list_shows_agents(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "My test agent"])
        result = runner.invoke(cli, ["list"])
        assert result.exit_code == 0
        assert "proj" in result.output
        assert "My test agent" in result.output

    def test_list_shows_extras(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--timeout",
                "600",
                "--model",
                "sonnet",
                "--max-budget",
                "2.0",
            ],
        )
        result = runner.invoke(cli, ["list"])
        assert "timeout=600s" in result.output
        assert "model=sonnet" in result.output
        assert "budget=$2.0" in result.output

    def test_list_shows_permissions(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--permission-mode",
                "bypassPermissions",
                "--allowed-tools",
                "Bash,Read",
            ],
        )
        result = runner.invoke(cli, ["list"])
        assert "permission_mode: bypassPermissions" in result.output
        assert "allowed_tools: Bash, Read" in result.output

    def test_list_shows_capabilities(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--capabilities",
                "docker_logs",
                "--risky-capabilities",
                "restart_services",
            ],
        )
        result = runner.invoke(cli, ["list"])
        assert "capabilities: docker_logs" in result.output
        assert "risky_capabilities: restart_services" in result.output

    def test_list_distinguishes_empty_from_inherit(self, tmp_path: Path):
        """Explicit allowed_tools=[] should show '(none)' to distinguish from inherit (None)."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        # Write config directly with explicit empty list
        import yaml

        from agent_dispatch.config import config_path

        cfg_path = config_path()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(
            {
                "agents": {
                    "proj": {
                        "directory": str(agent_dir),
                        "description": "Test",
                        "allowed_tools": [],
                        "disallowed_tools": [],
                    },
                },
            },
            cfg_path.open("w"),
        )

        result = runner.invoke(cli, ["list"])
        assert result.exit_code == 0
        assert "allowed_tools: (none)" in result.output
        assert "disallowed_tools: (none)" in result.output

    def test_list_hides_tools_when_none(self, tmp_path: Path):
        """allowed_tools=None (the default, meaning 'inherit') should not appear in list."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["list"])
        assert "allowed_tools" not in result.output
        assert "disallowed_tools" not in result.output


class TestUpdate:
    def test_update_permission_mode(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(
            cli,
            [
                "update",
                "proj",
                "--permission-mode",
                "bypassPermissions",
            ],
        )
        assert result.exit_code == 0
        assert "Updated" in result.output
        config = load_config()
        assert config.agents["proj"].permission_mode == "bypassPermissions"

    def test_update_clear_permission_mode(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--permission-mode",
                "bypassPermissions",
            ],
        )
        result = runner.invoke(cli, ["update", "proj", "--permission-mode", "none"])
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].permission_mode is None

    def test_update_nonexistent(self):
        result = runner.invoke(cli, ["update", "nonexistent", "-d", "x"])
        assert result.exit_code != 0
        assert "not found" in result.output

    def test_update_nothing(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["update", "proj"])
        assert result.exit_code != 0
        assert "Nothing to update" in result.output

    def test_update_unknown_permission_warns(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["update", "proj", "--permission-mode", "badMode"])
        assert result.exit_code == 0
        assert "Warning" in result.output

    def test_update_max_budget(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        runner.invoke(cli, ["update", "proj", "--max-budget", "2.5"])
        config = load_config()
        assert config.agents["proj"].max_budget_usd == 2.5
        # Clear it
        runner.invoke(cli, ["update", "proj", "--max-budget", "0"])
        config = load_config()
        assert config.agents["proj"].max_budget_usd is None

    def test_update_capabilities(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(
            cli,
            [
                "update",
                "proj",
                "--capabilities",
                "docker_logs,deploy_debug",
                "--risky-capabilities",
                "restart_services",
            ],
        )
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].capabilities == ["docker_logs", "deploy_debug"]
        assert config.agents["proj"].risky_capabilities == ["restart_services"]

        runner.invoke(
            cli,
            [
                "update",
                "proj",
                "--capabilities",
                "none",
                "--risky-capabilities",
                "none",
            ],
        )
        config = load_config()
        assert config.agents["proj"].capabilities == []
        assert config.agents["proj"].risky_capabilities == []

    def test_update_empty_string_clears_model(self, tmp_path: Path):
        """B2: --model "" should clear to None, not store empty string."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--model",
                "sonnet",
            ],
        )
        result = runner.invoke(cli, ["update", "proj", "--model", ""])
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].model is None

    def test_update_empty_string_clears_permission_mode(self, tmp_path: Path):
        """B2: --permission-mode "" should clear to None."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--permission-mode",
                "bypassPermissions",
            ],
        )
        result = runner.invoke(cli, ["update", "proj", "--permission-mode", ""])
        assert result.exit_code == 0
        config = load_config()
        assert config.agents["proj"].permission_mode is None

    def test_update_allowed_tools_empty_clears_to_none(self, tmp_path: Path):
        """B1+B2: --allowed-tools "" clears to None (inherit defaults)."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--allowed-tools",
                "Bash,Read",
            ],
        )
        runner.invoke(cli, ["update", "proj", "--allowed-tools", ""])
        config = load_config()
        assert config.agents["proj"].allowed_tools is None


class TestListUnreadable:
    def test_list_unreadable_directory(self, tmp_path: Path):
        """A4: is_dir() OSError should show UNREADABLE, not crash."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])

        with patch(
            "agent_dispatch.cli.Path.is_dir",
            side_effect=PermissionError("access denied"),
        ):
            result = runner.invoke(cli, ["list"])
        assert result.exit_code == 0
        assert "UNREADABLE" in result.output


class TestListMalformedConfig:
    def test_list_handles_bad_yaml(self, _isolated_config: Path):
        """A5: malformed YAML shows friendly error, not traceback."""
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text("agents: [not a dict\n")  # invalid YAML
        result = runner.invoke(cli, ["list"])
        assert result.exit_code != 0
        assert "not valid YAML" in result.output

    def test_list_handles_bad_schema(self, _isolated_config: Path):
        """A5: YAML that doesn't match schema shows friendly error."""
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text("agents: 42\nsettings: {}\n")
        result = runner.invoke(cli, ["list"])
        assert result.exit_code != 0
        assert "invalid schema" in result.output


class TestInit:
    def test_init_creates_config(self, _isolated_config: Path):
        config_file = _isolated_config
        assert not config_file.exists()
        with (
            patch("agent_dispatch.cli.shutil.which", return_value=None),
        ):
            result = runner.invoke(cli, ["init"])
        assert result.exit_code == 0
        assert "Created config" in result.output
        assert config_file.exists()

    def test_init_existing_config(self, _isolated_config: Path):
        config_file = _isolated_config
        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text("agents: {}\n")
        with patch("agent_dispatch.cli.shutil.which", return_value=None):
            result = runner.invoke(cli, ["init"])
        assert "already exists" in result.output

    def test_init_claude_not_found(self, _isolated_config: Path):
        with patch("agent_dispatch.cli.shutil.which", return_value=None):
            result = runner.invoke(cli, ["init"])
        assert result.exit_code == 0
        assert "claude CLI not found" in result.output

    def test_init_registers_mcp_server(self, _isolated_config: Path):
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            patch("agent_dispatch.cli.subprocess.run") as mock_run,
        ):
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="", stderr=""
            )
            result = runner.invoke(cli, ["init"])
        assert "Registered MCP server" in result.output
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert "claude" in cmd[0]
        assert "mcp" in cmd
        assert "add-json" in cmd

    def test_init_mcp_registration_fails(self, _isolated_config: Path):
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            patch("agent_dispatch.cli.subprocess.run") as mock_run,
        ):
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="registration failed"
            )
            result = runner.invoke(cli, ["init"])
        assert "Failed to register" in result.output


class TestDescribe:
    """Tests for `agent-dispatch describe <name>` command."""

    def test_describe_basic(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "My agent",
                "--timeout",
                "600",
                "--model",
                "sonnet",
                "--max-budget",
                "1.5",
                "--permission-mode",
                "bypassPermissions",
                "--allowed-tools",
                "Bash,Read",
            ],
        )
        result = runner.invoke(cli, ["describe", "proj"])
        assert result.exit_code == 0
        assert "proj" in result.output
        assert "OK" in result.output
        assert "My agent" in result.output
        assert "600s" in result.output
        assert "sonnet" in result.output
        assert "$1.5" in result.output
        assert "bypassPermissions" in result.output
        assert "Bash, Read" in result.output

    def test_describe_nonexistent(self):
        result = runner.invoke(cli, ["describe", "nonexistent"])
        assert result.exit_code != 0
        assert "not found" in result.output

    def test_describe_inherit_vs_explicit_empty(self, _isolated_config: Path, tmp_path: Path):
        """Tools field should distinguish None (inherit) from [] (override)."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        # Explicit empty list (override defaults)
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        import yaml as _yaml

        _yaml.safe_dump(
            {
                "agents": {
                    "proj": {
                        "directory": str(agent_dir),
                        "description": "Test",
                        "allowed_tools": [],  # explicit override
                        # disallowed_tools omitted → None → inherit
                    },
                },
            },
            _isolated_config.open("w"),
        )
        result = runner.invoke(cli, ["describe", "proj"])
        assert result.exit_code == 0
        # allowed_tools=[] → "(none — explicit override)"
        assert "explicit override" in result.output
        # disallowed_tools=None → "(inherit defaults)"
        assert "inherit defaults" in result.output

    def test_describe_missing_directory_shows_not_found(self, _isolated_config: Path):
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text(
            "agents:\n  proj:\n    directory: /nonexistent/xyz\n    description: Test\n"
        )
        result = runner.invoke(cli, ["describe", "proj"])
        assert result.exit_code == 0
        assert "NOT FOUND" in result.output

    def test_describe_lists_project_files(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        (agent_dir / "CLAUDE.md").write_text("# Proj")
        (agent_dir / "README.md").write_text("# Proj README")
        (agent_dir / ".mcp.json").write_text("{}")
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        result = runner.invoke(cli, ["describe", "proj"])
        assert "CLAUDE.md" in result.output
        assert "README.md" in result.output
        assert ".mcp.json" in result.output

    def test_describe_shows_capabilities(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(
            cli,
            [
                "add",
                "proj",
                str(agent_dir),
                "-d",
                "Test",
                "--capabilities",
                "docker_logs",
                "--risky-capabilities",
                "restart_services",
            ],
        )
        result = runner.invoke(cli, ["describe", "proj"])
        assert "capabilities:     docker_logs" in result.output
        assert "risky_caps:       restart_services" in result.output


class TestDoctor:
    """Tests for `agent-dispatch doctor` diagnostic command."""

    def test_json_healthy_report(self, tmp_path):
        directory = tmp_path / "проект"
        directory.mkdir()
        assert runner.invoke(cli, ["add", "proj", str(directory), "-d", "Test"]).exit_code == 0
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            self._patch_claude_mcp_list(),
        ):
            result = runner.invoke(cli, ["doctor", "--json", "--strict"])
        assert result.exit_code == 0, result.output
        report = json.loads(result.output)
        assert report["schema_version"] == 1
        assert report["status"] == "ok"
        assert report["issues"] == report["warnings"] == 0
        assert {check["section"] for check in report["checks"]} == {
            "Environment",
            "Running servers",
            "Config",
            "MCP registration",
            "Agents",
            "Groups",
        }
        assert all(check["status"] == "ok" for check in report["checks"])
        assert "проект" in result.output

    @pytest.mark.parametrize("strict", [False, True])
    @pytest.mark.parametrize("as_json", [False, True])
    def test_warning_exit_policy(self, strict, as_json):
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            self._patch_claude_mcp_list(),
        ):
            args = ["doctor"] + (["--json"] if as_json else []) + (["--strict"] if strict else [])
            result = runner.invoke(cli, args)
        assert result.exit_code == int(strict), result.output
        if as_json:
            report = json.loads(result.output)
            assert report["status"] == "warn"
            assert report["issues"] == 0
            assert report["warnings"] > 0
            check = next(check for check in report["checks"] if check["section"] == "Config")
            assert "Run: agent-dispatch init" in check["details"]

    @pytest.mark.parametrize("content", [b"agents: [", b"agents: 12", b"\xff\xfeinvalid"])
    def test_json_corrupt_config_reports_failure(self, _isolated_config, content):
        _isolated_config.write_bytes(content)
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            self._patch_claude_mcp_list(),
        ):
            result = runner.invoke(cli, ["doctor", "--json"])
        assert result.exit_code == 1, result.output
        report = json.loads(result.output)
        assert report["status"] == "fail"
        assert report["issues"] == sum(check["status"] == "fail" for check in report["checks"])
        assert report["warnings"] == sum(check["status"] == "warn" for check in report["checks"])
        check = next(check for check in report["checks"] if check["section"] == "Config")
        assert check["status"] == "fail"
        assert check["details"]

    def test_json_missing_cli_includes_remediation(self):
        with patch("agent_dispatch.cli.shutil.which", return_value=None):
            result = runner.invoke(cli, ["doctor", "--json"])
        assert result.exit_code == 1
        report = json.loads(result.output)
        check = next(check for check in report["checks"] if check["status"] == "fail")
        assert check["message"] == "claude CLI not found on PATH"
        assert any("Install:" in detail for detail in check["details"])

    def test_server_counts_use_one_snapshot(self):
        from agent_dispatch import __version__

        entries = [{"pid": 1, "version": __version__}, {"pid": 2, "version": "0.1.0"}]
        with (
            patch("agent_dispatch.cli.shutil.which", return_value=None),
            patch("agent_dispatch.servers.live_servers", return_value=entries) as scan,
        ):
            result = runner.invoke(cli, ["doctor", "--json"])
        report = json.loads(result.output)
        scan.assert_called_once()
        checks = [check for check in report["checks"] if check["section"] == "Running servers"]
        assert "2 server process(es) registered, 1 on" in checks[0]["message"]
        assert "1 server(s) still executing older code" in checks[1]["message"]

    @pytest.mark.parametrize("started", ["NaN", "Infinity", "broken"])
    def test_bad_server_timestamp_is_not_shown_as_uptime(self, started):
        with (
            patch("agent_dispatch.cli.shutil.which", return_value=None),
            patch(
                "agent_dispatch.servers.live_servers",
                return_value=[
                    {
                        "pid": 123,
                        "version": "0.1.0",
                        "started_at": started,
                    }
                ],
            ),
        ):
            result = runner.invoke(cli, ["doctor", "--json"])
        report = json.loads(result.output, parse_constant=pytest.fail)
        checks = [check for check in report["checks"] if check["section"] == "Running servers"]
        assert "pid 123: 0.1.0" in checks[1]["details"]

    def _patch_claude_mcp_list(
        self,
        *,
        registered: bool = True,
        fail: bool = False,
        stdout: str | None = None,
    ):
        """Helper: patch subprocess.run for `claude mcp list` calls.

        Mirrors the real CLI output format:
            agent-dispatch: /path/to/agent-dispatch serve - Connected
        """
        # The same subprocess.run mock would also answer the `claude --help`
        # probe (and never list --append-system-prompt), so pin that probe to
        # "supported" — TestDoctorProtocolProbe covers the other answers.
        supports = patch("agent_dispatch.cli._claude_supports_flag", return_value=True)
        if fail:
            run = patch(
                "agent_dispatch.cli.subprocess.run",
                side_effect=FileNotFoundError("no claude"),
            )
        else:
            if stdout is None:
                if registered:
                    stdout = (
                        "agent-dispatch: /opt/homebrew/bin/agent-dispatch serve - Connected\n"
                        "foo: /usr/bin/foo serve - Connected\n"
                    )
                else:
                    stdout = "foo: /usr/bin/foo serve - Connected\n"
            run = patch(
                "agent_dispatch.cli.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=stdout,
                    stderr="",
                ),
            )
        stack = contextlib.ExitStack()
        stack.enter_context(supports)
        stack.enter_context(run)
        return stack

    def test_all_ok(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0, result.output
        assert "claude CLI" in result.output
        assert "All checks passed" in result.output
        assert "FAIL" not in result.output

    def test_claude_cli_missing(self, tmp_path: Path):
        with patch("agent_dispatch.cli.shutil.which", return_value=None):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "claude CLI not found" in result.output
        assert "FAIL" in result.output

    def test_agent_dispatch_not_on_path_warns(self, tmp_path: Path):
        def which(name: str):
            return None if name == "agent-dispatch" else f"/usr/bin/{name}"

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=which),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "agent-dispatch not on PATH" in result.output
        assert "WARN" in result.output

    def test_config_missing_warns(self, _isolated_config: Path):
        """No config file → WARN, exit 0."""
        assert not _isolated_config.exists()
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0  # warnings don't fail
        assert "Config not found" in result.output
        assert "agent-dispatch init" in result.output

    def test_config_invalid_yaml_fails(self, _isolated_config: Path):
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text("agents: [not a dict\n")
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "not valid YAML" in result.output

    def test_config_invalid_schema_fails(self, _isolated_config: Path):
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text("agents: 42\nsettings: {}\n")
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "schema invalid" in result.output

    def test_mcp_not_registered_warns(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=False),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "not registered with Claude Code" in result.output
        assert "WARN" in result.output

    def test_mcp_check_avoids_false_positive_in_path(self, tmp_path: Path):
        """A line mentioning 'agent-dispatch' only in a path/command — but no
        MCP server entry by that name — should NOT be treated as registered."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        # Notice: 'agent-dispatch' appears only as a path component of another server
        misleading = "other-server: /opt/bin/agent-dispatch-helper - Connected\n"
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(stdout=misleading),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "not registered with Claude Code" in result.output

    def test_mcp_check_handles_timeout(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            patch(
                "agent_dispatch.cli.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="claude", timeout=10),
            ),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "timed out" in result.output

    def test_missing_agent_directory_fails(self, _isolated_config: Path):
        """Agent's directory was deleted after `add` → FAIL exit."""
        # Write config pointing at a directory that doesn't exist
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text(
            "agents:\n  proj:\n    directory: /nonexistent/path/xyz\n    description: Test\n"
        )
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "directory missing" in result.output

    def test_unreadable_directory_fails(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
            patch(
                "agent_dispatch.cli.Path.is_dir",
                side_effect=PermissionError("denied"),
            ),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "unreadable" in result.output

    def test_no_agents_warns(self, _isolated_config: Path):
        """Config exists but has no agents → WARN, exit 0."""
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text("agents: {}\nsettings: {}\n")
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "No agents configured" in result.output

    def test_lists_claude_md_and_mcp_json(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        (agent_dir / "CLAUDE.md").write_text("# Proj")
        (agent_dir / ".mcp.json").write_text("{}")
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "CLAUDE.md" in result.output
        assert ".mcp.json" in result.output

    def test_healthy_group_passes(self, tmp_path: Path, _isolated_config: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text(
            f"agents:\n  proj:\n    directory: {agent_dir}\n"
            "groups:\n  product:\n    members:\n      - agent: proj\n"
        )
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0, result.output
        assert "product: 1 member" in result.output
        assert "All checks passed" in result.output

    def test_dangling_group_member_fails(self, tmp_path: Path, _isolated_config: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text(
            f"agents:\n  proj:\n    directory: {agent_dir}\n"
            "groups:\n  product:\n    members:\n"
            "      - agent: proj\n      - agent: removed_gateway\n"
        )
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code != 0
        assert "product: unknown member(s): removed_gateway" in result.output
        assert "group remove product && agent-dispatch group add product --member" in result.output

    def test_empty_group_warns(self, tmp_path: Path, _isolated_config: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        _isolated_config.parent.mkdir(parents=True, exist_ok=True)
        _isolated_config.write_text(
            f"agents:\n  proj:\n    directory: {agent_dir}\ngroups:\n  product:\n    members: []\n"
        )
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}"),
            self._patch_claude_mcp_list(registered=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "product: no members configured" in result.output
        assert "1 warning" in result.output

    def test_summary_singular_plural(self, tmp_path: Path):
        """One issue should say 'issue' not 'issues'."""
        with patch("agent_dispatch.cli.shutil.which", return_value=None):
            result = runner.invoke(cli, ["doctor"])
        # Exactly one FAIL (claude CLI missing)
        assert "1 issue" in result.output
        assert "1 issues" not in result.output


class TestTestCommand:
    def test_success(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test agent"])
        with patch("agent_dispatch.runner.dispatch") as mock_dispatch:
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=True,
                result="This is a test project.",
                cost_usd=0.01,
                num_turns=1,
            )
            result = runner.invoke(cli, ["test", "proj"])
        assert result.exit_code == 0
        assert "This is a test project" in result.output
        assert "$0.0100" in result.output

    def test_agent_not_found(self):
        result = runner.invoke(cli, ["test", "nonexistent"])
        assert result.exit_code != 0
        assert "not found" in result.output

    def test_permission_error_shows_diagnosis(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with patch("agent_dispatch.runner.dispatch") as mock_dispatch:
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=False,
                result="",
                error="permission denied for tool Bash",
                error_type="permission",
            )
            result = runner.invoke(cli, ["test", "proj"])
        assert result.exit_code != 0
        assert "Diagnosis: permission error" in result.output
        assert "bypassPermissions" in result.output

    def test_timeout_error_shows_diagnosis(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with patch("agent_dispatch.runner.dispatch") as mock_dispatch:
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=False,
                result="",
                error="timed out after 300s",
                error_type="timeout",
            )
            result = runner.invoke(cli, ["test", "proj"])
        assert result.exit_code != 0
        assert "Diagnosis: timeout" in result.output
        assert "--timeout 600" in result.output

    def test_budget_error_shows_diagnosis(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with patch("agent_dispatch.runner.dispatch") as mock_dispatch:
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=False,
                result="",
                error="Agent 'proj' failed: Reached maximum budget ($0.10)",
                error_type="budget",
                budget_exceeded=True,
            )
            result = runner.invoke(cli, ["test", "proj"])
        assert result.exit_code != 0
        assert "Diagnosis: spend cap reached" in result.output
        assert "--max-budget-usd" in result.output

    def test_stream_uses_dispatch_stream(self, tmp_path: Path):
        """--stream should call dispatch_stream, not dispatch, and forward progress."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])

        def _fake_stream(name, task, agent, settings, on_progress=None, **_kw):
            assert on_progress is not None
            on_progress("Reading file foo.py")
            on_progress("Using tool: Edit")
            return DispatchResult(
                agent=name,
                success=True,
                result="done",
                cost_usd=0.01,
                num_turns=1,
            )

        with (
            patch("agent_dispatch.runner.dispatch_stream", side_effect=_fake_stream),
            patch("agent_dispatch.runner.dispatch") as plain_dispatch,
        ):
            result = runner.invoke(cli, ["test", "proj", "--stream"])
        assert result.exit_code == 0
        assert "done" in result.output
        # Progress goes to stderr, captured into result.output by CliRunner
        assert "Reading file foo.py" in result.output
        assert "Using tool: Edit" in result.output
        # Non-stream path must NOT be invoked
        plain_dispatch.assert_not_called()

    def test_no_stream_uses_dispatch(self, tmp_path: Path):
        """Default (no --stream) should call dispatch, not dispatch_stream."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with (
            patch("agent_dispatch.runner.dispatch") as mock_dispatch,
            patch("agent_dispatch.runner.dispatch_stream") as mock_stream,
        ):
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=True,
                result="ok",
            )
            runner.invoke(cli, ["test", "proj"])
        mock_dispatch.assert_called_once()
        mock_stream.assert_not_called()

    def test_timeout_flag_overrides_agent_config(self, tmp_path: Path):
        """--timeout applies a one-off override without touching the config."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        seen: dict = {}

        def _fake_dispatch(name, task, agent, settings, **_kw):
            seen["timeout"] = agent.timeout
            return DispatchResult(agent=name, success=True, result="ok")

        with patch("agent_dispatch.runner.dispatch", side_effect=_fake_dispatch):
            result = runner.invoke(cli, ["test", "proj", "--timeout", "900"])
        assert result.exit_code == 0
        assert seen["timeout"] == 900
        # Persisted config keeps the original timeout
        from agent_dispatch.config import load_config

        assert load_config().agents["proj"].timeout == 300

    def test_success_with_hint_prints_note(self, tmp_path: Path):
        """A successful-but-degraded result (denied tools) surfaces the hint."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Test"])
        with patch("agent_dispatch.runner.dispatch") as mock_dispatch:
            mock_dispatch.return_value = DispatchResult(
                agent="proj",
                success=True,
                result="partial",
                denied_tools=["Bash"],
                hint="1 tool call(s) were denied: Bash.",
            )
            result = runner.invoke(cli, ["test", "proj"])
        assert result.exit_code == 0
        assert "Note:" in result.output
        assert "denied" in result.output


@pytest.fixture()
def jobs_env(tmp_path: Path):
    """Point job storage at a temp dir and return a JobStore on it."""
    from agent_dispatch.jobs import JobStore

    jobs_dir = tmp_path / "_jobs"
    with patch.dict(os.environ, {"AGENT_DISPATCH_JOBS_DIR": str(jobs_dir)}):
        yield JobStore(jobs_dir)


class TestJobsCommands:
    @pytest.mark.parametrize("command", ["jobs", "job"])
    def test_bad_stored_cost_does_not_break_json_or_lose_result(self, jobs_env, command):
        job = jobs_env.create_completed(
            "infra", "task", DispatchResult(agent="infra", success=True, result="paid output")
        )
        payload = job.model_dump()
        payload["result"]["cost_usd"] = "NaN"
        (jobs_env.directory / f"{job.id}.json").write_text(json.dumps(payload), encoding="utf-8")
        args = ["jobs", "--json"] if command == "jobs" else ["job", job.id, "--json"]
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        data = json.loads(result.output, parse_constant=pytest.fail)
        if command == "jobs":
            assert data[0]["id"] == job.id
            assert "cost_usd" not in data[0]
        else:
            assert data["result"]["result"] == "paid output"
            assert "cost_usd" not in data["result"]

    def test_escape_sequences_in_the_config_are_not_printed(self, tmp_config):
        evil = "a\x1b]52;c;ZXZpbA==\x07\x9b2J\u202eb \U0001f469\u200d\U0001f4bb"
        fields = ("description", "model", "permission_mode", "instructions")
        lists = ("capabilities", "risky_capabilities", "allowed_tools", "disallowed_tools")
        agent = {"directory": "/tmp", **dict.fromkeys(fields, evil)}
        agent |= {key: [evil] for key in lists}
        member = {"agent": "a", "use_for": evil}
        group = {"description": evil, "shared_context": evil, "members": [member]}
        tmp_config.write_text(yaml.safe_dump({"agents": {"a": agent}, "groups": {"g": group}}))
        for args in (["list"], ["describe", "a"], ["group", "list"], ["group", "inspect", "g"]):
            out = CliRunner().invoke(cli, args, color=True)
            assert out.exit_code == 0, out.output
            assert not {"\x07", "\x9b", "\u202e"} & set(out.output), args
            assert "\x1b]" not in out.output, args
            assert "\U0001f469\u200d\U0001f4bb" in out.output, args

    def test_escape_sequences_of_a_task_and_a_model_are_not_printed(self, tmp_config, tmp_path):
        evil = "a\x1b]52;c;ZXZpbA==\x07b"
        tmp_config.write_text(yaml.safe_dump({"agents": {"a": {"directory": str(tmp_path)}}}))
        answer = DispatchResult(agent="a", success=True, result=evil)
        with patch("agent_dispatch.runner.dispatch", return_value=answer):
            out = CliRunner().invoke(cli, ["test", "a", evil], color=True)
        assert "Task: a" in out.output and "\x1b]" not in out.output

        record = {"t": time.time(), "agent": "a", "ok": False, "err": evil, "models": {evil: 9}}
        Path(os.environ["AGENT_DISPATCH_USAGE_LOG"]).write_text(json.dumps(record) + "\n")
        out = CliRunner().invoke(cli, ["stats"], color=True)
        assert "52;c" in out.output and "\x1b]" not in out.output

    def test_job_shows_the_whole_hint_or_says_it_is_cut(self, jobs_env):
        for size, whole in ((900, True), (3000, False)):
            job = jobs_env.create("infra", "t")
            jobs_env.fail(job.id, "x" * size + " END")
            out = CliRunner().invoke(cli, ["job", job.id]).output
            assert ("END" in out) is whole
            assert ("(cut; see --json)" in out) is not whole

    @pytest.mark.parametrize("command", ["jobs", "job", "gc"])
    def test_escape_sequences_of_an_agent_are_not_printed(self, jobs_env, command):
        evil = "a\x1b]52;c;ZXZpbA==\x07\x1b[2Jb"
        result = DispatchResult(agent="infra", success=True, result=f"{evil}\nline 2", hint=evil)
        job = jobs_env.create_completed("infra", evil, result)
        args = {"jobs": ["jobs"], "job": ["job", job.id], "gc": ["gc", "--all", "--dry-run"]}
        out = CliRunner().invoke(cli, args[command], color=True)
        assert out.exit_code == 0, out.output
        assert "\x1b]" not in out.output and "\x07" not in out.output
        assert "\x1b[2J" not in out.output
        if command == "job":
            assert "line 2" in out.output

    def test_jobs_json_empty(self, jobs_env):
        result = runner.invoke(cli, ["jobs", "--json"])
        assert result.exit_code == 0
        assert json.loads(result.output) == []

    @pytest.mark.parametrize("as_json", [False, True])
    def test_agent_and_status_filters_apply_before_limit(self, jobs_env, as_json):
        wanted = jobs_env.create_completed(
            "removed-agent",
            "проверить сервис",
            DispatchResult(agent="removed-agent", success=True, result="готово", cost_usd=0.03),
        )
        jobs_env.create("removed-agent", "still pending")
        jobs_env.create_completed(
            "other", "newer", DispatchResult(agent="other", success=True, result="done")
        )
        args = ["jobs", "--agent", "removed-agent", "--status", "done", "--limit", "1"]
        result = runner.invoke(cli, args + (["--json"] if as_json else []))
        assert result.exit_code == 0, result.output
        assert wanted.id in result.output
        assert "проверить сервис" in result.output
        assert "still pending" not in result.output
        assert "newer" not in result.output
        if as_json:
            data = json.loads(result.output)
            assert len(data) == 1
            assert data[0]["success"] is True
            assert data[0]["cost_usd"] == 0.03
            assert "result" not in data[0]

    def test_job_json_preserves_full_result_and_metadata(self, jobs_env):
        job = jobs_env.create("infra", "задача" * 100, context="контекст", caller="api")
        jobs_env.mark_running(job.id)
        progress = [f"шаг {i}" for i in range(20)]
        jobs_env.update_progress(job.id, progress)
        output = "результат\n" * 1000
        jobs_env.finish(
            job.id,
            DispatchResult(
                agent="infra",
                success=True,
                result=output,
                session_id="session-123",
                outcome="partial",
                hint="Continue the session",
                cost_usd=0.01,
            ),
        )
        result = runner.invoke(cli, ["job", job.id, "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["task"] == job.task
        assert data["context"] == "контекст"
        assert data["caller"] == "api"
        assert data["progress"] == progress
        assert data["result"]["result"] == output
        assert data["result"]["session_id"] == "session-123"
        assert data["result"]["outcome"] == "partial"
        assert data["result"]["hint"] == "Continue the session"
        assert "результат" in result.output

    @pytest.mark.parametrize("job_id", ["../invalid", "f" * 32])
    def test_job_json_errors_are_parseable(self, jobs_env, job_id):
        result = runner.invoke(cli, ["job", job_id, "--json"])
        assert result.exit_code == 1
        assert "error" in json.loads(result.output)

    @pytest.mark.parametrize("args", [["jobs"], ["job", "f" * 32]])
    def test_json_storage_error_is_parseable(self, tmp_path, monkeypatch, args):
        path = tmp_path / "not-a-directory"
        path.write_text("occupied", encoding="utf-8")
        monkeypatch.setenv("AGENT_DISPATCH_JOBS_DIR", str(path))
        result = runner.invoke(cli, [*args, "--json"])
        assert result.exit_code == 1
        assert "Could not read job storage" in json.loads(result.output)["error"]

    def test_jobs_empty(self, jobs_env):
        result = runner.invoke(cli, ["jobs"])
        assert result.exit_code == 0
        assert "No jobs found" in result.output

    def test_jobs_lists_recent(self, jobs_env):
        job = jobs_env.create("infra", "check pods in the cluster")
        result = runner.invoke(cli, ["jobs"])
        assert result.exit_code == 0
        assert job.id in result.output
        assert "infra" in result.output
        assert "check pods" in result.output

    def test_jobs_status_filter(self, jobs_env):
        pending = jobs_env.create("infra", "task one")
        done = jobs_env.create("db", "task two")
        jobs_env.mark_running(done.id)
        jobs_env.finish(done.id, DispatchResult(agent="db", success=True, result="ok"))
        result = runner.invoke(cli, ["jobs", "--status", "done"])
        assert result.exit_code == 0
        assert done.id in result.output
        assert pending.id not in result.output

    def test_job_show_detail(self, jobs_env):
        job = jobs_env.create("infra", "inspect logs")
        jobs_env.mark_running(job.id)
        jobs_env.update_progress(job.id, ["reading logs", "found 3 errors"])
        jobs_env.finish(
            job.id,
            DispatchResult(agent="infra", success=True, result="3 errors found", cost_usd=0.02),
        )
        result = runner.invoke(cli, ["job", job.id])
        assert result.exit_code == 0
        assert job.id in result.output
        assert "3 errors found" in result.output
        assert "$0.0200" in result.output
        assert "found 3 errors" in result.output  # progress tail survives

    def test_job_show_budget_exceeded(self, jobs_env):
        job = jobs_env.create("infra", "expensive task")
        jobs_env.mark_running(job.id)
        jobs_env.finish(
            job.id,
            DispatchResult(
                agent="infra",
                success=True,
                result="done",
                cost_usd=5.0,
                budget_exceeded=True,
            ),
        )
        result = runner.invoke(cli, ["job", job.id])
        assert result.exit_code == 0
        assert "EXCEEDED" in result.output

    def test_job_show_invalid_id(self, jobs_env):
        result = runner.invoke(cli, ["job", "../etc/passwd"])
        assert result.exit_code == 1
        assert "Invalid job id" in result.output

    def test_job_show_not_found(self, jobs_env):
        result = runner.invoke(cli, ["job", "f" * 32])
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_cancel_pending(self, jobs_env):
        job = jobs_env.create("infra", "task")
        result = runner.invoke(cli, ["cancel", job.id])
        assert result.exit_code == 0
        assert "Cancelled" in result.output
        assert jobs_env.get(job.id).status == "cancelled"

    def test_cancel_running_refused(self, jobs_env):
        job = jobs_env.create("infra", "task")
        jobs_env.mark_running(job.id)
        result = runner.invoke(cli, ["cancel", job.id])
        assert result.exit_code == 1
        assert "dispatch_cancel" in result.output
        assert jobs_env.get(job.id).status == "running"

    def test_cancel_terminal_noop(self, jobs_env):
        job = jobs_env.create("infra", "task")
        jobs_env.mark_running(job.id)
        jobs_env.finish(job.id, DispatchResult(agent="infra", success=True, result="ok"))
        result = runner.invoke(cli, ["cancel", job.id])
        assert result.exit_code == 0
        assert "already done" in result.output

    def test_gc_deletes_old_terminal(self, jobs_env):
        import time as _time

        job = jobs_env.create("infra", "old task")
        jobs_env.mark_running(job.id)
        jobs_env.finish(job.id, DispatchResult(agent="infra", success=True, result="ok"))
        # Backdate completion far past the threshold
        rec = jobs_env.get(job.id)
        rec.completed_at = _time.time() - 100 * 86400
        jobs_env._write(rec)
        result = runner.invoke(cli, ["gc", "--days", "7"])
        assert result.exit_code == 0
        assert "Deleted 1 job(s)" in result.output
        assert jobs_env.get(job.id) is None


class TestGroup:
    def _add_agents(self, tmp_path: Path, *names: str) -> None:
        for n in names:
            d = tmp_path / n
            d.mkdir(exist_ok=True)
            res = runner.invoke(cli, ["add", n, str(d), "-d", f"{n} agent"])
            assert res.exit_code == 0, res.output

    def test_group_add_and_list(self, tmp_path: Path):
        self._add_agents(tmp_path, "web", "infra")
        res = runner.invoke(
            cli,
            [
                "group",
                "add",
                "shop",
                "-d",
                "Coordinate the shop",
                "--shared-context",
                "Prod stack shop",
                "--member",
                "web",
                "--member",
                "infra",
            ],
        )
        assert res.exit_code == 0
        assert "Added group 'shop' (2 member(s))" in res.output

        loaded = load_config()
        assert "shop" in loaded.groups
        assert [m.agent for m in loaded.groups["shop"].members] == ["web", "infra"]

        res = runner.invoke(cli, ["group", "list"])
        assert res.exit_code == 0
        assert "shop" in res.output
        assert "shared context: yes" in res.output

    def test_group_add_duplicate_rejected(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(cli, ["group", "add", "shop", "--member", "web"])
        res = runner.invoke(cli, ["group", "add", "shop", "--member", "web"])
        assert res.exit_code == 1
        assert "already exists" in res.output

    def test_group_add_unknown_member_rejected(self, tmp_path: Path):
        res = runner.invoke(cli, ["group", "add", "shop", "--member", "ghost"])
        assert res.exit_code == 1
        assert "not found" in res.output
        # Nothing persisted.
        assert "shop" not in load_config().groups

    def test_group_add_invalid_name_rejected(self, tmp_path: Path):
        # `--` stops option parsing so the leading-dash name reaches validation.
        res = runner.invoke(cli, ["group", "add", "--", "-bad"])
        assert res.exit_code == 1
        assert "Invalid agent name" in res.output

    def test_group_add_empty_warns(self, tmp_path: Path):
        res = runner.invoke(cli, ["group", "add", "solo"])
        assert res.exit_code == 0
        assert "no members yet" in res.output

    def test_group_inspect(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(
            cli,
            ["group", "add", "shop", "--shared-context", "Stack facts", "--member", "web"],
        )
        res = runner.invoke(cli, ["group", "inspect", "shop"])
        assert res.exit_code == 0
        assert "Stack facts" in res.output
        assert "web" in res.output

    def test_group_inspect_missing(self, tmp_path: Path):
        res = runner.invoke(cli, ["group", "inspect", "nope"])
        assert res.exit_code == 1
        assert "not found" in res.output

    def test_group_update(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(cli, ["group", "add", "shop", "-d", "old", "--member", "web"])
        res = runner.invoke(cli, ["group", "update", "shop", "--shared-context", "new facts"])
        assert res.exit_code == 0
        assert load_config().groups["shop"].shared_context == "new facts"

    def test_group_update_clear_via_empty_string(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(cli, ["group", "add", "shop", "--shared-context", "facts", "--member", "web"])
        res = runner.invoke(cli, ["group", "update", "shop", "--shared-context", ""])
        assert res.exit_code == 0
        assert load_config().groups["shop"].shared_context == ""

    def test_group_update_nothing(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(cli, ["group", "add", "shop", "--member", "web"])
        res = runner.invoke(cli, ["group", "update", "shop"])
        assert res.exit_code == 1
        assert "Nothing to update" in res.output

    def test_group_remove(self, tmp_path: Path):
        self._add_agents(tmp_path, "web")
        runner.invoke(cli, ["group", "add", "shop", "--member", "web"])
        res = runner.invoke(cli, ["group", "remove", "shop"])
        assert res.exit_code == 0
        assert "shop" not in load_config().groups
        # Underlying agent is untouched.
        assert "web" in load_config().agents

    def test_group_remove_missing(self, tmp_path: Path):
        res = runner.invoke(cli, ["group", "remove", "nope"])
        assert res.exit_code == 1
        assert "not found" in res.output

    def test_group_list_empty(self, tmp_path: Path):
        res = runner.invoke(cli, ["group", "list"])
        assert res.exit_code == 0
        assert "No groups configured" in res.output


class TestGcGuards:
    """`gc --days 0` used to purge every terminal job while the MCP twin refused."""

    def _finished_job(self, store):
        return store.create_completed(
            "infra", "task", DispatchResult(agent="infra", success=True, result="done")
        )

    @pytest.mark.parametrize("args", [["--all"], ["--days", "7"]])
    def test_dry_run_previews_without_deleting(self, jobs_env, args):
        job = self._finished_job(jobs_env)
        job.completed_at = 1
        jobs_env._write(job)
        pending = jobs_env.create("infra", "pending")
        result = runner.invoke(cli, ["gc", *args, "--dry-run"])
        assert result.exit_code == 0, result.output
        assert job.id in result.output
        assert pending.id not in result.output
        assert "Would delete 1" in result.output
        assert jobs_env.get(job.id) == job

    def test_dry_run_empty(self, jobs_env):
        result = runner.invoke(cli, ["gc", "--dry-run"])
        assert result.exit_code == 0
        assert "Would delete 0" in result.output

    def test_dry_run_rejects_invalid_age(self, jobs_env):
        result = runner.invoke(cli, ["gc", "--days", "0", "--dry-run"])
        assert result.exit_code == 1
        assert "must be > 0" in result.output

    def test_days_zero_is_rejected(self, jobs_env):
        job = self._finished_job(jobs_env)
        result = runner.invoke(cli, ["gc", "--days", "0"])
        assert result.exit_code == 1
        assert "must be > 0" in result.output
        assert jobs_env.get(job.id) is not None  # nothing deleted

    def test_negative_days_is_rejected(self, jobs_env):
        job = self._finished_job(jobs_env)
        result = runner.invoke(cli, ["gc", "--days", "-5"])
        assert result.exit_code == 1
        assert jobs_env.get(job.id) is not None

    def test_all_flag_purges_everything_explicitly(self, jobs_env):
        job = self._finished_job(jobs_env)
        result = runner.invoke(cli, ["gc", "--all"])
        assert result.exit_code == 0
        assert "all ages" in result.output
        assert jobs_env.get(job.id) is None

    def test_normal_gc_keeps_fresh_jobs(self, jobs_env):
        job = self._finished_job(jobs_env)
        result = runner.invoke(cli, ["gc", "--days", "7"])
        assert result.exit_code == 0
        assert jobs_env.get(job.id) is not None


class TestTimeoutGuards:
    def test_add_rejects_negative_timeout(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(cli, ["add", "proj", str(agent_dir), "--timeout", "-5"])
        assert result.exit_code == 1
        assert "--timeout" in result.output
        assert not _isolated_config.exists()

    def test_update_rejects_negative_timeout(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "d"])
        result = runner.invoke(cli, ["update", "proj", "--timeout", "-1"])
        assert result.exit_code == 1
        # A negative timeout makes every dispatch fail instantly with a bogus
        # "timed out after -1s".
        assert load_config(_isolated_config).agents["proj"].timeout == 300

    def test_update_rejects_negative_budget(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "d"])
        result = runner.invoke(cli, ["update", "proj", "--max-budget", "-2"])
        assert result.exit_code == 1
        assert load_config(_isolated_config).agents["proj"].max_budget_usd is None


class TestMaxBudgetUsdAlias:
    """The budget hints printed by `test` and by runner._budget_error_hint name
    `--max-budget-usd`; that flag must actually exist."""

    def test_update_accepts_max_budget_usd(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "d"])
        result = runner.invoke(cli, ["update", "proj", "--max-budget-usd", "2.0"])
        assert result.exit_code == 0
        assert load_config(_isolated_config).agents["proj"].max_budget_usd == 2.0

    def test_add_accepts_max_budget_usd(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli, ["add", "proj", str(agent_dir), "-d", "d", "--max-budget-usd", "1.5"]
        )
        assert result.exit_code == 0
        assert load_config(_isolated_config).agents["proj"].max_budget_usd == 1.5

    def test_printed_budget_hint_is_a_runnable_command(self, tmp_path: Path, _isolated_config):
        """Feed the hint's flag back into the CLI — it must not be a usage error."""
        from agent_dispatch.runner import _budget_error_hint

        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "d"])
        hint = _budget_error_hint("proj", 1.0, None)
        flags = re.findall(r"--[a-z0-9-]+", hint)
        assert flags, hint
        for flag in flags:
            result = runner.invoke(cli, ["update", "proj", flag, "3.0"])
            assert result.exit_code == 0, f"{flag} is not a real flag: {result.output}"


class TestBrokenConfigMessages:
    def test_invalid_schema_is_reported_not_traced(self, _isolated_config):
        # directory: 123 used to raise a raw TypeError out of the validator.
        _isolated_config.write_text("agents:\n  bad:\n    directory: 123\n")
        result = runner.invoke(cli, ["list"])
        assert result.exit_code == 1
        assert "invalid schema" in result.output
        assert not isinstance(result.exception, TypeError)


class TestAddBudgetGuard:
    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e999"])
    def test_nonfinite_budget_never_changes_config(self, tmp_path, _isolated_config, value):
        assert runner.invoke(cli, ["add", "proj", str(tmp_path), "-d", "d"]).exit_code == 0
        before = _isolated_config.read_bytes()
        for command in (
            ["add", "new", str(tmp_path), "-d", "d"],
            ["update", "proj"],
        ):
            result = runner.invoke(cli, [*command, "--max-budget", value])
            assert result.exit_code == 1
            assert "finite" in result.output
            assert not isinstance(result.exception, ValidationError)
            assert _isolated_config.read_bytes() == before

    def test_add_rejects_negative_budget(self, tmp_path: Path, _isolated_config):
        # AgentConfig.max_budget_usd is ge=0 — the CLI must not leak the
        # pydantic ValidationError as a traceback.
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli, ["add", "proj", str(agent_dir), "-d", "d", "--max-budget", "-1"]
        )
        assert result.exit_code == 1
        assert "--max-budget" in result.output
        assert not isinstance(result.exception, ValidationError)
        assert not _isolated_config.exists()


class TestNonUtf8Config:
    def _write_cp1251(self, path: Path) -> None:
        path.write_bytes(
            'agents:\n  infra:\n    directory: /tmp\n    description: "Инфраструктура"\n'.encode(
                "cp1251"
            )
        )

    def test_list_reports_encoding_not_traceback(self, _isolated_config):
        self._write_cp1251(_isolated_config)
        result = runner.invoke(cli, ["list"])
        assert result.exit_code == 1
        assert "UTF-8" in result.output
        assert not isinstance(result.exception, UnicodeDecodeError)

    def test_doctor_diagnoses_instead_of_crashing(self, _isolated_config, monkeypatch):
        # doctor is the command you reach for when the config is broken — it
        # must never be the one that crashes on it.
        self._write_cp1251(_isolated_config)
        monkeypatch.setattr("agent_dispatch.cli.shutil.which", lambda name: None)
        result = runner.invoke(cli, ["doctor"])
        assert not isinstance(result.exception, UnicodeDecodeError)
        assert "not valid UTF-8" in result.output
        assert "Re-save the file as UTF-8" in result.output

    def test_unreadable_config_is_reported_by_doctor(self, _isolated_config, monkeypatch):
        monkeypatch.setattr("agent_dispatch.cli.shutil.which", lambda name: None)
        _isolated_config.write_text("agents: {}\n")
        monkeypatch.setattr(
            "agent_dispatch.cli.load_config",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("permission denied")),
        )
        result = runner.invoke(cli, ["doctor"])
        assert not isinstance(result.exception, OSError)
        assert "could not be read" in result.output


class TestWriteFailureMessages:
    def test_add_reports_write_failure_without_traceback(self, tmp_path: Path, _isolated_config):
        project = tmp_path / "proj"
        project.mkdir()
        with patch(
            "agent_dispatch.cli.save_config", side_effect=OSError(28, "No space left on device")
        ):
            result = runner.invoke(cli, ["add", "proj", str(project), "-d", "t"])
        assert result.exit_code == 1
        assert "could not write" in result.output
        assert "previous config is intact" in result.output
        assert not isinstance(result.exception, OSError)

    def test_previous_config_survives_a_failed_write(self, tmp_path: Path, _isolated_config):
        project = tmp_path / "proj"
        project.mkdir()
        runner.invoke(cli, ["add", "keep", str(project), "-d", "t"])
        with patch("agent_dispatch.cli.save_config", side_effect=OSError("disk full")):
            runner.invoke(cli, ["remove", "keep"])
        # The write is atomic, so the agent must still be there.
        assert "keep" in load_config(_isolated_config).agents


class TestConfigWriteFailureIsAMessage:
    """`_save_or_exit` caught only OSError, so an unrenderable value tracebacked."""

    def test_update_reports_a_serialization_failure(self, tmp_path: Path):
        import yaml

        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "Original"])

        def boom(*_a, **_kw):
            raise yaml.representer.RepresenterError("cannot represent object")

        with patch.object(yaml, "dump", side_effect=boom):
            result = runner.invoke(cli, ["update", "proj", "-d", "New"])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "could not serialize" in result.output
        assert "previous config is intact" in result.output

        # The original is still readable and unchanged.
        listing = runner.invoke(cli, ["list"])
        assert "Original" in listing.output


class TestInstructionsCli:
    """`--instructions`: standing orders on add/update, shown by inspect, pruned when empty."""

    def test_add_and_inspect(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        result = runner.invoke(
            cli,
            ["add", "proj", str(agent_dir), "-d", "T", "--instructions", "Read-only.\nNo restart."],
        )
        assert result.exit_code == 0, result.output
        assert load_config().agents["proj"].instructions == "Read-only.\nNo restart."
        out = runner.invoke(cli, ["describe", "proj"]).output
        assert "instructions:     Read-only." in out
        assert "No restart." in out

    def test_update_sets_and_none_clears(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T"])
        result = runner.invoke(cli, ["update", "proj", "--instructions", "  Be terse.  "])
        assert result.exit_code == 0, result.output
        assert "instructions" in result.output
        assert load_config().agents["proj"].instructions == "Be terse."

        result = runner.invoke(cli, ["update", "proj", "--instructions", "none"])
        assert result.exit_code == 0, result.output
        assert load_config().agents["proj"].instructions == ""
        # Cleared = pruned from YAML, like an empty capabilities list.
        assert "instructions" not in load_config.__globals__["config_path"]().read_text()

    def test_inspect_without_instructions_omits_the_line(self, tmp_path: Path):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T"])
        assert "instructions:" not in runner.invoke(cli, ["describe", "proj"]).output


class TestStartupTrims:
    """`update --no-skills / --strict-mcp`: opt-in startup-context trims."""

    def _add(self, tmp_path: Path) -> None:
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        assert runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T"]).exit_code == 0

    def test_set_show_and_reset(self, tmp_path: Path, _isolated_config):
        self._add(tmp_path)
        plain = runner.invoke(cli, ["describe", "proj"]).output
        assert "skills:" not in plain and "strict_mcp:" not in plain

        result = runner.invoke(cli, ["update", "proj", "--no-skills", "--strict-mcp"])
        assert result.exit_code == 0, result.output
        assert "skills" in result.output and "strict_mcp" in result.output
        agent = load_config().agents["proj"]
        assert agent.skills is False and agent.strict_mcp is True
        shown = runner.invoke(cli, ["describe", "proj"]).output
        assert "skills:           off" in shown and "strict_mcp:       on" in shown

        result = runner.invoke(cli, ["update", "proj", "--skills", "--no-strict-mcp"])
        assert result.exit_code == 0, result.output
        agent = load_config().agents["proj"]
        assert agent.skills is True and agent.strict_mcp is False
        raw = _isolated_config.read_text()
        assert "skills" not in raw and "strict_mcp" not in raw  # defaults are pruned

    def test_other_updates_leave_the_trims_alone(self, tmp_path: Path, _isolated_config):
        self._add(tmp_path)
        runner.invoke(cli, ["update", "proj", "--no-skills"])
        assert runner.invoke(cli, ["update", "proj", "--timeout", "90"]).exit_code == 0
        assert load_config().agents["proj"].skills is False

    def _doctor(self, help_text: str, *args: str):
        def run(cmd, **kw):
            if cmd[1:] == ["--help"]:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout=help_text, stderr=""
                )
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout="agent-dispatch: x serve - Connected\n", stderr=""
            )

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=lambda n: f"/usr/bin/{n}"),
            patch("agent_dispatch.cli.subprocess.run", side_effect=run),
        ):
            return runner.invoke(cli, ["doctor", *args])

    _NEW_CLI = "  --append-system-prompt\n  --disable-slash-commands\n  --strict-mcp-config\n"

    def test_doctor_is_silent_when_no_agent_uses_a_trim(self, tmp_path: Path, _isolated_config):
        self._add(tmp_path)
        output = self._doctor("  --append-system-prompt\n").output
        assert "--disable-slash-commands" not in output
        assert "--strict-mcp-config" not in output

    def test_doctor_confirms_supported_flags(self, tmp_path: Path, _isolated_config):
        self._add(tmp_path)
        runner.invoke(cli, ["update", "proj", "--no-skills", "--strict-mcp"])
        output = self._doctor(self._NEW_CLI).output
        assert "[OK] claude CLI supports --disable-slash-commands (used by proj)" in output
        assert "[OK] claude CLI supports --strict-mcp-config (used by proj)" in output

    def test_doctor_remedy_for_an_old_cli_is_runnable(self, tmp_path: Path, _isolated_config):
        self._add(tmp_path)
        runner.invoke(cli, ["update", "proj", "--no-skills", "--strict-mcp"])
        result = self._doctor("  --append-system-prompt\n")
        assert "[WARN] claude CLI predates --disable-slash-commands" in result.output
        assert "[WARN] claude CLI predates --strict-mcp-config" in result.output
        # Run the commands it prints; afterwards the warnings must be gone.
        remedies = [
            line.strip()
            for line in result.output.splitlines()
            if line.strip().startswith("agent-dispatch update proj")
        ]
        assert len(remedies) == 2
        for remedy in remedies:
            assert runner.invoke(cli, remedy.split()[1:]).exit_code == 0, remedy
        strict = self._doctor("  --append-system-prompt\n", "--strict")
        assert strict.exit_code == 0, strict.output
        assert "predates --disable" not in strict.output


class TestDoctorProtocolProbe:
    """doctor checks that the installed claude knows --append-system-prompt."""

    def _which(self, name: str):
        return f"/usr/bin/{name}"

    def _mcp_list(self):
        return subprocess.CompletedProcess(
            args=[], returncode=0, stdout="agent-dispatch: x serve - Connected\n", stderr=""
        )

    def test_supported_is_ok(self):
        def run(cmd, **kw):
            if cmd[1:] == ["--help"]:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="  --append-system-prompt <prompt>\n", stderr=""
                )
            return self._mcp_list()

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=self._which),
            patch("agent_dispatch.cli.subprocess.run", side_effect=run),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "[OK] claude CLI supports --append-system-prompt" in result.output

    def test_unsupported_warns_with_a_runnable_remedy(self, tmp_path: Path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T", "--instructions", "x"])

        def run(cmd, **kw):
            if cmd[1:] == ["--help"]:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="  --print\n", stderr=""
                )
            return self._mcp_list()

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=self._which),
            patch("agent_dispatch.cli.subprocess.run", side_effect=run),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "[WARN] claude CLI predates --append-system-prompt" in result.output
        assert "every dispatch will fail" in result.output
        assert "Agents with instructions: proj." in result.output
        # No CLI command sets settings, so the hint names the key and the file.
        assert f"set `dispatch_protocol: false` under `settings:` in {_isolated_config}" in (
            result.output
        )
        # Run the command the hint prints (remediation text is a contract).
        m = re.search(r"agent-dispatch (update proj --instructions none)", result.output)
        assert m, result.output
        assert runner.invoke(cli, m.group(1).split()).exit_code == 0
        assert load_config().agents["proj"].instructions == ""

    def _doctor_old_cli(self, *args: str):
        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=self._which),
            patch("agent_dispatch.cli._claude_supports_flag", return_value=False),
            patch("agent_dispatch.cli.subprocess.run", return_value=self._mcp_list()),
        ):
            return runner.invoke(cli, ["doctor", *args])

    def _protocol_check(self, result) -> dict:
        report = json.loads(result.output)
        return next(c for c in report["checks"] if "--append-system-prompt" in c["message"])

    def test_applying_the_printed_remedy_clears_the_warning(self, tmp_path, _isolated_config):
        """The WARN used to ignore the config, so following it could never pass --strict."""
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T", "--instructions", "x"])
        assert self._doctor_old_cli("--strict").exit_code == 1

        # Exactly what the hint says: the settings key, then the printed command.
        raw = yaml.safe_load(_isolated_config.read_text())
        raw.setdefault("settings", {})["dispatch_protocol"] = False
        _isolated_config.write_text(yaml.safe_dump(raw))
        partial = self._doctor_old_cli()
        assert "dispatches to proj will fail" in partial.output
        assert "dispatch_protocol: false" not in partial.output  # already done
        assert runner.invoke(cli, ["update", "proj", "--instructions", "none"]).exit_code == 0

        result = self._doctor_old_cli("--strict")
        assert result.exit_code == 0, result.output
        assert "[OK] claude CLI predates --append-system-prompt; unused" in result.output
        assert "All checks passed." in result.output

        as_json = self._doctor_old_cli("--json", "--strict")
        assert as_json.exit_code == 0, as_json.output
        check = self._protocol_check(as_json)
        assert (check["section"], check["status"]) == ("Environment", "ok")
        assert json.loads(as_json.output)["status"] == "ok"

    def test_protocol_on_without_instructions_still_warns(self, tmp_path, _isolated_config):
        agent_dir = tmp_path / "proj"
        agent_dir.mkdir()
        runner.invoke(cli, ["add", "proj", str(agent_dir), "-d", "T"])
        result = self._doctor_old_cli("--json", "--strict")
        assert result.exit_code == 1
        check = self._protocol_check(result)
        assert (check["section"], check["status"]) == ("Environment", "warn")
        assert "every dispatch will fail" in check["message"]
        assert "settings.dispatch_protocol is on (the default)." in check["details"]
        assert not any("--instructions none" in d for d in check["details"])

    @pytest.mark.parametrize("as_json", [False, True])
    def test_unloadable_config_cannot_clear_the_warning(self, _isolated_config, as_json):
        _isolated_config.write_text("settings:\n  dispatch_protocol: false\nagents: 12\n")
        result = self._doctor_old_cli(*(["--json"] if as_json else []))
        assert result.exit_code == 1  # the schema FAIL
        if as_json:
            check = self._protocol_check(result)
            assert (check["section"], check["status"]) == ("Environment", "warn")
            assert any("could not be loaded" in d for d in check["details"])
        else:
            assert "[WARN] claude CLI predates --append-system-prompt" in result.output
            assert "Config could not be loaded" in result.output

    def test_probe_failure_is_a_warning_not_a_crash(self):
        def run(cmd, **kw):
            if cmd[1:] == ["--help"]:
                raise subprocess.TimeoutExpired(cmd, 10)
            return self._mcp_list()

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=self._which),
            patch("agent_dispatch.cli.subprocess.run", side_effect=run),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "Could not run `claude --help`" in result.output
        assert result.exit_code == 0


class TestStatsCommand:
    @pytest.mark.parametrize("as_json", [False, True])
    def test_reasons_and_recent_sessions_are_reported(self, as_json):
        from agent_dispatch import usage

        usage.journal_path().write_text(
            '{"t": 1, "agent": "analytic", "ok": true, "caller": "x", "sid": "s",'
            ' "outcome": "partial", "why": "Missing data"}\n'
            '{"t": 2, "agent": "analytic", "ok": true, "caller": "x", "cost": 0.25,'
            ' "outcome": "blocked", "why": "missing data"}\n'
            '{"t": 3, "agent": "legacy", "ok": true, "outcome": "partial"}\n',
            encoding="utf-8",
        )
        result = runner.invoke(cli, ["stats", *(["--json"] if as_json else [])])
        assert result.exit_code == 0, result.output
        if as_json:
            report = json.loads(result.output, parse_constant=pytest.fail)
            assert report["total"]["fresh_after_session"] == {"n": 1, "cost": 0.25}
            assert report["agents"]["analytic"]["fresh_after_session"] == {
                "n": 1,
                "cost": 0.25,
            }
            assert report["agents"]["analytic"]["reasons"] == [{"reason": "Missing data", "n": 2}]
            assert "reasons" not in report["agents"]["legacy"]
            assert "fresh_after_session" not in report["agents"]["legacy"]
        else:
            totals, per_agent = result.output.split("Per agent\n")
            assert (
                "  resumable?:  1 fresh dispatches within 1h of a session with the same "
                "agent+caller, $0.25 in full"
            ) in totals
            assert "a fraction of it" in totals and "different topics" in totals
            assert result.output.count("resumable?:") == 1
            analytic, legacy = per_agent.split("legacy")
            assert "      why:        Missing data (x2)\n" in analytic
            assert "why:" not in legacy

    def test_lone_surrogate_in_journal_keeps_stats_json_valid(self):
        from agent_dispatch import usage

        usage.journal_path().write_text(
            '{"t": 1, "agent": "a", "ok": true, "caller": "c\\ud800",'
            ' "outcome": "partial", "why": "x\\udfff"}\n',
            encoding="utf-8",
        )
        result = runner.invoke(cli, ["stats", "--json"])
        assert result.exit_code == 0, result.output
        report = json.loads(result.output)
        assert report["agents"]["a"]["dispatches"] == 1
        assert "non-finite" not in result.output

    def test_hand_edited_reason_cannot_drive_the_terminal(self):
        from agent_dispatch import usage

        usage.journal_path().write_text(
            '{"t": 1, "agent": "a", "ok": true, "outcome": "partial",'
            ' "why": "\\u001b[2Jwiped\\nnext"}\n',
            encoding="utf-8",
        )
        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0, result.output
        assert "\x1b" not in result.output
        assert "why:        [2Jwiped next (x1)" in result.output

    def _seed_tokens(self):
        from agent_dispatch import usage

        usage.record(
            "analytic",
            ok=True,
            cost_usd=0.5,
            tokens={
                "in": 36000,
                "cr": 372000,
                "cw": 192000,
                "out": 155000,
                "model": "claude-fable-5-2",
            },
        )
        usage.record(
            "analytic",
            ok=True,
            cost_usd=0.5,
            tokens={
                "in": 36000,
                "cr": 372000,
                "cw": 192000,
                "out": 155000,
                "model": "claude-fable-5-2",
            },
        )
        usage.record("analytic", ok=False, tokens={"model": "cheap"})
        usage.record("legacy", ok=True)

    def test_token_text_reports_totals_per_agent_and_most_frequent_model(self):
        self._seed_tokens()
        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0, result.output
        assert (
            result.output.count("tokens:     in 1.2M (cache read 62%, cache write 32%), out 310k")
            == 2
        )
        assert "model:      claude-fable-5-2 +1 more" in result.output
        legacy = result.output.split("legacy", 1)[1]
        assert "tokens:" not in legacy and "model:" not in legacy

    def test_token_json_preserves_exact_counts_and_coverage(self):
        self._seed_tokens()
        result = runner.invoke(cli, ["stats", "--json"])
        assert result.exit_code == 0, result.output
        report = json.loads(result.output, parse_constant=pytest.fail)
        assert report["total"]["tokens"] == {
            "input": 72000,
            "output": 310000,
            "cache_read": 744000,
            "cache_write": 384000,
            "records": 2,
        }
        assert report["total"]["cache_read_share"] == 0.62
        assert report["total"]["models"] == {"claude-fable-5-2": 2, "cheap": 1}
        assert report["agents"]["analytic"]["tokens"] == report["total"]["tokens"]
        assert "tokens" not in report["agents"]["legacy"]

    def test_zero_input_tokens_do_not_print_cache_percentages(self):
        from agent_dispatch import usage

        usage.record("a", ok=True, tokens={"out": 4, "model": "m"})
        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0, result.output
        assert result.output.count("tokens:     in 0, out 4") == 2
        assert "cache read" not in result.output
        assert "model:      m\n" in result.output
        assert "+0 more" not in result.output

    @pytest.mark.parametrize("as_json", [False, True])
    def test_nonfinite_metrics_are_ignored(self, as_json):
        from agent_dispatch import usage

        usage.journal_path().write_text(
            '{"t": 1, "agent": "a", "ok": true, "ms": NaN, "cost": Infinity}\n'
            '{"t": 2, "agent": "a", "ok": true, "ms": 1000, "cost": 0.5}\n',
            encoding="utf-8",
        )
        result = runner.invoke(cli, ["stats", *(["--json"] if as_json else [])])
        assert result.exit_code == 0, result.output
        if as_json:
            report = json.loads(result.output, parse_constant=pytest.fail)
            assert report["total"]["cost_usd"] == 0.5
            assert report["total"]["median_ms"] == 1000
        else:
            assert "$0.5000" in result.output

    """`agent-dispatch stats` is the human answer to "what did this fleet cost"."""

    def _seed(self) -> None:
        from agent_dispatch import usage

        for _ in range(4):
            usage.record("analytic", ok=True, cost_usd=0.5, duration_ms=120_000, outcome="done")
        usage.record("analytic", ok=True, cost_usd=0.2, duration_ms=60_000, outcome="partial")
        usage.record("gitlab", ok=False, error_type="usage_limit", duration_ms=1_000)
        usage.record("gitlab", ok=True, cached=True)

    def test_empty_state_explains_where_to_look(self):
        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0
        assert "No dispatches recorded" in result.output
        assert "usage.jsonl" in result.output
        assert "settings.usage_log" in result.output

    def test_reports_spend_durations_outcomes_and_failures(self):
        self._seed()
        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0, result.output
        assert "dispatches: 6, 1 served from cache" in result.output
        assert "$2.2000" in result.output
        assert "done 4, partial 1" in result.output
        assert "usage_limit 1" in result.output
        # Per-agent block, biggest spender first.
        assert result.output.index("analytic") < result.output.index("gitlab")
        assert "5 runs" in result.output
        assert "1 run " in result.output
        assert "tokens:" not in result.output and "model:" not in result.output

    def test_json_is_valid_json_even_with_no_records(self):
        # A fresh install is exactly when a script first pipes this somewhere.
        result = runner.invoke(cli, ["stats", "--json"])
        assert result.exit_code == 0
        report = json.loads(result.output, parse_constant=pytest.fail)
        assert report["agents"] == {}
        assert report["total"]["dispatches"] == 0
        assert "fresh_after_session" not in report["total"]

    def test_a_corrupt_record_does_not_crash_the_report(self):
        from agent_dispatch import usage

        usage.journal_path().write_text(
            '{"t": "broken", "agent": "a", "ok": true}\n', encoding="utf-8"
        )
        assert runner.invoke(cli, ["stats", "--days", "7"]).exit_code == 0
        assert runner.invoke(cli, ["stats"]).exit_code == 0

    def test_agent_filter_and_json_output(self):
        self._seed()
        result = runner.invoke(cli, ["stats", "--agent", "gitlab", "--json"])
        assert result.exit_code == 0
        report = json.loads(result.output)
        assert set(report["agents"]) == {"gitlab"}
        assert report["total"]["cached_hits"] == 1

    def test_caller_text_uses_the_same_rows_as_agent_text(self):
        from agent_dispatch import usage

        usage.record("infra", ok=True, caller="ops", cost_usd=0.5, duration_ms=1_000)
        usage.record("db", ok=True, cached=True)
        result = runner.invoke(cli, ["stats", "--by", "caller"])
        assert result.exit_code == 0, result.output
        assert "Per caller\n" in result.output
        assert "Per agent" not in result.output
        assert "  ops" in result.output
        assert "1 run   $  0.5000" in result.output
        assert "  (none)" in result.output
        assert "1 cached" in result.output

    def test_caller_json_respects_agent_filter(self):
        from agent_dispatch import usage

        usage.record("infra", ok=True, caller="ops", cost_usd=0.5)
        usage.record("db", ok=True, caller="ops", cost_usd=1.0)
        result = runner.invoke(cli, ["stats", "--by", "caller", "--agent", "infra", "--json"])
        assert result.exit_code == 0, result.output
        report = json.loads(result.output)
        assert set(report) == {"total", "callers"}
        assert report["callers"] == {"ops": report["total"]}
        assert report["total"]["cost_usd"] == 0.5

    def test_invalid_grouping_is_rejected_by_click(self):
        result = runner.invoke(cli, ["stats", "--by", "model"])
        assert result.exit_code == 2
        assert "Invalid value for '--by'" in result.output

    def test_days_window_filters_old_records(self):
        import time as _time

        from agent_dispatch import usage

        usage.journal_path().write_text(
            json.dumps({"t": int(_time.time() - 30 * 86400), "agent": "old", "ok": True}) + "\n",
            encoding="utf-8",
        )
        assert "No dispatches recorded" in runner.invoke(cli, ["stats", "--days", "7"]).output
        assert "old" in runner.invoke(cli, ["stats"]).output

    def test_negative_window_is_rejected(self):
        result = runner.invoke(cli, ["stats", "--days", "-1"])
        assert result.exit_code == 1
        assert "must be >= 0" in result.output


class TestDoctorServerDrift:
    """doctor names the sessions still executing an older release."""

    def _patch_env(self):
        return patch("agent_dispatch.cli.shutil.which", side_effect=lambda x: f"/usr/bin/{x}")

    def _patch_run(self):
        return patch(
            "agent_dispatch.cli.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=[], returncode=0, stdout="agent-dispatch: x serve - Connected\n", stderr=""
            ),
        )

    def test_no_registered_servers_is_fine(self):
        with (
            self._patch_env(),
            self._patch_run(),
            patch("agent_dispatch.cli._claude_supports_flag", return_value=True),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "No agent-dispatch server is registered" in result.output
        # The count is a lower bound and must always say so.
        assert "Lower bound: only servers started on this version" in result.output
        assert "FAIL" not in result.output

    def test_old_servers_are_reported_with_pid_and_version(self, tmp_path: Path):
        from agent_dispatch import __version__, servers

        with (
            self._patch_env(),
            self._patch_run(),
            patch("agent_dispatch.cli._claude_supports_flag", return_value=True),
            patch.object(
                servers,
                "live_servers",
                return_value=[
                    {"pid": 4242, "version": "0.13.0", "started_at": time.time() - 7200},
                    {"pid": 4243, "version": __version__, "started_at": time.time()},
                ],
            ),
        ):
            result = runner.invoke(cli, ["doctor"])
        assert "2 server process(es) registered, 1 on" in result.output
        assert "Lower bound: only servers started on this version" in result.output
        assert "1 server(s) still executing older code: 1x 0.13.0" in result.output
        assert "pid 4242: 0.13.0" in result.output
        assert "pid 4243" not in result.output  # the current one needs no action
        assert "WARN" in result.output
        assert "FAIL" not in result.output


class TestDoctorNeverTracebacks:
    """doctor is what you run when something is broken; it must always report."""

    @pytest.mark.parametrize("as_json", [False, True])
    def test_non_utf8_mcp_list_output_is_decoded(self, tmp_path: Path, as_json):
        # A real child process: a mock returning str would skip the decode step
        # where UnicodeDecodeError (a ValueError) used to escape every handler.
        # Not named "claude" — conftest refuses to spawn anything by that name.
        fake = tmp_path / "fake-claude"
        fake.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "sys.stdout.buffer.write(b'agent-dispatch: /opt/\\xff\\xfe/bin serve - Connected\\n')\n"
        )
        fake.chmod(0o755)

        def which(name: str):
            return str(fake) if name == "claude" else f"/usr/bin/{name}"

        with (
            patch("agent_dispatch.cli.shutil.which", side_effect=which),
            patch("agent_dispatch.cli._claude_supports_flag", return_value=True),
        ):
            result = runner.invoke(cli, ["doctor", *(["--json"] if as_json else [])])
        assert result.exception is None or isinstance(result.exception, SystemExit)
        if as_json:
            report = json.loads(result.output)
            check = next(c for c in report["checks"] if c["section"] == "MCP registration")
            assert check["status"] == "ok", check
        else:
            assert "[OK] agent-dispatch is registered with Claude Code" in result.output

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0,
        reason="root ignores directory permissions",
    )
    @pytest.mark.parametrize("as_json", [False, True])
    def test_unsearchable_config_dir_is_a_fail_not_a_traceback(self, tmp_path: Path, as_json):
        locked = tmp_path / "locked"
        locked.mkdir()
        cfg = locked / "agents.yaml"
        cfg.write_text("agents: {}\n")
        locked.chmod(0o000)
        try:
            with (
                patch.dict(os.environ, {"AGENT_DISPATCH_CONFIG": str(cfg)}),
                patch("agent_dispatch.cli.shutil.which", return_value=None),
            ):
                result = runner.invoke(cli, ["doctor", *(["--json"] if as_json else [])])
        finally:
            locked.chmod(0o700)
        assert result.exit_code == 1
        assert not isinstance(result.exception, OSError), result.exception
        if as_json:
            report = json.loads(result.output)
            check = next(c for c in report["checks"] if c["section"] == "Config")
            assert check["status"] == "fail"
            assert check["message"] == f"Config could not be read: {cfg}"
            assert any("search (x) access to every parent" in d for d in check["details"])
            later = [c for c in report["checks"] if c["section"] in ("Agents", "Groups")]
            assert all(c["message"] == "Skipped (config could not be loaded)" for c in later)
        else:
            assert "[FAIL] Config could not be read" in result.output
            assert "search (x) access to every parent directory" in result.output


class TestJobStorageUnavailable:
    """gc/cancel took no OSError guard, unlike jobs/job — a traceback, not a message."""

    @pytest.fixture()
    def blocked_jobs_dir(self, tmp_path: Path):
        # A regular file where a directory must go: mkdir fails even for root,
        # unlike a chmod-based setup.
        (tmp_path / "f").write_text("")
        with patch.dict(os.environ, {"AGENT_DISPATCH_JOBS_DIR": str(tmp_path / "f" / "jobs")}):
            yield

    @pytest.mark.parametrize(
        "args",
        [
            ["gc"],
            ["gc", "--dry-run"],
            ["gc", "--all"],
            ["cancel", "0" * 32],
        ],
    )
    def test_reports_instead_of_raising(self, blocked_jobs_dir, args):
        result = runner.invoke(cli, args)
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit), result.exception
        assert "Could not access job storage" in result.output


class TestStatsJsonBackstop:
    def test_nonfinite_value_yields_a_json_error_not_bare_nan(self):
        report = {"total": {"dispatches": 1, "cost_usd": float("nan")}, "agents": {}}
        with patch("agent_dispatch.usage.summarize", return_value=report):
            result = runner.invoke(cli, ["stats", "--json"])
        assert result.exit_code == 1
        payload = json.loads(result.output, parse_constant=pytest.fail)
        assert "non-finite" in payload["error"]
