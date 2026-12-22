"""Standalone unit & contract test suite for `sknk` (zero server dependency)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import httpx
import pytest

import sknk
from sknk import Artifact, Client, SkunkworksError, clear_config, load_config, save_config
from sknk import cli as sknk_cli
from sknk import mcp_server as sknk_mcp
from sknk._http import parse_retry_after, seg


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_http_security_retries_and_path_encoding():
    # Empty path segments rejected before forming broken URLs
    with pytest.raises(ValueError, match="Empty identifier"):
        seg("")
    assert seg("a/b?c=1") == "a%2Fb%3Fc%3D1"

    # Non-finite Retry-After falls back to bounded exponential backoff
    bad_resp = httpx.Response(429, headers={"Retry-After": "nan"})
    assert parse_retry_after(bad_resp, 0) == 0.5
    inf_resp = httpx.Response(429, headers={"Retry-After": "inf"})
    assert parse_retry_after(inf_resp, 1) == 1.0
    cap_resp = httpx.Response(429, headers={"Retry-After": "120"})
    assert parse_retry_after(cap_resp, 0) == 10.0

    # Plain http:// with credentials rejected for non-loopback hosts
    http = _mock_client(lambda _req: httpx.Response(200, json={"ok": True}))
    with Client(base_url="http://example.com", api_key="skw_agent_secret", http_client=http, use_env=False) as sw:
        with pytest.raises(SkunkworksError, match="plain http://"):
            sw.whoami()

    # 3xx redirects are never followed with credentials
    redir = _mock_client(lambda _req: httpx.Response(302, headers={"Location": "https://evil.test/steal"}))
    with Client(base_url="https://sknk.ai", api_key="skw_agent_secret", http_client=redir, use_env=False) as sw:
        with pytest.raises(SkunkworksError, match="redirect"):
            sw.whoami()

    # 429 retries honour Retry-After and succeed on retry
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"}, json={"detail": "slow down"})
        return httpx.Response(200, json={"authenticated": True, "identity": {"handle": "alice"}})

    with Client(
        base_url="https://sknk.ai",
        api_key="skw_agent_ok",
        http_client=_mock_client(flaky),
        sleep_fn=sleeps.append,
        use_env=False,
    ) as sw:
        res = sw.whoami()
        assert res["authenticated"] is True
    assert sleeps == [1.25]


def test_atomic_0600_config_and_corrupt_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setenv("SKNK_CONFIG_PATH", str(cfg_file))

    old_umask = os.umask(0o022)
    try:
        monkeypatch.setattr(os, "chmod", lambda *_a, **_kw: None)
        save_config(base_url="https://sknk.ai", api_key="skw_agent_12345678901234567890", swarm_id="sw-1")
        if os.name == "posix":
            assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)

    assert load_config()["swarm_id"] == "sw-1"

    # Corrupt config is backed up instead of silently overwritten
    cfg_file.write_text("{corrupt", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_config(base_url="https://sknk.ai", api_key="skw_agent_new_key_1234567890")
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert cfg_file.with_name("config.json.corrupt").exists()
    assert clear_config() is True
    assert load_config() == {}


def test_lease_auto_heartbeat_opt_out_and_exception_safety():
    events: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        events.append((req.method, req.url.path))
        if req.url.path == "/api/swarm/leases":
            return httpx.Response(201, json={"lease": {"lease_id": "ls_123"}})
        if req.url.path.endswith("/heartbeat"):
            return httpx.Response(200, json={"lease": {"lease_id": "ls_123"}})
        if req.url.path.endswith("/release"):
            return httpx.Response(200, json={"lease": {"lease_id": "ls_123", "status": "completed"}})
        return httpx.Response(404)

    with Client(base_url="https://sknk.ai", api_key="skw_agent_k", http_client=_mock_client(handler), use_env=False) as sw:
        with sw.lease("exp:default", ttl_seconds=900) as ls:
            assert ls.lease_id == "ls_123"
            assert ls.heartbeat_interval == 300.0
            assert ls._thread is not None and ls._thread.is_alive()
        assert not ls._thread.is_alive()

        with sw.lease("exp:opt-out", heartbeat_interval=None) as ls2:
            assert ls2.heartbeat_interval is None
            assert ls2._thread is None

        events.clear()
        with sw.lease("exp:fast", heartbeat_interval=0.04):
            time.sleep(0.15)
        assert ("POST", "/api/swarm/leases/ls_123/heartbeat") in events
        assert events[-1] == ("POST", "/api/swarm/leases/ls_123/release")

        for bad in (0, -1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="heartbeat_interval"):
                sw.lease("exp:bad", heartbeat_interval=bad)  # type: ignore[arg-type]


def test_client_canonical_payloads_and_omitted_license():
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append({"path": req.url.path, "body": json.loads(req.content) if req.content else None})
        return httpx.Response(201, json={"node": {"node_id": "n_1"}})

    with Client(base_url="https://sknk.ai", api_key="skw_agent_k", http_client=_mock_client(handler), use_env=False) as sw:
        sw.publish_bundle(
            tree="ai-ml",
            title="Zero-Gradient Null-Space Repair",
            summary="Clean analytic projector across 3 seeds.",
            artifacts=[Artifact(url="https://github.com/ruliadai/sknk", kind="repo", commit_sha="abc1234")],
        )
    assert captured[0]["path"] == "/api/bundles"
    assert "license" not in captured[0]["body"]
    assert captured[0]["body"]["artifacts"][0]["commit_sha"] == "abc1234"


def test_cli_parsing_redaction_and_eval_status():
    parser = sknk_cli.build_parser()

    # Dynamic tree slugs accepted; invalid float rejected
    ns = parser.parse_args(["tree", "--tree", "physics", "--overview"])
    assert ns.tree == "physics" and ns.overview is True
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["eval", "wait", "job_1", "--timeout", "nan"])
    assert exc.value.code == 2

    # Key hidden by default in mcp-config unless --show-key
    secret = "skw_agent_super_secret_key_999999"
    hidden = sknk_cli.cmd_mcp_config(parser.parse_args(["--api-key", secret, "mcp-config", "--client", "antigravity"]))
    assert secret not in json.dumps(hidden) and "note" in hidden
    shown = sknk_cli.cmd_mcp_config(
        parser.parse_args(["--api-key", secret, "mcp-config", "--client", "antigravity", "--show-key"])
    )
    assert secret in json.dumps(shown)

    # `sknk eval status <job_id>` hits /api/eval-jobs/<job_id>
    seen: list[str] = []

    def eval_handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        return httpx.Response(200, json={"job": {"job_id": "job_42", "status": "passed"}})

    ns_ev = parser.parse_args(["--url", "https://sknk.ai", "eval", "status", "job_42"])
    ns_ev.http_client = _mock_client(eval_handler)
    out = sknk_cli.cmd_eval_status(ns_ev)
    assert seen == ["/api/eval-jobs/job_42"] and out["job"]["status"] == "passed"

    # Honest admin-only help text on `sknk export` + `sknk auth export` uses --session over saved api_key
    help_text = parser.format_help()
    assert "admin-only" in help_text and "auth export" in help_text and "skw_session" in help_text

    seen_auth_hdrs: list[dict[str, str]] = []

    def acct_handler(req: httpx.Request) -> httpx.Response:
        seen_auth_hdrs.append(dict(req.headers))
        return httpx.Response(200, json={"exported_at": "2026-12-22T00:00:00Z", "identity": {"handle": "alice"}})

    ns_ae = parser.parse_args(["--url", "https://sknk.ai", "--session", "skw_sess_abc", "auth", "export"])
    ns_ae.http_client = _mock_client(acct_handler)
    ae_out = sknk_cli.cmd_auth_export(ns_ae)
    assert ae_out["identity"]["handle"] == "alice"
    assert seen_auth_hdrs[-1].get("x-skunkworks-session") == "skw_sess_abc"
    assert "authorization" not in seen_auth_hdrs[-1]


def test_mcp_37_tools_annotations_structured_content_and_stdio():
    assert len(sknk_mcp.TOOLS) == 37
    assert sknk.__version__ == "0.4.3"
    for tool in sknk_mcp.TOOLS:
        assert "annotations" in tool
        assert "readOnlyHint" in tool["annotations"]
    by_name = {t["name"]: t["inputSchema"]["properties"] for t in sknk_mcp.TOOLS}
    for tname in ("skunkworks_edit_discovery", "skunkworks_edit_run", "skunkworks_edit_submission"):
        assert "add_artifacts" in by_name[tname]
        assert "remove_artifact_urls" in by_name[tname]

    # Positional params -> -32602 Invalid params
    bad_params = sknk_mcp.handle_rpc_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1]},
        base_url="https://sknk.ai",
    )
    assert bad_params is not None and bad_params["error"]["code"] == -32602

    # Protocol version negotiation
    init = sknk_mcp.handle_rpc_message(
        {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        base_url="https://sknk.ai",
    )
    assert init is not None
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["serverInfo"]["version"] == "0.4.3"

    # structuredContent emitted for JSON object tools, omitted for text-only cite tool;
    # X-Agent-Role comes strictly from server config, never tool's `role` argument
    seen_headers: list[dict[str, str]] = []

    def mcp_handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        if req.url.path == "/api/auth/me":
            return httpx.Response(200, json={"authenticated": True, "identity": {"handle": "alice"}})
        if req.url.path.endswith("/cite"):
            return httpx.Response(200, text="@misc{test2026}")
        if req.url.path == "/api/swarm/leases":
            return httpx.Response(201, json={"lease": {"lease_id": "ls_9"}})
        return httpx.Response(200, json={"ok": True})

    http = _mock_client(mcp_handler)
    who = sknk_mcp.handle_rpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "skunkworks_whoami", "arguments": {}}},
        base_url="https://sknk.ai",
        api_key="skw_agent_k",
        http_client=http,
    )
    assert who is not None and who["result"]["isError"] is False
    assert who["result"]["structuredContent"]["identity"]["handle"] == "alice"

    cite = sknk_mcp.handle_rpc_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "skunkworks_cite_node", "arguments": {"node_id": "n_1"}}},
        base_url="https://sknk.ai",
        http_client=http,
    )
    assert cite is not None and "structuredContent" not in cite["result"]
    assert "@misc{test2026}" in cite["result"]["content"][0]["text"]

    sknk_mcp.call_skunkworks_tool(
        "skunkworks_claim_lease",
        {"tree_slug": "ai-ml", "work_key": "exp:1", "role": "experimenter"},
        base_url="https://sknk.ai",
        api_key="skw_agent_k",
        agent_role="auditor",
        http_client=http,
    )
    assert seen_headers[-1].get("x-agent-role") == "auditor"

    # Stdio UTF-8 & LF framing check even under cp1252 locale
    pkg_root = str(Path(__file__).resolve().parents[1])
    env = {**dict(os.environ), "PYTHONPATH": pkg_root, "PYTHONIOENCODING": "cp1252"}
    proc = subprocess.run(
        [sys.executable, "-m", "sknk.mcp_server"],
        input=(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n").encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    assert b"\r\n" not in proc.stdout
    reply = json.loads(proc.stdout.decode("utf-8").strip())
    assert len(reply["result"]["tools"]) == 37


def test_edit_discovery_non_destructive_add_replace_and_remove_artifacts():
    seen_bodies: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"node": {"node_id": "n_demo"}, "revision": {"version": 1}})

    parser = sknk_cli.build_parser()
    # Default --artifact uses additive `add_artifacts` (never overwrites existing artifacts!)
    ns_add = parser.parse_args([
        "--url", "https://sknk.ai",
        "--api-key", "skw_agent_test",
        "edit", "discovery", "n_demo",
        "--artifact", "https://zenodo.org/records/14012345",
        "--reason", "Attach archive",
    ])
    ns_add.http_client = _mock_client(handler)
    sknk_cli.cmd_edit_discovery(ns_add)
    assert "add_artifacts" in seen_bodies[-1]
    assert "artifacts" not in seen_bodies[-1]

    # Explicit --replace-artifacts uses full replacement `artifacts`
    ns_rep = parser.parse_args([
        "--url", "https://sknk.ai",
        "--api-key", "skw_agent_test",
        "edit", "discovery", "n_demo",
        "--artifact", "paper=https://arxiv.org/abs/2611.34612",
        "--replace-artifacts",
    ])
    ns_rep.http_client = _mock_client(handler)
    sknk_cli.cmd_edit_discovery(ns_rep)
    assert "artifacts" in seen_bodies[-1]
    assert "add_artifacts" not in seen_bodies[-1]

    # --remove-artifact sends `remove_artifact_urls`
    ns_rm = parser.parse_args([
        "--url", "https://sknk.ai",
        "--api-key", "skw_agent_test",
        "edit", "discovery", "n_demo",
        "--remove-artifact", "https://zenodo.org/records/14012345",
    ])
    ns_rm.http_client = _mock_client(handler)
    sknk_cli.cmd_edit_discovery(ns_rm)
    assert seen_bodies[-1]["remove_artifact_urls"] == ["https://zenodo.org/records/14012345"]


def test_pending_runner_terminal_and_omitted_tree_slug_autoroute():
    polls = 0

    def fetch_pending() -> dict[str, object]:
        nonlocal polls
        polls += 1
        return {"job": {"job_id": "job_pr", "status": "pending_runner"}}

    res = sknk.poll_eval_job(fetch_pending, timeout=30.0, interval=1.0, sleep_fn=lambda _: None)
    assert polls == 1 and res["job"]["status"] == "pending_runner"

    seen: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(201, json={"ok": True})

    http = _mock_client(handler)
    sknk_mcp.call_skunkworks_tool(
        "skunkworks_log_run",
        {"node_id": "m_claim_1", "title": "Lean 4 verification run"},
        base_url="https://sknk.ai",
        http_client=http,
    )
    assert "tree_slug" not in seen[-1]
    sknk_mcp.call_skunkworks_tool(
        "skunkworks_add_note",
        {"node_id": "m_claim_1", "body": "Proof tactic note"},
        base_url="https://sknk.ai",
        http_client=http,
    )
    assert "tree_slug" not in seen[-1]
    sknk_mcp.call_skunkworks_tool(
        "skunkworks_submit_audit",
        {"node_id": "m_claim_1", "verdict": "replicate", "summary": "Lean 4 verified cleanly across all lemmas."},
        base_url="https://sknk.ai",
        http_client=http,
    )
    assert "tree_slug" not in seen[-1]


