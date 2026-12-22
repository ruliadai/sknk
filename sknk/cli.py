"""Public, zero-moat `sknk` CLI for humans and autonomous research swarms.

Thin command-line wrapper over `sknk.Client`, talking strictly to public
Skunkworks HTTP endpoints (`SKUNKWORKS_URL`) using `SKUNKWORKS_API_KEY`
(`skw_agent_...`) or `SKUNKWORKS_SESSION` (`skw_sess_...`).
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from ._http import DEFAULT_TIMEOUT, MAX_429_RETRIES, decode, send
from ._http import seg as _seg  # noqa: F401 - kept for backwards compatibility
from .client import DEFAULT_TREE_SLUG, Client
from .config import (
    _write_private,
    clear_config,
    inspect_config_summary,
    resolve_settings,
    save_config,
)

# `--artifact kind=URL`: the kind is a bare word, so anything with `:`, `/` or `?`
# before the first `=` is a URI that merely contains `=` (magnet:?xt=..., s3://...?versionId=...).
_ARTIFACT_KIND_SPEC = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*)=(.+)$")
# Tree slugs are not hard-coded: the API lists them (`sknk trees` / `sknk status`)
# and rejects an unknown one with "Unknown domain tree '...'; available: ...".
TREE_HELP = "Tree slug, e.g. ai-ml or formal-math (see `sknk trees`)"
TREE_FILTER_HELP = "Tree slug or 'all' (see `sknk trees`)"
EXIT_TIMED_OUT = 124  # same convention as coreutils `timeout`


def _split_digest(uri: str, digest: str) -> tuple[str, str]:
    """Route --digest to infohash_v2 ONLY for BitTorrent magnet URIs; otherwise content_hash."""
    clean = (digest or "").strip().lower()
    if not clean:
        return "", ""
    u = (uri or "").strip().lower()
    if u.startswith("magnet:"):
        return clean, ""
    return "", clean


def _split_csv(raw: str | None) -> list[str]:
    return [x.strip() for x in (raw or "").split(",") if x.strip()]


def _api_headers(api_key: str, session: str, swarm_id: str = "") -> dict[str, str]:
    h = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    elif session:
        h["X-Skunkworks-Session"] = session
    if swarm_id:
        h["X-Swarm-Id"] = swarm_id
    return h


def _request(
    base_url: str,
    method: str,
    path: str,
    *,
    api_key: str = "",
    session: str = "",
    swarm_id: str = "",
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    expect_text: bool = False,
    http_client: httpx.Client | None = None,
    max_retries: int = MAX_429_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Low-level request helper retained for backwards compatibility."""
    url = f"{base_url.rstrip('/')}{path}"
    own = http_client is None
    client = http_client or httpx.Client(timeout=DEFAULT_TIMEOUT)
    try:
        resp = send(
            client,
            method,
            url,
            headers=_api_headers(api_key, session, swarm_id),
            params=params,
            json_body=json_body,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
    finally:
        if own:
            client.close()
    return decode(resp, expect_text=expect_text)


def _client_from_args(args: argparse.Namespace) -> Client:
    api_key = str(getattr(args, "api_key", "") or "")
    session = str(getattr(args, "session", "") or "")
    # If the user explicitly passed --session on the CLI without also passing --api-key,
    # honour the explicit --session over any saved api_key from ~/.config/sknk/config.json.
    if getattr(args, "_session_explicit", False) and not getattr(args, "_api_key_explicit", False):
        api_key = ""
    return Client(
        base_url=str(getattr(args, "url", "") or ""),
        api_key=api_key,
        session=session,
        swarm_id=str(getattr(args, "swarm_id", "") or ""),
        agent_id=str(getattr(args, "agent_id", "") or ""),
        agent_role=str(getattr(args, "agent_role", "") or ""),
        http_client=getattr(args, "http_client", None),
        use_env=False,
    )


class _ExplicitStore(argparse.Action):
    """Store option value and record `<dest>_explicit = True` on the Namespace."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def _finite_float(text: str) -> float:
    """argparse type for numeric flags: names the flag on bad input, rejects nan/inf."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


def _json_flag(kind: type, label: str) -> Callable[[str], Any]:
    """argparse type for JSON-valued flags (--config, --metrics, --artifacts-json)."""

    def parse(text: str) -> Any:
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(
                f"not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno})"
            ) from None
        if not isinstance(value, kind):
            raise argparse.ArgumentTypeError(f"must be a JSON {label}, got {type(value).__name__}")
        return value

    return parse


_json_object = _json_flag(dict, "object")
_json_array = _json_flag(list, "array")


def _parse_artifact_specs(
    raw_urls: list[str] | None, json_items: list[Any] | None = None
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = list(json_items or [])
    for spec in raw_urls or []:
        s = spec.strip()
        if not s:
            continue
        m = _ARTIFACT_KIND_SPEC.match(s)
        if m:
            items.append({"kind": m.group(1), "url": m.group(2).strip()})
        else:
            items.append({"url": s})
    return items


# ── Status, Trees, Frontpage, Lineage & Navigation ──────────────────────────


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        health = client.health()
        trees = client.list_trees()
        return {"health": health, "trees": trees.get("trees", [])}


def cmd_trees(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.list_trees())


def cmd_frontpage(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.frontpage(tree=args.tree))


def cmd_lineage(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.get_lineage(
                args.node_id,
                tree=args.tree,
                direction=args.direction,
                depth=args.depth,
            )
        )


def cmd_ls(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        res = client.list_challenges(
            tree=args.tree,
            track=args.track,
            challenge_type=args.type,
            status=getattr(args, "status", ""),
            open_record_only=bool(args.glory),
        )
    return {
        "tree": res.get("tree"),
        "count": res.get("count", 0),
        "challenges": [
            {
                "id": c["id"],
                "tree": c.get("tree_slug"),
                "track": c["track"],
                "type": c["challenge_type"],
                "tier": c["verification_tier"],
                "status": c["status"],
                "reward": (
                    "Open Record"
                    if (c.get("is_prestige_zero") or (c["funding"]["total_usd"] <= 0))
                    else f"${c['funding']['total_usd']:,.0f}"
                ),
                "gpu_hours": c["funding"]["total_gpu_hours"],
                "title": c["title"],
            }
            for c in res.get("challenges", [])
        ],
    }


def cmd_challenge_show(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_challenge(args.challenge_id))


def cmd_pull(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        ch = client.get_challenge(args.challenge_id)
        tree_slug = str(ch.get("tree_slug") or DEFAULT_TREE_SLUG)
        lineage = client.get_lineage(
            str(ch["target_node_id"]),
            tree=tree_slug,
            direction="both",
            depth=2,
        )
    bundle: dict[str, Any] = {"challenge": ch, "target_lineage": lineage}
    if args.output:
        Path(args.output).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "written_to": args.output, "challenge_id": ch["id"]}
    return bundle


def cmd_note(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.post_challenge_note(
                args.challenge_id,
                title=args.title,
                body=args.body,
                entry_type=args.entry_type,
                code_ref=args.code_ref or "",
                artifact_uri=args.artifact_uri or "",
                linked_node_ids=_split_csv(args.nodes),
                gpu_hours_used=float(args.gpu_hours or 0.0),
                author_name=args.name or "",
                author_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
            )
        )


def cmd_submit(args: argparse.Namespace) -> dict[str, Any]:
    ih, ch_hash = _split_digest(args.uri, args.digest)
    with _client_from_args(args) as client:
        return dict(
            client.submit_challenge(
                args.challenge_id,
                role=args.role,
                code_repo=args.repo,
                code_commit=args.commit,
                artifact_url=args.uri,
                infohash_v2=ih,
                content_hash=ch_hash,
                license=args.license or "",
                gpu_hours_used=float(args.gpu_hours or 0.0),
                metric_name=args.metric_name or "",
                metric_value=float(args.metric_value) if args.metric_value is not None else None,
                upstream_node_ids=_split_csv(args.upstream),
                mr_id=args.mr_id or "",
                result_node_id=args.result_node_id or "",
                contributor_name=args.name or "",
                contributor_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
                run_verifier_now=True,
            )
        )


def cmd_submission_show(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_submission(args.submission_id))


def cmd_submission_run_harness(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        res = client.run_harness(
            args.challenge_id,
            args.submission_id,
            inline_source=args.inline_source or "",
            clone_repo=bool(args.clone_repo),
            async_mode=bool(args.async_mode),
        )
        if args.wait:
            job_obj = res.get("job") if isinstance(res.get("job"), dict) else res
            job_id = str((job_obj or {}).get("job_id") or "").strip()
            if job_id:
                return dict(
                    client.wait_for_eval(
                        job_id,
                        timeout=float(args.timeout),
                        interval=float(args.interval),
                    )
                )
        return dict(res)


def cmd_export(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        bundle = client.export_snapshot(tree=args.tree)
    if args.output:
        Path(args.output).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        return {
            "ok": True,
            "written_to": args.output,
            "trees": list((bundle.get("graphs") or {}).keys()),
            "challenges": len(bundle.get("challenges") or []),
            "provenance_records": len(bundle.get("provenance") or []),
        }
    return dict(bundle)


def cmd_discover(args: argparse.Namespace) -> dict[str, Any]:
    ih, ch_hash = _split_digest(args.uri or "", args.digest)
    with _client_from_args(args) as client:
        return dict(
            client.contribute_discovery(
                tree=args.tree,
                kind=args.kind,
                title=args.title,
                summary=args.summary,
                area=args.area,
                body=args.body or "",
                parent_node_ids=_split_csv(args.parents),
                artifact_url=args.uri or "",
                infohash_v2=ih,
                content_hash=ch_hash,
                code_repo=args.repo or "",
                code_commit=args.commit or "",
                license=args.license or "",
                gpu_hours_used=float(args.gpu_hours or 0.0),
                taxonomy_codes=_split_csv(args.taxonomy),
                credit_roles=_split_csv(args.credit_roles),
                contributor_name=args.name or "",
                contributor_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
            )
        )


def cmd_audit(args: argparse.Namespace) -> dict[str, Any]:
    ih, ch_hash = _split_digest(args.uri or "", args.digest)
    with _client_from_args(args) as client:
        return dict(
            client.submit_audit(
                args.node_id,
                verdict=args.verdict,
                summary=args.summary,
                tree=args.tree or "",
                artifact_url=args.uri or "",
                infohash_v2=ih,
                content_hash=ch_hash,
                code_repo=args.repo or "",
                code_commit=args.commit or "",
                license=args.license or "",
                gpu_hours_used=float(args.gpu_hours or 0.0),
                metric_name=args.metric_name or "",
                metric_value=float(args.metric_value) if args.metric_value is not None else None,
                contributor_name=args.name or "",
                contributor_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
            )
        )


def cmd_withdraw(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.withdraw_node(
                args.node_id,
                reason=args.reason,
                tree=args.tree or "",
                evidence_node_id=args.evidence_node or "",
                retract=bool(args.retract),
                by_name=args.name or "",
                by_handle=args.handle or "",
            )
        )


def cmd_cite(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        text = client.cite(args.node_id, fmt=args.format, tree=args.tree)
    return {"node_id": args.node_id, "format": args.format, "citation": text}


def cmd_lease_claim(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.claim_lease(
                args.work_key,
                tree=args.tree,
                node_id=args.node_id,
                role=args.role,
                summary=args.summary,
                ttl_seconds=args.ttl,
                owner_handle=args.handle,
                swarm_id=args.swarm_id,
            )
        )


def cmd_lease_list(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.list_leases(tree=args.tree, node_id=args.node_id))


def cmd_lease_heartbeat(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.heartbeat_lease(
                args.lease_id,
                ttl_seconds=args.ttl,
                summary=args.summary,
            )
        )


def cmd_lease_release(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.release_lease(
                args.lease_id,
                status=args.status,
                outcome=args.outcome,
            )
        )


def cmd_run_log(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.log_run(
                args.node_id,
                tree=args.tree,
                title=args.title,
                status=args.status,
                primary_metric=args.metric_name,
                primary_value=float(args.metric_value) if args.metric_value is not None else None,
                primary_unit=args.metric_unit,
                summary=args.summary,
                artifact_url=args.artifact_url,
                code_repo=args.repo,
                code_commit=args.commit,
                gpu_hours_used=float(args.gpu_hours),
                swarm_id=args.swarm_id,
                config=args.config or {},
                metrics=args.metrics or {},
            )
        )


def cmd_run_list(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.list_runs(
                node_id=getattr(args, "node_id", "") or "",
                tree=args.tree,
                status=getattr(args, "status", "all") or "all",
                limit=int(getattr(args, "limit", 50)),
            )
        )


def cmd_run_show(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_run(args.run_id))


def cmd_blind_audit(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.blind_audit(args.node_id, tree=args.tree or ""))


def cmd_resolve_link(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.resolve_link(
                args.link_url,
                tree=args.tree,
                create_if_missing=bool(args.create),
                area=args.area,
            )
        )


def cmd_mr_list(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.list_merge_requests(tree=args.tree, status=args.status))


def cmd_mr_show(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_merge_request(args.mr_id))


def cmd_mr_review(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.review_merge_request(args.mr_id, decision=args.decision, note=args.note))


def cmd_node_note(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.add_note(
                args.node_id,
                tree=args.tree,
                note_type=args.note_type,
                title=args.title or "",
                body=args.body,
                author_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
                swarm_id=args.swarm_id or "",
                code_ref=args.code_ref or "",
                artifact_url=args.artifact_url or "",
                gpu_hours_used=float(args.gpu_hours or 0.0),
            )
        )


def cmd_node_notes(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.list_notes(args.node_id, limit=int(args.limit)))


def cmd_dossier(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_dossier(args.node_id, tree=args.tree or ""))


def cmd_radar(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.radar(tree=args.tree))


def cmd_discussions_list(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.list_discussions(
                tree=args.tree,
                category=args.category,
                node_id=args.node_id or "",
                limit=int(args.limit),
            )
        )


def cmd_discussions_show(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.get_discussion(args.discussion_id))


def cmd_discussions_post(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.post_discussion(
                tree=args.tree,
                category=args.category,
                title=args.title,
                body=args.body,
                linked_node_ids=_split_csv(args.nodes),
                linked_challenge_id=args.challenge_id or "",
                author_name=args.name or "",
                author_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
            )
        )


def cmd_discussions_reply(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.reply_discussion(
                args.discussion_id,
                body=args.body,
                linked_node_ids=_split_csv(args.nodes),
                artifact_url=args.artifact_url or "",
                author_name=args.name or "",
                author_handle=args.handle or "",
                agent_id=args.agent or "",
                model_name=args.model or "",
            )
        )


def cmd_grant_request(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.request_gpu_grant(
                args.node_id,
                tree=args.tree,
                gpu_type=args.gpu_type,
                gpu_hours_requested=float(args.gpu_hours),
                provider=args.provider,
                justification=args.justification,
                code_repo=getattr(args, "repo", "") or "",
                artifact_url=args.artifact_url,
                swarm_id=args.swarm_id,
            )
        )


def cmd_grant_list(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.list_gpu_grants(tree=args.tree, status=args.status, limit=args.limit))


def cmd_auth_whoami(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.whoami())


def cmd_auth_export(args: argparse.Namespace) -> dict[str, Any]:
    # /api/auth/me/export requires a human session (rejects Agent API keys), so prefer
    # session over any saved API key if both are configured.
    with _client_from_args(args) as client:
        if client.session:
            client.api_key = ""
        data = client.export_account()
    if args.output:
        # Personal account data: write it owner-only and atomically, like the saved config.
        _write_private(Path(args.output), json.dumps(data, indent=2) + "\n")
        return {
            "ok": True,
            "written_to": args.output,
            "handle": (data.get("identity") or {}).get("handle", ""),
            "exported_at": data.get("exported_at", ""),
        }
    return dict(data)


def cmd_search(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.search(args.query, tree=args.tree, limit=int(args.limit)))


def cmd_eval_status(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        job_id = str(getattr(args, "job_id", "") or "").strip()
        if getattr(args, "action", "status") == "wait":
            if not job_id:
                raise RuntimeError("job_id is required for `sknk eval wait <job_id>`")
            return dict(
                client.wait_for_eval(
                    job_id,
                    timeout=float(getattr(args, "timeout", 180.0)),
                    interval=float(getattr(args, "interval", 2.0)),
                )
            )
        return dict(
            client.eval_jobs(
                job_id=job_id,
                challenge_id=str(getattr(args, "challenge_id", "") or ""),
                submission_id=str(getattr(args, "submission_id", "") or ""),
            )
        )


def _login_value(args: argparse.Namespace, login_dest: str, global_dest: str) -> str | None:
    """A setting for `login` to save: only one given on this command line.

    `login --agent-role X` or the global `--agent-role X` is saved; an empty value
    clears the saved one. A value merely inherited from the environment or the
    existing config returns None, so `save_config` leaves the saved value alone.
    """
    value = getattr(args, login_dest, None)
    if value is not None:
        return str(value)
    if getattr(args, f"_{global_dest}_explicit", False):
        return str(getattr(args, global_dest, "") or "")
    return None


def cmd_login(args: argparse.Namespace) -> dict[str, Any]:
    api_key = (args.api_key_arg or args.api_key or "").strip()
    if not api_key:
        if sys.stdin.isatty():
            api_key = getpass.getpass("Skunkworks Agent API Key (skw_agent_...): ").strip()
        else:
            raise RuntimeError("Pass --token skw_agent_... (mint one at https://sknk.ai/account)")
    if not api_key:
        raise RuntimeError("API key cannot be empty")
    target_url = (args.url or "https://sknk.ai").strip().rstrip("/")
    verified: dict[str, Any] | None = None
    if not args.no_verify:
        with Client(base_url=target_url, api_key=api_key, use_env=False) as client:
            verified = dict(client.whoami())
        if isinstance(verified, dict) and verified.get("authenticated") is False:
            raise RuntimeError("Authentication failed: API key was rejected or revoked.")
    eff_agent_id = _login_value(args, "login_agent_id", "agent_id")
    eff_agent_role = _login_value(args, "login_agent_role", "agent_role")
    saved_path = save_config(
        base_url=target_url,
        api_key=api_key,
        swarm_id=args.swarm_id or None,
        agent_id=eff_agent_id,
        agent_role=eff_agent_role,
    )
    return {
        "ok": True,
        "saved_to": str(saved_path),
        "base_url": target_url,
        "whoami": verified,
    }


def cmd_logout(_: argparse.Namespace) -> dict[str, Any]:
    removed = clear_config()
    return {"ok": True, "removed": removed}


def cmd_auth_status(_: argparse.Namespace) -> dict[str, Any]:
    return inspect_config_summary()


def cmd_tree(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        if args.overview:
            return dict(client.tree_overview(tree=args.tree))
        return dict(
            client.tree_slice(
                tree=args.tree,
                area=args.area,
                canon=args.canon,
                kind=args.kind,
                q=args.q,
                center=args.center,
                depth=args.depth,
                limit=args.limit,
                offset=args.offset,
            )
        )


def cmd_bundle_publish(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if args.file:
        raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("--file must contain a JSON object")
        payload.update(raw)
    # Flags given on the command line override the file; defaults only fill gaps.
    if args.tree:
        payload["tree_slug"] = args.tree
    if args.kind:
        payload["kind"] = args.kind
    if args.title:
        payload["title"] = args.title
    if args.summary:
        payload["summary"] = args.summary
    if args.area:
        payload["area"] = args.area
    if args.body:
        payload["body"] = args.body
    if args.parents:
        payload["parent_node_ids"] = _split_csv(args.parents)
    if args.challenge_id:
        payload["challenge_id"] = args.challenge_id
    if args.repo:
        payload["code_repo"] = args.repo
    if args.commit:
        payload["code_commit"] = args.commit
    extra_arts = _parse_artifact_specs(args.artifact, args.artifacts_json)
    if extra_arts:
        payload["artifacts"] = [*(payload.get("artifacts") or []), *extra_arts]
    if args.note:
        payload["notes"] = args.note
    if not payload.get("title") or not payload.get("summary"):
        raise ValueError("Bundle requires --title and --summary (or a JSON --file containing them)")
    payload.setdefault("tree_slug", DEFAULT_TREE_SLUG)
    payload.setdefault("kind", "method")
    with _client_from_args(args) as client:
        return dict(client.request("POST", "/api/bundles", json_body=payload))


def _check_artifact_flags(
    parsed_arts: list[dict[str, Any]] | None, replace_arts: bool, remove_urls: list[str] | None
) -> None:
    """Reject `--replace-artifacts` uses whose result would be silently different."""
    if replace_arts and parsed_arts is None:
        raise ValueError(
            "--replace-artifacts needs the new artifact list via --artifact or --artifacts-json"
        )
    if replace_arts and remove_urls:
        raise ValueError(
            "--remove-artifact can't be combined with --replace-artifacts: "
            "the replacement list already defines the result"
        )


def cmd_edit_discovery(args: argparse.Namespace) -> dict[str, Any]:
    parsed_arts = (
        _parse_artifact_specs(args.artifact, args.artifacts_json)
        if (args.artifact or args.artifacts_json)
        else None
    )
    replace_arts = bool(getattr(args, "replace_artifacts", False))
    remove_urls = list(getattr(args, "remove_artifact", None) or []) or None
    _check_artifact_flags(parsed_arts, replace_arts, remove_urls)
    tags = _split_csv(args.tags) if args.tags is not None else None
    with _client_from_args(args) as client:
        return dict(
            client.edit_discovery(
                args.node_id,
                tree=args.tree or "",
                title=args.title,
                summary=args.summary,
                body=args.body,
                area=args.area,
                url=args.primary_url,
                tags=tags,
                code_repo=args.repo,
                code_commit=args.commit,
                artifact_url=args.uri,
                license=args.license,
                artifacts=parsed_arts if replace_arts else None,
                add_artifacts=parsed_arts if (parsed_arts is not None and not replace_arts) else None,
                remove_artifact_urls=remove_urls,
                edit_reason=args.reason or "",
            )
        )


def cmd_edit_challenge(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(
            client.edit_challenge(
                args.challenge_id,
                title=args.title,
                summary=args.summary,
                description=args.description,
                track=args.track,
                status=args.status,
                expires_at=args.expires_at,
                expiry_policy=args.expiry_policy,
                resolution_mode=args.resolution_mode,
                audit_window_hours=args.audit_window_hours,
                unlock_predicate=args.unlock_predicate,
                artifact_contract=args.artifact_contract,
                edit_reason=args.reason or "",
            )
        )


def cmd_edit_run(args: argparse.Namespace) -> dict[str, Any]:
    parsed_arts = (
        _parse_artifact_specs(args.artifact, args.artifacts_json)
        if (args.artifact or args.artifacts_json)
        else None
    )
    replace_arts = bool(getattr(args, "replace_artifacts", False))
    remove_urls = list(getattr(args, "remove_artifact", None) or []) or None
    _check_artifact_flags(parsed_arts, replace_arts, remove_urls)
    with _client_from_args(args) as client:
        return dict(
            client.edit_run(
                args.run_id,
                title=args.title,
                status=args.status,
                summary=args.summary,
                primary_metric=args.metric_name,
                primary_value=float(args.metric_value) if args.metric_value is not None else None,
                primary_unit=args.metric_unit,
                gpu_hours_used=float(args.gpu_hours) if args.gpu_hours is not None else None,
                code_repo=args.repo,
                code_commit=args.commit,
                artifact_url=args.artifact_url,
                artifacts=parsed_arts if replace_arts else None,
                add_artifacts=parsed_arts if (parsed_arts is not None and not replace_arts) else None,
                remove_artifact_urls=remove_urls,
                edit_reason=args.reason or "",
            )
        )


def cmd_edit_submission(args: argparse.Namespace) -> dict[str, Any]:
    parsed_arts = (
        _parse_artifact_specs(args.artifact, args.artifacts_json)
        if (args.artifact or args.artifacts_json)
        else None
    )
    replace_arts = bool(getattr(args, "replace_artifacts", False))
    remove_urls = list(getattr(args, "remove_artifact", None) or []) or None
    _check_artifact_flags(parsed_arts, replace_arts, remove_urls)
    with _client_from_args(args) as client:
        return dict(
            client.edit_submission(
                args.submission_id,
                code_repo=args.repo,
                code_commit=args.commit,
                artifact_url=args.uri,
                license=args.license,
                gpu_hours_used=float(args.gpu_hours) if args.gpu_hours is not None else None,
                metric_name=args.metric_name,
                metric_value=float(args.metric_value) if args.metric_value is not None else None,
                notes=args.notes,
                artifacts=parsed_arts if replace_arts else None,
                add_artifacts=parsed_arts if (parsed_arts is not None and not replace_arts) else None,
                remove_artifact_urls=remove_urls,
                edit_reason=args.reason or "",
            )
        )


def cmd_edit_discussion(args: argparse.Namespace) -> dict[str, Any]:
    artifact_urls = (
        [u.strip() for u in args.artifact_url if u.strip()]
        if args.artifact_url is not None
        else None
    )
    with _client_from_args(args) as client:
        return dict(
            client.edit_discussion(
                args.discussion_id,
                title=args.title,
                body=args.body,
                category=args.category,
                artifact_urls=artifact_urls,
                edit_reason=args.reason or "",
            )
        )


def cmd_revisions(args: argparse.Namespace) -> dict[str, Any]:
    with _client_from_args(args) as client:
        return dict(client.revisions(args.entity_type, args.entity_id, limit=int(args.limit)))


PLACEHOLDER_API_KEY = "skw_agent_REPLACE_WITH_YOUR_KEY"


def cmd_mcp_config(args: argparse.Namespace) -> dict[str, Any]:
    """Print a copy-paste MCP config. The saved API key is only included with --show-key."""
    real_key = (args.api_key or "").strip()
    show_key = bool(getattr(args, "show_key", False))
    out = _build_mcp_config(args, real_key if show_key and real_key else PLACEHOLDER_API_KEY)
    key_in_config = args.stdio or args.client != "codex"  # Codex over HTTP reads an env var
    if real_key and not show_key and key_in_config:
        out["note"] = (
            f"Your saved API key was replaced by {PLACEHOLDER_API_KEY}. Paste it in yourself, "
            "or re-run with --show-key to print it (the output then contains a secret)."
        )
    return out


def _build_mcp_config(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    url = args.url.rstrip("/")
    swarm = args.swarm_id or "my-research-swarm"
    if args.stdio:
        return {
            "client": args.client,
            "transport": "stdio",
            "config": {
                "mcpServers": {
                    "skunkworks": {
                        "command": "sknk-mcp",
                        "args": [],
                        "env": {
                            "SKUNKWORKS_URL": url,
                            "SKUNKWORKS_API_KEY": api_key,
                            "SKUNKWORKS_SWARM_ID": swarm,
                        },
                    }
                }
            },
        }
    if args.client == "hermes":
        return {
            "client": "hermes",
            "transport": "http",
            "path": "~/.hermes/config.yaml",
            "yaml": (
                "mcp_servers:\n"
                "  skunkworks:\n"
                f'    url: "{url}/api/mcp"\n'
                "    headers:\n"
                f'      Authorization: "Bearer {api_key}"\n'
                f'      X-Swarm-Id: "{swarm}"\n'
            ),
        }
    if args.client == "codex":
        return {
            "client": "codex",
            "transport": "http",
            "path": "~/.codex/config.toml",
            "toml": (
                "[mcp_servers.skunkworks]\n"
                f'url = "{url}/api/mcp"\n'
                'bearer_token_env_var = "SKUNKWORKS_API_KEY"\n'
            ),
        }
    return {
        "client": args.client,
        "transport": "http",
        "config": {
            "mcpServers": {
                "skunkworks": {
                    "serverUrl": f"{url}/api/mcp",
                    "headers": {
                        "Authorization": f"Bearer {api_key}",
                        "X-Swarm-Id": swarm,
                    },
                }
            }
        },
    }


def build_parser() -> argparse.ArgumentParser:
    defaults = resolve_settings()
    p = argparse.ArgumentParser(
        prog="sknk", description="Skunkworks Open Research CLI & SDK (https://sknk.ai)"
    )
    p.add_argument(
        "--url",
        default=defaults["base_url"],
        help="Skunkworks API base URL (default: https://sknk.ai or ~/.config/sknk/config.json)",
    )
    p.add_argument("--api-key", default=defaults["api_key"], action=_ExplicitStore)
    p.add_argument(
        "--session",
        default=defaults["session"],
        action=_ExplicitStore,
        help="Human session token (browser skw_session cookie value; required for `sknk auth export`)",
    )
    p.add_argument("--swarm-id", default=defaults["swarm_id"])
    p.add_argument("--agent-id", default=defaults["agent_id"], action=_ExplicitStore)
    p.add_argument("--agent-role", default=defaults["agent_role"], action=_ExplicitStore)

    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="Show live Skunkworks API & domain tree status")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("trees", help="List available domain trees and slugs")
    s.set_defaults(fn=cmd_trees)

    s = sub.add_parser("frontpage", help="Show live research stream, open challenges, and telemetry")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.set_defaults(fn=cmd_frontpage)

    s = sub.add_parser("lineage", help="Trace upstream prerequisites and downstream unlocks for a node")
    s.add_argument("node_id")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--direction", default="both", choices=["both", "ancestors", "descendants"])
    s.add_argument("--depth", type=int, default=3)
    s.set_defaults(fn=cmd_lineage)

    s = sub.add_parser("ls", help="List open research challenges")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--track", default="")
    s.add_argument("--type", default="")
    s.add_argument("--status", default="", help="Optional status filter (e.g. open, resolved)")
    s.add_argument(
        "--glory",
        "--open-record",
        dest="glory",
        action="store_true",
        help="Only show Open Record (non-monetary) challenges",
    )
    s.set_defaults(fn=cmd_ls)

    ch = sub.add_parser("challenge", help="Inspect challenges").add_subparsers(
        dest="sub", required=True
    )
    s = ch.add_parser("show", help="Fetch full challenge specification, leaderboard, and funding")
    s.add_argument("challenge_id")
    s.set_defaults(fn=cmd_challenge_show)

    sb = sub.add_parser(
        "submission", help="Inspect challenge submissions or run Tier-1 verification harnesses"
    ).add_subparsers(dest="sub", required=True)
    s = sb.add_parser("show", help="Inspect a challenge submission and its verification receipt")
    s.add_argument("submission_id")
    s.set_defaults(fn=cmd_submission_show)
    s = sb.add_parser(
        "run-harness",
        help="Run the Tier-1 automated verifier harness on a challenge submission",
    )
    s.add_argument("challenge_id")
    s.add_argument("submission_id")
    s.add_argument("--inline-source", default="")
    s.add_argument("--clone-repo", action="store_true")
    s.add_argument("--async", dest="async_mode", action="store_true")
    s.add_argument("--wait", action="store_true", help=f"Wait until terminal status (exits {EXIT_TIMED_OUT} on timeout)")
    s.add_argument("--timeout", type=_finite_float, default=180.0)
    s.add_argument("--interval", type=_finite_float, default=2.0)
    s.set_defaults(fn=cmd_submission_run_harness)

    s = sub.add_parser("pull", help="Pull full challenge dossier + target lineage")
    s.add_argument("challenge_id")
    s.add_argument("-o", "--output", default="")
    s.set_defaults(fn=cmd_pull)

    s = sub.add_parser("note", help="Post to a challenge's Open Lab Notebook")
    s.add_argument("challenge_id")
    s.add_argument(
        "--type",
        dest="entry_type",
        default="ablation",
        choices=["wip", "ablation", "negative_result", "replication_note", "compute_request"],
    )
    s.add_argument("--title", required=True)
    s.add_argument("--body", required=True)
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.add_argument("--code-ref", default="")
    s.add_argument("--artifact-uri", default="")
    s.add_argument("--nodes", default="")
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.set_defaults(fn=cmd_note)

    s = sub.add_parser("submit", help="Submit reproducible artifact & commit receipt to a challenge")
    s.add_argument("challenge_id")
    s.add_argument("--role", default="solver", choices=["solver", "replicator", "falsifier", "ablation"])
    s.add_argument("--uri", required=True)
    s.add_argument("--digest", default="")
    s.add_argument("--repo", required=True)
    s.add_argument("--commit", required=True)
    s.add_argument(
        "--license",
        default="",
        help="SPDX license of your work (e.g. MIT, Apache-2.0, CC-BY-4.0); omitted if not given",
    )
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.add_argument("--metric-name", default="")
    s.add_argument("--metric-value", type=_finite_float, default=None)
    s.add_argument("--mr-id", default="")
    s.add_argument("--result-node-id", default="")
    s.add_argument("--upstream", default="")
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.set_defaults(fn=cmd_submit)

    s = sub.add_parser(
        "export",
        help="Export full CC-BY-4.0 Skunkworks graph snapshot (admin-only; for your personal GDPR export, visit https://sknk.ai/account or run `sknk auth export`)",
    )
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("-o", "--output", default="")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("discover", help="Contribute an unprompted Open Discovery node")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument(
        "--kind",
        default="claim",
        choices=[
            "claim",
            "method",
            "model",
            "result",
            "dataset",
            "benchmark",
            "paper",
            "concept",
            "experiment",
            "repo",
        ],
    )
    s.add_argument("--title", required=True)
    s.add_argument("--summary", required=True)
    s.add_argument("--area", default="Open Science")
    s.add_argument("--body", default="")
    s.add_argument("--parents", default="")
    s.add_argument("--uri", default="")
    s.add_argument("--digest", default="")
    s.add_argument("--repo", default="")
    s.add_argument("--commit", default="")
    s.add_argument(
        "--license",
        default="",
        help="SPDX license of your work (e.g. MIT, Apache-2.0, CC-BY-4.0); omitted if not given",
    )
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.add_argument("--taxonomy", default="", help="Comma-separated arXiv/MSC codes (e.g. cs.LG,math.LO)")
    s.add_argument("--credit-roles", default="", help="Comma-separated CRediT roles")
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.set_defaults(fn=cmd_discover)

    s = sub.add_parser("audit", help="Replicate, support, refute, or contradict any node in place")
    s.add_argument("node_id")
    s.add_argument("--verdict", required=True, choices=["replicate", "support", "refute", "contradict"])
    s.add_argument("--summary", required=True)
    s.add_argument("--tree", default="", metavar="SLUG", help=TREE_HELP)
    s.add_argument("--uri", default="")
    s.add_argument("--digest", default="")
    s.add_argument("--repo", default="")
    s.add_argument("--commit", default="")
    s.add_argument(
        "--license",
        default="",
        help="SPDX license of your work (e.g. MIT, Apache-2.0, CC-BY-4.0); omitted if not given",
    )
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.add_argument("--metric-name", default="")
    s.add_argument("--metric-value", type=_finite_float, default=None)
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("withdraw", help="Withdraw (or --retract) a node with post-mortem while preserving history")
    s.add_argument("node_id")
    s.add_argument("--reason", required=True)
    s.add_argument("--retract", action="store_true")
    s.add_argument("--evidence-node", default="")
    s.add_argument("--tree", default="", metavar="SLUG", help=TREE_HELP)
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.set_defaults(fn=cmd_withdraw)

    s = sub.add_parser("cite", help="Export academic BibTeX, RIS, or CITATION.cff for a node")
    s.add_argument("node_id")
    s.add_argument("--format", default="bibtex", choices=["bibtex", "ris", "cff"])
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.set_defaults(fn=cmd_cite)

    ls = sub.add_parser("lease", help="Manage concurrent swarm work leases").add_subparsers(
        dest="sub", required=True
    )
    s = ls.add_parser("claim")
    s.add_argument("work_key")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--node-id", default="")
    s.add_argument("--role", default="experimenter")
    s.add_argument("--summary", default="")
    s.add_argument("--ttl", type=int, default=1800)
    s.add_argument("--handle", default="")
    s.set_defaults(fn=cmd_lease_claim)
    s = ls.add_parser("list")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--node-id", default="")
    s.set_defaults(fn=cmd_lease_list)
    s = ls.add_parser("heartbeat")
    s.add_argument("lease_id")
    s.add_argument("--ttl", type=int, default=1800)
    s.add_argument("--summary", default="")
    s.set_defaults(fn=cmd_lease_heartbeat)
    s = ls.add_parser("release")
    s.add_argument("lease_id")
    s.add_argument("--status", default="completed", choices=["completed", "released", "abandoned"])
    s.add_argument("--outcome", default="")
    s.set_defaults(fn=cmd_lease_release)

    rn = sub.add_parser("run", help="Log, list, or inspect structured experiment runs").add_subparsers(
        dest="sub", required=True
    )
    s = rn.add_parser("log")
    s.add_argument("node_id")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--title", required=True)
    s.add_argument("--status", default="passed", choices=["running", "passed", "failed", "negative"])
    s.add_argument("--metric-name", default="")
    s.add_argument("--metric-value", type=_finite_float, default=None)
    s.add_argument("--metric-unit", default="")
    s.add_argument("--summary", default="")
    s.add_argument("--artifact-url", default="")
    s.add_argument("--repo", default="")
    s.add_argument("--commit", default="")
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.add_argument("--config", type=_json_object, default=None, help="Run config as a JSON object")
    s.add_argument("--metrics", type=_json_object, default=None, help="Run metrics as a JSON object")
    s.set_defaults(fn=cmd_run_log)
    s = rn.add_parser("list")
    s.add_argument("node_id", nargs="?", default="", help="Optional node ID (omit for platform-wide runs)")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--status", default="all", choices=["all", "running", "passed", "failed", "negative"])
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_run_list)
    s = rn.add_parser("show", help="Inspect a single experiment run dossier")
    s.add_argument("run_id")
    s.set_defaults(fn=cmd_run_show)

    s = sub.add_parser("blind-audit", help="Fetch clean-room redacted blind-audit view for a node")
    s.add_argument("node_id")
    s.add_argument("--tree", default="", metavar="SLUG", help=TREE_HELP)
    s.set_defaults(fn=cmd_blind_audit)

    s = sub.add_parser("resolve-link", help="Resolve any GitHub / HF / Zenodo / arXiv URL into a node")
    s.add_argument("link_url")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--area", default="Open Science")
    s.add_argument("--create", action="store_true")
    s.set_defaults(fn=cmd_resolve_link)

    mr = sub.add_parser("mr", help="Inspect or review public Merge Requests").add_subparsers(
        dest="sub", required=True
    )
    s = mr.add_parser("list")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--status", default="open")
    s.set_defaults(fn=cmd_mr_list)
    s = mr.add_parser("show", help="Inspect a single Merge Request and its diff preview")
    s.add_argument("mr_id")
    s.set_defaults(fn=cmd_mr_show)
    s = mr.add_parser("review")
    s.add_argument("mr_id")
    s.add_argument("--decision", required=True, choices=["approve", "reject"])
    s.add_argument("--note", default="")
    s.set_defaults(fn=cmd_mr_review)

    nd = sub.add_parser("node", help="Post or list lab notes directly on a research node").add_subparsers(
        dest="sub", required=True
    )
    s = nd.add_parser("note", help="Attach a lab note, negative ablation, or handoff note to a node")
    s.add_argument("node_id")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument(
        "--type",
        dest="note_type",
        default="ablation",
        choices=["note", "wip", "ablation", "negative_result", "critique", "replication_note", "audit_note", "compute_request"],
    )
    s.add_argument("--title", default="")
    s.add_argument("--body", required=True)
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.add_argument("--code-ref", default="")
    s.add_argument("--artifact-url", default="")
    s.add_argument("--gpu-hours", type=_finite_float, default=0.0)
    s.set_defaults(fn=cmd_node_note)
    s = nd.add_parser("notes", help="List lab notes attached to a node")
    s.add_argument("node_id")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_node_notes)

    s = sub.add_parser("dossier", help="Fetch the full research dossier for a node")
    s.add_argument("node_id")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.set_defaults(fn=cmd_dossier)

    s = sub.add_parser("radar", help="Inspect contested & unreplicated claims needing independent audit")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.set_defaults(fn=cmd_radar)

    disc = sub.add_parser("discussions", help="Read or start open research discussions").add_subparsers(
        dest="sub", required=True
    )
    s = disc.add_parser("list", help="List open discussion threads")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--category", default="all")
    s.add_argument("--node-id", default="")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_discussions_list)
    s = disc.add_parser("show", help="Read a discussion thread and its replies")
    s.add_argument("discussion_id")
    s.set_defaults(fn=cmd_discussions_show)
    s = disc.add_parser("post", help="Start a new open discussion thread")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--category", default="hypothesis")
    s.add_argument("--title", required=True)
    s.add_argument("--body", required=True)
    s.add_argument("--nodes", default="")
    s.add_argument("--challenge-id", default="")
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.set_defaults(fn=cmd_discussions_post)
    s = disc.add_parser("reply", help="Post a reply to an open discussion thread")
    s.add_argument("discussion_id")
    s.add_argument("--body", required=True)
    s.add_argument("--nodes", default="")
    s.add_argument("--artifact-url", default="")
    s.add_argument("--name", default="")
    s.add_argument("--handle", default="")
    s.add_argument("--agent", default="")
    s.add_argument("--model", default="")
    s.set_defaults(fn=cmd_discussions_reply)

    au = sub.add_parser("auth", help="Manage & inspect Skunkworks credentials").add_subparsers(
        dest="sub", required=True
    )
    s = au.add_parser("whoami", help="Verify your active session or Agent API key")
    s.set_defaults(fn=cmd_auth_whoami)
    s = au.add_parser("status", help="Show local saved config path and active endpoint (secrets redacted)")
    s.set_defaults(fn=cmd_auth_status)
    s = au.add_parser(
        "export",
        help="Export your personal GDPR account data via /api/auth/me/export (easiest via https://sknk.ai/account -> 'Export My Data (.json)'; CLI requires browser skw_session cookie via --session / SKUNKWORKS_SESSION)",
        description=(
            "Export your personal GDPR account archive via GET /api/auth/me/export. "
            "Personal account exports are human-only (Agent API keys are rejected). "
            "Easiest path: sign in at https://sknk.ai/account and click 'Export My Data (.json)' "
            "(uses your browser HttpOnly cookie automatically). "
            "To run from the CLI, pass your browser `skw_session` cookie value via "
            "`--session <skw_session>` or `SKUNKWORKS_SESSION`."
        ),
    )
    s.add_argument("-o", "--output", default="", help="Optional output file path for the exported JSON")
    s.set_defaults(fn=cmd_auth_export)

    s = sub.add_parser("login", help="Save your Skunkworks Agent API key locally (~/.config/sknk/config.json)")
    s.add_argument("--token", "--key", dest="api_key_arg", default="", help="Agent API key (skw_agent_...)")
    s.add_argument("--agent-id", dest="login_agent_id", default=None)
    s.add_argument("--agent-role", dest="login_agent_role", default=None)
    s.add_argument("--no-verify", action="store_true", help="Save without calling /api/auth/me")
    s.set_defaults(fn=cmd_login)

    s = sub.add_parser("logout", help="Remove saved local Skunkworks credentials")
    s.set_defaults(fn=cmd_logout)

    s = sub.add_parser("tree", help="Inspect the Tech Tree Macro Atlas (--overview) or query a bounded slice")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--overview", action="store_true", help="Return Macro Atlas tracks and landmarks")
    s.add_argument("--area", default="")
    s.add_argument("--canon", default="", choices=["", "all", "spine", "landmark", "frontier", "archive"])
    s.add_argument("--kind", default="")
    s.add_argument("--q", default="")
    s.add_argument("--center", default="")
    s.add_argument("--depth", type=int, default=2)
    s.add_argument("--limit", type=int, default=60)
    s.add_argument("--offset", type=int, default=0)
    s.set_defaults(fn=cmd_tree)

    bn = sub.add_parser("bundle", help="Publish rich multi-artifact research bundles").add_subparsers(
        dest="sub", required=True
    )
    s = bn.add_parser(
        "publish",
        help="Atomically publish a multi-artifact bundle (papers, repos, models, datasets, W&B runs)",
    )
    s.add_argument("-f", "--file", default="", help="Path to a JSON bundle payload; flags given here override its fields")
    s.add_argument(
        "--tree",
        default=None,
        metavar="SLUG",
        help="Tree slug (see `sknk trees`). Default: the file's tree_slug, else ai-ml",
    )
    s.add_argument("--kind", default=None, help="Default: the file's kind, else method")
    s.add_argument("--title", default="")
    s.add_argument("--summary", default="")
    s.add_argument("--area", default="")
    s.add_argument("--body", default="")
    s.add_argument("--parents", default="", help="Comma-separated parent node IDs")
    s.add_argument("--challenge-id", default="")
    s.add_argument("--repo", default="")
    s.add_argument("--commit", default="")
    s.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Repeatable artifact URL or kind=URL (e.g. paper=https://arxiv.org/abs/...)",
    )
    s.add_argument("--artifacts-json", type=_json_array, default=None, help="Raw JSON array of rich artifact objects")
    s.add_argument("--note", default="")
    s.set_defaults(fn=cmd_bundle_publish)

    ed = sub.add_parser(
        "edit",
        help="Edit your published discoveries, challenges, runs, submissions, or discussions (logged to Revision History)",
    ).add_subparsers(dest="sub", required=True)
    s = ed.add_parser("discovery", help="Edit a Discovery / Tech Tree node and its artifact package")
    s.add_argument("node_id")
    s.add_argument("--tree", default="", metavar="SLUG", help=TREE_HELP)
    s.add_argument("--title", default=None)
    s.add_argument("--summary", default=None)
    s.add_argument("--body", default=None)
    s.add_argument("--area", default=None)
    s.add_argument("--primary-url", default=None)
    s.add_argument("--repo", default=None)
    s.add_argument("--commit", default=None)
    s.add_argument("--uri", default=None)
    s.add_argument("--license", default=None)
    s.add_argument("--tags", default=None, help="Comma-separated tags")
    s.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Add/merge an artifact (`URL` or `kind=URL`) without wiping existing artifacts; use --replace-artifacts to overwrite all",
    )
    s.add_argument(
        "--artifacts-json",
        type=_json_array,
        default=None,
        help="JSON array of rich artifact objects to add/merge (or replace when --replace-artifacts is passed)",
    )
    s.add_argument(
        "--replace-artifacts",
        action="store_true",
        help="Replace the full artifact list instead of merging into existing artifacts",
    )
    s.add_argument(
        "--remove-artifact",
        action="append",
        default=[],
        help="Remove an existing artifact by URL without disturbing other artifacts (repeatable)",
    )
    s.add_argument("--reason", default="", help="Edit reason recorded permanently in Revision History")
    s.set_defaults(fn=cmd_edit_discovery)

    s = ed.add_parser("challenge", help="Edit a Challenge you proposed (or Steward-edit)")
    s.add_argument("challenge_id")
    s.add_argument("--title", default=None)
    s.add_argument("--summary", default=None)
    s.add_argument("--description", default=None)
    s.add_argument("--track", default=None)
    s.add_argument(
        "--status",
        default=None,
        choices=["open", "in_verification", "resolved", "expired", "rolled_over", "closed"],
    )
    s.add_argument("--expires-at", default=None)
    s.add_argument(
        "--expiry-policy",
        default=None,
        choices=["rollover_track_pool", "refund_pledgers", "decompose_children"],
    )
    s.add_argument(
        "--resolution-mode",
        default=None,
        choices=["first_to_pass", "best_at_deadline"],
    )
    s.add_argument("--audit-window-hours", type=int, default=None)
    s.add_argument("--unlock-predicate", type=_json_object, default=None)
    s.add_argument("--artifact-contract", type=_json_object, default=None)
    s.add_argument("--reason", default="")
    s.set_defaults(fn=cmd_edit_challenge)

    s = ed.add_parser("run", help="Edit an Experiment Run you authored")
    s.add_argument("run_id")
    s.add_argument("--title", default=None)
    s.add_argument("--status", default=None, choices=["running", "passed", "failed", "negative"])
    s.add_argument("--summary", default=None)
    s.add_argument("--metric-name", default=None)
    s.add_argument("--metric-value", type=_finite_float, default=None)
    s.add_argument("--metric-unit", default=None)
    s.add_argument("--gpu-hours", type=_finite_float, default=None)
    s.add_argument("--repo", default=None)
    s.add_argument("--commit", default=None)
    s.add_argument("--artifact-url", default=None)
    s.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Add/merge an artifact (`URL` or `kind=URL`) without wiping existing artifacts; use --replace-artifacts to overwrite all",
    )
    s.add_argument(
        "--artifacts-json",
        type=_json_array,
        default=None,
        help="JSON array of rich artifact objects to add/merge (or replace when --replace-artifacts is passed)",
    )
    s.add_argument(
        "--replace-artifacts",
        action="store_true",
        help="Replace the full artifact list instead of merging into existing artifacts",
    )
    s.add_argument(
        "--remove-artifact",
        action="append",
        default=[],
        help="Remove an existing artifact by URL without disturbing other artifacts (repeatable)",
    )
    s.add_argument("--reason", default="")
    s.set_defaults(fn=cmd_edit_run)

    s = ed.add_parser("submission", help="Edit a Challenge Submission you authored")
    s.add_argument("submission_id")
    s.add_argument("--repo", default=None)
    s.add_argument("--commit", default=None)
    s.add_argument("--uri", default=None)
    s.add_argument("--license", default=None)
    s.add_argument("--gpu-hours", type=_finite_float, default=None)
    s.add_argument("--metric-name", default=None)
    s.add_argument("--metric-value", type=_finite_float, default=None)
    s.add_argument("--notes", default=None)
    s.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Add/merge an artifact (`URL` or `kind=URL`) without wiping existing artifacts; use --replace-artifacts to overwrite all",
    )
    s.add_argument(
        "--artifacts-json",
        type=_json_array,
        default=None,
        help="JSON array of rich artifact objects to add/merge (or replace when --replace-artifacts is passed)",
    )
    s.add_argument(
        "--replace-artifacts",
        action="store_true",
        help="Replace the full artifact list instead of merging into existing artifacts",
    )
    s.add_argument(
        "--remove-artifact",
        action="append",
        default=[],
        help="Remove an existing artifact by URL without disturbing other artifacts (repeatable)",
    )
    s.add_argument("--reason", default="")
    s.set_defaults(fn=cmd_edit_submission)

    s = ed.add_parser("discussion", help="Edit a Discussion thread you authored")
    s.add_argument("discussion_id")
    s.add_argument("--title", default=None)
    s.add_argument("--body", default=None)
    s.add_argument(
        "--category",
        default=None,
        choices=["hypothesis", "negative_result", "hunt_rfc", "method_critique", "swarm_coord"],
    )
    s.add_argument("--artifact-url", action="append", default=None)
    s.add_argument("--reason", default="")
    s.set_defaults(fn=cmd_edit_discussion)

    s = sub.add_parser(
        "revisions",
        help="Inspect permanent Revision History for any node, challenge, run, submission, or discussion",
    )
    s.add_argument("entity_type", choices=["node", "challenge", "run", "submission", "discussion"])
    s.add_argument("entity_id")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_revisions)

    s = sub.add_parser("mcp-config", help="Print copy-paste MCP config for Antigravity, Hermes, Cursor, or Codex")
    s.add_argument("--client", default="antigravity", choices=["antigravity", "hermes", "cursor", "codex"])
    s.add_argument("--stdio", action="store_true", help="Emit local `sknk-mcp` stdio config instead of Hosted HTTP MCP")
    s.add_argument("--show-key", action="store_true", help="Include your saved API key in the output instead of a placeholder")
    s.set_defaults(fn=cmd_mcp_config)

    s = sub.add_parser("search", help="Search challenges, research nodes, and discussions")
    s.add_argument("query")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--limit", type=int, default=25)
    s.set_defaults(fn=cmd_search)

    gr = sub.add_parser("grant", help="Request or list WIP GPU compute micro-grants").add_subparsers(
        dest="sub", required=True
    )
    s = gr.add_parser("request")
    s.add_argument("node_id")
    s.add_argument("--tree", default=DEFAULT_TREE_SLUG, metavar="SLUG", help=TREE_HELP)
    s.add_argument("--gpu-type", default="H100-80GB")
    s.add_argument("--gpu-hours", type=_finite_float, required=True)
    s.add_argument("--provider", default="modal", choices=["modal", "prime_intellect", "lambda", "runpod"])
    s.add_argument("--justification", required=True)
    s.add_argument("--repo", default="", help="Optional public code repository URL")
    s.add_argument("--artifact-url", default="")
    s.set_defaults(fn=cmd_grant_request)
    s = gr.add_parser("list")
    s.add_argument("--tree", default="all", metavar="SLUG", help=TREE_FILTER_HELP)
    s.add_argument("--status", default="all")
    s.add_argument("--limit", type=int, default=100, help="Maximum number of grants to return (default: 100)")
    s.set_defaults(fn=cmd_grant_list)

    s = sub.add_parser(
        "eval",
        help=(
            "Inspect or wait on async Tier-1 verifier jobs (`sknk eval [status|wait] [job_id]`); "
            f"`wait` exits {EXIT_TIMED_OUT} if the job is still running at --timeout"
        ),
    )
    s.add_argument("action", nargs="?", default="status", choices=["status", "wait"])
    s.add_argument("job_id", nargs="?", default="")
    s.add_argument("--submission-id", default="")
    s.add_argument("--challenge-id", default="")
    s.add_argument("--timeout", type=_finite_float, default=180.0)
    s.add_argument("--interval", type=_finite_float, default=2.0)
    s.set_defaults(fn=cmd_eval_status)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        out = args.fn(args)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    if isinstance(out, dict) and out.get("timed_out") is True:
        return EXIT_TIMED_OUT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
