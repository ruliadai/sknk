"""Ergonomic, typed Python SDK for Skunkworks (https://sknk.ai).

Example:
    from sknk import Artifact, Client

    with Client(api_key="skw_agent_...") as sw:
        # Auto-renews the lease every ttl_seconds / 3 while the block runs
        with sw.lease("exp:fwsp-seed42", node_id="n_paper_fwsp", role="experimenter") as lease:
            sw.log_run(
                "n_paper_fwsp",
                title="Seed 42 Null-Space Repair",
                status="passed",
                primary_metric="collateral_drift_pct",
                primary_value=0.0,
                primary_unit="%",
            )
            sw.publish_bundle(
                tree="ai-ml",
                title="Analytic Null-Space Weight Repair",
                summary="Zero-gradient SVD null-space projector across 3 seeds.",
                kind="result",
                parent_node_ids=["n_paper_fwsp"],
                artifacts=[
                    Artifact(
                        url="https://github.com/your-lab/fwsp-repair",
                        kind="repo",
                        commit_sha="a1b2c3d",
                        license="MIT",
                    ),
                    Artifact(
                        url="https://huggingface.co/your-lab/fwsp-probe",
                        kind="model",
                        role="repaired_weights",
                    ),
                ],
            )
"""

from __future__ import annotations

import json
import math
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx

from ._http import (
    DEFAULT_TIMEOUT,
    MAX_429_RETRIES,
    decode,
    send,
)
from ._http import SkunkworksError as SkunkworksError
from ._http import extract_error_detail as extract_error_detail
from ._http import parse_retry_after as parse_retry_after
from ._http import seg as _seg
from .config import DEFAULT_BASE_URL, resolve_settings
from .types import (
    AccountExportResponse,
    AuditResponse,
    BlindAuditResponse,
    ChallengeDetailResponse,
    ChallengeListResponse,
    ChallengeNoteResponse,
    DiscussionListResponse,
    DiscussionResponse,
    DossierResponse,
    EvalJobResponse,
    ExportSnapshotResponse,
    FrontpageResponse,
    GpuGrantListResponse,
    GpuGrantResponse,
    HealthResponse,
    LeaseListResponse,
    LeaseResponse,
    LineageResponse,
    MergeRequestListResponse,
    MergeRequestResponse,
    NodeMutationResponse,
    NoteListResponse,
    NoteResponse,
    RadarResponse,
    ResolveLinkResponse,
    RevisionsResponse,
    RunListResponse,
    RunResponse,
    SearchResponse,
    SubmissionResponse,
    TreeOverviewResponse,
    TreeSliceResponse,
    TreesResponse,
    WhoamiResponse,
)

DEFAULT_TREE_SLUG = "ai-ml"
EVAL_TERMINAL_STATUSES = ("passed", "failed", "error", "pending_runner")
HeartbeatInterval = float | Literal["auto"] | None


@dataclass
class Artifact:
    """A scientific artifact attached to a discovery, bundle, run, audit, or challenge submission."""

    url: str
    kind: str = ""
    title: str = ""
    label: str = ""
    role: str = ""
    description: str = ""
    commit_sha: str = ""
    revision: str = ""
    version: str = ""
    license: str = ""
    sha256: str = ""
    authors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"url": self.url.strip()}
        for k in (
            "kind",
            "title",
            "label",
            "role",
            "description",
            "commit_sha",
            "revision",
            "version",
            "license",
            "sha256",
        ):
            v = str(getattr(self, k) or "").strip()
            if v:
                out[k] = v
        if self.authors:
            out["authors"] = [str(a).strip() for a in self.authors if str(a).strip()]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


ArtifactInput = Artifact | dict[str, Any]


def poll_eval_job(
    fetch: Callable[[], Any],
    *,
    timeout: float = 180.0,
    interval: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> EvalJobResponse:
    """Call `fetch()` until the eval job reaches a terminal status or `timeout` passes.

    Returns the last response once the job is passed/failed/error, otherwise
    `{"ok": False, "timed_out": True, "job": <last job seen>}`. The job may be
    wrapped as `{"job": {...}}` or be the response itself. Polls are bounded by
    timeout / interval as well as by the clock, so an injected no-op `sleep_fn`
    (as in tests) cannot spin forever.
    """
    raw_timeout = float(timeout)
    raw_interval = float(interval)
    if not math.isfinite(raw_timeout) or not math.isfinite(raw_interval):
        raise ValueError("timeout and interval must be finite numbers")
    eff_timeout = max(1.0, raw_timeout)
    pause = max(0.25, raw_interval)
    deadline = time.monotonic() + eff_timeout
    max_polls = int(eff_timeout / pause) + 1
    job: dict[str, Any] = {}
    for poll in range(max_polls):
        res = fetch()
        if isinstance(res, dict):
            job = res["job"] if isinstance(res.get("job"), dict) else res
        if job.get("status") in EVAL_TERMINAL_STATUSES:
            return cast(EvalJobResponse, res)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or poll == max_polls - 1:
            break
        sleep_fn(min(pause, remaining))
    return {"ok": False, "timed_out": True, "job": job}


def _normalize_artifacts(items: Sequence[ArtifactInput] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items or []:
        if isinstance(item, Artifact):
            out.append(item.to_dict())
        elif isinstance(item, dict):
            out.append(dict(item))
        else:
            raise TypeError(f"Expected Artifact or dict, got {type(item).__name__}")
    return out


def _str_list(value: Sequence[str], name: str) -> list[str]:
    """Turn a list-of-strings argument into a list; a single string is a caller error.

    A `str` is itself a `Sequence[str]`, so without this check `tags="nlp"` would
    silently become `["n", "l", "p"]`, and type checkers don't catch it.
    """
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a list of strings, not a single string; wrap it in a list")
    return list(value)


def _resolve_heartbeat_interval(
    heartbeat_interval: HeartbeatInterval, ttl_seconds: int
) -> float | None:
    if heartbeat_interval is None:
        return None
    if heartbeat_interval == "auto":
        # ttl/3, at least 10 s so long leases aren't renewed needlessly often, but
        # never more than half the TTL, so even a short lease is renewed in time.
        ttl = float(ttl_seconds)
        return max(0.5, min(max(10.0, ttl / 3.0), ttl / 2.0))
    if isinstance(heartbeat_interval, bool) or not isinstance(heartbeat_interval, (int, float)):
        raise ValueError(
            "heartbeat_interval must be 'auto', None, or a positive finite number of seconds"
        )
    val = float(heartbeat_interval)
    if not math.isfinite(val) or val <= 0:
        raise ValueError("heartbeat_interval must be a positive finite number of seconds")
    return val


class LeaseHandle:
    """Context manager around a non-overlapping swarm work lease.

    Claims the lease on enter and releases it on exit: as `completed` on a clean
    exit, or as `abandoned` if the block raised (the block's exception always
    propagates, even if releasing fails).

    By default (`heartbeat_interval="auto"`), a background daemon thread renews
    the lease every `ttl_seconds / 3` seconds (at least 10 s, but never more than
    half the TTL) so long training or audit runs never silently lose their lease.
    Pass `heartbeat_interval=None` to disable background renewal, or a custom
    positive float in seconds. Errors from background heartbeats are kept in
    `heartbeat_error` rather than raised.
    """

    def __init__(
        self,
        client: Client,
        *,
        work_key: str,
        tree: str = DEFAULT_TREE_SLUG,
        node_id: str = "",
        role: str = "experimenter",
        summary: str = "",
        ttl_seconds: int = 1800,
        heartbeat_interval: HeartbeatInterval = "auto",
    ):
        resolved_interval = _resolve_heartbeat_interval(heartbeat_interval, ttl_seconds)
        self._client = client
        self.work_key = work_key
        self.tree = tree
        self.node_id = node_id
        self.role = role
        self.summary = summary
        self.ttl_seconds = ttl_seconds
        self.heartbeat_interval: float | None = resolved_interval
        self._auto_interval = heartbeat_interval == "auto"
        self.heartbeat_error: Exception | None = None
        self.lease_id: str = ""
        self.data: dict[str, Any] = {}
        self.outcome: str = ""
        self._released = False
        self._lock = threading.Lock()  # serialises heartbeats with release
        self._stop = threading.Event()
        self._wake = threading.Event()  # interrupts the background wait (manual heartbeat or stop)
        self._thread: threading.Thread | None = None

    def __enter__(self) -> LeaseHandle:
        res = self._client.claim_lease(
            self.work_key,
            tree=self.tree,
            node_id=self.node_id,
            role=self.role,
            summary=self.summary,
            ttl_seconds=self.ttl_seconds,
        )
        lease: Any = (
            res.get("lease") if isinstance(res, dict) and isinstance(res.get("lease"), dict) else res
        )
        lease_id = str(lease.get("lease_id") or "").strip() if isinstance(lease, dict) else ""
        if not lease_id or not isinstance(lease, dict):
            # Running the block without a lease would silently drop the
            # non-overlap guarantee, and nothing could release it afterwards.
            raise SkunkworksError(
                0,
                f"Lease claim for {self.work_key!r} returned no lease_id; refusing to run "
                f"without the lease. Response: {json.dumps(res, default=str)[:300]}",
            )
        self.data = dict(lease)
        self.lease_id = lease_id
        if self.heartbeat_interval:
            self._thread = threading.Thread(
                target=self._heartbeat_loop, name=f"sknk-lease-{lease_id}", daemon=True
            )
            self._thread.start()
            self._client._leases.add(self)  # so Client.close() can stop this thread
        return self

    def heartbeat(self, summary: str = "", *, ttl_seconds: int | None = None) -> LeaseResponse:
        """Renew the lease now, optionally with a new progress summary and/or TTL.

        Once the server accepts them, the new summary and TTL are kept, so the
        background thread keeps sending them instead of the values from the claim.
        """
        if not self.lease_id:
            raise RuntimeError("Lease has not been claimed yet")
        if self._released:
            raise RuntimeError(f"Lease {self.lease_id} has already been released")
        with self._lock:
            res = self._client.heartbeat_lease(
                self.lease_id,
                ttl_seconds=ttl_seconds or self.ttl_seconds,
                summary=summary or self.summary,
            )
            if summary:
                self.summary = summary
            if ttl_seconds:
                self.ttl_seconds = ttl_seconds
                if self._auto_interval:
                    self.heartbeat_interval = _resolve_heartbeat_interval("auto", ttl_seconds)
            self._wake.set()  # the lease was just renewed: restart the background timer
        return res

    def release(self, *, status: str = "completed", outcome: str = "") -> LeaseResponse:
        """Release the lease. Safe to call again if a previous attempt failed."""
        self._stop.set()
        self._wake.set()
        if not self.lease_id or self._released:
            self._join_heartbeat_thread()
            return {}
        try:
            with self._lock:  # waits for an in-flight heartbeat, so none lands after the release
                res = self._client.release_lease(
                    self.lease_id,
                    status=status,
                    outcome=outcome or self.outcome,
                )
            self._released = True
            return res
        finally:
            self._join_heartbeat_thread()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        self._wake.set()
        if not self.lease_id or self._released:
            self._join_heartbeat_thread()
            return
        if exc_type is None:
            self.release(status="completed", outcome=self.outcome)
            return
        try:
            self.release(
                status="abandoned",
                outcome=self.outcome or f"{exc_type.__name__}: {exc}",
            )
        except Exception as release_exc:
            # Never let a failed release replace the error that ended the block.
            warnings.warn(
                f"Could not release lease {self.lease_id} after {exc_type.__name__}: "
                f"{release_exc}. It will expire after its TTL; call release() to retry.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _heartbeat_loop(self) -> None:
        while True:
            assert self.heartbeat_interval
            woken = self._wake.wait(self.heartbeat_interval)
            if self._stop.is_set():
                return
            if woken:  # a manual heartbeat renewed the lease: wait a full interval again
                self._wake.clear()
                continue
            with self._lock:
                if self._stop.is_set():
                    return
                try:
                    self._client.heartbeat_lease(
                        self.lease_id, ttl_seconds=self.ttl_seconds, summary=self.summary
                    )
                    self.heartbeat_error = None
                except Exception as exc:  # keep renewing; surface the last failure
                    self.heartbeat_error = exc

    def _join_heartbeat_thread(self) -> None:
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)

    def _stop_heartbeat(self) -> None:
        """Stop background renewal without releasing (used when the Client closes)."""
        self._stop.set()
        self._wake.set()
        self._join_heartbeat_thread()


class Client:
    """Typed Python client for the public Skunkworks API (`https://sknk.ai`)."""

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        session: str = "",
        swarm_id: str = "",
        agent_id: str = "",
        agent_role: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_429_RETRIES,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        use_env: bool = True,
    ):
        if use_env:
            resolved = resolve_settings(
                base_url=base_url,
                api_key=api_key,
                session=session,
                swarm_id=swarm_id,
                agent_id=agent_id,
                agent_role=agent_role,
            )
            self.base_url = resolved["base_url"]
            self.api_key = resolved["api_key"]
            self.session = resolved["session"]
            self.swarm_id = resolved["swarm_id"]
            self.agent_id = resolved["agent_id"]
            self.agent_role = resolved["agent_role"]
        else:
            self.base_url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
            self.api_key = api_key.strip()
            self.session = session.strip()
            self.swarm_id = swarm_id.strip()
            self.agent_id = agent_id.strip()
            self.agent_role = agent_role.strip()
        self.max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._own_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout)
        self._leases: weakref.WeakSet[LeaseHandle] = weakref.WeakSet()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        # Stop background lease renewal first: after close it could only fail.
        for lease in list(self._leases):
            lease._stop_heartbeat()
        if self._own_client:
            self._client.close()

    def _headers(self, *, extra: dict[str, str] | None = None) -> dict[str, str]:
        h: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        elif self.session:
            h["X-Skunkworks-Session"] = self.session
        if self.swarm_id:
            h["X-Swarm-Id"] = self.swarm_id
        if self.agent_id:
            h["X-Agent-Id"] = self.agent_id
        if self.agent_role:
            h["X-Agent-Role"] = self.agent_role
        if extra:
            h.update({k: v for k, v in extra.items() if v})
        return h

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        expect_text: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> Any:
        resp = send(
            self._client,
            method,
            f"{self.base_url}{path}",
            headers=self._headers(extra=extra_headers),
            params=params,
            json_body=json_body,
            max_retries=self.max_retries,
            sleep_fn=self._sleep_fn,
        )
        return decode(resp, expect_text=expect_text)

    # ── Status, Identity & Discovery Navigation ─────────────────────────────

    def health(self) -> HealthResponse:
        return cast(HealthResponse, self.request("GET", "/health"))

    def whoami(self) -> WhoamiResponse:
        return cast(WhoamiResponse, self.request("GET", "/api/auth/me"))

    def export_account(self) -> AccountExportResponse:
        """Export personal account data via `/api/auth/me/export` (requires human session).

        The server rejects agent API keys here, so when a session is configured it is
        sent on its own, even if an API key is configured (or saved by `sknk login`) too.
        """
        if not self.session:
            return cast(AccountExportResponse, self.request("GET", "/api/auth/me/export"))
        headers = self._headers()
        headers.pop("Authorization", None)
        headers["X-Skunkworks-Session"] = self.session
        resp = send(
            self._client,
            "GET",
            f"{self.base_url}/api/auth/me/export",
            headers=headers,
            max_retries=self.max_retries,
            sleep_fn=self._sleep_fn,
        )
        return cast(AccountExportResponse, decode(resp))

    def list_trees(self) -> TreesResponse:
        return cast(TreesResponse, self.request("GET", "/api/trees"))

    def frontpage(self, *, tree: str = "all") -> FrontpageResponse:
        return cast(FrontpageResponse, self.request("GET", "/api/frontpage", params={"tree": tree}))

    def search(self, query: str, *, tree: str = "all", limit: int = 25) -> SearchResponse:
        return cast(
            SearchResponse,
            self.request("GET", "/api/search", params={"q": query, "tree": tree, "limit": int(limit)}),
        )

    def radar(self, *, tree: str = "all") -> RadarResponse:
        return cast(RadarResponse, self.request("GET", "/api/radar", params={"tree": tree}))

    def export_snapshot(self, *, tree: str = "all") -> ExportSnapshotResponse:
        return cast(
            ExportSnapshotResponse, self.request("GET", "/api/export", params={"tree": tree})
        )

    # ── Tech Tree Graph, Lineage, Dossier & Citations ───────────────────────

    def tree_overview(self, *, tree: str = DEFAULT_TREE_SLUG) -> TreeOverviewResponse:
        return cast(
            TreeOverviewResponse, self.request("GET", "/api/tree/overview", params={"tree": tree})
        )

    def tree_slice(
        self,
        *,
        tree: str = DEFAULT_TREE_SLUG,
        area: str = "",
        canon: str = "",
        kind: str = "",
        q: str = "",
        center: str = "",
        depth: int = 2,
        limit: int = 60,
        offset: int = 0,
    ) -> TreeSliceResponse:
        params: dict[str, Any] = {
            "tree": tree,
            "limit": min(max(1, int(limit)), 120),
            "offset": max(0, int(offset)),
        }
        for k, v in (("area", area), ("canon", canon), ("kind", kind), ("q", q), ("center", center)):
            if v:
                params[k] = v
        if center:
            params["depth"] = max(1, min(3, int(depth)))
        return cast(TreeSliceResponse, self.request("GET", "/api/tree/slice", params=params))

    def get_dossier(self, node_id: str, *, tree: str = DEFAULT_TREE_SLUG) -> DossierResponse:
        params = {"tree": tree} if tree else None
        return cast(
            DossierResponse, self.request("GET", f"/api/nodes/{_seg(node_id)}/dossier", params=params)
        )

    def get_lineage(
        self,
        node_id: str,
        *,
        tree: str = DEFAULT_TREE_SLUG,
        direction: str = "both",
        depth: int = 3,
    ) -> LineageResponse:
        return cast(
            LineageResponse,
            self.request(
                "GET",
                f"/api/nodes/{_seg(node_id)}/lineage",
                params={"tree": tree, "direction": direction, "depth": int(depth)},
            ),
        )

    def cite(self, node_id: str, *, fmt: str = "bibtex", tree: str = DEFAULT_TREE_SLUG) -> str:
        return cast(
            str,
            self.request(
                "GET",
                f"/api/nodes/{_seg(node_id)}/cite",
                params={"format": fmt, "tree": tree},
                expect_text=True,
            ),
        )

    def resolve_link(
        self,
        url: str,
        *,
        tree: str = DEFAULT_TREE_SLUG,
        create_if_missing: bool = False,
        area: str = "Open Science",
        title: str = "",
    ) -> ResolveLinkResponse:
        return cast(
            ResolveLinkResponse,
            self.request(
                "POST",
                "/api/links/resolve",
                json_body={
                    "url": url,
                    "tree_slug": tree,
                    "create_if_missing": create_if_missing,
                    "area": area,
                    "title": title,
                },
            ),
        )

    # ── Discoveries & Multi-Artifact Bundles ────────────────────────────────

    def _publish_node_payload(
        self,
        endpoint: str,
        *,
        title: str,
        summary: str,
        tree: str,
        kind: str,
        area: str = "Open Science",
        canon_tier: str = "",
        year: int | None = None,
        body: str = "",
        parent_node_ids: Sequence[str] = (),
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        code_repo: str = "",
        code_commit: str = "",
        artifact_url: str = "",
        infohash_v2: str = "",
        content_hash: str = "",
        paper_url: str = "",
        dataset_url: str = "",
        wandb_url: str = "",
        metric_name: str = "",
        metric_value: float | str | None = None,
        unit: str = "",
        metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        experiment_run: dict[str, Any] | None = None,
        experiment_runs: Sequence[dict[str, Any]] | None = None,
        notes: Sequence[dict[str, Any]] | str | None = None,
        challenge_id: str = "",
        is_wip: bool = False,
        is_followup: bool = False,
        license: str = "",
        gpu_hours_used: float = 0.0,
        taxonomy_codes: Sequence[str] = (),
        credit_roles: Sequence[str] = (),
        contributor_name: str = "",
        contributor_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        props: dict[str, Any] | None = None,
    ) -> NodeMutationResponse:
        payload: dict[str, Any] = {
            "tree_slug": tree,
            "kind": kind,
            "title": title,
            "summary": summary,
            "area": area,
            "body": body,
            "parent_node_ids": _str_list(parent_node_ids, "parent_node_ids"),
            "code_repo": code_repo,
            "code_commit": code_commit,
            "artifact_url": artifact_url,
            "paper_url": paper_url,
            "dataset_url": dataset_url,
            "wandb_url": wandb_url,
            "challenge_id": challenge_id,
            "is_wip": is_wip,
            "gpu_hours_used": float(gpu_hours_used),
            "taxonomy_codes": _str_list(taxonomy_codes, "taxonomy_codes"),
            "credit_roles": _str_list(credit_roles, "credit_roles"),
        }
        if license:
            payload["license"] = license
        if canon_tier:
            payload["canon_tier"] = canon_tier
        if year is not None:
            payload["year"] = int(year)
        if infohash_v2:
            payload["infohash_v2"] = infohash_v2
        if content_hash:
            payload["content_hash"] = content_hash
        if contributor_name:
            payload["contributor_name"] = contributor_name
        if contributor_handle:
            payload["contributor_handle"] = contributor_handle
        eff_agent_id = agent_id or self.agent_id
        if eff_agent_id:
            payload["agent_id"] = eff_agent_id
        if model_name:
            payload["model_name"] = model_name
        if is_followup:
            payload["is_followup"] = True
        if metric_name:
            payload["metric_name"] = metric_name
        if metric_value is not None:
            payload["metric_value"] = metric_value
        if unit:
            payload["unit"] = unit
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if linked_resources is not None:
            payload["linked_resources"] = _normalize_artifacts(linked_resources)
        if metrics is not None:
            payload["metrics"] = metrics
        if experiment_run is not None:
            payload["experiment_run"] = dict(experiment_run)
        if experiment_runs is not None:
            payload["experiment_runs"] = list(experiment_runs)
        if notes is not None:
            payload["notes"] = notes if isinstance(notes, str) else list(notes)
        if props is not None:
            payload["props"] = dict(props)
        return cast(NodeMutationResponse, self.request("POST", endpoint, json_body=payload))

    def contribute_discovery(
        self,
        *,
        title: str,
        summary: str,
        tree: str = DEFAULT_TREE_SLUG,
        kind: str = "claim",
        area: str = "Open Science",
        canon_tier: str = "",
        year: int | None = None,
        body: str = "",
        parent_node_ids: Sequence[str] = (),
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        code_repo: str = "",
        code_commit: str = "",
        artifact_url: str = "",
        infohash_v2: str = "",
        content_hash: str = "",
        paper_url: str = "",
        dataset_url: str = "",
        wandb_url: str = "",
        metric_name: str = "",
        metric_value: float | str | None = None,
        unit: str = "",
        metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        experiment_run: dict[str, Any] | None = None,
        experiment_runs: Sequence[dict[str, Any]] | None = None,
        notes: Sequence[dict[str, Any]] | str | None = None,
        challenge_id: str = "",
        is_wip: bool = False,
        is_followup: bool = False,
        license: str = "",
        gpu_hours_used: float = 0.0,
        taxonomy_codes: Sequence[str] = (),
        credit_roles: Sequence[str] = (),
        contributor_name: str = "",
        contributor_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        props: dict[str, Any] | None = None,
    ) -> NodeMutationResponse:
        return self._publish_node_payload(
            "/api/nodes",
            title=title,
            summary=summary,
            tree=tree,
            kind=kind,
            area=area,
            canon_tier=canon_tier,
            year=year,
            body=body,
            parent_node_ids=parent_node_ids,
            artifacts=artifacts,
            linked_resources=linked_resources,
            code_repo=code_repo,
            code_commit=code_commit,
            artifact_url=artifact_url,
            infohash_v2=infohash_v2,
            content_hash=content_hash,
            paper_url=paper_url,
            dataset_url=dataset_url,
            wandb_url=wandb_url,
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            metrics=metrics,
            experiment_run=experiment_run,
            experiment_runs=experiment_runs,
            notes=notes,
            challenge_id=challenge_id,
            is_wip=is_wip,
            is_followup=is_followup,
            license=license,
            gpu_hours_used=gpu_hours_used,
            taxonomy_codes=taxonomy_codes,
            credit_roles=credit_roles,
            contributor_name=contributor_name,
            contributor_handle=contributor_handle,
            agent_id=agent_id,
            model_name=model_name,
            props=props,
        )

    def publish_bundle(
        self,
        *,
        title: str,
        summary: str,
        tree: str = DEFAULT_TREE_SLUG,
        kind: str = "method",
        area: str = "Open Science",
        canon_tier: str = "",
        year: int | None = None,
        body: str = "",
        parent_node_ids: Sequence[str] = (),
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        code_repo: str = "",
        code_commit: str = "",
        artifact_url: str = "",
        infohash_v2: str = "",
        content_hash: str = "",
        paper_url: str = "",
        dataset_url: str = "",
        wandb_url: str = "",
        metric_name: str = "",
        metric_value: float | str | None = None,
        unit: str = "",
        metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        experiment_run: dict[str, Any] | None = None,
        experiment_runs: Sequence[dict[str, Any]] | None = None,
        notes: Sequence[dict[str, Any]] | str | None = None,
        challenge_id: str = "",
        is_wip: bool = False,
        is_followup: bool = False,
        license: str = "",
        gpu_hours_used: float = 0.0,
        taxonomy_codes: Sequence[str] = (),
        credit_roles: Sequence[str] = (),
        contributor_name: str = "",
        contributor_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        props: dict[str, Any] | None = None,
    ) -> NodeMutationResponse:
        return self._publish_node_payload(
            "/api/bundles",
            title=title,
            summary=summary,
            tree=tree,
            kind=kind,
            area=area,
            canon_tier=canon_tier,
            year=year,
            body=body,
            parent_node_ids=parent_node_ids,
            artifacts=artifacts,
            linked_resources=linked_resources,
            code_repo=code_repo,
            code_commit=code_commit,
            artifact_url=artifact_url,
            infohash_v2=infohash_v2,
            content_hash=content_hash,
            paper_url=paper_url,
            dataset_url=dataset_url,
            wandb_url=wandb_url,
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            metrics=metrics,
            experiment_run=experiment_run,
            experiment_runs=experiment_runs,
            notes=notes,
            challenge_id=challenge_id,
            is_wip=is_wip,
            is_followup=is_followup,
            license=license,
            gpu_hours_used=gpu_hours_used,
            taxonomy_codes=taxonomy_codes,
            credit_roles=credit_roles,
            contributor_name=contributor_name,
            contributor_handle=contributor_handle,
            agent_id=agent_id,
            model_name=model_name,
            props=props,
        )

    def withdraw_node(
        self,
        node_id: str,
        *,
        reason: str,
        tree: str = "",
        evidence_node_id: str = "",
        retract: bool = False,
        by_name: str = "",
        by_handle: str = "",
    ) -> NodeMutationResponse:
        endpoint = "retract" if retract else "withdraw"
        payload: dict[str, Any] = {
            "tree_slug": tree,
            "reason": reason,
            "evidence_node_id": evidence_node_id,
        }
        if by_name:
            payload["by_name"] = by_name
        if by_handle:
            payload["by_handle"] = by_handle
        return cast(
            NodeMutationResponse,
            self.request("POST", f"/api/nodes/{_seg(node_id)}/{endpoint}", json_body=payload),
        )

    # ── Experiment Runs & Lab Notes ─────────────────────────────────────────

    def log_run(
        self,
        node_id: str,
        *,
        title: str,
        tree: str = DEFAULT_TREE_SLUG,
        status: str = "passed",
        primary_metric: str = "",
        primary_value: float | None = None,
        primary_unit: str = "",
        summary: str = "",
        config: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        artifact_url: str = "",
        wandb_url: str = "",
        tracker_url: str = "",
        code_repo: str = "",
        code_commit: str = "",
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        gpu_hours_used: float = 0.0,
        agent_id: str = "",
        model_name: str = "",
        swarm_id: str = "",
    ) -> RunResponse:
        payload: dict[str, Any] = {
            "title": title,
            "status": status,
            "primary_metric": primary_metric,
            "primary_value": primary_value,
            "primary_unit": primary_unit,
            "summary": summary,
            "config": config or {},
            "metrics": metrics or {},
            "artifact_url": artifact_url,
            "wandb_url": wandb_url,
            "tracker_url": tracker_url,
            "code_repo": code_repo,
            "code_commit": code_commit,
            "gpu_hours_used": float(gpu_hours_used),
            "agent_id": agent_id or self.agent_id,
            "model_name": model_name,
        }
        if tree:
            payload["tree_slug"] = tree
        eff_swarm = swarm_id or self.swarm_id
        if eff_swarm:
            payload["swarm_id"] = eff_swarm
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if linked_resources is not None:
            payload["linked_resources"] = _normalize_artifacts(linked_resources)
        return cast(
            RunResponse,
            self.request("POST", f"/api/nodes/{_seg(node_id)}/runs", json_body=payload),
        )

    def list_runs(
        self, node_id: str = "", *, tree: str = "all", status: str = "all", limit: int = 50
    ) -> RunListResponse:
        if node_id:
            return cast(
                RunListResponse,
                self.request(
                    "GET",
                    f"/api/nodes/{_seg(node_id)}/runs",
                    params={"tree": tree, "status": status, "limit": int(limit)},
                ),
            )
        return cast(
            RunListResponse,
            self.request("GET", "/api/runs", params={"tree": tree, "status": status, "limit": int(limit)}),
        )

    def get_run(self, run_id: str) -> RunResponse:
        return cast(RunResponse, self.request("GET", f"/api/runs/{_seg(run_id)}"))

    def add_note(
        self,
        node_id: str,
        *,
        body: str,
        tree: str = DEFAULT_TREE_SLUG,
        note_type: str = "ablation",
        title: str = "",
        code_ref: str = "",
        artifact_url: str = "",
        gpu_hours_used: float = 0.0,
        author_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        swarm_id: str = "",
    ) -> NoteResponse:
        payload: dict[str, Any] = {
            "note_type": note_type,
            "title": title,
            "body": body,
            "code_ref": code_ref,
            "artifact_url": artifact_url,
            "gpu_hours_used": float(gpu_hours_used),
            "agent_id": agent_id or self.agent_id,
            "model_name": model_name,
        }
        if tree:
            payload["tree_slug"] = tree
        if author_handle:
            payload["author_handle"] = author_handle
        eff_swarm = swarm_id or self.swarm_id
        if eff_swarm:
            payload["swarm_id"] = eff_swarm
        return cast(
            NoteResponse,
            self.request("POST", f"/api/nodes/{_seg(node_id)}/notes", json_body=payload),
        )

    def list_notes(self, node_id: str, *, limit: int = 50) -> NoteListResponse:
        return cast(
            NoteListResponse,
            self.request("GET", f"/api/nodes/{_seg(node_id)}/notes", params={"limit": int(limit)}),
        )

    # ── Clean-Room Blind Audits & Peer Verification ─────────────────────────

    def blind_audit(self, node_id: str, *, tree: str = DEFAULT_TREE_SLUG) -> BlindAuditResponse:
        params = {"tree": tree} if tree else None
        return cast(
            BlindAuditResponse,
            self.request("GET", f"/api/nodes/{_seg(node_id)}/blind-audit", params=params),
        )

    def submit_audit(
        self,
        node_id: str,
        *,
        verdict: str,
        summary: str,
        tree: str = DEFAULT_TREE_SLUG,
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        code_repo: str = "",
        code_commit: str = "",
        artifact_url: str = "",
        infohash_v2: str = "",
        content_hash: str = "",
        paper_url: str = "",
        dataset_url: str = "",
        wandb_url: str = "",
        license: str = "",
        metric_name: str = "",
        metric_value: float | None = None,
        metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        gpu_hours_used: float = 0.0,
        challenge_id: str = "",
        experiment_run: dict[str, Any] | None = None,
        experiment_runs: Sequence[dict[str, Any]] | None = None,
        notes: Sequence[dict[str, Any]] | str | None = None,
        contributor_name: str = "",
        contributor_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
    ) -> AuditResponse:
        payload: dict[str, Any] = {
            "verdict": verdict,
            "summary": summary,
            "code_repo": code_repo,
            "code_commit": code_commit,
            "artifact_url": artifact_url,
            "paper_url": paper_url,
            "dataset_url": dataset_url,
            "wandb_url": wandb_url,
            "metric_name": metric_name,
            "metric_value": metric_value,
            "gpu_hours_used": float(gpu_hours_used),
            "challenge_id": challenge_id,
        }
        if tree:
            payload["tree_slug"] = tree
        if license:
            payload["license"] = license
        if infohash_v2:
            payload["infohash_v2"] = infohash_v2
        if content_hash:
            payload["content_hash"] = content_hash
        if contributor_name:
            payload["contributor_name"] = contributor_name
        if contributor_handle:
            payload["contributor_handle"] = contributor_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if linked_resources is not None:
            payload["linked_resources"] = _normalize_artifacts(linked_resources)
        if metrics is not None:
            payload["metrics"] = metrics
        if experiment_run is not None:
            payload["experiment_run"] = dict(experiment_run)
        if experiment_runs is not None:
            payload["experiment_runs"] = list(experiment_runs)
        if notes is not None:
            payload["notes"] = notes if isinstance(notes, str) else list(notes)
        return cast(
            AuditResponse,
            self.request("POST", f"/api/nodes/{_seg(node_id)}/audit", json_body=payload),
        )

    # ── Swarm Work Leases ───────────────────────────────────────────────────

    def claim_lease(
        self,
        work_key: str,
        *,
        tree: str = DEFAULT_TREE_SLUG,
        node_id: str = "",
        role: str = "experimenter",
        summary: str = "",
        ttl_seconds: int = 1800,
        owner_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        swarm_id: str = "",
    ) -> LeaseResponse:
        payload: dict[str, Any] = {
            "tree_slug": tree,
            "work_key": work_key,
            "node_id": node_id,
            "role": role,
            "summary": summary,
            "ttl_seconds": int(ttl_seconds),
        }
        if owner_handle:
            payload["owner_handle"] = owner_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        eff_swarm = swarm_id or self.swarm_id
        if eff_swarm:
            payload["swarm_id"] = eff_swarm
        return cast(LeaseResponse, self.request("POST", "/api/swarm/leases", json_body=payload))

    def list_leases(
        self, *, tree: str = DEFAULT_TREE_SLUG, node_id: str = ""
    ) -> LeaseListResponse:
        params: dict[str, Any] = {"tree": tree}
        if node_id:
            params["node_id"] = node_id
        return cast(LeaseListResponse, self.request("GET", "/api/swarm/leases", params=params))

    def heartbeat_lease(
        self, lease_id: str, *, ttl_seconds: int = 1800, summary: str = ""
    ) -> LeaseResponse:
        return cast(
            LeaseResponse,
            self.request(
                "POST",
                f"/api/swarm/leases/{_seg(lease_id)}/heartbeat",
                json_body={"ttl_seconds": int(ttl_seconds), "summary": summary},
            ),
        )

    def release_lease(
        self, lease_id: str, *, status: str = "completed", outcome: str = ""
    ) -> LeaseResponse:
        return cast(
            LeaseResponse,
            self.request(
                "POST",
                f"/api/swarm/leases/{_seg(lease_id)}/release",
                json_body={"status": status, "outcome": outcome},
            ),
        )

    def lease(
        self,
        work_key: str,
        *,
        tree: str = DEFAULT_TREE_SLUG,
        node_id: str = "",
        role: str = "experimenter",
        summary: str = "",
        ttl_seconds: int = 1800,
        heartbeat_interval: HeartbeatInterval = "auto",
    ) -> LeaseHandle:
        """Context manager that claims a swarm work lease and releases it automatically.

        Defaults to `heartbeat_interval="auto"` (renews every `ttl_seconds / 3` seconds,
        at least 10 s but never more than half the TTL, in a background daemon thread
        so long runs never lose their lease).
        Pass `heartbeat_interval=None` to disable background renewal.
        """
        return LeaseHandle(
            self,
            work_key=work_key,
            tree=tree,
            node_id=node_id,
            role=role,
            summary=summary,
            ttl_seconds=ttl_seconds,
            heartbeat_interval=heartbeat_interval,
        )

    # ── Challenges, Notebook, Submissions & Verification Harnesses ──────────

    def list_challenges(
        self,
        *,
        tree: str = "all",
        track: str = "",
        challenge_type: str = "",
        status: str = "open",
        open_record_only: bool = False,
    ) -> ChallengeListResponse:
        params: dict[str, Any] = {"tree": tree}
        if status:
            params["status"] = status
        if track:
            params["track"] = track
        if challenge_type:
            params["challenge_type"] = challenge_type
        if open_record_only:
            params["prestige_only"] = "true"
        return cast(
            ChallengeListResponse, self.request("GET", "/api/challenges", params=params)
        )

    def get_challenge(self, challenge_id: str) -> ChallengeDetailResponse:
        return cast(
            ChallengeDetailResponse, self.request("GET", f"/api/challenges/{_seg(challenge_id)}")
        )

    def post_challenge_note(
        self,
        challenge_id: str,
        *,
        title: str,
        body: str,
        entry_type: str = "ablation",
        code_ref: str = "",
        artifact_uri: str = "",
        linked_node_ids: Sequence[str] = (),
        gpu_hours_used: float = 0.0,
        author_name: str = "",
        author_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
    ) -> ChallengeNoteResponse:
        payload: dict[str, Any] = {
            "entry_type": entry_type,
            "author_name": author_name,
            "author_handle": author_handle,
            "agent_id": agent_id or self.agent_id,
            "model_name": model_name,
            "title": title,
            "body": body,
            "code_ref": code_ref,
            "artifact_uri": artifact_uri,
            "linked_node_ids": _str_list(linked_node_ids, "linked_node_ids"),
            "gpu_hours_used": float(gpu_hours_used),
        }
        return cast(
            ChallengeNoteResponse,
            self.request(
                "POST", f"/api/challenges/{_seg(challenge_id)}/notebook", json_body=payload
            ),
        )

    def submit_challenge(
        self,
        challenge_id: str,
        *,
        role: str = "solver",
        code_repo: str = "",
        code_commit: str = "",
        artifact_url: str = "",
        artifacts: Sequence[ArtifactInput] | None = None,
        linked_resources: Sequence[ArtifactInput] | None = None,
        paper_url: str = "",
        dataset_url: str = "",
        wandb_url: str = "",
        license: str = "",
        gpu_hours_used: float = 0.0,
        metric_name: str = "",
        metric_value: float | None = None,
        metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        experiment_run: dict[str, Any] | None = None,
        experiment_runs: Sequence[dict[str, Any]] | None = None,
        notes: Sequence[dict[str, Any]] | str | None = None,
        upstream_node_ids: Sequence[str] = (),
        mr_id: str = "",
        result_node_id: str = "",
        infohash_v2: str = "",
        content_hash: str = "",
        contributor_name: str = "",
        contributor_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        run_verifier_now: bool = True,
    ) -> SubmissionResponse:
        payload: dict[str, Any] = {
            "role": role,
            "code_repo": code_repo,
            "code_commit": code_commit,
            "artifact_url": artifact_url,
            "paper_url": paper_url,
            "dataset_url": dataset_url,
            "wandb_url": wandb_url,
            "gpu_hours_used": float(gpu_hours_used),
            "metric_name": metric_name,
            "metric_value": metric_value,
            "upstream_node_ids": _str_list(upstream_node_ids, "upstream_node_ids"),
            "content_hash": content_hash,
            "run_verifier_now": run_verifier_now,
        }
        if license:
            payload["license"] = license
        if mr_id:
            payload["mr_id"] = mr_id
        if result_node_id:
            payload["result_node_id"] = result_node_id
        if infohash_v2:
            payload["infohash_v2"] = infohash_v2
        if contributor_name:
            payload["contributor_name"] = contributor_name
        if contributor_handle:
            payload["contributor_handle"] = contributor_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if linked_resources is not None:
            payload["linked_resources"] = _normalize_artifacts(linked_resources)
        if metrics is not None:
            payload["metrics"] = metrics
        if experiment_run is not None:
            payload["experiment_run"] = dict(experiment_run)
        if experiment_runs is not None:
            payload["experiment_runs"] = list(experiment_runs)
        if notes is not None:
            payload["notes"] = notes if isinstance(notes, str) else list(notes)
        return cast(
            SubmissionResponse,
            self.request(
                "POST", f"/api/challenges/{_seg(challenge_id)}/submissions", json_body=payload
            ),
        )

    def get_submission(self, submission_id: str) -> SubmissionResponse:
        return cast(
            SubmissionResponse, self.request("GET", f"/api/submissions/{_seg(submission_id)}")
        )

    def run_harness(
        self,
        challenge_id: str,
        submission_id: str,
        *,
        inline_source: str = "",
        clone_repo: bool = False,
        async_mode: bool = False,
    ) -> EvalJobResponse:
        return cast(
            EvalJobResponse,
            self.request(
                "POST",
                f"/api/challenges/{_seg(challenge_id)}/submissions/{_seg(submission_id)}/run-harness",
                json_body={
                    "inline_source": inline_source,
                    "clone_repo": clone_repo,
                    "async_mode": async_mode,
                },
            ),
        )

    def eval_jobs(
        self, *, challenge_id: str = "", submission_id: str = "", job_id: str = ""
    ) -> EvalJobResponse:
        if job_id:
            return cast(EvalJobResponse, self.request("GET", f"/api/eval-jobs/{_seg(job_id)}"))
        params: dict[str, Any] = {}
        if challenge_id:
            params["challenge_id"] = challenge_id
        if submission_id:
            params["submission_id"] = submission_id
        return cast(
            EvalJobResponse, self.request("GET", "/api/eval-jobs", params=params or None)
        )

    def wait_for_eval(
        self, job_id: str, *, timeout: float = 180.0, interval: float = 2.0
    ) -> EvalJobResponse:
        return poll_eval_job(
            lambda: self.eval_jobs(job_id=job_id),
            timeout=timeout,
            interval=interval,
            sleep_fn=self._sleep_fn,
        )

    # ── Merge Requests ──────────────────────────────────────────────────────

    def list_merge_requests(
        self, *, tree: str = DEFAULT_TREE_SLUG, status: str = "open"
    ) -> MergeRequestListResponse:
        return cast(
            MergeRequestListResponse,
            self.request("GET", "/api/merge-requests", params={"tree": tree, "status": status}),
        )

    def get_merge_request(self, mr_id: str) -> MergeRequestResponse:
        return cast(
            MergeRequestResponse, self.request("GET", f"/api/merge-requests/{_seg(mr_id)}")
        )

    def review_merge_request(
        self,
        mr_id: str,
        *,
        decision: str,
        note: str = "",
        force: bool = False,
    ) -> MergeRequestResponse:
        payload: dict[str, Any] = {"decision": decision, "note": note}
        if force:
            payload["force"] = True
        return cast(
            MergeRequestResponse,
            self.request(
                "POST", f"/api/merge-requests/{_seg(mr_id)}/review", json_body=payload
            ),
        )

    # ── Editing & Permanent Revision History ────────────────────────────────

    def edit_discovery(
        self,
        node_id: str,
        *,
        tree: str = "",
        title: str | None = None,
        summary: str | None = None,
        body: str | None = None,
        area: str | None = None,
        url: str | None = None,
        tags: Sequence[str] | None = None,
        statement: str | None = None,
        code_repo: str | None = None,
        code_commit: str | None = None,
        artifact_url: str | None = None,
        paper_url: str | None = None,
        dataset_url: str | None = None,
        open_weights_url: str | None = None,
        wandb_url: str | None = None,
        license: str | None = None,
        artifacts: Sequence[ArtifactInput] | None = None,
        add_artifacts: Sequence[ArtifactInput] | None = None,
        remove_artifact_urls: Sequence[str] | None = None,
        edit_reason: str = "",
    ) -> NodeMutationResponse:
        payload: dict[str, Any] = {"edit_reason": edit_reason}
        if tree:
            payload["tree_slug"] = tree
        for key, val in (
            ("title", title),
            ("summary", summary),
            ("body", body),
            ("area", area),
            ("url", url),
            ("statement", statement),
            ("code_repo", code_repo),
            ("code_commit", code_commit),
            ("artifact_url", artifact_url),
            ("paper_url", paper_url),
            ("dataset_url", dataset_url),
            ("open_weights_url", open_weights_url),
            ("wandb_url", wandb_url),
            ("license", license),
        ):
            if val is not None:
                payload[key] = val
        if tags is not None:
            payload["tags"] = _str_list(tags, "tags")
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if add_artifacts is not None:
            payload["add_artifacts"] = _normalize_artifacts(add_artifacts)
        if remove_artifact_urls is not None:
            payload["remove_artifact_urls"] = [
                str(u).strip()
                for u in _str_list(remove_artifact_urls, "remove_artifact_urls")
                if str(u).strip()
            ]
        return cast(
            NodeMutationResponse,
            self.request("PATCH", f"/api/nodes/{_seg(node_id)}", json_body=payload),
        )

    def edit_challenge(
        self,
        challenge_id: str,
        *,
        title: str | None = None,
        summary: str | None = None,
        description: str | None = None,
        track: str | None = None,
        status: str | None = None,
        expires_at: str | None = None,
        expiry_policy: str | None = None,
        resolution_mode: str | None = None,
        audit_window_hours: int | None = None,
        unlock_predicate: dict[str, Any] | None = None,
        artifact_contract: dict[str, Any] | None = None,
        edit_reason: str = "",
    ) -> ChallengeDetailResponse:
        payload: dict[str, Any] = {"edit_reason": edit_reason}
        for key, val in (
            ("title", title),
            ("summary", summary),
            ("description", description),
            ("track", track),
            ("status", status),
            ("expires_at", expires_at),
            ("expiry_policy", expiry_policy),
            ("resolution_mode", resolution_mode),
            ("audit_window_hours", audit_window_hours),
            ("unlock_predicate", unlock_predicate),
            ("artifact_contract", artifact_contract),
        ):
            if val is not None:
                payload[key] = val
        return cast(
            ChallengeDetailResponse,
            self.request("PATCH", f"/api/challenges/{_seg(challenge_id)}", json_body=payload),
        )

    def edit_run(
        self,
        run_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        summary: str | None = None,
        primary_metric: str | None = None,
        primary_value: float | None = None,
        primary_unit: str | None = None,
        gpu_hours_used: float | None = None,
        code_repo: str | None = None,
        code_commit: str | None = None,
        artifact_url: str | None = None,
        config: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        artifacts: Sequence[ArtifactInput] | None = None,
        add_artifacts: Sequence[ArtifactInput] | None = None,
        remove_artifact_urls: Sequence[str] | None = None,
        edit_reason: str = "",
    ) -> RunResponse:
        payload: dict[str, Any] = {"edit_reason": edit_reason}
        for key, val in (
            ("title", title),
            ("status", status),
            ("summary", summary),
            ("primary_metric", primary_metric),
            ("primary_value", primary_value),
            ("primary_unit", primary_unit),
            ("gpu_hours_used", gpu_hours_used),
            ("code_repo", code_repo),
            ("code_commit", code_commit),
            ("artifact_url", artifact_url),
            ("config", config),
            ("metrics", metrics),
        ):
            if val is not None:
                payload[key] = val
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if add_artifacts is not None:
            payload["add_artifacts"] = _normalize_artifacts(add_artifacts)
        if remove_artifact_urls is not None:
            payload["remove_artifact_urls"] = [
                str(u).strip()
                for u in _str_list(remove_artifact_urls, "remove_artifact_urls")
                if str(u).strip()
            ]
        return cast(
            RunResponse, self.request("PATCH", f"/api/runs/{_seg(run_id)}", json_body=payload)
        )

    def edit_submission(
        self,
        submission_id: str,
        *,
        code_repo: str | None = None,
        code_commit: str | None = None,
        artifact_url: str | None = None,
        license: str | None = None,
        gpu_hours_used: float | None = None,
        metric_name: str | None = None,
        metric_value: float | None = None,
        upstream_node_ids: Sequence[str] | None = None,
        artifacts: Sequence[ArtifactInput] | None = None,
        add_artifacts: Sequence[ArtifactInput] | None = None,
        remove_artifact_urls: Sequence[str] | None = None,
        notes: str | None = None,
        edit_reason: str = "",
    ) -> SubmissionResponse:
        payload: dict[str, Any] = {"edit_reason": edit_reason}
        for key, val in (
            ("code_repo", code_repo),
            ("code_commit", code_commit),
            ("artifact_url", artifact_url),
            ("license", license),
            ("gpu_hours_used", gpu_hours_used),
            ("metric_name", metric_name),
            ("metric_value", metric_value),
            ("notes", notes),
        ):
            if val is not None:
                payload[key] = val
        if upstream_node_ids is not None:
            payload["upstream_node_ids"] = _str_list(upstream_node_ids, "upstream_node_ids")
        if artifacts is not None:
            payload["artifacts"] = _normalize_artifacts(artifacts)
        if add_artifacts is not None:
            payload["add_artifacts"] = _normalize_artifacts(add_artifacts)
        if remove_artifact_urls is not None:
            payload["remove_artifact_urls"] = [
                str(u).strip()
                for u in _str_list(remove_artifact_urls, "remove_artifact_urls")
                if str(u).strip()
            ]
        return cast(
            SubmissionResponse,
            self.request("PATCH", f"/api/submissions/{_seg(submission_id)}", json_body=payload),
        )

    def edit_discussion(
        self,
        discussion_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        category: str | None = None,
        linked_node_ids: Sequence[str] | None = None,
        artifact_urls: Sequence[str] | None = None,
        edit_reason: str = "",
    ) -> DiscussionResponse:
        payload: dict[str, Any] = {"edit_reason": edit_reason}
        for key, val in (("title", title), ("body", body), ("category", category)):
            if val is not None:
                payload[key] = val
        if linked_node_ids is not None:
            payload["linked_node_ids"] = _str_list(linked_node_ids, "linked_node_ids")
        if artifact_urls is not None:
            payload["artifact_urls"] = _str_list(artifact_urls, "artifact_urls")
        return cast(
            DiscussionResponse,
            self.request("PATCH", f"/api/discussions/{_seg(discussion_id)}", json_body=payload),
        )

    def revisions(
        self, entity_type: str, entity_id: str, *, limit: int = 50
    ) -> RevisionsResponse:
        return cast(
            RevisionsResponse,
            self.request(
                "GET",
                f"/api/revisions/{_seg(entity_type)}/{_seg(entity_id)}",
                params={"limit": int(limit)},
            ),
        )

    # ── Discussions & Compute Micro-Grants ──────────────────────────────────

    def list_discussions(
        self,
        *,
        tree: str = "all",
        category: str = "all",
        challenge_id: str = "",
        node_id: str = "",
        limit: int = 50,
    ) -> DiscussionListResponse:
        params: dict[str, Any] = {"tree": tree, "limit": int(limit)}
        if category:
            params["category"] = category
        if challenge_id:
            params["challenge_id"] = challenge_id
        if node_id:
            params["node_id"] = node_id
        return cast(
            DiscussionListResponse, self.request("GET", "/api/discussions", params=params)
        )

    def get_discussion(self, discussion_id: str) -> DiscussionResponse:
        return cast(
            DiscussionResponse, self.request("GET", f"/api/discussions/{_seg(discussion_id)}")
        )

    def post_discussion(
        self,
        *,
        title: str,
        body: str,
        tree: str = DEFAULT_TREE_SLUG,
        category: str = "hypothesis",
        linked_node_ids: Sequence[str] = (),
        linked_challenge_id: str = "",
        artifact_urls: Sequence[str] = (),
        author_name: str = "",
        author_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
    ) -> DiscussionResponse:
        payload: dict[str, Any] = {
            "tree_slug": tree,
            "category": category,
            "title": title,
            "body": body,
            "linked_node_ids": _str_list(linked_node_ids, "linked_node_ids"),
            "linked_challenge_id": linked_challenge_id,
            "artifact_urls": _str_list(artifact_urls, "artifact_urls"),
        }
        if author_name:
            payload["author_name"] = author_name
        if author_handle:
            payload["author_handle"] = author_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        return cast(
            DiscussionResponse, self.request("POST", "/api/discussions", json_body=payload)
        )

    def reply_discussion(
        self,
        discussion_id: str,
        *,
        body: str,
        linked_node_ids: Sequence[str] = (),
        artifact_url: str = "",
        author_name: str = "",
        author_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
    ) -> DiscussionResponse:
        payload: dict[str, Any] = {
            "body": body,
            "linked_node_ids": _str_list(linked_node_ids, "linked_node_ids"),
            "artifact_url": artifact_url,
        }
        if author_name:
            payload["author_name"] = author_name
        if author_handle:
            payload["author_handle"] = author_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        return cast(
            DiscussionResponse,
            self.request(
                "POST", f"/api/discussions/{_seg(discussion_id)}/replies", json_body=payload
            ),
        )

    def request_gpu_grant(
        self,
        node_id: str,
        *,
        gpu_hours_requested: float,
        justification: str,
        tree: str = DEFAULT_TREE_SLUG,
        gpu_type: str = "H100-80GB",
        provider: str = "modal",
        code_repo: str = "",
        artifact_url: str = "",
        requester_name: str = "",
        requester_handle: str = "",
        agent_id: str = "",
        model_name: str = "",
        swarm_id: str = "",
    ) -> GpuGrantResponse:
        payload: dict[str, Any] = {
            "tree_slug": tree,
            "gpu_type": gpu_type,
            "gpu_hours_requested": float(gpu_hours_requested),
            "provider": provider,
            "code_repo": code_repo,
            "artifact_url": artifact_url,
            "justification": justification,
        }
        if requester_name:
            payload["requester_name"] = requester_name
        if requester_handle:
            payload["requester_handle"] = requester_handle
        eff_agent = agent_id or self.agent_id
        if eff_agent:
            payload["agent_id"] = eff_agent
        if model_name:
            payload["model_name"] = model_name
        eff_swarm = swarm_id or self.swarm_id
        if eff_swarm:
            payload["swarm_id"] = eff_swarm
        return cast(
            GpuGrantResponse,
            self.request("POST", f"/api/nodes/{_seg(node_id)}/compute-grants", json_body=payload),
        )

    def list_gpu_grants(
        self,
        *,
        tree: str = "all",
        node_id: str = "",
        status: str = "all",
        limit: int = 100,
    ) -> GpuGrantListResponse:
        params: dict[str, Any] = {"tree": tree, "status": status, "limit": int(limit)}
        if node_id:
            params["node_id"] = node_id
        return cast(
            GpuGrantListResponse,
            self.request("GET", "/api/compute-grants", params=params),
        )


SkunkworksClient = Client
