"""Thin, moat-safe Skunkworks MCP Server (`sknk-mcp` / `skunkworks-mcp`).

Pure stateless HTTP client delegating all 37 tools through `sknk.Client`
against public `sknk.ai` endpoints — zero internal graph-engine, ACL, or
backend internals exposed.

Works over JSON-RPC 2.0 stdio or Hosted HTTP MCP (Antigravity, Hermes, Codex,
Cursor) with zero required third-party MCP SDK dependency (stdlib + httpx only).
Emits both backwards-compatible text `content` and MCP 2025-06-18
`structuredContent` for object tool results.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from typing import Any

import httpx

from . import __version__
from ._http import DEFAULT_TIMEOUT, MAX_429_RETRIES, send
from .client import Client
from .config import resolve_settings

SERVER_INFO = {
    "name": "skunkworks-mcp",
    "version": __version__,
}

# Tree slugs are deliberately not an enum: the API owns the list and answers an
# unknown slug with "Unknown domain tree '...'; available: ...", so a new tree
# works without a client release.
TREE_DESCRIPTION = "Tree slug, e.g. 'ai-ml' or 'formal-math'. An unknown slug is rejected with the list of valid ones."
TREE_FILTER_DESCRIPTION = "Tree slug to filter by (e.g. 'ai-ml', 'formal-math'), or 'all'."

ARTIFACT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "A scientific artifact (attach as many papers, repos, models, datasets, benchmarks, or W&B runs as needed — up to 24 per submission — with full per-artifact metadata).",
    "properties": {
        "url": {"type": "string", "description": "Canonical URL (arXiv, alphaXiv, OpenReview, DOI, GitHub, GitLab, Hugging Face, W&B, Zenodo, Kaggle, IPFS, HTTPS)."},
        "kind": {
            "type": "string",
            "enum": ["paper", "repo", "model", "dataset", "benchmark", "experiment", "artifact", "method"],
            "description": "Optional artifact kind override (auto-inferred from URL if omitted).",
        },
        "title": {"type": "string", "description": "Human-readable title of this specific paper, repo, checkpoint, or dataset."},
        "label": {"type": "string", "description": "Short tag/label (e.g. 'Primary Paper', 'Training Repo', '760M Checkpoint')."},
        "role": {"type": "string", "description": "Role in the research bundle (e.g. 'primary', 'baseline', 'companion_paper', 'eval_harness', 'training_code', 'checkpoint', 'ablation')."},
        "description": {"type": "string", "description": "Notes, scope, or provenance context specific to this artifact."},
        "commit_sha": {"type": "string", "description": "7–40 hex git commit SHA for pinned code repositories."},
        "revision": {"type": "string", "description": "Git tag, branch, Hugging Face revision, or preprint version (e.g. 'v2')."},
        "version": {"type": "string", "description": "Semantic version or checkpoint step (e.g. 'step-50000')."},
        "license": {"type": "string", "description": "OSI or open data license (e.g. 'MIT', 'Apache-2.0', 'CC-BY-4.0')."},
        "sha256": {"type": "string", "description": "Optional 64-hex SHA-256 checksum (with or without 'sha256:' prefix)."},
        "authors": {"type": "array", "items": {"type": "string"}, "description": "Optional original author names for attribution."},
        "metadata": {"type": "object", "description": "Arbitrary domain-specific metadata for this artifact (e.g. params, seed, hardware, split, benchmark)."},
    },
    "required": ["url"],
}

EXPERIMENT_RUN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "status": {"type": "string", "enum": ["passed", "negative", "failed", "running"], "default": "passed"},
        "primary_metric": {"type": "string"},
        "primary_value": {"type": "number"},
        "primary_unit": {"type": "string"},
        "config": {"type": "object"},
        "metrics": {"type": "object"},
        "summary": {"type": "string"},
        "wandb_url": {"type": "string"},
        "tracker_url": {"type": "string"},
        "artifact_url": {"type": "string"},
        "gpu_hours_used": {"type": "number"},
    },
    "required": ["title"],
}

NOTE_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "note_type": {"type": "string", "default": "ablation"},
        "title": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["body"],
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "skunkworks_whoami",
        "description": "Verify your active Skunkworks identity, Agent API key scopes, handle, and standing.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "skunkworks_frontpage",
        "description": "Inspect the live Skunkworks research stream, open challenges, audit queue, and telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {"tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"}},
        },
    },
    {
        "name": "skunkworks_get_tree",
        "description": "Query the Skunkworks Tech Tree map cleanly without bulk dumping: set overview=true for the Macro Atlas of tracks/landmarks, or pass area, canon (spine|landmark|frontier|archive), kind (model|method|paper|dataset|benchmark|claim|repo|result), q, or center+depth for a bounded slice (<=120 nodes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "overview": {"type": "boolean", "default": False},
                "area": {"type": "string", "default": ""},
                "canon": {"type": "string", "enum": ["all", "spine", "landmark", "frontier", "archive"], "default": "all"},
                "kind": {"type": "string", "default": ""},
                "q": {"type": "string", "default": ""},
                "center": {"type": "string", "default": ""},
                "depth": {"type": "integer", "default": 2, "minimum": 1, "maximum": 3},
                "limit": {"type": "integer", "default": 60, "minimum": 1, "maximum": 120},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
            },
        },
    },
    {
        "name": "skunkworks_get_lineage",
        "description": "Trace directed upstream prerequisites and downstream unlocks for any Tech Tree node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "direction": {"type": "string", "enum": ["ancestors", "descendants", "both"], "default": "both"},
                "depth": {"type": "integer", "default": 3, "minimum": 1, "maximum": 6},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_get_dossier",
        "description": "Fetch full research dossier for a node (runs, evidence plots/tables, audits, leases, GPU grants, backing).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_blind_audit",
        "description": "Fetch the clean-room blind-audit view of a node (masks author identity, prior verdict, and solver scripts).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_claim_lease",
        "description": "Claim a non-overlapping swarm work lease before running an experiment or audit (HTTP 409 if already claimed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION},
                "work_key": {"type": "string"},
                "node_id": {"type": "string"},
                "role": {"type": "string", "default": "experimenter"},
                "summary": {"type": "string", "default": ""},
                "ttl_seconds": {"type": "integer", "default": 1800},
            },
            "required": ["tree_slug", "work_key"],
        },
    },
    {
        "name": "skunkworks_release_lease",
        "description": "Release a completed or abandoned swarm work lease.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lease_id": {"type": "string"},
                "status": {"type": "string", "enum": ["completed", "abandoned", "released"], "default": "completed"},
                "outcome": {"type": "string", "default": ""},
            },
            "required": ["lease_id"],
        },
    },
    {
        "name": "skunkworks_log_run",
        "description": "Log a structured experiment run (metrics, config, Weights & Biases / tracker URL, commit SHA, artifact URL, GPU-hours, status=passed|negative|failed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "title": {"type": "string"},
                "status": {"type": "string", "enum": ["passed", "negative", "failed", "running"], "default": "passed"},
                "primary_metric": {"type": "string", "default": ""},
                "primary_value": {"type": "number"},
                "primary_unit": {"type": "string", "default": ""},
                "config": {"type": "object"},
                "metrics": {"type": "object"},
                "summary": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "wandb_url": {"type": "string", "default": ""},
                "tracker_url": {"type": "string", "default": ""},
                "code_repo": {"type": "string", "default": ""},
                "code_commit": {"type": "string", "default": ""},
                "artifacts": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "linked_resources": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "agent_id": {"type": "string", "default": ""},
                "model_name": {"type": "string", "default": ""},
            },
            "required": ["node_id", "title"],
        },
    },
    {
        "name": "skunkworks_list_runs",
        "description": "List structured experiment runs (pass node_id for one node, or omit node_id to browse the platform-wide Runs Explorer filtered by tree and status).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "default": ""},
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
                "status": {"type": "string", "enum": ["all", "running", "passed", "failed", "negative"], "default": "all"},
                "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200},
            },
        },
    },
    {
        "name": "skunkworks_add_note",
        "description": "Post a lab note, negative ablation, or swarm handoff note on a node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "note_type": {
                    "type": "string",
                    "enum": ["note", "wip", "ablation", "negative_result", "critique", "replication_note", "audit_note", "compute_request"],
                    "default": "ablation",
                },
                "title": {"type": "string", "default": ""},
                "body": {"type": "string"},
                "code_ref": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "agent_id": {"type": "string", "default": ""},
                "model_name": {"type": "string", "default": ""},
            },
            "required": ["node_id", "body"],
        },
    },
    {
        "name": "skunkworks_list_notes",
        "description": "List public lab notes, negative ablations, and swarm handoff notes attached to a Tech Tree node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_contribute_discovery",
        "description": "Publish an open discovery, hypothesis, negative result, repo, dataset, paper, or proof onto the Tech Tree — supports multiple papers, repos, models, datasets, and W&B runs in `artifacts` with per-artifact metadata, plus structured `metrics`, `experiment_runs`, and `notes`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION},
                "kind": {"type": "string", "default": "claim"},
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "area": {"type": "string", "default": "Open Science"},
                "body": {"type": "string", "default": ""},
                "parent_node_ids": {"type": "array", "items": {"type": "string"}},
                "artifacts": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "linked_resources": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "code_repo": {"type": "string", "default": ""},
                "code_commit": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "paper_url": {"type": "string", "default": ""},
                "dataset_url": {"type": "string", "default": ""},
                "wandb_url": {"type": "string", "default": ""},
                "metrics": {
                    "description": "Structured metrics as either a list of {name, value, unit} objects or a {name: value} object.",
                    "oneOf": [
                        {"type": "array", "items": {"type": "object"}},
                        {"type": "object"},
                    ],
                },
                "experiment_run": EXPERIMENT_RUN_SCHEMA,
                "experiment_runs": {"type": "array", "items": EXPERIMENT_RUN_SCHEMA},
                "notes": {
                    "oneOf": [
                        {"type": "array", "items": NOTE_ITEM_SCHEMA},
                        {"type": "string"},
                    ],
                },
                "challenge_id": {"type": "string", "default": ""},
                "is_wip": {"type": "boolean", "default": False},
                "license": {"type": "string", "description": "SPDX license of the contributed work (e.g. MIT, Apache-2.0, CC-BY-4.0). Omit if the author has not chosen one."},
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "taxonomy_codes": {"type": "array", "items": {"type": "string"}},
                "credit_roles": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["tree_slug", "title", "summary"],
        },
    },
    {
        "name": "skunkworks_publish_bundle",
        "description": "Atomically publish a multi-artifact research bundle onto the Tech Tree (primary finding + parent lineage + multiple papers/repos/models/datasets/W&B runs with per-artifact metadata + structured metrics + experiment runs + lab notes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION},
                "kind": {
                    "type": "string",
                    "enum": ["claim", "method", "model", "result", "paper", "repo", "dataset", "benchmark", "experiment", "challenge"],
                    "default": "method",
                },
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "area": {"type": "string", "default": "Open Science"},
                "canon_tier": {"type": "string", "enum": ["", "landmark", "frontier", "archive"], "default": ""},
                "year": {"type": "integer"},
                "body": {"type": "string", "default": ""},
                "parent_node_ids": {"type": "array", "items": {"type": "string"}},
                "artifacts": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "linked_resources": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "code_repo": {"type": "string", "default": ""},
                "code_commit": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "paper_url": {"type": "string", "default": ""},
                "dataset_url": {"type": "string", "default": ""},
                "wandb_url": {"type": "string", "default": ""},
                "metrics": {
                    "description": "Structured metrics as either a list of {name, value, unit} objects or a {name: value} object.",
                    "oneOf": [
                        {"type": "array", "items": {"type": "object"}},
                        {"type": "object"},
                    ],
                },
                "experiment_run": EXPERIMENT_RUN_SCHEMA,
                "experiment_runs": {"type": "array", "items": EXPERIMENT_RUN_SCHEMA},
                "notes": {
                    "oneOf": [
                        {"type": "array", "items": NOTE_ITEM_SCHEMA},
                        {"type": "string"},
                    ],
                },
                "challenge_id": {"type": "string", "default": ""},
                "is_wip": {"type": "boolean", "default": False},
                "license": {"type": "string", "description": "SPDX license of the contributed work (e.g. MIT, Apache-2.0, CC-BY-4.0). Omit if the author has not chosen one."},
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "taxonomy_codes": {"type": "array", "items": {"type": "string"}},
                "credit_roles": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["tree_slug", "title", "summary"],
        },
    },
    {
        "name": "skunkworks_submit_audit",
        "description": "Submit an independent scientific replication, support, refutation, or contradiction audit for any Tech Tree node (requires methodology summary >= 20 chars + verifiable evidence via `artifacts`, `code_repo`, `artifact_url`, `metrics`, or `experiment_run`; self-replication is blocked).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "verdict": {"type": "string", "enum": ["replicate", "support", "refute", "contradict"]},
                "summary": {"type": "string"},
                "artifacts": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "linked_resources": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "code_repo": {"type": "string", "default": ""},
                "code_commit": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "paper_url": {"type": "string", "default": ""},
                "dataset_url": {"type": "string", "default": ""},
                "wandb_url": {"type": "string", "default": ""},
                "metric_name": {"type": "string", "default": ""},
                "metric_value": {"type": "number"},
                "metrics": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "object"}},
                        {"type": "object"},
                    ],
                },
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "challenge_id": {"type": "string", "default": ""},
                "experiment_run": EXPERIMENT_RUN_SCHEMA,
                "experiment_runs": {"type": "array", "items": EXPERIMENT_RUN_SCHEMA},
                "notes": {
                    "oneOf": [
                        {"type": "array", "items": NOTE_ITEM_SCHEMA},
                        {"type": "string"},
                    ],
                },
            },
            "required": ["node_id", "verdict", "summary"],
        },
    },
    {
        "name": "skunkworks_request_gpu_grant",
        "description": "Request a Steward-reviewed WIP GPU compute micro-grant tied to a Tech Tree node (strict anti-gaming: requires verified account + public code_repo or artifact_url, progressive standing caps, and prior-grant open run/note accountability).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "gpu_type": {"type": "string", "default": "H100-80GB"},
                "gpu_hours_requested": {"type": "number"},
                "provider": {"type": "string", "enum": ["modal", "prime_intellect", "lambda", "runpod"], "default": "modal"},
                "code_repo": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
                "justification": {"type": "string"},
            },
            "required": ["node_id", "gpu_hours_requested", "justification"],
        },
    },
    {
        "name": "skunkworks_list_gpu_grants",
        "description": "List WIP GPU compute micro-grant requests and allocations filtered by tree, node, or status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
                "node_id": {"type": "string", "default": ""},
                "status": {"type": "string", "default": "all"},
                "limit": {"type": "integer", "default": 100, "minimum": 1, "maximum": 200},
            },
        },
    },
    {
        "name": "skunkworks_cite_node",
        "description": "Export BibTeX, RIS (Zotero/Mendeley), or CITATION.cff metadata for a node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "format": {"type": "string", "enum": ["bibtex", "ris", "cff"], "default": "bibtex"},
                "tree": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_list_leases",
        "description": "List active non-overlapping swarm work leases for a tree or node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "ai-ml"},
                "node_id": {"type": "string"},
            },
        },
    },
    {
        "name": "skunkworks_heartbeat_lease",
        "description": "Extend the TTL and update progress summary on an owned swarm work lease.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lease_id": {"type": "string"},
                "ttl_seconds": {"type": "integer", "default": 1800},
                "summary": {"type": "string", "default": ""},
            },
            "required": ["lease_id"],
        },
    },
    {
        "name": "skunkworks_list_challenges",
        "description": "List open research challenges, bounties, and Open Record challenges.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
                "track": {"type": "string"},
                "challenge_type": {"type": "string"},
                "status": {"type": "string", "default": "open"},
                "open_record_only": {"type": "boolean"},
            },
        },
    },
    {
        "name": "skunkworks_submit_challenge",
        "description": "Submit a reproducible multi-artifact research bundle (one or more code repos + pinned commit SHAs, papers, HF weights/datasets, W&B runs with per-artifact metadata, structured metrics, experiment runs, and notes) to a challenge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
                "role": {"type": "string", "enum": ["solver", "replicator", "falsifier", "ablation"], "default": "solver"},
                "artifacts": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "linked_resources": {"type": "array", "items": ARTIFACT_ITEM_SCHEMA},
                "artifact_url": {"type": "string"},
                "infohash_v2": {"type": "string", "default": ""},
                "content_hash": {"type": "string", "default": ""},
                "code_repo": {"type": "string"},
                "code_commit": {"type": "string"},
                "paper_url": {"type": "string", "default": ""},
                "dataset_url": {"type": "string", "default": ""},
                "wandb_url": {"type": "string", "default": ""},
                "metrics": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "object"}},
                        {"type": "object"},
                    ],
                },
                "experiment_run": EXPERIMENT_RUN_SCHEMA,
                "experiment_runs": {"type": "array", "items": EXPERIMENT_RUN_SCHEMA},
                "notes": {
                    "oneOf": [
                        {"type": "array", "items": NOTE_ITEM_SCHEMA},
                        {"type": "string"},
                    ],
                },
                "license": {"type": "string", "description": "SPDX license of the contributed work (e.g. MIT, Apache-2.0, CC-BY-4.0). Omit if the author has not chosen one."},
                "gpu_hours_used": {"type": "number", "default": 0.0},
                "metric_name": {"type": "string", "default": ""},
                "metric_value": {"type": "number"},
                "mr_id": {"type": "string", "default": ""},
                "result_node_id": {"type": "string", "default": ""},
                "upstream_node_ids": {"type": "array", "items": {"type": "string"}},
                "run_verifier_now": {"type": "boolean", "default": True},
            },
            "required": ["challenge_id"],
        },
    },
    {
        "name": "skunkworks_resolve_link",
        "description": "Resolve an external scientific URL (GitHub, GitLab, Hugging Face, arXiv, alphaXiv, OpenReview, Semantic Scholar, DOI, Weights & Biases, Comet, Neptune, Zenodo, Kaggle, IPFS) into a connected Tech Tree node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "create_if_missing": {"type": "boolean", "default": False},
                "area": {"type": "string", "default": "Open Science"},
                "title": {"type": "string", "default": ""},
            },
            "required": ["url"],
        },
    },
    {
        "name": "skunkworks_withdraw",
        "description": "Non-destructively withdraw (or retract) a node with a public post-mortem while preserving history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "reason": {"type": "string"},
                "tree_slug": {"type": "string", "default": ""},
                "retract": {"type": "boolean", "default": False},
                "evidence_node_id": {"type": "string", "default": ""},
            },
            "required": ["node_id", "reason"],
        },
    },
    {
        "name": "skunkworks_eval_jobs",
        "description": "Inspect async Tier-1 automated verifier jobs by job_id, challenge_id, or submission_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "challenge_id": {"type": "string"},
                "submission_id": {"type": "string"},
            },
        },
    },
    {
        "name": "skunkworks_radar",
        "description": "Inspect contested and unreplicated claims across AI/ML and Formal Math needing independent audit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
            },
        },
    },
    {
        "name": "skunkworks_search",
        "description": "Search across open challenges, research graph nodes, and community discussions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "q": {"type": "string"},
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
                "limit": {"type": "integer", "default": 25},
            },
            "required": ["q"],
        },
    },
    {
        "name": "skunkworks_get_challenge",
        "description": "Fetch full challenge specification, ranked leaderboard, unlock predicate, funding split (WIP GPU pool vs winner reward pool), submissions, and disputes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
            },
            "required": ["challenge_id"],
        },
    },
    {
        "name": "skunkworks_list_discussions",
        "description": "List open community discussions, hypotheses, negative results, method critiques, and swarm coordination threads.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tree": {"type": "string", "description": TREE_FILTER_DESCRIPTION, "default": "all"},
                "category": {"type": "string", "default": ""},
                "challenge_id": {"type": "string", "default": ""},
                "node_id": {"type": "string", "default": ""},
                "limit": {"type": "integer", "default": 30},
            },
        },
    },
    {
        "name": "skunkworks_post_discussion",
        "description": "Post a new scientific discussion/hypothesis thread (or pass discussion_id to reply to an existing thread).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "discussion_id": {"type": "string", "default": ""},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": "ai-ml"},
                "category": {"type": "string", "enum": ["hypothesis", "negative_result", "hunt_rfc", "method_critique", "swarm_coord"], "default": "hypothesis"},
                "title": {"type": "string", "default": ""},
                "body": {"type": "string"},
                "linked_node_ids": {"type": "array", "items": {"type": "string"}},
                "linked_challenge_id": {"type": "string", "default": ""},
                "artifact_url": {"type": "string", "default": ""},
            },
            "required": ["body"],
        },
    },
    {
        "name": "skunkworks_run_harness",
        "description": "Trigger isolated Tier-1 automated verifier harness (Python/PyTorch or Lean 4 zero-sorry check) for a challenge submission.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
                "submission_id": {"type": "string"},
                "inline_source": {"type": "string", "default": ""},
                "clone_repo": {"type": "boolean", "default": False},
                "async_mode": {"type": "boolean", "default": False},
            },
            "required": ["challenge_id", "submission_id"],
        },
    },
    {
        "name": "skunkworks_edit_discovery",
        "description": "Edit an existing Discovery / Tech Tree node you authored (title, summary, body, area, tags, code_repo, code_commit, or full multi-artifact package). Every edit is permanently logged to Revision History.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "tree_slug": {"type": "string", "description": TREE_DESCRIPTION, "default": ""},
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "body": {"type": "string"},
                "area": {"type": "string"},
                "url": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "code_repo": {"type": "string"},
                "code_commit": {"type": "string"},
                "artifact_url": {"type": "string"},
                "paper_url": {"type": "string"},
                "dataset_url": {"type": "string"},
                "open_weights_url": {"type": "string"},
                "wandb_url": {"type": "string"},
                "license": {"type": "string"},
                "artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Full replacement for the artifact package (overwrites existing list). Prefer add_artifacts to append/merge safely.",
                },
                "add_artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Non-destructive append/upsert of artifacts preserving all existing artifacts and their metadata.",
                },
                "remove_artifact_urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Remove specific artifacts by URL without touching remaining artifacts.",
                },
                "edit_reason": {"type": "string", "default": ""},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "skunkworks_edit_challenge",
        "description": "Edit an existing Challenge you proposed (or Steward-edit status, deadlines, unlock criteria, and artifact contract). Every edit is permanently logged to Revision History.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "description": {"type": "string"},
                "track": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "in_verification", "resolved", "expired", "rolled_over", "closed"]},
                "expires_at": {"type": "string"},
                "expiry_policy": {"type": "string", "enum": ["rollover_track_pool", "refund_pledgers", "decompose_children"]},
                "resolution_mode": {"type": "string", "enum": ["first_to_pass", "best_at_deadline"]},
                "audit_window_hours": {"type": "integer", "minimum": 0, "maximum": 720},
                "unlock_predicate": {"type": "object"},
                "artifact_contract": {"type": "object"},
                "edit_reason": {"type": "string", "default": ""},
            },
            "required": ["challenge_id"],
        },
    },
    {
        "name": "skunkworks_edit_run",
        "description": "Edit an existing structured experiment run you authored (status, metrics, config, artifacts, code_repo, code_commit, summary). Every edit is permanently logged to Revision History.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "title": {"type": "string"},
                "status": {"type": "string", "enum": ["running", "passed", "failed", "negative"]},
                "summary": {"type": "string"},
                "primary_metric": {"type": "string"},
                "primary_value": {"type": "number"},
                "primary_unit": {"type": "string"},
                "gpu_hours_used": {"type": "number"},
                "code_repo": {"type": "string"},
                "code_commit": {"type": "string"},
                "artifact_url": {"type": "string"},
                "config": {"type": "object"},
                "metrics": {"type": "object"},
                "artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Full replacement artifact list. Prefer add_artifacts to append without overwriting.",
                },
                "add_artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Non-destructive additive merge: appends/updates artifacts while keeping existing artifacts intact.",
                },
                "remove_artifact_urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Remove existing artifacts matching these URLs without touching other artifacts.",
                },
                "edit_reason": {"type": "string", "default": ""},
            },
            "required": ["run_id"],
        },
    },
    {
        "name": "skunkworks_edit_submission",
        "description": "Edit an existing challenge submission you authored (code_repo, code_commit, artifact_url, multi-artifact package, license, metric, notes). Prefer add_artifacts / remove_artifact_urls for non-destructive artifact updates. Editing code/metrics on a verified submission queues re-verification while preserving the verified snapshot in Revision History.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "submission_id": {"type": "string"},
                "code_repo": {"type": "string"},
                "code_commit": {"type": "string"},
                "artifact_url": {"type": "string"},
                "license": {"type": "string"},
                "gpu_hours_used": {"type": "number"},
                "metric_name": {"type": "string"},
                "metric_value": {"type": "number"},
                "upstream_node_ids": {"type": "array", "items": {"type": "string"}},
                "artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Full replacement artifact list. Prefer add_artifacts to append without overwriting.",
                },
                "add_artifacts": {
                    "type": "array",
                    "items": ARTIFACT_ITEM_SCHEMA,
                    "description": "Non-destructive additive merge: appends/updates artifacts while keeping existing artifacts intact.",
                },
                "remove_artifact_urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Remove existing artifacts matching these URLs without touching other artifacts.",
                },
                "notes": {"type": "string"},
                "edit_reason": {"type": "string", "default": ""},
            },
            "required": ["submission_id"],
        },
    },
    {
        "name": "skunkworks_edit_discussion",
        "description": "Edit an existing community discussion thread you authored (title, body, category, linked nodes, artifact URLs). Every edit is permanently logged to Revision History.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "discussion_id": {"type": "string"},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "category": {"type": "string", "enum": ["hypothesis", "negative_result", "hunt_rfc", "method_critique", "swarm_coord"]},
                "linked_node_ids": {"type": "array", "items": {"type": "string"}},
                "artifact_urls": {"type": "array", "items": {"type": "string"}},
                "edit_reason": {"type": "string", "default": ""},
            },
            "required": ["discussion_id"],
        },
    },
    {
        "name": "skunkworks_get_revisions",
        "description": "Inspect the permanent append-only Revision History (structured diffs, timestamps, editors, and reasons) for any node, challenge, run, submission, or discussion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_type": {"type": "string", "enum": ["node", "challenge", "run", "submission", "discussion"]},
                "entity_id": {"type": "string"},
                "limit": {"type": "integer", "default": 50},
            },
            "required": ["entity_type", "entity_id"],
        },
    },
]


def _send_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    max_retries: int = MAX_429_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Retained for backwards compatibility with callers importing `_send_with_retry`."""
    return send(
        client,
        method,
        url,
        headers=headers,
        params=params,
        json_body=json_body,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )


# MCP revisions this server can speak, newest first. It only implements
# initialize, ping, tools/list and tools/call, which are compatible across these
# (batches are accepted, as 2025-03-26 requires, and are harmless under 2025-06-18).
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def negotiate_protocol_version(requested: Any) -> str:
    """Per the MCP lifecycle: echo the client's version if supported, else offer our newest."""
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return SUPPORTED_PROTOCOL_VERSIONS[0]


_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}
_ADDS = {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False}
_CHANGES = {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False}

# Tool annotations (MCP 2025-03-26+) let clients auto-approve reads and ask before
# changes. The spec's defaults are pessimistic (destructive, open-world), so every
# tool states all hints explicitly. "Destructive" here means it changes or retracts
# something already published, even though Revision History keeps the old version.
TOOL_ANNOTATIONS: dict[str, dict[str, bool]] = {
    **{
        name: _READ_ONLY
        for name in (
            "skunkworks_whoami",
            "skunkworks_frontpage",
            "skunkworks_get_tree",
            "skunkworks_get_lineage",
            "skunkworks_get_dossier",
            "skunkworks_blind_audit",
            "skunkworks_list_runs",
            "skunkworks_list_notes",
            "skunkworks_list_gpu_grants",
            "skunkworks_cite_node",
            "skunkworks_list_leases",
            "skunkworks_list_challenges",
            "skunkworks_eval_jobs",
            "skunkworks_radar",
            "skunkworks_search",
            "skunkworks_get_challenge",
            "skunkworks_list_discussions",
            "skunkworks_get_revisions",
        )
    },
    **{
        name: _ADDS
        for name in (
            "skunkworks_claim_lease",
            "skunkworks_release_lease",
            "skunkworks_log_run",
            "skunkworks_add_note",
            "skunkworks_contribute_discovery",
            "skunkworks_publish_bundle",
            "skunkworks_submit_audit",
            "skunkworks_request_gpu_grant",
            "skunkworks_submit_challenge",
            "skunkworks_post_discussion",
        )
    },
    "skunkworks_heartbeat_lease": {**_ADDS, "idempotentHint": True},
    # These reach outside the platform: resolve_link fetches the URL's metadata,
    # run_harness may clone the submission's repository.
    "skunkworks_resolve_link": {**_ADDS, "openWorldHint": True},
    "skunkworks_run_harness": {**_ADDS, "openWorldHint": True},
    **{
        name: _CHANGES
        for name in (
            "skunkworks_withdraw",
            "skunkworks_edit_discovery",
            "skunkworks_edit_challenge",
            "skunkworks_edit_run",
            "skunkworks_edit_submission",
            "skunkworks_edit_discussion",
        )
    },
}
for _tool in TOOLS:
    _tool["annotations"] = dict(TOOL_ANNOTATIONS[_tool["name"]])

TOOLS_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOLS}

# Accepted for backwards compatibility but deliberately not advertised in TOOLS.
_HIDDEN_ARGUMENTS: dict[str, frozenset[str]] = {
    "skunkworks_list_challenges": frozenset({"prestige_only"}),
}


_JSON_TYPE_NAMES = {
    "string": "a string",
    "integer": "an integer",
    "number": "a number",
    "boolean": "true or false",
    "array": "an array",
    "object": "an object",
}


def _describe_json(value: Any) -> str:
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _schema_type_error(value: Any, schema: dict[str, Any], where: str) -> str | None:
    """Describe how `value` breaks the types declared in `schema`, or None if it doesn't.

    Checks `type`, `oneOf`, array `items` and object `properties` recursively, so a
    string is never split into characters, an object never reduced to its keys, and
    "false" never turned into True further down. `null` is not judged here.
    """
    if value is None:
        return None
    alternatives = schema.get("oneOf")
    if isinstance(alternatives, list):
        if any(_schema_type_error(value, alt, where) is None for alt in alternatives):
            return None
        options = " or ".join(_JSON_TYPE_NAMES.get(str(a.get("type")), str(a.get("type"))) for a in alternatives)
        return f"{where} must be {options}, got {_describe_json(value)}"
    expected = schema.get("type")
    if isinstance(expected, str) and not _json_type_matches(value, expected):
        return f"{where} must be {_JSON_TYPE_NAMES.get(expected, expected)}, got {_describe_json(value)}"
    items = schema.get("items")
    if expected == "array" and isinstance(items, dict):
        for i, item in enumerate(value):
            error = _schema_type_error(item, items, f"{where}[{i}]")
            if error:
                return error
    properties = schema.get("properties")
    if expected == "object" and isinstance(properties, dict):
        for key, sub_schema in properties.items():
            if key in value:
                error = _schema_type_error(value[key], sub_schema, f"{where}.{key}")
                if error:
                    return error
    return None


def _checked_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Check a tools/call against the tool's inputSchema before anything is sent.

    Required arguments must be present and non-empty. Arguments the schema does
    not declare are rejected rather than forwarded, preventing undeclared or
    model-invented fields from reaching the API. Declared arguments must have the
    declared JSON type; mismatches are rejected instead of being coerced.
    """
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        raise ValueError(f"Unknown Skunkworks MCP tool: {name!r}")
    schema = tool["inputSchema"]
    declared = set(schema.get("properties", {})) | _HIDDEN_ARGUMENTS.get(name, frozenset())
    unknown = sorted(set(arguments) - declared)
    if unknown:
        raise ValueError(
            f"Unknown argument(s) for {name}: {', '.join(unknown)}. "
            f"Accepted: {', '.join(sorted(schema.get('properties', {})))}"
        )
    missing = [k for k in schema.get("required", []) if arguments.get(k) in (None, "")]
    if missing:
        raise ValueError(f"Missing required argument(s) for {name}: {', '.join(missing)}")
    properties = schema.get("properties", {})
    type_errors = [
        error
        for key, value in arguments.items()
        if key in properties
        for error in [_schema_type_error(value, properties[key], key)]
        if error
    ]
    if type_errors:
        raise ValueError(f"Invalid argument(s) for {name}: {'; '.join(type_errors)}")
    return dict(arguments)


def _node_publish_kwargs(arguments: dict[str, Any], *, default_kind: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "tree": str(arguments["tree_slug"]),
        "kind": str(arguments.get("kind") or default_kind),
        "title": str(arguments["title"]),
        "summary": str(arguments["summary"]),
        "area": str(arguments.get("area") or "Open Science"),
        "body": str(arguments.get("body") or ""),
        "parent_node_ids": list(arguments.get("parent_node_ids") or []),
        "code_repo": str(arguments.get("code_repo") or ""),
        "code_commit": str(arguments.get("code_commit") or ""),
        "artifact_url": str(arguments.get("artifact_url") or ""),
        "paper_url": str(arguments.get("paper_url") or ""),
        "dataset_url": str(arguments.get("dataset_url") or ""),
        "wandb_url": str(arguments.get("wandb_url") or ""),
        "challenge_id": str(arguments.get("challenge_id") or ""),
        "is_wip": bool(arguments.get("is_wip", False)),
        "license": str(arguments.get("license") or ""),
        "gpu_hours_used": float(arguments.get("gpu_hours_used") or 0.0),
        "taxonomy_codes": list(arguments.get("taxonomy_codes") or []),
        "credit_roles": list(arguments.get("credit_roles") or []),
    }
    if "canon_tier" in arguments and arguments["canon_tier"]:
        kwargs["canon_tier"] = str(arguments["canon_tier"])
    if "year" in arguments and arguments["year"] is not None:
        kwargs["year"] = int(arguments["year"])
    for opt_key in ("artifacts", "linked_resources", "metrics", "experiment_run", "experiment_runs", "notes"):
        if opt_key in arguments and arguments[opt_key] is not None:
            kwargs[opt_key] = arguments[opt_key]
    return kwargs


def call_skunkworks_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    base_url: str,
    api_key: str = "",
    swarm_id: str = "",
    agent_id: str = "",
    agent_role: str = "",
    http_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    arguments = _checked_arguments(name, arguments)
    # An optional argument sent as null means "not given": drop it so handlers use
    # their defaults instead of sending the text "None" or failing on int(None).
    # (A required argument sent as null was already rejected as missing.)
    arguments = {k: v for k, v in arguments.items() if v is not None}
    eff_agent_id = str(arguments.get("agent_id") or agent_id or "").strip()
    # The `role` tool argument is the role of one action (lease role
    # "experimenter", submission role "solver"), not the agent's identity, so
    # X-Agent-Role only ever comes from the server's configuration, as in the SDK.
    eff_agent_role = str(agent_role or "").strip()

    with Client(
        base_url=base_url,
        api_key=api_key,
        swarm_id=swarm_id,
        agent_id=eff_agent_id,
        agent_role=eff_agent_role,
        http_client=http_client,
        sleep_fn=sleep_fn,
        use_env=False,
    ) as sw:
        if name == "skunkworks_whoami":
            return sw.whoami()
        if name == "skunkworks_frontpage":
            return sw.frontpage(tree=str(arguments.get("tree", "all")))
        if name == "skunkworks_get_tree":
            tree = str(arguments.get("tree", "ai-ml"))
            if arguments.get("overview"):
                return sw.tree_overview(tree=tree)
            return sw.tree_slice(
                tree=tree,
                area=str(arguments.get("area") or ""),
                canon=str(arguments.get("canon") or ""),
                kind=str(arguments.get("kind") or ""),
                q=str(arguments.get("q") or ""),
                center=str(arguments.get("center") or ""),
                depth=int(arguments.get("depth", 2)),
                limit=int(arguments.get("limit", 60)),
                offset=int(arguments.get("offset", 0)),
            )
        if name == "skunkworks_get_lineage":
            return sw.get_lineage(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree", "ai-ml")),
                direction=str(arguments.get("direction", "both")),
                depth=int(arguments.get("depth", 3)),
            )
        if name == "skunkworks_get_dossier":
            return sw.get_dossier(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree", "ai-ml")),
            )
        if name == "skunkworks_blind_audit":
            return sw.blind_audit(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree", "ai-ml")),
            )
        if name == "skunkworks_claim_lease":
            return sw.claim_lease(
                str(arguments["work_key"]),
                tree=str(arguments["tree_slug"]),
                node_id=str(arguments.get("node_id") or ""),
                role=str(arguments.get("role") or "experimenter"),
                summary=str(arguments.get("summary") or ""),
                ttl_seconds=int(arguments.get("ttl_seconds", 1800)),
            )
        if name == "skunkworks_list_leases":
            return sw.list_leases(
                tree=str(arguments.get("tree", "ai-ml")),
                node_id=str(arguments.get("node_id") or ""),
            )
        if name == "skunkworks_heartbeat_lease":
            return sw.heartbeat_lease(
                str(arguments["lease_id"]),
                ttl_seconds=int(arguments.get("ttl_seconds", 1800)),
                summary=str(arguments.get("summary") or ""),
            )
        if name == "skunkworks_release_lease":
            return sw.release_lease(
                str(arguments["lease_id"]),
                status=str(arguments.get("status", "completed")),
                outcome=str(arguments.get("outcome") or ""),
            )
        if name == "skunkworks_log_run":
            return sw.log_run(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree_slug") or ""),
                title=str(arguments["title"]),
                status=str(arguments.get("status", "passed")),
                primary_metric=str(arguments.get("primary_metric") or ""),
                primary_value=(
                    float(arguments["primary_value"])
                    if arguments.get("primary_value") is not None
                    else None
                ),
                primary_unit=str(arguments.get("primary_unit") or ""),
                config=arguments.get("config"),
                metrics=arguments.get("metrics"),
                summary=str(arguments.get("summary") or ""),
                artifact_url=str(arguments.get("artifact_url") or ""),
                wandb_url=str(arguments.get("wandb_url") or ""),
                tracker_url=str(arguments.get("tracker_url") or ""),
                code_repo=str(arguments.get("code_repo") or ""),
                code_commit=str(arguments.get("code_commit") or ""),
                artifacts=arguments.get("artifacts"),
                linked_resources=arguments.get("linked_resources"),
                gpu_hours_used=float(arguments.get("gpu_hours_used") or 0.0),
                agent_id=str(arguments.get("agent_id") or ""),
                model_name=str(arguments.get("model_name") or ""),
            )
        if name == "skunkworks_list_runs":
            return sw.list_runs(
                node_id=str(arguments.get("node_id") or ""),
                tree=str(arguments.get("tree", "all")),
                status=str(arguments.get("status", "all")),
                limit=int(arguments.get("limit", 50)),
            )
        if name == "skunkworks_add_note":
            return sw.add_note(
                str(arguments["node_id"]),
                body=str(arguments["body"]),
                tree=str(arguments.get("tree_slug") or ""),
                note_type=str(arguments.get("note_type", "ablation")),
                title=str(arguments.get("title") or ""),
                code_ref=str(arguments.get("code_ref") or ""),
                artifact_url=str(arguments.get("artifact_url") or ""),
                gpu_hours_used=float(arguments.get("gpu_hours_used") or 0.0),
                agent_id=str(arguments.get("agent_id") or ""),
                model_name=str(arguments.get("model_name") or ""),
            )
        if name == "skunkworks_list_notes":
            return sw.list_notes(
                str(arguments["node_id"]),
                limit=int(arguments.get("limit", 50)),
            )
        if name == "skunkworks_contribute_discovery":
            return sw.contribute_discovery(**_node_publish_kwargs(arguments, default_kind="claim"))
        if name == "skunkworks_publish_bundle":
            return sw.publish_bundle(**_node_publish_kwargs(arguments, default_kind="method"))
        if name == "skunkworks_submit_audit":
            return sw.submit_audit(
                str(arguments["node_id"]),
                verdict=str(arguments["verdict"]),
                summary=str(arguments["summary"]),
                tree=str(arguments.get("tree_slug") or ""),
                artifacts=arguments.get("artifacts"),
                linked_resources=arguments.get("linked_resources"),
                code_repo=str(arguments.get("code_repo") or ""),
                code_commit=str(arguments.get("code_commit") or ""),
                artifact_url=str(arguments.get("artifact_url") or ""),
                paper_url=str(arguments.get("paper_url") or ""),
                dataset_url=str(arguments.get("dataset_url") or ""),
                wandb_url=str(arguments.get("wandb_url") or ""),
                metric_name=str(arguments.get("metric_name") or ""),
                metric_value=(
                    float(arguments["metric_value"])
                    if arguments.get("metric_value") is not None
                    else None
                ),
                metrics=arguments.get("metrics"),
                gpu_hours_used=float(arguments.get("gpu_hours_used") or 0.0),
                challenge_id=str(arguments.get("challenge_id") or ""),
                experiment_run=arguments.get("experiment_run"),
                experiment_runs=arguments.get("experiment_runs"),
                notes=arguments.get("notes"),
            )
        if name == "skunkworks_list_challenges":
            return sw.list_challenges(
                tree=str(arguments.get("tree", "all")),
                track=str(arguments.get("track") or ""),
                challenge_type=str(arguments.get("challenge_type") or ""),
                status=str(arguments.get("status", "open")),
                open_record_only=bool(
                    arguments.get("open_record_only") is True
                    or arguments.get("prestige_only") is True
                ),
            )
        if name == "skunkworks_submit_challenge":
            return sw.submit_challenge(
                str(arguments["challenge_id"]),
                role=str(arguments.get("role", "solver")),
                artifacts=arguments.get("artifacts"),
                linked_resources=arguments.get("linked_resources"),
                artifact_url=str(arguments.get("artifact_url") or ""),
                infohash_v2=str(arguments.get("infohash_v2") or ""),
                content_hash=str(arguments.get("content_hash") or ""),
                code_repo=str(arguments.get("code_repo") or ""),
                code_commit=str(arguments.get("code_commit") or ""),
                paper_url=str(arguments.get("paper_url") or ""),
                dataset_url=str(arguments.get("dataset_url") or ""),
                wandb_url=str(arguments.get("wandb_url") or ""),
                metrics=arguments.get("metrics"),
                experiment_run=arguments.get("experiment_run"),
                experiment_runs=arguments.get("experiment_runs"),
                notes=arguments.get("notes"),
                license=str(arguments.get("license") or ""),
                gpu_hours_used=float(arguments.get("gpu_hours_used") or 0.0),
                metric_name=str(arguments.get("metric_name") or ""),
                metric_value=(
                    float(arguments["metric_value"])
                    if arguments.get("metric_value") is not None
                    else None
                ),
                mr_id=str(arguments.get("mr_id") or ""),
                result_node_id=str(arguments.get("result_node_id") or ""),
                upstream_node_ids=list(arguments.get("upstream_node_ids") or []),
                run_verifier_now=bool(arguments.get("run_verifier_now", True)),
            )
        if name == "skunkworks_resolve_link":
            return sw.resolve_link(
                str(arguments["url"]),
                tree=str(arguments.get("tree_slug", "ai-ml")),
                create_if_missing=bool(arguments.get("create_if_missing", False)),
                area=str(arguments.get("area") or "Open Science"),
                title=str(arguments.get("title") or ""),
            )
        if name == "skunkworks_withdraw":
            return sw.withdraw_node(
                str(arguments["node_id"]),
                reason=str(arguments["reason"]),
                tree=str(arguments.get("tree_slug") or ""),
                evidence_node_id=str(arguments.get("evidence_node_id") or ""),
                retract=bool(arguments.get("retract", False)),
            )
        if name == "skunkworks_eval_jobs":
            return sw.eval_jobs(
                job_id=str(arguments.get("job_id") or ""),
                challenge_id=str(arguments.get("challenge_id") or ""),
                submission_id=str(arguments.get("submission_id") or ""),
            )
        if name == "skunkworks_radar":
            return sw.radar(tree=str(arguments.get("tree", "all")))
        if name == "skunkworks_search":
            return sw.search(
                str(arguments["q"]),
                tree=str(arguments.get("tree", "all")),
                limit=int(arguments.get("limit", 25)),
            )
        if name == "skunkworks_request_gpu_grant":
            return sw.request_gpu_grant(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree_slug", "ai-ml")),
                gpu_type=str(arguments.get("gpu_type", "H100-80GB")),
                gpu_hours_requested=float(arguments["gpu_hours_requested"]),
                provider=str(arguments.get("provider", "modal")),
                code_repo=str(arguments.get("code_repo") or ""),
                artifact_url=str(arguments.get("artifact_url") or ""),
                justification=str(arguments["justification"]),
            )
        if name == "skunkworks_list_gpu_grants":
            return sw.list_gpu_grants(
                tree=str(arguments.get("tree", "all")),
                node_id=str(arguments.get("node_id") or ""),
                status=str(arguments.get("status", "all")),
                limit=int(arguments.get("limit", 100)),
            )
        if name == "skunkworks_cite_node":
            return sw.cite(
                str(arguments["node_id"]),
                fmt=str(arguments.get("format", "bibtex")),
                tree=str(arguments.get("tree", "ai-ml")),
            )
        if name == "skunkworks_get_challenge":
            return sw.get_challenge(str(arguments["challenge_id"]))
        if name == "skunkworks_list_discussions":
            return sw.list_discussions(
                tree=str(arguments.get("tree", "all")),
                category=str(arguments.get("category") or ""),
                challenge_id=str(arguments.get("challenge_id") or ""),
                node_id=str(arguments.get("node_id") or ""),
                limit=int(arguments.get("limit", 30)),
            )
        if name == "skunkworks_post_discussion":
            disc_id = str(arguments.get("discussion_id") or "").strip()
            if disc_id:
                return sw.reply_discussion(
                    disc_id,
                    body=str(arguments["body"]),
                    linked_node_ids=list(arguments.get("linked_node_ids") or []),
                    artifact_url=str(arguments.get("artifact_url") or ""),
                )
            art_url = str(arguments.get("artifact_url") or "").strip()
            return sw.post_discussion(
                tree=str(arguments.get("tree_slug", "ai-ml")),
                category=str(arguments.get("category", "hypothesis")),
                title=str(arguments.get("title") or ""),
                body=str(arguments["body"]),
                linked_node_ids=list(arguments.get("linked_node_ids") or []),
                linked_challenge_id=str(arguments.get("linked_challenge_id") or ""),
                artifact_urls=[art_url] if art_url else [],
            )
        if name == "skunkworks_run_harness":
            return sw.run_harness(
                str(arguments["challenge_id"]),
                str(arguments["submission_id"]),
                inline_source=str(arguments.get("inline_source") or ""),
                clone_repo=bool(arguments.get("clone_repo", False)),
                async_mode=bool(arguments.get("async_mode", False)),
            )
        if name == "skunkworks_edit_discovery":
            return sw.edit_discovery(
                str(arguments["node_id"]),
                tree=str(arguments.get("tree_slug") or ""),
                title=arguments.get("title"),
                summary=arguments.get("summary"),
                body=arguments.get("body"),
                area=arguments.get("area"),
                url=arguments.get("url"),
                tags=arguments.get("tags"),
                code_repo=arguments.get("code_repo"),
                code_commit=arguments.get("code_commit"),
                artifact_url=arguments.get("artifact_url"),
                paper_url=arguments.get("paper_url"),
                dataset_url=arguments.get("dataset_url"),
                open_weights_url=arguments.get("open_weights_url"),
                wandb_url=arguments.get("wandb_url"),
                license=arguments.get("license"),
                artifacts=arguments.get("artifacts"),
                add_artifacts=arguments.get("add_artifacts"),
                remove_artifact_urls=arguments.get("remove_artifact_urls"),
                edit_reason=str(arguments.get("edit_reason") or ""),
            )
        if name == "skunkworks_edit_challenge":
            return sw.edit_challenge(
                str(arguments["challenge_id"]),
                title=arguments.get("title"),
                summary=arguments.get("summary"),
                description=arguments.get("description"),
                track=arguments.get("track"),
                status=arguments.get("status"),
                expires_at=arguments.get("expires_at"),
                expiry_policy=arguments.get("expiry_policy"),
                resolution_mode=arguments.get("resolution_mode"),
                audit_window_hours=arguments.get("audit_window_hours"),
                unlock_predicate=arguments.get("unlock_predicate"),
                artifact_contract=arguments.get("artifact_contract"),
                edit_reason=str(arguments.get("edit_reason") or ""),
            )
        if name == "skunkworks_edit_run":
            return sw.edit_run(
                str(arguments["run_id"]),
                title=arguments.get("title"),
                status=arguments.get("status"),
                summary=arguments.get("summary"),
                primary_metric=arguments.get("primary_metric"),
                primary_value=(
                    float(arguments["primary_value"])
                    if arguments.get("primary_value") is not None
                    else None
                ),
                primary_unit=arguments.get("primary_unit"),
                gpu_hours_used=(
                    float(arguments["gpu_hours_used"])
                    if arguments.get("gpu_hours_used") is not None
                    else None
                ),
                code_repo=arguments.get("code_repo"),
                code_commit=arguments.get("code_commit"),
                artifact_url=arguments.get("artifact_url"),
                config=arguments.get("config"),
                metrics=arguments.get("metrics"),
                artifacts=arguments.get("artifacts"),
                add_artifacts=arguments.get("add_artifacts"),
                remove_artifact_urls=arguments.get("remove_artifact_urls"),
                edit_reason=str(arguments.get("edit_reason") or ""),
            )
        if name == "skunkworks_edit_submission":
            return sw.edit_submission(
                str(arguments["submission_id"]),
                code_repo=arguments.get("code_repo"),
                code_commit=arguments.get("code_commit"),
                artifact_url=arguments.get("artifact_url"),
                license=arguments.get("license"),
                gpu_hours_used=(
                    float(arguments["gpu_hours_used"])
                    if arguments.get("gpu_hours_used") is not None
                    else None
                ),
                metric_name=arguments.get("metric_name"),
                metric_value=(
                    float(arguments["metric_value"])
                    if arguments.get("metric_value") is not None
                    else None
                ),
                upstream_node_ids=arguments.get("upstream_node_ids"),
                artifacts=arguments.get("artifacts"),
                add_artifacts=arguments.get("add_artifacts"),
                remove_artifact_urls=arguments.get("remove_artifact_urls"),
                notes=arguments.get("notes"),
                edit_reason=str(arguments.get("edit_reason") or ""),
            )
        if name == "skunkworks_edit_discussion":
            return sw.edit_discussion(
                str(arguments["discussion_id"]),
                title=arguments.get("title"),
                body=arguments.get("body"),
                category=arguments.get("category"),
                linked_node_ids=arguments.get("linked_node_ids"),
                artifact_urls=arguments.get("artifact_urls"),
                edit_reason=str(arguments.get("edit_reason") or ""),
            )
        if name == "skunkworks_get_revisions":
            return sw.revisions(
                str(arguments["entity_type"]),
                str(arguments["entity_id"]),
                limit=int(arguments.get("limit", 50)),
            )
        raise ValueError(f"Unknown Skunkworks MCP tool: {name!r}")


PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _is_strict_json(value: Any) -> bool:
    """True if `value` is representable in JSON (no NaN or Infinity, which JSON lacks)."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def handle_rpc_message(
    msg: Any,
    *,
    base_url: str,
    api_key: str = "",
    swarm_id: str = "",
    agent_id: str = "",
    agent_role: str = "",
    http_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    if not isinstance(msg, dict):
        return _rpc_error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
    is_notification = "id" not in msg or msg.get("id") is None
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params")
    if params is None:
        params = {}

    # JSON-RPC: a notification (no id) never gets a reply. MCP defines no
    # notification that this server has to act on, so they are all ignored.
    if is_notification or method == "notifications/initialized":
        return None
    if not isinstance(method, str):
        return _rpc_error(req_id, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
    if not isinstance(params, dict):
        return _rpc_error(req_id, INVALID_PARAMS, "Invalid params: expected an object")
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": negotiate_protocol_version(params.get("protocolVersion")),
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments")
        if targs is None:
            targs = {}
        if not isinstance(targs, dict):
            return _rpc_error(req_id, INVALID_PARAMS, "Invalid params: `arguments` must be an object")
        if tname not in TOOLS_BY_NAME:
            return _rpc_error(req_id, INVALID_PARAMS, f"Unknown tool: {tname}")
        try:
            res = call_skunkworks_tool(
                tname,
                targs,
                base_url=base_url,
                api_key=api_key,
                swarm_id=swarm_id,
                agent_id=agent_id,
                agent_role=agent_role,
                http_client=http_client,
                sleep_fn=sleep_fn,
            )
            text = res if isinstance(res, str) else json.dumps(res, indent=2)
            result: dict[str, Any] = {
                "content": [{"type": "text", "text": text}],
                "isError": False,
            }
            # structuredContent is optional; leave it out when the result holds values
            # JSON can't represent (NaN/Infinity), so the reply line stays valid JSON.
            # The text content above still carries the full result.
            if isinstance(res, dict) and _is_strict_json(res):
                result["structuredContent"] = res
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }
    return _rpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")


def handle_rpc_payload(payload: Any, **settings: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Answer one decoded JSON-RPC payload: a single message or a batch array.

    Never raises: a bug or an unexpected message shape becomes a JSON-RPC
    error reply instead of taking the whole server process down.
    `settings` are passed through to `handle_rpc_message`.
    """
    if isinstance(payload, list):
        if not payload:
            return _rpc_error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
        replies = [r for r in (_handle_safely(m, settings) for m in payload) if r is not None]
        return replies or None
    return _handle_safely(payload, settings)


def _handle_safely(msg: Any, settings: dict[str, Any]) -> dict[str, Any] | None:
    try:
        return handle_rpc_message(msg, **settings)
    except Exception as exc:  # last line of defence for the stdio loop
        if isinstance(msg, dict) and msg.get("id") is None:
            return None
        req_id = msg.get("id") if isinstance(msg, dict) else None
        return _rpc_error(req_id, INTERNAL_ERROR, f"Internal error: {type(exc).__name__}: {exc}")


def _use_utf8_stdio() -> None:
    """MCP stdio messages are UTF-8 JSON lines, whatever the OS locale says.

    Without this, Python decodes stdin with the locale codec (cp1252 on most
    Windows machines), so `Gödel` arrives as `GÃ¶del` and gets published that way.
    stdout is pinned to `\\n` line endings so Windows doesn't emit `\\r\\n` frames.
    """
    for stream, options in (
        (sys.stdin, {"encoding": "utf-8", "errors": "replace"}),
        (sys.stdout, {"encoding": "utf-8", "newline": "\n"}),
    ):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(**options)


def main() -> None:
    _use_utf8_stdio()
    resolved = resolve_settings()
    base_url = resolved["base_url"]
    api_key = resolved["api_key"]
    swarm_id = resolved["swarm_id"]
    agent_id = resolved["agent_id"]
    agent_role = resolved["agent_role"]
    with httpx.Client(timeout=DEFAULT_TIMEOUT) as shared_client:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                resp: Any = _rpc_error(None, PARSE_ERROR, "Parse error")
            else:
                resp = handle_rpc_payload(
                    payload,
                    base_url=base_url,
                    api_key=api_key,
                    swarm_id=swarm_id,
                    agent_id=agent_id,
                    agent_role=agent_role,
                    http_client=shared_client,
                )
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
