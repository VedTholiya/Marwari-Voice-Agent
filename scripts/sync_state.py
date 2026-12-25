#!/usr/bin/env python3
"""Atomic, collision-free cross-chat event log for this repository.

Stores immutable one-file-per-event JSON records under ``.agent_sync/events/``
(gitignored) so Antigravity main chats, ``/btw`` side chats, Codex, and Claude
sessions can share operational state (HF uploads, audits, GPU runs, recording
server status) without conflicting edits to tracked files.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SYNC_DIR = REPO_ROOT / ".agent_sync"
VALID_KINDS = (
    "audit",
    "hf_push",
    "recording",
    "gpu",
    "git",
    "decision",
    "note",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def log_event(
    *,
    source: str,
    kind: str,
    summary: str,
    artifact: str | None = None,
    conversation_id: str | None = None,
    timestamp_utc: str | None = None,
    sync_dir: Path = DEFAULT_SYNC_DIR,
) -> Path:
    """Atomically write one immutable event file under ``sync_dir/events/``."""
    clean_source = source.strip()
    clean_kind = kind.strip()
    clean_summary = " ".join(summary.strip().split())
    if not clean_source:
        raise ValueError("source must be non-empty")
    if clean_kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {VALID_KINDS}, got {clean_kind!r}")
    if not clean_summary:
        raise ValueError("summary must be non-empty")

    now = _utc_now()
    ts_iso = timestamp_utc or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    file_ts = ts_iso.replace(":", "").replace("-", "")
    events_dir = sync_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    token = secrets.token_hex(4)
    final_path = events_dir / f"{file_ts}_{os.getpid()}_{token}.json"
    tmp_path = events_dir / f".tmp_{file_ts}_{os.getpid()}_{token}.json"

    payload: dict[str, Any] = {
        "timestamp_utc": ts_iso,
        "source": clean_source,
        "kind": clean_kind,
        "summary": clean_summary,
        "artifact": artifact.strip() if artifact else None,
        "conversation_id": (
            conversation_id.strip()
            if conversation_id
            else os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or None
        ),
    }

    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, final_path)
    return final_path


def load_events(
    *,
    sync_dir: Path = DEFAULT_SYNC_DIR,
    last: int = 15,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    """Load events sorted chronologically by timestamp_utc and filename."""
    events_dir = sync_dir / "events"
    if not events_dir.exists():
        return []

    records: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(events_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if kind and data.get("kind") != kind:
            continue
        records.append((str(data.get("timestamp_utc", "")), path.name, data))

    records.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in records]
    if last > 0:
        return ordered[-last:]
    return ordered


def _live_checks(repo_root: Path) -> dict[str, Any]:
    """Quick local checks that take milliseconds and need no network."""
    git_dirty = 0
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            git_dirty = len([ln for ln in proc.stdout.splitlines() if ln.strip()])
    except (OSError, subprocess.SubprocessError):
        git_dirty = -1

    recorder_running = False
    try:
        proc = subprocess.run(
            ["pgrep", "-f", "gold_recorder_app"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        recorder_running = proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        recorder_running = False

    reviews_dir = DEFAULT_SYNC_DIR / "reviews"
    reviews = (
        sorted(p.name for p in reviews_dir.iterdir() if p.is_file())
        if reviews_dir.exists()
        else []
    )
    return {
        "git_dirty_files": git_dirty,
        "recorder_running": recorder_running,
        "saved_reviews": reviews,
    }


def format_status(
    *,
    sync_dir: Path = DEFAULT_SYNC_DIR,
    last: int = 15,
    kind: str | None = None,
    include_live: bool = True,
) -> str:
    events = load_events(sync_dir=sync_dir, last=last, kind=kind)
    lines: list[str] = ["=== Cross-Chat Sync Log (.agent_sync/events) ==="]
    if not events:
        lines.append("  (no events recorded yet)")
    else:
        for ev in events:
            ts = ev.get("timestamp_utc", "?")
            src = ev.get("source", "?")
            k = ev.get("kind", "?")
            summ = ev.get("summary", "")
            art = ev.get("artifact")
            suffix = f" | artifact: {art}" if art else ""
            lines.append(f"  [{ts}] ({src}/{k}) {summ}{suffix}")

    if include_live:
        live = _live_checks(REPO_ROOT)
        lines.append("=== Live Workspace State ===")
        lines.append(
            f"  git_dirty_files={live['git_dirty_files']} | "
            f"recorder_running={live['recorder_running']} | "
            f"saved_reviews={live['saved_reviews']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Log or inspect cross-chat project events under .agent_sync/."
    )
    parser.add_argument(
        "--sync-dir",
        type=Path,
        default=DEFAULT_SYNC_DIR,
        help="Override sync directory (default: <repo>/.agent_sync)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("log", help="Append one immutable event file")
    p_log.add_argument(
        "--source",
        required=True,
        help="Origin of the action (e.g. main, side, claude, codex, user)",
    )
    p_log.add_argument("--kind", required=True, choices=VALID_KINDS)
    p_log.add_argument("--summary", required=True, help="Concise factual summary")
    p_log.add_argument("--artifact", default=None, help="Optional local file/URL")
    p_log.add_argument("--conversation-id", default=None)
    p_log.add_argument("--timestamp-utc", default=None)

    p_status = sub.add_parser("status", help="Show recent cross-chat events")
    p_status.add_argument("--last", type=int, default=15)
    p_status.add_argument("--kind", default=None, choices=VALID_KINDS)
    p_status.add_argument("--json", action="store_true", dest="as_json")
    p_status.add_argument("--no-live", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "log":
        path = log_event(
            source=args.source,
            kind=args.kind,
            summary=args.summary,
            artifact=args.artifact,
            conversation_id=args.conversation_id,
            timestamp_utc=args.timestamp_utc,
            sync_dir=args.sync_dir,
        )
        print(f"Logged event: {path}")
        return 0

    if args.cmd == "status":
        if args.as_json:
            payload = {
                "events": load_events(
                    sync_dir=args.sync_dir, last=args.last, kind=args.kind
                ),
            }
            if not args.no_live:
                payload["live"] = _live_checks(REPO_ROOT)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                format_status(
                    sync_dir=args.sync_dir,
                    last=args.last,
                    kind=args.kind,
                    include_live=not args.no_live,
                )
            )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
