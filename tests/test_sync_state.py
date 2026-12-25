"""Tests for scripts/sync_state.py atomic cross-chat event logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sync_state  # noqa: E402


def test_log_and_load_events_chronological(tmp_path: Path) -> None:
    p2 = sync_state.log_event(
        source="side",
        kind="audit",
        summary="Claude audit returned FIX BEFORE P2/P3a",
        artifact=".agent_sync/reviews/p2_p3a_claude.md",
        timestamp_utc="2026-12-25T05:23:18Z",
        sync_dir=tmp_path,
    )
    p1 = sync_state.log_event(
        source="side",
        kind="hf_push",
        summary="Pushed 30 Batch #1 clips to HF",
        artifact="https://huggingface.co/datasets/Ved-iitm/marwari-farmer-voice-eval-100",
        timestamp_utc="2026-12-25T05:12:32Z",
        sync_dir=tmp_path,
    )

    assert p1 != p2
    assert p1.exists() and p2.exists()
    events = sync_state.load_events(sync_dir=tmp_path, last=10)
    assert [e["kind"] for e in events] == ["hf_push", "audit"]
    assert events[0]["source"] == "side"
    assert events[1]["artifact"] == ".agent_sync/reviews/p2_p3a_claude.md"


def test_log_event_rejects_invalid_kind_or_empty_summary(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kind"):
        sync_state.log_event(
            source="main",
            kind="bogus",
            summary="bad",
            sync_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="summary"):
        sync_state.log_event(
            source="main",
            kind="note",
            summary="   ",
            sync_dir=tmp_path,
        )


def test_cli_log_and_status_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = sync_state.main(
        [
            "--sync-dir",
            str(tmp_path),
            "log",
            "--source",
            "codex",
            "--kind",
            "audit",
            "--summary",
            "Codex audit found 6 blockers",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    rc2 = sync_state.main(
        [
            "--sync-dir",
            str(tmp_path),
            "status",
            "--json",
            "--no-live",
        ]
    )
    assert rc2 == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["events"]) == 1
    assert out["events"][0]["source"] == "codex"
    assert out["events"][0]["summary"] == "Codex audit found 6 blockers"
