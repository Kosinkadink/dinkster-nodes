"""Pack intake reuses reviewed proposal inventory without losing earlier arrivals."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from tools import submit_upstream_nodes as intake


@pytest.mark.parametrize(
    "scenario",
    [
        "legacy",
        "stable",
        "notes-only",
        "retry",
        "unchanged",
        "duplicates",
        "ready",
        "not-draft",
        "head",
        "unmarked",
        "closed",
        "merged",
        "closed-report",
        "merged-report",
        "oversize",
        "new",
    ],
)
def test_pack_sync_preserves_inventory_and_review_decisions(monkeypatch, scenario: str) -> None:
    upstream = "b" * 40
    branch = "upstream-nodes-image-" + "a" * 12
    if scenario == "stable":
        branch = "upstream-nodes-image"
    old_body = "<!-- upstream-node-intake -->\nHuman introduction\nOldNode report"
    if scenario != "notes-only":
        old_body += "\n<!-- intake-report-end -->\nHuman review notes"
    if scenario in {"retry", "closed-report", "merged-report"}:
        old_body += f"\nhttps://github.com/Comfy-Org/ComfyUI/commit/{upstream}"
    if scenario == "oversize":
        old_body += "x" * 60_000
    item = {
        "number": 42,
        "html_url": "https://example.test/42",
        "head": {"ref": branch, "sha": "c" * 40, "repo": {"full_name": intake.REPOSITORY}},
        "base": {"ref": "main"},
        "body": old_body,
        "state": "open",
        "merged_at": None,
    }
    if scenario in {"closed", "merged", "closed-report", "merged-report"}:
        if scenario in {"closed", "merged"}:
            item["head"]["ref"] = "upstream-nodes-image-" + upstream[:12]
        item["state"] = "closed"
        item["merged_at"] = "today" if scenario.startswith("merged") else None
    if scenario == "unmarked":
        item["body"] = "Human proposal"
    detail = {
        "state": "OPEN",
        "isDraft": scenario != "not-draft",
        "headRefOid": "c" * 40,
        "body": item["body"],
        "labels": [{"name": "ready-to-land"}] if scenario == "ready" else [],
    }
    pages = [
        [{**item, "head": {**item["head"], "ref": "upstream-nodes-image-other-aaaaaaaaaaaa"}}],
        [item],
    ]
    if scenario == "duplicates":
        duplicate = deepcopy(item)
        duplicate["number"] = 43
        duplicate["head"]["ref"] = "upstream-nodes-image-dddddddddddd"
        pages[0].append(duplicate)
    if scenario == "new":
        pages = [pages[0]]
    writes = []
    views = 0

    def gh(*args, data=None):
        nonlocal views
        if args[:3] == ("api", "--paginate", "--slurp"):
            return pages
        if args[:2] == ("pr", "view"):
            views += 1
            if scenario == "head" and views == 2:
                detail["headRefOid"] = "e" * 40
            return deepcopy(detail)
        writes.append((args, data))
        if "/git/refs/heads/" in args[-1]:
            assert data is not None
            assert data["force"] is False
            detail["headRefOid"] = data["sha"]

    def api(path, data):
        writes.append((path, data))
        if path == "git/trees":
            assert data["base_tree"] == "human-tree"
            return {"sha": "human-tree" if scenario == "unchanged" else "new-tree"}
        if path == "git/commits":
            assert data["parents"] == ["c" * 40]
            return {"sha": "d" * 40}
        if path == "pulls":
            return {"number": 99, "html_url": "https://example.test/99"}
        return {}

    def git(root, *args):
        if args[0] == "ls-remote":
            return ""
        if args == ("rev-parse", "origin/main"):
            return "c" * 40
        return "human-tree"

    monkeypatch.setattr(intake, "gh", gh)
    monkeypatch.setattr(intake, "api", api)
    monkeypatch.setattr(intake, "git", git)
    monkeypatch.setattr(intake.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(intake, "changed_files", lambda *args: {"new.py": "new node"})
    result = {"upstream": upstream, "inference": "f" * 40, "prerequisites": None}
    rows = [
        {
            "name": "NewNode",
            "pack": "image",
            "change": "added",
            "mechanical": True,
            "reason": "native",
            "consolidation": "keep",
        }
    ]
    errors = {
        "duplicates": "multiple open proposals",
        "ready": "review state changed",
        "not-draft": "review state changed",
        "head": "review state changed",
        "unmarked": "not an intake-owned proposal",
        "closed": "proposal was closed",
        "closed-report": "proposal was closed",
        "oversize": "report needs review",
    }
    if scenario in errors:
        with pytest.raises(ValueError, match=errors[scenario]):
            intake.submit_pack(Path("."), "image", rows, result)
        assert not any("/git/refs/heads/" in str(path) for path, _ in writes)
        assert not any(path == "pulls" for path, _ in writes)
        if scenario != "head":
            assert not writes
        return
    url = intake.submit_pack(Path("."), "image", rows, result)
    if scenario.startswith("merged"):
        assert url == item["html_url"] and not writes
    elif scenario == "new":
        assert url == "https://example.test/99"
        assert any(path == "pulls" for path, _ in writes)
    else:
        assert url == item["html_url"]
        assert not any(path == "pulls" for path, _ in writes)
        updates = [(path, data) for path, data in writes if isinstance(path, tuple)]
        if scenario != "unchanged":
            assert updates[0][0][-1].endswith("/git/refs/heads/" + branch)
        else:
            assert len(updates) == 1
        body = updates[-1][1]["body"]
        assert "Human introduction\nOldNode report" in body
        if scenario == "retry":
            assert body == old_body
        else:
            assert "NewNode" in body
        if scenario != "notes-only":
            assert "Human review notes" in body
