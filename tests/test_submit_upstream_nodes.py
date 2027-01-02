"""Pack intake reuses reviewed proposal inventory without losing earlier arrivals."""

from __future__ import annotations

import json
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
        "paged",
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
    if scenario == "paged":
        old_body += "x" * 58_000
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
    comments = []

    def gh(*args, data=None):
        nonlocal views
        if args[:3] == ("api", "--paginate", "--slurp"):
            if "/issues/42/comments" in args[-1]:
                return [comments[:1], comments[1:]]
            return pages
        if args[:2] == ("pr", "view"):
            views += 1
            if scenario == "head" and views == 2:
                detail["headRefOid"] = "e" * 40
            return deepcopy(detail)
        writes.append((args, data))
        assert data is not None
        if args[-1].endswith("/pulls/42"):
            detail["body"] = item["body"] = data["body"]
        if "/git/refs/heads/" in args[-1]:
            assert data["force"] is False
            detail["headRefOid"] = data["sha"]

    def api(path, data):
        writes.append((path, data))
        if path == "issues/42/comments":
            comments.append({**data, "user": {"login": "github-actions[bot]"}})
        if path == "git/trees":
            assert data["base_tree"] == "human-tree"
            return {"sha": "human-tree" if scenario in {"unchanged", "paged"} else "new-tree"}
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
    if scenario == "paged":
        rows = [{**rows[0], "name": f"Node{i}"} for i in range(61)]
        assert intake.submit_pack(Path("."), "image", rows, result) == item["html_url"]
        assert len(comments) == 2 and "Node60" in comments[1]["body"]
        assert "Human introduction\nOldNode report" in item["body"]
        assert item["body"].endswith("Human review notes" + "x" * 58_000)
        assert all(len(entry["body"].encode()) <= 60_000 for entry in [item, *comments])
        comments[0]["body"] += "\nHuman annotation"
        writes.clear()
        assert intake.submit_pack(Path("."), "image", rows, result) == item["html_url"]
        assert [path for path, _ in writes] == ["git/trees"]
        item["state"] = "closed"
        with pytest.raises(intake.ProposalRefused, match="proposal was closed"):
            intake.submit_pack(Path("."), "image", rows, result)
        return
    errors = {
        "duplicates": "multiple open proposals",
        "ready": "review state changed",
        "not-draft": "review state changed",
        "head": "review state changed",
        "unmarked": "ownership marker is missing",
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
        if scenario == "retry":
            assert len(updates) == 1
            return
        body = updates[-1][1]["body"]
        assert "Human introduction\nOldNode report" in body
        assert "NewNode" in body
        if scenario != "notes-only":
            assert "Human review notes" in body


@pytest.mark.parametrize(
    "refusal",
    [
        "head",
        "ready",
        "post-update",
        "concurrent-update",
        "review-during-reconcile",
        "reconciled",
        None,
    ],
)
def test_arrivals_reports_refusal_and_updates_independent_pack(
    monkeypatch, tmp_path: Path, capsys, refusal: str | None
) -> None:
    baseline, upstream, original, advanced, edited = (letter * 40 for letter in "abcde")
    output, summary = tmp_path / "arrivals.md", tmp_path / "summary.md"
    reference = tmp_path / "tools/data/comfy_core_reference.json"
    reference.parent.mkdir(parents=True)
    reference.write_text(json.dumps({"source_commit": baseline}))
    issue = {
        "number": 10,
        "state": "open",
        "body": f"<!-- upstream-node-intake: {baseline} -->\n<!-- intake-report-end -->\nNotes",
    }
    pulls = [
        {
            "number": number,
            "html_url": f"https://github.com/{intake.REPOSITORY}/pull/{number}",
            "head": {
                "ref": f"upstream-nodes-{pack}",
                "sha": original,
                "repo": {"full_name": intake.REPOSITORY},
            },
            "base": {"ref": "main"},
            "body": "<!-- upstream-node-intake -->\nHuman notes",
            "state": "open",
            "merged_at": None,
        }
        for number, pack in [(42, "image"), (43, "video")]
    ]
    views = {42: 0, 43: 0}
    delays = []
    updates = []
    comments = []

    def gh(*args, data=None):
        if args[:2] == ("label", "list"):
            return [{"name": args[args.index("--search") + 1]}]
        if args[:2] == ("issue", "list"):
            return [deepcopy(issue)]
        if args[:3] == ("api", "--paginate", "--slurp"):
            return [deepcopy(pulls)] if "/pulls?" in args[-1] else [deepcopy(comments)]
        if args[:2] == ("pr", "view"):
            number = int(args[2])
            pull = pulls[number - 42]
            views[number] += 1
            if number == 42 and refusal == "head" and views[number] == 2:
                pull["head"]["sha"] = edited
            if number == 42 and refusal == "concurrent-update" and views[number] == 4:
                pull["head"]["sha"] = edited
            stale = number == 42 and (
                refusal == "post-update"
                or refusal == "reconciled"
                and views[number] in {3, 4}
                or refusal in {"concurrent-update", "review-during-reconcile"}
                and views[number] == 3
            )
            return {
                "state": "OPEN",
                "isDraft": True,
                "headRefOid": original if stale else pull["head"]["sha"],
                "body": pull["body"],
                "labels": [{"name": "ready-to-land"}]
                if number == 42
                and (
                    refusal == "ready"
                    or refusal == "review-during-reconcile"
                    and views[number] >= 4
                )
                else [],
            }
        if args == ("api", f"repos/{intake.REPOSITORY}/issues/10"):
            return deepcopy(issue)
        assert args[:3] == ("api", "--method", "PATCH")
        assert data is not None
        if "/git/refs/heads/" in args[-1]:
            pull = next(pull for pull in pulls if args[-1].endswith(pull["head"]["ref"]))
            assert data == {"sha": advanced, "force": False}
            updates.append((pull["number"], "ref"))
            pull["head"]["sha"] = data["sha"]
        elif "/pulls/" in args[-1]:
            number = int(args[-1].split("/")[-1])
            updates.append((number, "body"))
            pulls[number - 42]["body"] = data["body"]
        else:
            assert args[-1].endswith("/issues/10")
            issue["body"] = data["body"]

    def api(path, data):
        if path == "git/trees":
            return {"sha": "new-tree"}
        if path == "git/commits":
            assert data["parents"] == [original]
            return {"sha": advanced}
        assert path == "issues/10/comments"
        comments.append({"body": data["body"]})
        return {}

    rows = [
        {
            "name": f"New{pack}",
            "pack": pack,
            "change": "added",
            "mechanical": True,
            "reason": "native",
            "consolidation": "keep",
        }
        for pack in ["image", "video"]
    ]
    monkeypatch.setattr(intake, "gh", gh)
    monkeypatch.setattr(intake, "api", api)
    monkeypatch.setattr(
        intake, "git", lambda *args: "new-tree" if args[-1] == advanced + "^{tree}" else "tree"
    )
    monkeypatch.setattr(intake.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(intake.time, "sleep", delays.append)
    monkeypatch.setattr(intake, "changed_files", lambda *args: {"new.py": "new node"})
    monkeypatch.setattr(
        intake,
        "inspect_changes",
        lambda *args: {"nodes": rows, "upstream": upstream, "inference": "f" * 40, "removed": []},
    )
    monkeypatch.setattr(intake, "published_api", lambda *args: {"version": "1", "url": "api"})
    monkeypatch.setattr(intake, "published_inference", lambda *args: None)
    monkeypatch.setattr(intake, "publication_records", lambda *args: [])
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(
        "sys.argv",
        [
            "intake",
            "--root",
            str(tmp_path),
            "--inference",
            ".",
            "--output",
            str(output),
            "--submit",
        ],
    )

    unresolved = refusal not in {None, "reconciled"}
    assert intake.main() == (1 if unresolved else 0)
    assert pulls[1]["head"]["sha"] == advanced
    assert "Human notes" in pulls[1]["body"] and "Newvideo" in pulls[1]["body"]
    assert "Preserved proposals" not in pulls[1]["body"]
    state = intake.STATE.search(issue["body"])
    assert state is not None and state[1] == (baseline if unresolved else upstream)
    assert issue["body"].endswith("\nNotes")
    assert summary.read_text() == output.read_text()
    assert updates.count((42, "ref")) <= 1
    assert updates.count((42, "body")) == (0 if unresolved else 1)
    assert delays == {
        "post-update": [1, 2, 4, 8],
        "concurrent-update": [1],
        "review-during-reconcile": [1],
        "reconciled": [1, 2],
    }.get(refusal or "", [])
    if unresolved:
        assert refusal is not None
        assert pulls[0]["body"] == "<!-- upstream-node-intake -->\nHuman notes"
        assert (
            pulls[0]["head"]["sha"]
            == {
                "head": edited,
                "ready": original,
                "post-update": advanced,
                "concurrent-update": edited,
                "review-during-reconcile": advanced,
            }[refusal]
        )
        reason = (
            "ready-to-land label is present"
            if refusal in {"ready", "review-during-reconcile"}
            else "head is "
        )
        for text in [output.read_text(), issue["body"], capsys.readouterr().out]:
            assert pulls[0]["html_url"] in text and reason in text
            assert "before " in text and "expected " in text and "Next action:" in text
        if refusal not in {"ready", "review-during-reconcile"}:
            assert f"expected {original if refusal == 'head' else advanced}" in output.read_text()
    if refusal == "ready":
        previous = deepcopy(pulls[1]), deepcopy(comments), list(updates)
        assert intake.main() == 1
        assert (pulls[1], comments, updates) == previous
