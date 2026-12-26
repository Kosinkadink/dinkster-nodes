"""Print each job's wall time, step median and seconds per node from workflow benchmark
reports of either system.

    python node_times.py REPORT_DIRECTORY...

ComfyUI node times are the benchmark node pack's start and finish events. Dinkster node
times are the timestamps of the run journal's node_started and node_finished records.
The two clocks are not synchronized the same way, so compare them per stage, not to the
millisecond. A node missing from a job was served from the cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def comfyui_nodes(events: list[dict]) -> dict[str, float]:
    started: dict[str, float] = {}
    spent: dict[str, float] = {}
    for event in events:
        if event["event"] == "node_start":
            started[event["node"]] = event["t"]
        elif event["event"] == "node_finish" and event["node"] in started:
            spent[event["node"]] = event["t"] - started.pop(event["node"])
    return spent


def dinkster_nodes(journal: dict) -> dict[str, float]:
    started: dict[str, float] = {}
    spent: dict[str, float] = {}
    for record in journal["records"]:
        node = record["payload"].get("nodeId")
        if record["name"] == "node_started":
            started[node] = record["timestamp"]
        elif record["name"] == "node_finished" and node in started:
            spent[node] = record["timestamp"] - started.pop(node)
    return spent


def main() -> int:
    for directory in map(Path, sys.argv[1:]):
        report = json.loads((directory / "report.json").read_text())
        memory = report.get("memory", {})
        print(
            f"{directory.name}: {report['system']} all_ok={report['all_ok']} "
            f"peak tree RSS {memory.get('sampled_peak_tree_rss_bytes', 0) / 2**30:.2f} GiB, "
            f"peak device {memory.get('sampled_peak_device_used_bytes', 0) / 2**30:.2f} GiB, "
            f"swap out {memory.get('swap_out_bytes')}"
        )
        for index, run in enumerate(report["runs"]):
            if not run["completed"]:
                # A job that failed left no node times; its wall time is to the failure.
                print(f"  {run['phase']}: failed after {run['client_wall_seconds']:.2f} s")
                continue
            if report["system"] == "comfyui":
                nodes = comfyui_nodes(json.loads((directory / run["step_events_file"]).read_text()))
            else:
                nodes = dinkster_nodes(
                    json.loads((directory / f"{index}-journal.json").read_text())
                )
            steps = run.get("steps", {})
            print(
                f"  {run['phase']}: wall {run['client_wall_seconds']:.2f} s, "
                f"step median {steps.get('median_seconds', float('nan')):.3f} s"
            )
            print("    " + ", ".join(f"{node}={seconds:.2f}" for node, seconds in nodes.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
