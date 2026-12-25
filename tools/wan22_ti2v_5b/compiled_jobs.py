"""Make the comparison's native job requests the ones the workflow compiler writes, in
place of the hand-written ones of prepare_inputs.py.

    python compiled_jobs.py graphs OUT
    python compiled_jobs.py bind OUT COMPILER

OUT is the folder prepare_inputs.py wrote. `graphs` writes job-0.json and job-1.json there:
the ComfyUI API graph of the cold job and of the job with the changed prompt and seed.
After the compiler has compiled each and capture_compiled.py has kept its request as
job-N.request.json, `bind` rewrites native-jobs.json from those requests and records its
digest in provenance.json. COMPILER is a line that names the compiler, for the record.

The compiler names K Sampler's nodes after the editor's expansion, so the export says
where the seed and the changed text are in its graph and which node reports the steps.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

API = "wan22-ti2v-5b-api.json"
CHANGED_TEXT = "changed-text.json"
SEED = 2374
# What the workflow benchmark accepts in a job request. The compiler also sends the
# project, the workflow's file name and the image storage choice, each at its default.
REQUEST_KEYS = ("graph", "targets", "previews")
# Where the benchmark's varied inputs are in the compiled graph, and the node that
# reports sampling steps.
BINDINGS = {"3.seed": "n3.n1.noise_seed", "6.text": "n6.text"}
STEP_NODE = "n3.n3"


def json_digest(value: object) -> str:
    # The benchmark's canonical form of a graph.
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def job_graphs(out: Path) -> list[dict]:
    source = json.loads((out / API).read_text())
    graphs = []
    for index, edits in enumerate([{}, *json.loads((out / CHANGED_TEXT).read_text())]):
        graph = copy.deepcopy(source)
        graph["3"]["inputs"]["seed"] = SEED + index
        for binding, text in edits.items():
            node_id, _, name = binding.rpartition(".")
            graph[node_id]["inputs"][name] = text
        graphs.append(graph)
    return graphs


def main() -> int:
    action, out = sys.argv[1], Path(sys.argv[2]).resolve()
    graphs = job_graphs(out)
    if action == "graphs":
        for index, graph in enumerate(graphs):
            (out / f"job-{index}.json").write_text(json.dumps(graph, indent=1) + "\n")
        return 0
    compiler = sys.argv[3]
    jobs = []
    for index, graph in enumerate(graphs):
        request = json.loads((out / f"job-{index}.request.json").read_text())
        jobs.append(
            {
                "seed": SEED + index,
                "source_graph_sha256": json_digest(graph),
                "request": {key: request[key] for key in REQUEST_KEYS},
            }
        )
    origin = (
        f"Compiled by {compiler} from the ComfyUI API graph of each job and kept by "
        "capture_compiled.py as the compiler submitted it: the graph, targets and preview "
        "choice of each request, without its client, job and project ids, workflow name "
        "and image storage choice."
    )
    export = {
        "api_sha256": hashlib.sha256((out / API).read_bytes()).hexdigest(),
        "origin": origin,
        "bindings": BINDINGS,
        "step_node": STEP_NODE,
        "jobs": jobs,
    }
    native = json.dumps(export, indent=1, sort_keys=True) + "\n"
    (out / "native-jobs.json").write_text(native)
    provenance = json.loads((out / "provenance.json").read_text())
    provenance["native_jobs_sha256"] = hashlib.sha256(native.encode()).hexdigest()
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
