"""Check the installable worker artifacts rather than the development imports."""

import json
import subprocess
import sys
from base64 import urlsafe_b64encode
from email.parser import BytesParser
from functools import cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement

from scripts.build_native_worker import addon, build

_ORDINARY_INSTALL = """
import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[3:]
import dinkster_conditioning, dinkster_flux, dinkster_latent
import dinkster_minimax, dinkster_models, dinkster_sampling
from dinkster_api.v1 import LocalAssetRef
from dinkster_pack_helpers.native_runtime import UnsupportedNativeCapability, load_native
from dinkster_schema.wire import schema_signature, schema_to_wire

packs = (
    dinkster_conditioning, dinkster_flux, dinkster_latent,
    dinkster_minimax, dinkster_models, dinkster_sampling,
)
LocalAssetRef.local_path = lambda self: Path(self.binding)
loaded = []
for path in sys.argv[1:3]:
    try:
        loaded.append(type(load_native("vae", LocalAssetRef(path, "vae", 1, path))).__name__)
    except UnsupportedNativeCapability as error:
        loaded.append(str(error))
watched = ("dinkster_native_addon", "dinkster_runtime")
nodes = [c.schema() for p in packs for c in p.NODES]
print(json.dumps({
    "catalog": {schema.node_type: schema_to_wire(schema) for schema in nodes},
    "signatures": {schema.node_type: schema_signature(schema) for schema in nodes},
    "count": len(nodes),
    "loaded": loaded,
    "imported": [name for name in watched if name in sys.modules],
}))
"""


def _runtime_wheel(path: Path, bindings: str) -> Path:
    """A stand-in runtime wheel with its record, as an installer would lay it out."""
    files = {
        "dinkster_runtime/__init__.py": bindings.encode(),
        "dinkster_runtime-0.1.7.dist-info/METADATA": (
            b"Metadata-Version: 2.1\nName: dinkster-runtime\nVersion: 0.1.7\n"
        ),
    }
    record = "".join(
        f"{name},sha256={urlsafe_b64encode(sha256(data).digest()).rstrip(b'=').decode()},"
        f"{len(data)}\n"
        for name, data in files.items()
    )
    files["dinkster_runtime-0.1.7.dist-info/RECORD"] = record.encode()
    path.parent.mkdir(parents=True)
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def test_addon_turns_on_only_its_routes_and_keeps_every_identity_of_the_ordinary_catalog(
    tmp_path: Path,
) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    h3, other = tmp_path / "h3.safetensors", tmp_path / "other.safetensors"
    save_file({"pre_block.attn.zero_k_bias": np.zeros(2048, "f")}, h3)
    save_file({"decoder.conv_in.weight": np.zeros((512, 16, 3, 3), "f2")}, other)
    current = "__version__ = '0.1.7'\ncuda_visible_device_count = lambda: 1\n"
    bindings = {
        "current": current + "admit_host = host_demand = None\n",
        # The same version built from other sources, and bindings without host admission
        # on a worker with no device, where the software is still what the refusal names.
        "rebuilt": current + "admit_host = host_demand = None\nREBUILT = True\n",
        "older": current.replace("lambda: 1", "lambda: 0"),
    }
    wheels = {
        name: _runtime_wheel(tmp_path / name / "dinkster_runtime-0.1.7-py3-none-any.whl", text)
        for name, text in bindings.items()
    }
    for name, wheel in wheels.items():
        with ZipFile(wheel) as archive:
            archive.extractall(tmp_path / name / "installed")
    for name in ("current", "older"):
        addon(tmp_path / name / "addon-wheel", wheels[name], ("minimax-h3",))
        (wheel,) = (tmp_path / name / "addon-wheel").glob("*.whl")
        with ZipFile(wheel) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            headers = BytesParser().parsebytes(archive.read(metadata))
            archive.extractall(tmp_path / name / "addon")
        # Only the add-on brings the runtime and the cuBLAS its library links.
        assert [Requirement(r).name for r in headers.get_all("Requires-Dist", [])] == [
            "dinkster-runtime",
            "nvidia-cublas",
        ]
        assert "Private :: Do Not Upload" in headers.get_all("Classifier", [])

    def install(*paths: Path) -> dict[str, Any]:
        # Import in a fresh process: the route selection is read once per worker.
        result = subprocess.run(
            [sys.executable, "-I", "-c", _ORDINARY_INSTALL, str(h3), str(other), *map(str, paths)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    python = install()
    rust = install(tmp_path / "current/addon", tmp_path / "current/installed")
    assert python["loaded"] == ["NoneType", "NoneType"] and python["imported"] == []
    # The other family is not listed, so its file loads in Python.
    assert rust["loaded"] == ["NativeVAE", "NoneType"]
    assert rust["imported"] == ["dinkster_native_addon", "dinkster_runtime"]
    assert rust["count"] == len(rust["catalog"])
    # One catalog carries every MiniMax H3 identity a saved graph can hold, so a graph keeps
    # its nodes, values and links on either install.
    catalog = rust["catalog"]
    assert rust["signatures"] == python["signatures"]
    for node in ("continue_h3", "join_h3", "apply_h3_control_latent"):
        assert f"dinkster.minimax.{node}" in catalog
    assert not {"dinkster.minimax.load_native_h3", "dinkster.minimax.decode_h3_video"} & set(
        catalog
    )
    # Only what the Rust route alone samples is laid out differently without it: a wired
    # pin stays with the reason beside it, an unwired one and the node are not offered.
    rust_only = {
        "apply_h3_control_latent": None,
        "mini_max_h3_add_guide": "guide_latent",
        "mini_max_h3_reference_to_video": "audio_latent",
    }
    assert {t for t in catalog if catalog[t] != python["catalog"][t]} == {
        f"dinkster.minimax.{node}" for node in rust_only
    }
    for node, name in rust_only.items():
        offered = catalog[f"dinkster.minimax.{node}"]
        kept = python["catalog"][f"dinkster.minimax.{node}"]
        shown, reason = json.dumps(offered), json.dumps(kept)
        assert "which this install lacks" in reason and "which this install lacks" not in shown
        if name is None:
            assert kept["searchVisibility"] == "hidden" and "searchVisibility" not in offered
        else:
            assert f'"id": "{name}"' in shown and f'"formula": "linked({name})"' not in shown
            assert reason.count(f'"formula": "linked({name})"') == 3

    # A runtime the add-on was not built for, or one the pack is too new for, refuses the
    # route's file by name and still leaves the other family to Python.
    rebuilt = install(tmp_path / "current/addon", tmp_path / "rebuilt/installed")
    assert "another build of 0.1.7" in rebuilt["loaded"][0] and rebuilt["loaded"][1] == "NoneType"
    older = install(tmp_path / "older/addon", tmp_path / "older/installed")
    assert "has no admit_host, host_demand" in older["loaded"][0]
    assert older["loaded"][1] == "NoneType"
    assert rebuilt["catalog"] == older["catalog"] == catalog


def _no_library() -> int:
    raise FileNotFoundError("Could not locate libdinkster_ffi.so")


@pytest.mark.parametrize(
    "runtime, reason",
    [
        (None, "not installed"),
        (SimpleNamespace(__version__="0.1.6"), "is 0.1.6 and the add-on was built for 0.1.7"),
        (SimpleNamespace(__version__="0.1.7", cuda_visible_device_count=lambda: 0), "no CUDA"),
        (SimpleNamespace(__version__="0.1.7", cuda_visible_device_count=_no_library), "library"),
    ],
)
def test_a_listed_route_that_cannot_run_refuses_its_files_and_leaves_others_to_python(
    monkeypatch: pytest.MonkeyPatch, runtime: object, reason: str
) -> None:
    from dinkster_api.v1 import LocalAssetRef
    from dinkster_pack_helpers import native_runtime

    class Handle(native_runtime.NativeHandle):
        native_route = "probe"

    for cached in (
        native_runtime.selection,
        native_runtime._route_refusal,
    ):
        monkeypatch.setattr(native_runtime, cached.__name__, cache(cached.__wrapped__))
    monkeypatch.setitem(
        sys.modules,
        native_runtime.ADDON,
        SimpleNamespace(ROUTES=("probe",), RUNTIME="0.1.7", RUNTIME_BUILD="build"),
    )
    monkeypatch.setitem(sys.modules, "dinkster_runtime", runtime)
    monkeypatch.setattr(native_runtime, "_installed_build", lambda: "build")
    monkeypatch.setattr(native_runtime, "_offered", {})
    native_runtime.offer_route("probe", lambda kind, asset: Handle() if kind == "vae" else None)
    native_runtime.offer_route("unlisted", lambda kind, asset: Handle())
    asset = LocalAssetRef("file", "file", 1, "file")
    with pytest.raises(native_runtime.UnsupportedNativeCapability, match=reason):
        native_runtime.load_native("vae", asset)
    assert native_runtime.load_native("diffusion", asset) is None
    # A handle names the operation its route lacks, and optional probes still find nothing.
    with pytest.raises(native_runtime.UnsupportedNativeCapability, match="'clone' operation"):
        getattr(Handle(), "clone")  # noqa: B009
    assert getattr(Handle(), "clone", None) is None


def test_native_wheels_supply_text_runtime_and_only_native_catalogs(tmp_path: Path) -> None:
    import dinkster_llm
    import dinkster_minimax
    from dinkster_llm.qwen3 import LoadQwen3

    assert LoadQwen3 not in dinkster_llm.NODES
    assert dinkster_minimax.LoadNativeMiniMaxH3 not in dinkster_minimax.NODES
    standard = dinkster_minimax.MiniMaxH3ImageToVideo.schema()
    assert [i.id for i in standard.inputs if i.id.endswith("vae") and i.required] == ["vae"]
    assert not any(
        i.id == "native_vae" for cls in dinkster_minimax.NODES for i in cls.schema().inputs
    )
    build(tmp_path)
    installed = tmp_path / "installed"
    dependencies = set()
    for wheel in tmp_path.glob("*.whl"):
        with ZipFile(wheel) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            headers = BytesParser().parsebytes(archive.read(metadata))
            assert headers["Version"].endswith("+native")
            dependencies.update(Requirement(r) for r in headers.get_all("Requires-Dist", []))
            archive.extractall(installed)
    assert not {r.name for r in dependencies} & {"torch", "dinkster-inference"}
    assert Requirement("dinkster-runtime[text]==0.1.7") in dependencies

    # Import in a fresh process: pytest has already imported the full catalogs.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import json
import sys
from pathlib import Path
from importlib import import_module
from dinkster_workers import load_manifest
from dinkster_workers.doctor import prepare_catalog
from dinkster_workers.pack_wheel import installed_pack_manifests

sys.path.insert(0, sys.argv[1])
nodes = set()
for _, path in installed_pack_manifests(Path(sys.argv[1])):
    report = prepare_catalog(path, environment={'PYTHONPATH': sys.argv[1]})
    assert report.ok, report.to_json()
    manifest = load_manifest(path)
    module, attr = manifest.nodes_entry.split(':')
    classes = getattr(import_module(module), attr)
    english = next(json.loads(c.data) for c in manifest.locale_catalogs if c.locale == 'en')
    assert set(english['nodes']) == {cls.schema().node_type for cls in classes}
    nodes.update(cls.__name__ for cls in classes)
assert {'LoadNativeMiniMaxH3', 'CLIPTextEncode', 'KSampler', 'LoraLoaderModelOnly'} <= nodes
assert {'DecodeMiniMaxH3Audio', 'DecodeMiniMaxH3Video'} <= nodes
assert {'MiniMaxH3Continue', 'MiniMaxH3Join'} <= nodes
assert 'MiniMaxMusic3TextEncode' not in nodes
from dinkster_sampling import KSampler
widgets = {i.id: i.widget for i in KSampler.schema().inputs}
assert [o.value for o in widgets['scheduler'].options] == ['simple']
samplers = {o.value for o in widgets['sampler_name'].options}
assert samplers == {'res_multistep', 'euler', 'heun', 'dpmpp_2m', 'uni_pc', 'uni_pc_bh2'}
assert widgets['steps'].max == 1000
assert widgets['denoise'].min == widgets['denoise'].max == 1.0
from dinkster_schema import failed_rules
valid = dict(scheduler='simple', sampler_name='res_multistep', steps=1000, denoise=1.0)
assert not failed_rules(KSampler.schema(), valid)
for name in ('uni_pc', 'uni_pc_bh2'):
    assert not failed_rules(KSampler.schema(), valid | dict(sampler_name=name, steps=999))
for change in (
    dict(scheduler='normal'), dict(sampler_name='uni_pc'), dict(sampler_name='uni_pc_bh2'),
    dict(sampler_name='euler_ancestral'),
    dict(steps=1001), dict(steps=0), dict(denoise=0.8),
):
    assert failed_rules(KSampler.schema(), valid | change), change
from dinkster_minimax import MiniMaxH3ImageToVideo
native = MiniMaxH3ImageToVideo.schema()
assert [i.id for i in native.inputs if i.id.endswith('vae') and i.required] == ['native_vae']
""",
            str(installed),
        ],
        check=True,
    )
