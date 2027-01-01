"""Check the installable worker artifacts rather than the development imports."""

import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement

from scripts.build_native_worker import build, managed_source


def _install_pack(source: Path, installed: Path) -> None:
    from dinkster_workers import load_manifest
    from dinkster_workers.pack_wheel import build_pack_archive, wheel_filename

    wheel = installed.parent / wheel_filename(load_manifest(source / "dinkster-pack.toml"))
    build_pack_archive(source, wheel)
    with ZipFile(wheel) as archive:
        archive.extractall(installed)


def test_installed_packs_charge_shared_native_pages_once(tmp_path: Path) -> None:
    installed = tmp_path / "installed"
    for name in ("core", "model-families"):
        _install_pack(Path("packages") / f"dinkster-nodes-{name}", installed)

    # Import the installed entries before the legacy alias in a clean worker.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import asyncio
import sys
from contextvars import Context
from pathlib import Path
from dinkster_api.v1 import PressureSignal
from dinkster_memory.governor import MemoryGovernor
from dinkster_workers import load_manifest
from dinkster_workers.host import load_consumers

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
governor = MemoryGovernor()
owners = []
for name in ('core', 'model_families'):
    module = 'dinkster_' + name
    manifest = load_manifest(root / module / 'dinkster-pack.toml')
    assert manifest.reservations_entry
    pool = Context().run(load_consumers, manifest)['native-pools']
    assert Path(sys.modules[module].__file__).is_relative_to(root)
    governor.register_shedder(pool, name=name)
    owners.append(pool)

from dinkster_pack_helpers.native_memory import native_pool, _LegacyPool
from types import SimpleNamespace
assert all(owner is native_pool for owner in owners)
assert 'dinkster_runtime' not in sys.modules

# Supply an independent registry through the runtime API on CPU-only CI.
registry = _LegacyPool()
sys.modules['dinkster_runtime'] = SimpleNamespace(native_pool=lambda: registry)

class Backend:
    device_ordinal = 0
    _handle = object()

    def __init__(self, revision):
        self.revision = revision
        self.pages = 120 + revision

    def pool_residency(self):
        return dict(revision=self.revision, host_pool=5, host_bytes=70 + self.revision,
                    device_pool=8, device_uuid='GPU-a', device_bytes=self.pages,
                    shared_context_bytes=11)

    def reclaim_vram(self, size):
        self.pages -= size
        return size

newer, older = Backend(3), Backend(1)
owners[0].track(newer)
owners[1].track(older)
pressure = PressureSignal('vram:cuda:0', 17)
with owners[0].use_devices(1):
    assert registry.trim('vram:cuda:0', 17) == 0
with registry.use_devices((2, 0), None):
    assert asyncio.run(owners[1].shed(pressure)) == 0
assert registry.footprint('vram:cuda:0') == 134
assert governor.footprint('vram:cuda:0') == 134
assert asyncio.run(owners[1].shed(pressure)) == 17
for owner in owners:
    assert governor.footprint('ram') == 73
    assert governor.footprint('vram:cuda:0') == 117
    governor.unregister_shedder(owner)
assert governor.footprint('ram') == governor.footprint('vram:cuda:0') == 0
""",
            str(installed),
        ],
        check=True,
    )


def test_managed_pack_keeps_torch_nodes_and_uses_the_ordinary_vae_input(tmp_path: Path) -> None:
    from dinkster_workers import load_manifest

    source = tmp_path / "managed"
    managed_source(source)
    manifest = load_manifest(source / "dinkster-pack.toml")
    assert manifest.name == "dinkster-model-families"
    assert any(d.pack == "dinkster-core" and d.accepts("0.0.1") for d in manifest.dependencies)
    assert {"torch", "dinkster-inference", "dinkster-runtime[text]==0.1.6"} <= set(
        manifest.requires_for("cuda")
    )
    installed = tmp_path / "installed"
    _install_pack(Path("packages/dinkster-nodes-core"), installed)
    _install_pack(source, installed)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import json, sys
from importlib import import_module
from pathlib import Path
from dinkster_workers import load_manifest
from dinkster_workers.doctor import prepare_catalog
sys.path.insert(0, sys.argv[1])
path = Path(sys.argv[1]) / 'dinkster_model_families/dinkster-pack.toml'
report = prepare_catalog(path, environment={'PYTHONPATH': sys.argv[1]})
assert report.ok, report.to_json()
manifest = load_manifest(path)
module, attr = manifest.nodes_entry.split(':')
classes = getattr(import_module(module), attr)
english = next(json.loads(c.data) for c in manifest.locale_catalogs if c.locale == 'en')
assert set(english['nodes']) == {cls.schema().node_type for cls in classes}
from dinkster_core.models.model_selections import native_loaders
from dinkster_model_families import NODES, minimax
assert classes == (*NODES, minimax.ApplyMiniMaxH3ControlLatent)
assert minimax.native.load_h3 in native_loaders
assert {minimax.MiniMaxH3Continue, minimax.MiniMaxH3Join} <= set(NODES)
assert set(NODES).isdisjoint(minimax.NATIVE_ONLY)
assert 'dinkster_runtime' not in sys.modules
inputs = minimax.MiniMaxH3ImageToVideo.schema().inputs
vaes = {i.id: i.required for i in inputs if i.id.endswith('vae')}
assert vaes == {'vae': True}
assert not any(i.id == 'native_vae' for cls in classes for i in cls.schema().inputs)
""",
            str(installed),
        ],
        check=True,
    )


def test_native_wheels_supply_text_runtime_and_only_native_catalogs(tmp_path: Path) -> None:
    from dinkster_model_families import NODES, minimax
    from dinkster_model_families.llm.qwen3 import LoadQwen3
    from dinkster_model_families.minimax.minimax_h3_latent import MiniMaxH3ImageToVideo
    from dinkster_model_families.minimax.native import LoadNativeMiniMaxH3

    assert LoadQwen3 not in NODES
    assert LoadNativeMiniMaxH3 not in NODES
    standard = MiniMaxH3ImageToVideo.schema()
    assert [i.id for i in standard.inputs if i.id.endswith("vae") and i.required] == ["vae"]
    assert not any(i.id == "native_vae" for cls in minimax.NODES for i in cls.schema().inputs)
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
    assert Requirement("dinkster-runtime[text]==0.1.6") in dependencies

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
nodes = {}
for _, path in installed_pack_manifests(Path(sys.argv[1])):
    report = prepare_catalog(path, environment={'PYTHONPATH': sys.argv[1]})
    assert report.ok, report.to_json()
    manifest = load_manifest(path)
    assert manifest.consumers_entry and manifest.reservations_entry
    module, attr = manifest.nodes_entry.split(':')
    classes = getattr(import_module(module), attr)
    english = next(json.loads(c.data) for c in manifest.locale_catalogs if c.locale == 'en')
    assert set(english['nodes']) == {cls.schema().node_type for cls in classes}
    nodes[manifest.name] = {cls.__name__ for cls in classes}
assert not {'torch', 'dinkster_inference', 'dinkster_runtime'} & sys.modules.keys()
assert nodes == {
    'dinkster-core': {
        'ExecutionPreferences', 'LoraLoaderModelOnly', 'ModelAttentionBackend',
        'MultiGPUWorkUnits', 'CLIPTextEncode', 'KSampler',
    },
    'dinkster-model-families': {
        'ApplyMiniMaxH3ControlLatent', 'DecodeMiniMaxH3Audio', 'DecodeMiniMaxH3Video',
        'LoadNativeMiniMaxH3', 'EmptyMiniMaxH3LatentAV', 'MiniMaxH3ContextWindows',
        'MiniMaxH3Continue', 'MiniMaxH3Join', 'MiniMaxH3ImageToVideo', 'MiniMaxH3AddGuide',
        'MiniMaxH3ReferenceToVideo',
    },
}
from dinkster_core.sampling import KSampler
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
from dinkster_model_families.minimax import MiniMaxH3ImageToVideo
native = MiniMaxH3ImageToVideo.schema()
assert [i.id for i in native.inputs if i.id.endswith('vae') and i.required] == ['native_vae']
""",
            str(installed),
        ],
        check=True,
    )
