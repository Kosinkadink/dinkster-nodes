"""Check the installable worker artifacts rather than the development imports."""

import subprocess
import sys
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement

from scripts.build_native_worker import build, managed_source


def _installed_managed_pack(tmp_path: Path, pack: str) -> Path:
    from dinkster_workers import load_manifest
    from dinkster_workers.pack_wheel import build_pack_archive, wheel_filename

    source = tmp_path / "managed"
    managed_source(source, pack)
    manifest = load_manifest(source / "dinkster-pack.toml")
    assert {"torch", "dinkster-inference", "dinkster-runtime[text]==0.1.7"} <= set(
        manifest.requires_for("cuda")
    )
    wheel = tmp_path / wheel_filename(manifest)
    build_pack_archive(source, wheel)
    installed = tmp_path / "installed"
    with ZipFile(wheel) as archive:
        archive.extractall(installed)
    return installed


@pytest.mark.parametrize(
    ("pack", "loader"),
    [("flux", "load_flux"), ("wan", "load_wan"), ("qwen", "load_qwen_image")],
)
def test_a_managed_pack_keeps_its_nodes_and_installs_the_native_loader(
    tmp_path: Path, pack: str, loader: str
) -> None:
    installed = _installed_managed_pack(tmp_path, pack)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys, tomllib
from importlib import import_module
from pathlib import Path
from dinkster_workers import load_manifest
from dinkster_workers.doctor import prepare_catalog
installed, pack, loader, models = sys.argv[1:]
sys.path.insert(0, installed)
path = Path(installed) / f'dinkster_{pack}/dinkster-pack.toml'
report = prepare_catalog(path, environment={'PYTHONPATH': installed})
assert report.ok, report.to_json()
manifest = load_manifest(path)
required = tomllib.loads(path.read_text())['pack']['dependencies']['dinkster-models']
assert required == '>=' + models
module, attr = manifest.nodes_entry.split(':')
from dinkster_models.model_selections import native_loaders
assert native_loaders == []
classes = getattr(import_module(module), attr)
standard = import_module(f'dinkster_{pack}').NODES
installs = getattr(import_module(f'dinkster_{pack}.native'), loader)
assert classes == standard and native_loaders == [installs]
""",
            str(installed),
            pack,
            loader,
            version("dinkster-models"),
        ],
        check=True,
    )


def test_managed_pack_keeps_torch_nodes_and_uses_the_ordinary_vae_input(tmp_path: Path) -> None:
    installed = _installed_managed_pack(tmp_path, "minimax")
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
path = Path(sys.argv[1]) / 'dinkster_minimax/dinkster-pack.toml'
report = prepare_catalog(path, environment={'PYTHONPATH': sys.argv[1]})
assert report.ok, report.to_json()
manifest = load_manifest(path)
module, attr = manifest.nodes_entry.split(':')
classes = getattr(import_module(module), attr)
english = next(json.loads(c.data) for c in manifest.locale_catalogs if c.locale == 'en')
assert set(english['nodes']) == {cls.schema().node_type for cls in classes}
from dinkster_minimax import NODES, LoadNativeMiniMaxH3, MiniMaxH3ImageToVideo
from dinkster_minimax import DecodeMiniMaxH3Video, DecodeMiniMaxH3Audio
from dinkster_minimax import MiniMaxH3Continue, MiniMaxH3Join
assert set(NODES) < set(classes)
assert {MiniMaxH3Continue, MiniMaxH3Join} <= set(NODES)
assert set(classes).isdisjoint({LoadNativeMiniMaxH3, DecodeMiniMaxH3Video, DecodeMiniMaxH3Audio})
inputs = MiniMaxH3ImageToVideo.schema().inputs
vaes = {i.id: i.required for i in inputs if i.id.endswith('vae')}
assert vaes == {'vae': True}
assert not any(i.id == 'native_vae' for cls in classes for i in cls.schema().inputs)
""",
            str(installed),
        ],
        check=True,
    )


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
from dinkster_workers.manifest import load_pack_blueprints
from dinkster_workers.pack_wheel import installed_pack_manifests

sys.path.insert(0, sys.argv[1])
nodes = set()
for _, path in installed_pack_manifests(Path(sys.argv[1])):
    report = prepare_catalog(path, environment={'PYTHONPATH': sys.argv[1]})
    assert report.ok, report.to_json()
    # K Sampler stays one node: no blueprint puts nodes these wheels lack in its place.
    assert not load_pack_blueprints(path), path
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
