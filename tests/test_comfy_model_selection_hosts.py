"""Native selection loaders cross ordinary hosts with controlled inference seams."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from dinkster_assets import MountDef, MountTable
from dinkster_workers import detect_bubblewrap

PROBE = """
import json
from pathlib import Path
from types import SimpleNamespace
from dinkster_api.v1 import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_core.models import model_selections

class VAE:
    def __init__(self, **kwargs):
        self.arguments = kwargs
        self.patcher = SimpleNamespace()
    def model_size(self):
        return len(self.arguments['sd']['weight'])
    def throw_exception_if_invalid(self):
        self.validated = True

def load(path, *, safe_load, return_metadata=False):
    assert safe_load
    data = {'weight': Path(path).read_text()}
    return (data, {'format': 'test'}) if return_metadata else data

def register_types(registry):
    from dinkster_api.v1 import register_inference_types
    register_inference_types(registry)
    model_selections.initialize_inference_process = lambda: None
    # Only the loader uses doubles. Worker startup needs real Torch and Kitchen.
    modules = {
        'torch': SimpleNamespace(tensor=lambda value: value),
        'dinkster_inference.utils': SimpleNamespace(load_torch_file=load),
        'dinkster_inference.sd': SimpleNamespace(VAE=VAE, load_vae_patcher=object()),
    }
    model_selections.importlib = SimpleNamespace(import_module=modules.__getitem__)

class Inspect(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type='selectionprobe.inspect', body=(
            Input('vae', TypeExpr.concrete('VAE')),
            Output('summary', TypeExpr.concrete('STRING')),
        ))
    @classmethod
    def execute(cls, *, vae):
        assert vae.validated
        return cls.outputs(summary=json.dumps({**vae.arguments,
            'reload': hasattr(vae.patcher, 'cached_patcher_init')}))

class ReadEncoder(Node):
    @classmethod
    def define_schema(cls):
        from dinkster_api.v1 import AssetWidget
        return NodeSchema(node_type='selectionprobe.encoder', body=(
            Input('file', TypeExpr.concrete('ASSET'),
                widget=AssetWidget(kind='model/text-encoder')),
            Input('readonly', TypeExpr.concrete('BOOLEAN')),
            Output('text', TypeExpr.concrete('STRING')),
        ), idempotent=False)
    @classmethod
    def execute(cls, *, file, readonly):
        path = file.local_path()
        if readonly:
            try:
                path.open('ab').close()
            except OSError:
                pass
            else:
                raise AssertionError('encoder grant was writable')
        return cls.outputs(text=path.read_text())

NODES = (Inspect, ReadEncoder)
"""

SCENARIO = """
import asyncio
import json
import sys
from pathlib import Path
from dinkster.compose import PackSpec, compose_serving
from dinkster_engine import ExecutionError
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral, validate
from dinkster_server.preflight import bind_model_names
from dinkster_workers import SandboxPolicy

async def main():
    mode, root, native, probe = sys.argv[1:]
    root, native, probe = Path(root), Path(native), Path(probe)
    isolated = mode != 'in-process'
    manifests = (native, probe)
    specs = [PackSpec(path, in_process=not isolated, trust_reserved=True,
        **({'worker_group':'selection-host', 'group_manifests':manifests} if isolated else {}))
        for path in manifests]
    policy = (SandboxPolicy(gpu=True, ro_binds=(str(native.parents[1]), str(root)))
        if mode == 'sandbox' else None)
    composition = await compose_serving(specs, include_default_packs=False,
        worker_env={'DINKSTER_MOUNTS_SNAPSHOT':str(root / 'snapshot.json')}, sandbox_policy=policy)
    try:
        engine = composition.make_engine(lambda event: None)
        encoder = Graph({'read':GraphNode('selectionprobe.encoder', {
            'file':json.loads((root / 'encoder-wire.json').read_text()),
            'readonly':mode == 'sandbox'})})
        for _ in range(2):
            read = await engine.run(encoder,['read'])
            assert read.outputs['read']['text'].resolve() == 'encoder bytes'
        async def run(node_type, input_id, value):
            if node_type == 'VAELoader' and isinstance(value, str):
                value = TypedLiteral('COMBO', value)
            graph = Graph({'load':GraphNode(node_type, {input_id:value}),
                'inspect':GraphNode('selectionprobe.inspect', {'vae':Link('load','VAE')})})
            bound, missing = bind_model_names(graph, composition.schemas, None)
            assert not missing, missing
            result = await engine.run(bound, ['inspect'])
            assert not result.diagnostics, result.diagnostics
            return json.loads(result.outputs['inspect']['summary'].resolve())
        assert await run('VAELoader','vae_name','pixel_space') == {
            'sd':{'pixel_space_vae':1.0},'metadata':None,'reload':False}
        assert await run('VAELoader','vae_name','real.safetensors') == {
            'sd':{'weight':'file'},'metadata':{'format':'test'},'reload':True}
        assert await run('VAELoader','vae_name','taesd') == {
            'sd':{'taesd_encoder.weight':'enc','taesd_decoder.weight':'dec',
                'vae_scale':0.18215,'vae_shift':0.0},'metadata':None,'reload':False}
        assert await run('VAELoader','vae_name',TypedLiteral('COMBO','pixel_space')) == {
            'sd':{'pixel_space_vae':1.0},'metadata':None,'reload':False}
        (root / 'model-vae-approx/taesd_encoder.safetensors').write_text('changed')
        changed = await run('VAELoader','vae_name','taesd')
        assert changed['sd']['taesd_encoder.weight'] == 'changed'
        print(json.dumps({'host':mode,'literal':True,'file':True,'pair':True,
            }))
    finally:
        await composition.close()

# Standalone host script uses the parent subprocess deadline, not pytest helpers.
asyncio.run(main())
"""


@pytest.mark.parametrize("mode", ["in-process", "isolated", "sandbox"])
def test_native_selection_loaders_in_public_hosts(tmp_path: Path, mode: str) -> None:
    if mode == "sandbox":
        capability = detect_bubblewrap()
        if not capability.available:
            pytest.skip(capability.detail)
    root = Path(__file__).resolve().parents[1]
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    probe = fixture / "dinkster-pack.toml"
    probe.write_text(
        '[pack]\nname="selection-probe"\npublisher="dinkster"\n'
        'namespaces=["selectionprobe"]\n[pack.entry]\n'
        'nodes="selection_probe:NODES"\ntypes="selection_probe:register_types"\n'
    )
    (fixture / "selection_probe.py").write_text(PROBE)
    table = MountTable(tmp_path / "snapshot.json")
    for kind, files in (
        ("model/vae", {"real.safetensors": "file"}),
        (
            "model/vae-approx",
            {"taesd_encoder.safetensors": "enc", "taesd_decoder.safetensors": "dec"},
        ),
        ("model/text-encoder", {"vendor/encoder.bin": "encoder bytes"}),
    ):
        path = tmp_path / kind.replace("/", "-")
        for relative, text in files.items():
            member = path / relative
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_text(text)
        table.add(MountDef(kind.replace("/", "-"), path, kind=kind))
        if kind != "model/text-encoder":
            table.scan(kind.replace("/", "-"))
    encoder = table.bind_name("vendor/encoder.bin", "model/text-encoder")
    assert encoder is not None
    (tmp_path / "encoder-wire.json").write_text(json.dumps(encoder.to_wire()))
    native = root / "packages/dinkster-nodes-core/dinkster-pack.toml"
    environment = {
        **os.environ,
        "DINKSTER_MOUNTS_SNAPSHOT": str(tmp_path / "snapshot.json"),
        "PYTHONPATH": os.pathsep.join((str(fixture), os.environ.get("PYTHONPATH", ""))),
    }
    result = subprocess.run(
        [sys.executable, "-c", SCENARIO, mode, str(tmp_path), str(native), str(probe)],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"pair": true' in result.stdout
