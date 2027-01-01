from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO, Never, cast

import numpy as np
import pytest
from dinkster_api.v1 import Item, Members, Record
from dinkster_media.image.ported import glsl as glsl_module
from dinkster_media.image.ported.glsl import DEFAULT_FRAGMENT_SHADER, NativeGlslShader
from numpy.lib.format import write_array_header_1_0


def _image(batch: int = 1, height: int = 2, width: int = 3) -> np.ndarray:
    values = np.arange(batch * height * width * 3, dtype=np.float32)
    return values.reshape(batch, height, width, 3) / max(1, values.size - 1)


def _outputs(batch: int, height: int, width: int) -> tuple[np.ndarray, ...]:
    return tuple(
        np.full((batch, height, width, 4), index / 4, dtype=np.float32) for index in range(4)
    )


def _renderer_unavailable(reason: str) -> Never:
    if sys.platform == "linux" and os.environ.get("GITHUB_ACTIONS") == "true":
        pytest.fail(reason)
    pytest.skip(reason)


def _run_angle_renderer_or_skip(
    request: Path,
    expected_shape: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        return glsl_module._run_isolated_renderer(request, expected_shape)
    except RuntimeError as exc:
        if str(exc).startswith("GLSL shader execution is unavailable:"):
            _renderer_unavailable(str(exc))
        raise


@pytest.mark.parametrize(
    ("size_mode", "width", "height"),
    ((Record("from_input", {}), 512, 512), (Record("custom", {"width": 5, "height": 4}), 5, 4)),
)
def test_native_execute_takes_the_size_choice_and_members_in_position_order(
    monkeypatch: pytest.MonkeyPatch, size_mode: Record, width: int, height: int
) -> None:
    captured: dict[str, object] = {}

    def execute_glsl(**kwargs: object) -> dict[str, np.ndarray]:
        captured.update(kwargs)
        return {f"image{index}": output for index, output in enumerate(_outputs(1, 4, 5))}

    monkeypatch.setattr(glsl_module, "_execute_glsl", execute_glsl)
    first, second = _image(), _image(height=3)
    result = NativeGlslShader.execute(
        size_mode=size_mode,
        images=Members((Item("image1", first), Item("image0", second))),
        floats=Members((Item("u_float3", None), Item("u_float0", 2.5))),
    )

    assert captured["size_mode"] == size_mode.key
    assert (captured["width"], captured["height"]) == (width, height)
    images = cast(dict[str, object], captured["images"])
    assert list(images) == ["u_image0", "u_image1"]
    assert images["u_image0"] is first and images["u_image1"] is second
    assert captured["floats"] == {"u_float0": 0.0, "u_float1": 2.5}
    assert captured["ints"] == {} and captured["curves"] == {}
    assert list(result) == ["IMAGE0", "IMAGE1", "IMAGE2", "IMAGE3"]


@pytest.mark.parametrize(
    ("status", "error_type", "message"),
    [
        (
            {"ok": False, "kind": "unavailable", "message": "no ANGLE wheel"},
            RuntimeError,
            "execution is unavailable: no ANGLE wheel",
        ),
        (
            {"ok": False, "kind": "shader", "message": "syntax error"},
            ValueError,
            "compilation failed: syntax error",
        ),
        (
            {"ok": False, "kind": "runtime", "message": "context lost"},
            RuntimeError,
            "execution failed: context lost",
        ),
    ],
)
def test_parent_translates_child_refusals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")

    def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
        return subprocess.CompletedProcess([], 2, "", "")

    monkeypatch.setattr("dinkster_media.image.ported.glsl.subprocess.run", run)
    with pytest.raises(error_type, match=message):
        glsl_module._run_isolated_renderer(request, (1, 1, 1, 4))


def test_parent_translates_child_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")

    def timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(["python"], 30)

    monkeypatch.setattr("dinkster_media.image.ported.glsl.subprocess.run", timeout)
    with pytest.raises(RuntimeError, match="exceeded 30 seconds"):
        glsl_module._run_isolated_renderer(request, (1, 1, 1, 4))


def test_parent_refuses_unbounded_child_output_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")

    def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        (tmp_path / "status.json").write_text('{"ok":true}', encoding="utf-8")
        with (tmp_path / "output-0.npy").open("wb") as file:
            write_array_header_1_0(
                file,
                {"descr": "<f4", "fortran_order": False, "shape": (1_000_000_000, 4)},
            )
            file.write(bytes(16))
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr("dinkster_media.image.ported.glsl.subprocess.run", run)
    monkeypatch.setattr(
        np,
        "load",
        lambda *_args, **_kwargs: pytest.fail("invalid child output reached np.load"),
    )
    with pytest.raises(RuntimeError, match="invalid output 0"):
        glsl_module._run_isolated_renderer(request, (1, 1, 1, 4))


@pytest.mark.skipif(os.name == "nt", reason="Windows denies replacing an open file")
def test_parent_reads_from_validated_descriptor_when_output_path_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "output-0.npy"
    expected = np.ones((1, 1, 1, 4), dtype=np.float32)
    np.save(path, expected, allow_pickle=False)
    replacement = tmp_path / "replacement.npy"
    np.save(replacement, np.full(expected.shape, 9, dtype=np.float32), allow_pickle=False)
    read_header = np.lib.format.read_array_header_1_0

    def read_then_replace(file: BinaryIO, *, max_header_size: int):
        header = read_header(file, max_header_size=max_header_size)
        replacement.replace(path)
        return header

    monkeypatch.setattr(np.lib.format, "read_array_header_1_0", read_then_replace)

    output = glsl_module._load_child_output(path, index=0, expected_shape=expected.shape)

    np.testing.assert_array_equal(output, expected)
    assert output.flags.writeable is True


def test_angle_child_renders_mrt_multipass_and_typed_uniforms(tmp_path: Path) -> None:
    missing = [name for name in ("comfy_angle", "OpenGL") if importlib.util.find_spec(name) is None]
    if missing:
        _renderer_unavailable(f"ANGLE dependencies unavailable: {', '.join(missing)}")
    source = """#version 300 es
#pragma passes 2
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_image0;
uniform sampler2D u_image1;
uniform sampler2D u_curve0;
uniform vec2 u_resolution;
uniform float u_float0;
uniform int u_int0;
uniform bool u_bool0;
uniform int u_pass;
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
layout(location = 1) out vec4 fragColor1;
layout(location = 2) out vec4 fragColor2;
layout(location = 3) out vec4 fragColor3;
void main() {
    vec4 base = u_pass == 0 ? texture(u_image1, v_texCoord) : texture(u_image0, v_texCoord);
    float typed = u_float0 + float(u_int0) * 0.01 + (u_bool0 ? 0.04 : 0.0);
    fragColor0 = base + vec4(typed + (u_pass == 0 ? 0.0 : 0.1), 0.0, 0.0, 0.0);
    fragColor1 = vec4(texture(u_curve0, vec2(0.5, 0.5)).r);
    fragColor2 = vec4(float(u_int0), float(u_bool0), float(u_pass), 1.0);
    fragColor3 = vec4(u_resolution / 10.0, float(u_pass), 1.0);
}
"""
    image = np.asarray(
        [[[[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]], [[0.6, 0.7, 0.8], [0.9, 1.0, 0.2]]]],
        dtype=np.float32,
    )
    request = glsl_module._write_request(
        tmp_path,
        source=source,
        width=2,
        height=2,
        images=[("u_image1", image)],
        floats=[("u_float0", 0.2)],
        ints=[("u_int0", 3)],
        bools=[("u_bool0", True)],
        curves=[("u_curve0", np.linspace(0, 1, 256, dtype=np.float32))],
    )
    image0, image1, image2, image3 = _run_angle_renderer_or_skip(request, (1, 2, 2, 4))
    expected0 = np.ones((1, 2, 2, 4), dtype=np.float32)
    expected0[..., :3] = image
    expected0[..., 0] += 0.64
    np.testing.assert_allclose(image0, expected0, rtol=0, atol=2e-6)
    np.testing.assert_allclose(image1, 0.5, rtol=0, atol=2e-3)
    expected2 = np.broadcast_to([3.0, 1.0, 1.0, 1.0], image2.shape)
    expected3 = np.broadcast_to([0.2, 0.2, 1.0, 1.0], image3.shape)
    np.testing.assert_allclose(image2, expected2, rtol=0, atol=1e-6)
    np.testing.assert_allclose(image3, expected3, rtol=0, atol=1e-6)


def test_angle_child_expands_single_channel_images_to_grayscale(tmp_path: Path) -> None:
    missing = [name for name in ("comfy_angle", "OpenGL") if importlib.util.find_spec(name) is None]
    if missing:
        _renderer_unavailable(f"ANGLE dependencies unavailable: {', '.join(missing)}")
    grayscale = np.asarray([[[[0.1], [0.7]]]], dtype=np.float32)
    request = glsl_module._write_request(
        tmp_path,
        source=DEFAULT_FRAGMENT_SHADER,
        width=2,
        height=1,
        images=[("u_image0", grayscale)],
        floats=[],
        ints=[],
        bools=[],
        curves=[],
    )

    image0, _image1, _image2, _image3 = _run_angle_renderer_or_skip(request, (1, 1, 2, 4))

    expected = np.ones((1, 1, 2, 4), dtype=np.float32)
    expected[..., :3] = grayscale
    np.testing.assert_allclose(image0, expected, rtol=0, atol=1e-6)
    reference = np.broadcast_to(
        np.array([0.2, 0.7], dtype=np.float32)[:, None, None, None], (2, 3, 5, 3)
    ).copy()
    for policy, levels in (
        ("repeat the last", [0.2, 0.7, 0.7]),
        ("cycle", [0.2, 0.7, 0.2]),
        ("stop at the shorter", [0.2, 0.7]),
    ):
        result = NativeGlslShader.execute(
            size_mode=Record("from_input", {}),
            images=Members(
                (
                    Item("image0", np.zeros((3, 1, 2, 3), dtype=np.float32)),
                    Item("image1", reference),
                )
            ),
            fragment_shader=DEFAULT_FRAGMENT_SHADER.replace("u_image0", "u_image1"),
            if_counts_differ=policy,
        )["IMAGE0"]
        expected = np.ones((len(levels), 1, 2, 4), dtype=np.float32)
        expected[..., :3] = np.array(levels)[:, None, None, None]
        np.testing.assert_allclose(np.asarray(result), expected, rtol=0, atol=1e-6)
