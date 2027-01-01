"""CPU tensor and ordinary-pack execution behavior for post-processing nodes."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from dinkster_inference.cli_args import args
from kornia import color

args.cpu = True

from dinkster_api.v1 import (  # noqa: E402
    CORE_FLOAT,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Output,
    Record,
    TypeExpr,
    materialize_image,
    materialize_latent,
)
from dinkster_core.latent.post_processing import BatchLatentsNode  # noqa: E402
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements  # noqa: E402
from dinkster_media.image.media_batch import Batch  # noqa: E402
from dinkster_media.image.media_lists import ListToBatch  # noqa: E402
from dinkster_media.image.ported.image_filters import ImageBlur  # noqa: E402
from dinkster_media.image.ported.post_processing import (  # noqa: E402
    ColorTransfer,
)

from dinkster.compose import PackSpec, ServingComposer, _installed_pack_spec  # noqa: E402

_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_LATENT = TypeExpr.concrete(LATENT_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)


def _members(values: Mapping[str, object]) -> Members[Item]:
    return Members(Item(key, value) for key, value in values.items())


def test_blur_accepts_masks_without_turning_width_into_channels() -> None:
    mask = torch.zeros(2, 9, 13)
    mask[0, 4, 5], mask[1, 2, 8] = 0.25, 0.75
    edge = math.exp(-2)
    kernel = (
        torch.tensor(
            [[edge * edge, edge, edge * edge], [edge, 1, edge], [edge * edge, edge, edge * edge]]
        )
        / (1 + 2 * edge) ** 2
    )
    expected = torch.zeros_like(mask)
    expected[0, 3:6, 4:7] = kernel * 0.25
    expected[1, 1:4, 7:10] = kernel * 0.75
    result = ImageBlur.execute(image=mask, blur_radius=1, sigma=0.5)["IMAGE"]
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-7)
    assert ImageBlur.execute(image=mask, blur_radius=0, sigma=0.5)["IMAGE"] is mask


def test_wavelet_color_transfer_keeps_alpha_and_reuses_the_last_reference() -> None:
    target = torch.tensor([0.3, 0.4, 0.5, 0.0]).expand(3, 13, 19, 4).clone()
    target[..., 3] = torch.linspace(0.0, 1.0, 3 * 13 * 19).reshape(3, 13, 19)
    reference = torch.tensor([[0.1, 0.8, 0.4], [0.9, 0.2, 0.6]])[:, None, None].expand(2, 7, 11, 3)
    before = target.clone()
    result = ColorTransfer.execute(
        image_target=target,
        image_ref=reference,
        method="wavelet",
        source_stats=Record("target_frame", {"target_index": 999}),
        strength=0.4,
    )["image"]
    expected = torch.tensor([[0.22, 0.56, 0.46], [0.54, 0.32, 0.54], [0.54, 0.32, 0.54]])
    torch.testing.assert_close(result[..., :3], expected[:, None, None].expand(3, 13, 19, 3))
    assert torch.equal(result[..., 3], before[..., 3])
    assert torch.equal(target, before)
    for policy, rows in (("cycle", [0, 1, 0]), ("stop at the shorter", [0, 1])):
        result = ColorTransfer.execute(
            image_target=target,
            image_ref=reference,
            method="wavelet",
            source_stats=Record("per_frame", {}),
            strength=0.4,
            if_counts_differ=policy,
        )["image"]
        torch.testing.assert_close(
            result[..., :3], expected[rows, None, None].expand(len(rows), 13, 19, 3)
        )
        torch.testing.assert_close(result[..., 3], before[: len(rows), ..., 3])


def test_batch_size_choices_keep_order_and_choose_area_with_earliest_ties() -> None:
    for kind in ("pictures", "masks", "latents"):
        planes = [
            torch.full((count, 1, height, width), value)
            for count, height, width, value in (
                (2, 2, 6, 0.25),
                (1, 4, 4, 0.5),
                (1, 1, 16, 0.75),
                (1, 3, 2, 1.0),
            )
        ]
        values = (
            [{"samples": plane} for plane in planes]
            if kind == "latents"
            else [plane.squeeze(1) if kind == "masks" else plane.movedim(1, -1) for plane in planes]
        )
        nodes = (BatchLatentsNode,) if kind == "latents" else (Batch, ListToBatch)
        for node in nodes:
            for choice, height, width in (
                ("resize to the first", 2, 6),
                ("resize to the largest", 4, 4),
                ("resize to the smallest", 3, 2),
            ):
                policy = Record(choice, {"method": "nearest-exact", "fit": "stretch"})
                inputs = (
                    {"list": values}
                    if node is ListToBatch
                    else {
                        "latents" if kind == "latents" else "items": _members(
                            {f"item{i}": value for i, value in enumerate(values)}
                        )
                    }
                )
                result = node.execute(**inputs, if_sizes_differ=policy)
                joined = result["LATENT"]["samples"] if kind == "latents" else result["batch"]
                expected = torch.tensor([0.25, 0.25, 0.5, 0.75, 1.0]).reshape(5, 1, 1, 1)
                expected = expected.expand(5, 1, height, width)
                if kind != "latents":
                    expected = expected.squeeze(1) if kind == "masks" else expected.movedim(1, -1)
                torch.testing.assert_close(joined, expected)


def test_batch_stop_names_first_differing_sizes_for_each_media_kind() -> None:
    for kind in ("pictures", "masks", "latents"):
        planes = [torch.zeros(1, 1, h, w) for h, w in ((2, 3), (2, 3), (4, 5))]
        values = (
            [{"samples": plane} for plane in planes]
            if kind == "latents"
            else [plane.squeeze(1) if kind == "masks" else plane.movedim(1, -1) for plane in planes]
        )
        nodes = (BatchLatentsNode,) if kind == "latents" else (Batch, ListToBatch)
        for node in nodes:
            inputs = (
                {"list": values}
                if node is ListToBatch
                else {
                    "latents" if kind == "latents" else "items": _members(
                        {f"item{i}": value for i, value in enumerate(values)}
                    )
                }
            )
            units = " latent cells" if kind == "latents" else ""
            with pytest.raises(
                ValueError, match=f"^The {kind} differ in size: 3 x 2 and 5 x 4{units}\\.$"
            ):
                node.execute(**inputs, if_sizes_differ=Record("stop", {}))


def test_post_processing_uses_real_cpu_inference_utilities_at_asymmetric_boundaries() -> None:
    latents = BatchLatentsNode.execute(
        latents=_members(
            {
                "latent0": {"samples": torch.ones((1, 4, 2, 3)), "batch_index": [7]},
                "latent1": {"samples": torch.zeros((2, 4, 4, 5))},
            }
        ),
    )["LATENT"]
    assert latents["samples"].shape == (3, 4, 2, 3)
    assert latents["batch_index"] == [7, 0, 1]

    target = torch.tensor(
        [[[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]], [[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]]]]
    )
    reference = 1.0 - target
    target_before = target.clone()
    transfer = ColorTransfer.execute(
        image_target=target,
        image_ref=reference,
        method="histogram",
        source_stats=Record("per_frame", {}),
        strength=1.0,
    )["image"]
    assert torch.count_nonzero(transfer - target) > 0
    torch.testing.assert_close(target, target_before)


@pytest.mark.parametrize(("stats", "target_index"), (("uniform", 0), ("target_frame", 1)))
def test_mkl_lab_shared_statistics_preserve_reference_operation_order(
    stats: str, target_index: int
) -> None:
    generator = torch.Generator().manual_seed(511)
    target = torch.rand((2, 7, 11, 3), generator=generator)
    reference = torch.rand((1, 5, 9, 3), generator=generator)
    target_before = target.clone()
    epsilon = 1e-6
    channels, pixels = target.shape[-1], target.shape[1] * target.shape[2]

    def to_lab(images: torch.Tensor, index: int) -> torch.Tensor:
        return color.rgb_to_lab(
            images[index : index + 1].to(dtype=torch.float32).permute(0, 3, 1, 2)
        )

    def pooled_statistics(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frame_count = images.shape[0]
        frame_pixels = images.shape[1] * images.shape[2]
        mean = torch.zeros((channels, 1), dtype=torch.float32)
        for index in range(frame_count):
            mean += to_lab(images, index).view(channels, -1).mean(dim=-1, keepdim=True)
        mean /= frame_count
        covariance = torch.zeros((channels, channels), dtype=torch.float32)
        for index in range(frame_count):
            centered = to_lab(images, index).view(channels, -1) - mean
            covariance += centered @ centered.T / frame_pixels
        return mean, covariance / frame_count

    def frame_statistics(lab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = lab.mean(dim=-1, keepdim=True)
        centered = lab - mean
        return mean, centered @ centered.T / pixels

    def mkl_matrix(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        source_values, source_vectors = torch.linalg.eigh(source)
        source_root = torch.sqrt(source_values.clamp_min(0)).clamp_min(epsilon)
        scaled_vectors = source_vectors * source_root.unsqueeze(0)
        middle_values, middle_vectors = torch.linalg.eigh(
            scaled_vectors.T @ reference @ scaled_vectors
        )
        middle_root = torch.sqrt(middle_values.clamp_min(0))
        inverse_scaled = source_vectors * (1.0 / source_root).unsqueeze(0)
        return (
            inverse_scaled
            @ ((middle_vectors * middle_root.unsqueeze(0)) @ middle_vectors.T)
            @ inverse_scaled.T
        )

    reference_mean, reference_covariance = pooled_statistics(reference)
    if stats == "uniform":
        source_mean, source_covariance = pooled_statistics(target)
    else:
        source_mean, source_covariance = frame_statistics(
            to_lab(target, target_index).view(channels, -1)
        )
    transform = mkl_matrix(source_covariance, reference_covariance)
    offset = reference_mean - transform @ source_mean

    def render(*, legacy_association: bool) -> torch.Tensor:
        frames = []
        for index in range(target.shape[0]):
            source = to_lab(target, index)
            flattened = source.view(channels, -1)
            corrected = (
                transform @ flattened + reference_mean - transform @ source_mean
                if legacy_association
                else transform @ flattened + offset
            )
            frames.append(
                color.lab_to_rgb(corrected.view_as(source)).squeeze(0).permute(1, 2, 0).clamp(0, 1)
            )
        return torch.stack(frames)

    expected = render(legacy_association=False)
    legacy = render(legacy_association=True)
    actual = ColorTransfer.execute(
        image_target=target,
        image_ref=reference,
        method="mkl_lab",
        source_stats=Record(stats, {"target_index": target_index}),
        strength=1.0,
    )["image"]

    assert not torch.equal(expected, legacy)
    assert torch.equal(actual, expected)
    assert torch.equal(target, target_before)


class PostProcessingSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="post-processing-fixture.source",
            body=(
                Output("target", _IMAGE),
                Output("reference", _IMAGE),
                Output("image", _IMAGE),
                Output("mask", _MASK),
                Output("latent", _LATENT),
            ),
        )

    @classmethod
    def execute(cls) -> dict[str, object]:
        target = np.arange(45, dtype=np.float32).reshape(1, 3, 5, 3) / 45
        return cls.outputs(
            target=target,
            reference=1.0 - target,
            image=np.full((1, 2, 3, 3), 0.25, dtype=np.float32),
            mask=np.arange(6, dtype=np.float32).reshape(1, 2, 3) / 5,
            latent={"samples": np.arange(24, dtype=np.float32).reshape(1, 4, 2, 3)},
        )


class PostProcessingInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="post-processing-fixture.inspect",
            body=(
                Input("source", _IMAGE),
                Input("resized", _IMAGE),
                Input("images", _IMAGE),
                Input("masks", _MASK),
                Input("latents", _LATENT),
                Input("transfer", _IMAGE),
                Output("source_pixel", _FLOAT),
                Output("resized_width", _FLOAT),
                Output("image_batch", _FLOAT),
                Output("mask_batch", _FLOAT),
                Output("latent_batch", _FLOAT),
                Output("transfer_delta", _FLOAT),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        source: Any,
        resized: Any,
        images: Any,
        masks: Any,
        latents: Any,
        transfer: Any,
    ) -> dict[str, object]:
        source = materialize_image(source)
        resized = materialize_image(resized)
        images = materialize_image(images)
        masks = materialize_image(masks)
        latents = materialize_latent(latents)
        transfer = materialize_image(transfer)
        return cls.outputs(
            source_pixel=float(source[0, 0, 0, 0]),
            resized_width=float(resized.shape[2]),
            image_batch=float(images.shape[0]),
            mask_batch=float(masks.shape[0]),
            latent_batch=float(latents["samples"].shape[0]),
            transfer_delta=float(torch.abs(transfer - source).sum()),
        )


@pytest.mark.parametrize("in_process", (True,))
def test_ordinary_manifest_executes_post_processing_dynamic_nodes_with_decoded_numpy_values(
    tmp_path: Path, in_process: bool
) -> None:
    async def scenario() -> None:
        composer = ServingComposer(worker_env={"PYTHONPATH": str(Path(__file__).parent)})
        try:
            (tmp_path / "post_processing_fixture_sources.py").write_text(
                "from test_post_processing_torch import (\n"
                "    PostProcessingInspect, PostProcessingSource,\n"
                ")\n"
                "from dinkster_api.v1 import register_inference_types\n"
                "NODES = (PostProcessingSource, PostProcessingInspect)\n",
                encoding="ascii",
            )
            source_manifest = tmp_path / "dinkster-pack.toml"
            source_manifest.write_text(
                '[pack]\nname = "post-processing-fixture"\npublisher = "dinkster"\n'
                'namespaces = ["post-processing-fixture"]\n[pack.entry]\n'
                'nodes = "post_processing_fixture_sources:NODES"\n'
                'types = "post_processing_fixture_sources:register_inference_types"\n',
                encoding="ascii",
            )
            for identity, module in (
                ("dinkster-media", "dinkster_media"),
                ("dinkster-core", "dinkster_core"),
            ):
                await composer.add_pack(
                    _installed_pack_spec(identity, module, in_process=in_process)
                )
            await composer.add_pack(PackSpec(manifest=source_manifest, in_process=in_process))
            result = await composer.composition.make_engine(lambda _event: None).run(
                migrate_node_replacements(
                    Graph(
                        nodes={
                            "source": GraphNode("post-processing-fixture.source"),
                            "resize": GraphNode(
                                "dinkster.image.resize",
                                {
                                    "input": Link("source", "target"),
                                    "method": "nearest-exact",
                                    "to.width": 4,
                                    "to.height": 0,
                                },
                                slot_variants={"to": "size", "to.fit": "stretch"},
                            ),
                            "images": GraphNode(
                                "BatchImagesNode",
                                {
                                    "images.image0": Link("source", "image"),
                                    "images.image1": Link("source", "target"),
                                },
                            ),
                            "masks": GraphNode(
                                "BatchMasksNode",
                                {
                                    "masks.mask0": Link("source", "mask"),
                                    "masks.mask1": Link("source", "mask"),
                                },
                            ),
                            "latents": GraphNode(
                                "BatchLatentsNode",
                                {
                                    "latents.latent0": Link("source", "latent"),
                                    "latents.latent1": Link("source", "latent"),
                                },
                            ),
                            "transfer": GraphNode(
                                "dinkster.image.color_transfer",
                                {
                                    "image_target": Link("source", "target"),
                                    "image_ref": Link("source", "reference"),
                                    "method": "histogram",
                                    "strength": 1.0,
                                },
                                slot_variants={"source_stats": "uniform"},
                            ),
                            "inspect": GraphNode(
                                "post-processing-fixture.inspect",
                                {
                                    "source": Link("source", "target"),
                                    "resized": Link("resize", "output"),
                                    "images": Link("images", "IMAGE"),
                                    "masks": Link("masks", "MASK"),
                                    "latents": Link("latents", "LATENT"),
                                    "transfer": Link("transfer", "image"),
                                },
                            ),
                        }
                    ),
                    composer.composition.schemas,
                ),
                ["inspect"],
            )
            output = result.outputs["inspect"]
            assert output["source_pixel"].resolve() == 0.0
            assert output["resized_width"].resolve() == 4.0
            assert output["image_batch"].resolve() == 2.0
            assert output["mask_batch"].resolve() == 2.0
            assert output["latent_batch"].resolve() == 2.0
            assert output["transfer_delta"].resolve() > 0.0
        finally:
            await composer.close()

    asyncio.run(scenario())
