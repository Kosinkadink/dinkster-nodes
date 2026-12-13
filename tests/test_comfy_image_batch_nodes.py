"""Image dimensions use scalar sockets; rebatching uses explicit domain lists."""

from typing import Any, cast

from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    NumberWidget,
    TypeExpr,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_latent import NODES as LATENT_NODES
from dinkster_latent.rebatch import RebatchImages, RebatchLatents


def test_image_utility_socket_contracts_roundtrip() -> None:
    for node, registered, node_type, input_name, value_type, output_names in (
        (
            RebatchImages,
            LATENT_NODES,
            "dinkster.latent.rebatch_images",
            "images",
            IMAGE_TYPE,
            ("IMAGE",),
        ),
        (
            RebatchLatents,
            LATENT_NODES,
            "dinkster.latent.rebatch_latents",
            "latents",
            LATENT_TYPE,
            ("LATENT",),
        ),
    ):
        assert node in registered
        schema = node.schema()
        assert schema.node_type == node_type
        assert schema.inputs[0].id == input_name
        assert tuple(output.id for output in schema.outputs) == output_names
        if node in (RebatchImages, RebatchLatents):
            domain_type = TypeExpr.list_of(TypeExpr.concrete(value_type))
            assert schema.inputs[0].type == domain_type
            assert schema.outputs[0].type == domain_type
            size = schema.inputs[1]
            assert size.id == "batch_size" and size.type == TypeExpr.concrete(CORE_INT)
            assert size.default == 1
            assert isinstance(size.widget, NumberWidget)
            assert size.widget.min == 1 and size.widget.max == 4096
        else:
            assert schema.inputs[0].type == TypeExpr.concrete(value_type)
            assert all(output.type == TypeExpr.concrete(CORE_INT) for output in schema.outputs)
        assert schema_to_wire(schema_from_wire(schema_to_wire(schema))) == schema_to_wire(schema)


def test_rebatch_preserves_video_counts_and_attached_data() -> None:
    import pytest
    from dinkster_latent.image_dimensions import GetLatentSize

    torch = pytest.importorskip("torch")
    samples = torch.arange(5 * 4 * 3 * 2 * 3).reshape(5, 4, 3, 2, 3).float()
    mask = torch.linspace(0, 1, 5 * 3 * 2 * 3).reshape(5, 1, 3, 2, 3)
    description = {"kind": "video", "temporal": {"axis": 2, "first": 1, "stride": 4}}
    sources = [
        {
            "samples": samples[start:end],
            "noise_mask": mask[start:end],
            "batch_index": list(range(10 + start, 10 + end)),
            "description": description,
            "downscale_ratio_spacial": 8,
        }
        for start, end in ((0, 3), (3, 5))
    ]
    outputs = cast(
        list[dict[str, Any]], RebatchLatents.execute(latents=sources, batch_size=2)["LATENT"]
    )
    assert len(outputs) == 3
    torch.testing.assert_close(torch.cat([value["samples"] for value in outputs]), samples)
    torch.testing.assert_close(torch.cat([value["noise_mask"] for value in outputs]), mask)
    assert [value["batch_index"] for value in outputs] == [[10, 11], [12, 13], [14]]
    for output, clips in zip(outputs, (2, 2, 1), strict=True):
        info = GetLatentSize.execute(latent=output)
        assert info["picture_frames"] == 9 and info["batch_size"] == clips
        assert (info["pixel_width"], info["pixel_height"]) == (24, 16)

    sequence = samples[:, :, 0]
    sources = [
        {
            "samples": sequence[start:end],
            "noise_mask": mask[start:end, :, 0],
            "batch_index": list(range(20 + start, 20 + end)),
            "description": {"kind": "video", "temporal": {"axis": 0, "sizes": spans}},
        }
        for start, end, spans in ((0, 2, [1, 4]), (2, 5, [2, 7, 1]))
    ]
    outputs = cast(
        list[dict[str, Any]], RebatchLatents.execute(latents=sources, batch_size=2)["LATENT"]
    )
    torch.testing.assert_close(torch.cat([value["samples"] for value in outputs]), sequence)
    torch.testing.assert_close(torch.cat([value["noise_mask"] for value in outputs]), mask[:, :, 0])
    assert [value["batch_index"] for value in outputs] == [[20, 21], [22, 23], [24]]
    for output, frames in zip(outputs, (5, 9, 1), strict=True):
        info = GetLatentSize.execute(latent=output)
        assert info["is_video"] is True and info["picture_frames"] == frames
        assert info["batch_size"] == 1

    pictures = {"samples": sequence[:1], "description": {"kind": "picture"}}
    outputs = cast(
        list[dict[str, Any]],
        RebatchLatents.execute(latents=[sources[0], pictures], batch_size=4)["LATENT"],
    )
    assert len(outputs) == 2
    assert GetLatentSize.execute(latent=outputs[0])["picture_frames"] == 5
    assert GetLatentSize.execute(latent=outputs[1])["is_video"] is False
