"""Torch-free Hunyuan image latent node interfaces."""

from typing import cast

from dinkster_api.v1 import NumberWidget, schema_to_wire
from dinkster_hunyuan import NODES
from dinkster_hunyuan.hunyuan_latent import EmptyHunyuanImageLatent, HunyuanRefinerLatent

from tests.body_rows import advanced_ids


def test_hunyuan_image_latent_schemas_match_the_fixed_reference_contract() -> None:
    empty, refiner = EmptyHunyuanImageLatent, HunyuanRefinerLatent
    empty_schema = empty.schema()
    assert empty in NODES
    assert empty_schema.node_type == "dinkster.hunyuan.empty_hunyuan_image_latent"
    assert empty_schema.display_name == "Empty Hunyuan Image Latent"
    assert empty_schema.category == "model/latent/hunyuan image"
    assert [(input_spec.id, input_spec.default) for input_spec in empty_schema.inputs] == [
        ("width", 2048),
        ("height", 2048),
        ("batch_size", 1),
    ]
    assert [
        (
            cast(NumberWidget, input_spec.widget).min,
            cast(NumberWidget, input_spec.widget).max,
            cast(NumberWidget, input_spec.widget).step,
        )
        for input_spec in empty_schema.inputs
    ] == [(64, 16384, 32), (64, 16384, 32), (1, 4096, None)]
    assert [(output.id, output.type.types) for output in empty_schema.outputs] == [
        ("LATENT", ("LATENT",))
    ]

    refiner_schema = refiner.schema()
    assert refiner in NODES
    assert refiner_schema.node_type == "dinkster.hunyuan.hunyuan_refiner_latent"
    assert refiner_schema.display_name == "Hunyuan Latent Refiner"
    assert refiner_schema.category == "model/conditioning/hunyuan video"
    assert [(input_spec.id, input_spec.default) for input_spec in refiner_schema.inputs] == [
        ("positive", None),
        ("negative", None),
        ("latent", None),
        ("noise_augmentation", 0.1),
    ]
    noise = refiner_schema.inputs[-1]
    assert cast(NumberWidget, noise.widget) == NumberWidget(min=0.0, max=1.0, step=0.01)
    assert advanced_ids(refiner_schema.body) == ("noise_augmentation",)
    assert [(output.id, output.type.types) for output in refiner_schema.outputs] == [
        ("positive", ("CONDITIONING",)),
        ("negative", ("CONDITIONING",)),
        ("latent", ("LATENT",)),
    ]
    assert schema_to_wire(empty_schema)
    assert schema_to_wire(refiner_schema)


def test_hunyuan_refiner_reports_picture_dimensions_without_a_vae() -> None:
    import pytest
    from dinkster_latent.image_dimensions import GetLatentSize

    torch = pytest.importorskip("torch")
    source = torch.linspace(-1, 2, 2 * 64 * 1 * 3 * 5).reshape(2, 64, 1, 3, 5)
    result = HunyuanRefinerLatent.execute(
        positive=[], negative=[], latent={"samples": source}, noise_augmentation=0.1
    )
    info = GetLatentSize.execute(latent=result["latent"])
    assert info["is_video"] is False
    assert info["picture_frames"] == 1
    assert info["batch_size"] == 2
    assert (info["pixel_width"], info["pixel_height"]) == (80, 48)
