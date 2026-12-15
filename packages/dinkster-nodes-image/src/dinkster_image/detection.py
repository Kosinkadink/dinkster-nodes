"""Region construction, selection and full-frame mask conversion."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    IMAGE_TYPE,
    BooleanWidget,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Node,
    NodeSchema,
    Output,
    Region,
    RegionItem,
    Regions,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    StringWidget,
    TypeExpr,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOLEAN
from dinkster_pack_helpers.declaration_types import FLOAT as FLOAT
from dinkster_pack_helpers.declaration_types import INT as INT
from dinkster_pack_helpers.declaration_types import MASK as MASK
from dinkster_pack_helpers.declaration_types import REGION as REGIONS
from dinkster_pack_helpers.declaration_types import STRING as STRING
from scipy import ndimage

from .drawing import draw_region_masks
from .support import MAX_DIMENSION
from .support import combo_input as _combo
from .support import mask_array as _mask_array
from .support import number_input as _number
from .support import validate_canvas as _validate_canvas

_SEARCH = ("box", "bbox", "bounding box", "detection", "region", "segs")
_SORT_KEYS = ("score", "area", "left", "top", "label")


class CreateRegion(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.region.create",
            display_name="Create Region",
            category="image/region",
            search_terms=_SEARCH,
            body=(
                _number("x", FLOAT, 0.0, step=1.0),
                _number("y", FLOAT, 0.0, step=1.0),
                _number("width", FLOAT, 512.0, minimum=0.0, step=1.0),
                _number("height", FLOAT, 512.0, minimum=0.0, step=1.0),
                Input("label", STRING, required=False, default="", widget=StringWidget()),
                Input("mask", MASK, required=False),
                Output("regions", REGIONS),
            ),
            replacements=(
                ReplacementRule(
                    "PrimitiveBoundingBox",
                    source_body=(
                        *(
                            _number(name, INT, 0 if name in ("x", "y") else 512, step=1)
                            for name in ("x", "y", "width", "height")
                        ),
                        Output("BOUNDING_BOX", REGIONS),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.region.create",
                            inputs={
                                name: MappingSource.copy(name)
                                for name in ("x", "y", "width", "height")
                            },
                            outputs={"regions": "BOUNDING_BOX"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        x: float = 0.0,
        y: float = 0.0,
        width: float = 512.0,
        height: float = 512.0,
        label: str = "",
        mask: object = ABSENT,
    ) -> Mapping[str, object]:
        pixels = None
        size = None
        if mask is not ABSENT and mask is not None:
            array = _mask_array(mask)
            if len(array) != 1:
                raise ValueError("Create Region expects one mask")
            pixels = array[0]
            size = (pixels.shape[0], pixels.shape[1])
        return cls.outputs(
            regions=Regions(
                ((RegionItem(Region(x, y, width, height), label or None, mask=pixels),),), size
            )
        )


class RegionInformation(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        coordinates = ("x", "y", "width", "height", "center_x", "center_y")
        source_outputs = ("x_min", "y_min", "width", "height", "center_x", "center_y")
        return NodeSchema(
            node_type="dinkster.image.region.information",
            display_name="Region Information",
            category="image/region",
            search_terms=_SEARCH,
            body=(
                Input("regions", REGIONS),
                Output("regions", REGIONS),
                *(
                    Output(
                        name, TypeExpr.list_of(TypeExpr.list_of(kind)), label=name.replace("_", " ")
                    )
                    for name, kind in (
                        ("x", FLOAT),
                        ("y", FLOAT),
                        ("width", FLOAT),
                        ("height", FLOAT),
                        ("center_x", FLOAT),
                        ("center_y", FLOAT),
                        ("label", STRING),
                        ("score", FLOAT),
                        ("area", FLOAT),
                        ("has_mask", BOOLEAN),
                    )
                ),
            ),
            replacements=(
                ReplacementRule(
                    "BboxToInt",
                    source_body=(
                        Input("bboxes", REGIONS),
                        _number("index", INT, 0, minimum=0, maximum=99999999, step=1),
                        *(Output(name, INT) for name in source_outputs),
                    ),
                    migration=ReplacementMigration(("bboxes", "index")),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.region.information",
                            nodes={
                                "index": ReplacementNode("dinkster.utilities.primitive_int"),
                                **{
                                    f"{name}_{part}": ReplacementNode(node_type)
                                    for name in coordinates
                                    for part, node_type in (
                                        ("frame", "dinkster.utilities.get_item_from_list"),
                                        ("box", "dinkster.utilities.get_item_from_list"),
                                        ("integer", "dinkster.utilities.math_expression"),
                                    )
                                },
                            },
                            inputs={
                                "regions": MappingSource.copy("bboxes"),
                                "index:value": MappingSource.copy("index"),
                                **{
                                    f"{name}_{part}:{field}": MappingSource.constant(value)
                                    for name in coordinates
                                    for part, field, value in (
                                        ("box", "index", 0),
                                        ("integer", "expression", "a"),
                                    )
                                },
                            },
                            input_families={
                                f"{name}_integer:values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build("a", inputs={})
                                )
                                for name in coordinates
                            },
                            links=tuple(
                                link
                                for name in coordinates
                                for link in (
                                    ReplacementLink(name, f"{name}_frame:list"),
                                    ReplacementLink("index:INT", f"{name}_frame:index"),
                                    ReplacementLink(f"{name}_frame:item", f"{name}_box:list"),
                                    ReplacementLink(f"{name}_box:item", f"{name}_integer:values.a"),
                                )
                            ),
                            outputs={
                                f"{name}_integer:INT": source
                                for name, source in zip(coordinates, source_outputs, strict=True)
                            },
                            warning="With several boxes in a frame, the selection counts frames "
                            "instead of boxes.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, regions: Regions) -> Mapping[str, object]:
        values: dict[str, object] = {"regions": regions}
        for name in ("x", "y", "width", "height"):
            values[name] = [
                [float(getattr(item.box, name)) for item in frame] for frame in regions.frames
            ]
        values["center_x"] = [
            [float(item.box.x + item.box.width / 2) for item in frame] for frame in regions.frames
        ]
        values["center_y"] = [
            [float(item.box.y + item.box.height / 2) for item in frame] for frame in regions.frames
        ]
        values["label"] = [[item.label or "" for item in frame] for frame in regions.frames]
        values["score"] = [
            [item.score if item.score is not None else 0.0 for item in frame]
            for frame in regions.frames
        ]
        values["area"] = [
            [float(item.box.width * item.box.height) for item in frame] for frame in regions.frames
        ]
        values["has_mask"] = [[item.mask is not None for item in frame] for frame in regions.frames]
        return cls.outputs(**values)


class FilterRegions(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.region.filter",
            display_name="Filter Regions",
            category="image/region",
            search_terms=_SEARCH,
            body=(
                Input("regions", REGIONS),
                Input("labels", STRING, required=False, default="", widget=StringWidget()),
                Input(
                    "object_indices",
                    STRING,
                    required=False,
                    default="",
                    widget=StringWidget(),
                    tooltip="Zero-based numbers, e.g. 0,2,3. Empty selects all.",
                ),
                _number("min_score", FLOAT, 0.0, minimum=0.0, maximum=1.0, step=0.01),
                _number("min_area", FLOAT, 0.0, minimum=0.0, step=1.0),
                _number("max_area", FLOAT, 0.0, minimum=0.0, step=1.0),
                _number("max_results", INT, 0, minimum=0, step=1),
                Output("regions", REGIONS),
                Output("count", TypeExpr.list_of(INT)),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        regions: Regions,
        labels: str = "",
        object_indices: str = "",
        min_score: float = 0.0,
        min_area: float = 0.0,
        max_area: float = 0.0,
        max_results: int = 0,
    ) -> Mapping[str, object]:
        if not all(math.isfinite(value) for value in (min_score, min_area, max_area)):
            raise ValueError("region filter bounds must be finite")
        if max_results < 0:
            raise ValueError("max_results must be non-negative")
        allowed = frozenset(part.strip() for part in labels.split(",") if part.strip())
        indices = None
        if object_indices.strip():
            indices = frozenset(
                int(part.strip()) for part in object_indices.split(",") if part.strip()
            )
            if any(index < 0 for index in indices):
                raise ValueError("region numbers must be zero or greater")
        frames: list[tuple[RegionItem, ...]] = []
        for frame in regions.frames:
            kept: list[RegionItem] = []
            for index, item in enumerate(frame):
                area = item.box.width * item.box.height
                if indices is not None and index not in indices:
                    continue
                if allowed and item.label not in allowed:
                    continue
                if (item.score if item.score is not None else 0.0) < min_score:
                    continue
                if area < min_area or (max_area > 0 and area > max_area):
                    continue
                kept.append(item)
            frames.append(tuple(kept[:max_results] if max_results else kept))
        return cls.outputs(
            regions=Regions(tuple(frames), regions.image_size),
            count=[len(frame) for frame in frames],
        )


class SortRegions(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.region.sort",
            display_name="Sort Regions",
            category="image/region",
            search_terms=_SEARCH,
            body=(
                Input("regions", REGIONS),
                _combo("key", _SORT_KEYS, "score"),
                Input("descending", BOOLEAN, required=False, default=True),
                Output("regions", REGIONS),
            ),
        )

    @classmethod
    def execute(
        cls, *, regions: Regions, key: str = "score", descending: bool = True
    ) -> Mapping[str, object]:
        if key not in _SORT_KEYS:
            raise ValueError(f"unknown region sort key: {key}")

        def value(item: RegionItem) -> float | str:
            if key == "label":
                return item.label or ""
            if key == "score":
                return item.score if item.score is not None else 0.0
            if key == "area":
                return float(item.box.width * item.box.height)
            return float(item.box.x if key == "left" else item.box.y)

        return cls.outputs(
            regions=Regions(
                tuple(
                    tuple(sorted(frame, key=value, reverse=descending)) for frame in regions.frames
                ),
                regions.image_size,
            )
        )


class RegionsToMasks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.region.to_masks",
            display_name="Regions to Masks",
            category="image/region",
            search_terms=_SEARCH,
            body=(
                Input("regions", REGIONS),
                _number("width", INT, 512, minimum=1, maximum=MAX_DIMENSION, step=1),
                _number("height", INT, 512, minimum=1, maximum=MAX_DIMENSION, step=1),
                _number("dilation", INT, 0, minimum=-4096, maximum=4096, step=1),
                Input(
                    "tapered_corners",
                    BOOLEAN,
                    required=False,
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("masks", TypeExpr.list_of(TypeExpr.list_of(MASK))),
                Output("combined", MASK),
                # The node shows every region of a frame told apart, without a socket.
                Output(
                    "drawn",
                    TypeExpr.concrete(IMAGE_TYPE),
                    preview=True,
                    visible=False,
                    optional=True,
                ),
            ),
        )
        selected = ReplacementCase.build(
            schema.node_type,
            when=ReplacementPredicate.any_of(
                ReplacementPredicate.input_connected("object_indices"),
                ReplacementPredicate.all_of(
                    ReplacementPredicate.value_present("object_indices"),
                    ReplacementPredicate.not_(
                        ReplacementPredicate.value_equals("object_indices", "")
                    ),
                ),
            ),
            nodes={"select": ReplacementNode("dinkster.image.region.filter")},
            inputs={
                "select:regions": MappingSource.copy("track_data"),
                "select:object_indices": MappingSource.copy("object_indices"),
            },
            links=(ReplacementLink("select:regions", "regions"),),
            outputs={"combined": "masks"},
        )
        all_regions = ReplacementCase.build(
            schema.node_type,
            inputs={"regions": MappingSource.copy("track_data")},
            outputs={"combined": "masks"},
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="SAM3_TrackToMask",
                    source_body=(
                        Input("track_data", REGIONS),
                        Input("object_indices", STRING, default="", widget=StringWidget()),
                        Output("masks", MASK),
                    ),
                    cases=(selected, all_regions),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        regions: Regions,
        width: int = 512,
        height: int = 512,
        dilation: int = 0,
        tapered_corners: bool = True,
    ) -> Mapping[str, object]:
        if regions.image_size is not None:
            height, width = regions.image_size
        _validate_canvas(width, height, max(1, len(regions.frames)))
        masks: list[list[np.ndarray]] = []
        shown: list[list[tuple[RegionItem, np.ndarray]]] = []
        combined = np.zeros((len(regions.frames), height, width), dtype=np.float32)
        for index, frame in enumerate(regions.frames):
            frame_masks: list[np.ndarray] = []
            for item in frame:
                pixels = item.to_mask(width, height)
                if dilation:
                    footprint = ndimage.generate_binary_structure(2, 1 if tapered_corners else 2)
                    operation = ndimage.maximum_filter if dilation > 0 else ndimage.minimum_filter
                    for _ in range(abs(dilation)):
                        pixels = operation(pixels, footprint=footprint, mode="constant", cval=0)
                frame_masks.append(pixels[None])
                np.maximum(combined[index], pixels, out=combined[index])
            masks.append(frame_masks)
            shown.append([(item, mask[0]) for item, mask in zip(frame, frame_masks, strict=True)])
        drawn = draw_region_masks(shown, width, height) if shown else ABSENT
        return cls.outputs(masks=masks, combined=combined, drawn=drawn)


REGION_NODES: tuple[type[Node], ...] = (
    CreateRegion,
    RegionInformation,
    FilterRegions,
    SortRegions,
    RegionsToMasks,
)
