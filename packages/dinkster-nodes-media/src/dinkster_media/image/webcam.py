"""Expose browser-captured camera frames as images."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    BooleanWidget,
    CustomWidgetDescriptor,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementRule,
    TypeExpr,
)


class WebcamCapture(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.webcam_capture",
            display_name="Webcam Capture",
            category="image",
            search_terms=(
                "WebcamCapture",
                "camera input",
                "live capture",
                "camera feed",
                "snapshot",
            ),
            body=(
                Input(
                    "image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    pin=False,
                    widget=CustomWidgetDescriptor(
                        "WEBCAM",
                        reads={
                            "width": "width",
                            "height": "height",
                            "capture_on_queue": "capture_on_queue",
                        },
                    ),
                ),
                *(
                    Input(
                        name,
                        TypeExpr.concrete(CORE_INT),
                        default=0,
                        widget=NumberWidget(min=0, max=16384, step=1),
                    )
                    for name in ("width", "height")
                ),
                Input(
                    "capture_on_queue",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=True,
                    tooltip=(
                        "On: take a new camera picture when you queue the run. "
                        "Off: capture a picture manually and reuse it until you take another."
                    ),
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="WebcamCapture",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={spec.id: MappingSource.copy(spec.id) for spec in schema.inputs},
                            outputs={spec.id: spec.id for spec in schema.outputs},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="WebcamCaptureCV2",
                    source_body=(
                        *(
                            Input(
                                name,
                                TypeExpr.concrete(CORE_INT),
                                default=512 if name in ("width", "height") else 0,
                                widget=NumberWidget(min=0, max=4096, step=1),
                            )
                            for name in ("x", "y", "width", "height", "cam_index")
                        ),
                        Input(
                            "release",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={name: MappingSource.copy(name) for name in ("width", "height")},
                            outputs={"IMAGE": "image"},
                            warning="The browser's camera replaces the computer's camera.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: object,
        width: int = 0,
        height: int = 0,
        capture_on_queue: bool = True,
    ) -> Mapping[str, object]:
        return cls.outputs(IMAGE=image)
